//! Zero-dependency deterministic pseudorandom number generation (`SplitMix64` + `Xoshiro256PlusPlus`).
//!
//! Provides bit-for-bit reproducible uniform, Gaussian, Gamma, Beta, Dirichlet, Student-t,
//! and bounded integer sampling for Lyon-Barber-Tsai (1999) BHAR bootstrapping and synthetic
//! parity/scale generators.

use crate::error::{EventstudyError, Result};

/// SplitMix64 generator used strictly to expand a 64-bit seed into uncorrelated
/// 256-bit state for [`Xoshiro256PlusPlus`].
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initializes a `SplitMix64` stream from a 64-bit seed.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next scrambled 64-bit unsigned integer.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Deterministic `xoshiro256++` generator (Blackman & Vigna, 2021).
///
/// Period `2^256 - 1`, passes BigCrush/PractRand, and supports independent
/// stream creation via deterministic seed splitting for multi-threaded execution.
#[derive(Debug, Clone)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
    cached_normal: Option<f64>,
}

/// Precomputed reciprocal reducer replacing slow runtime `u64` division in `r % bound`
/// with bit-identical multiply-shift + single branchless conditional subtract.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FastMod64 {
    bound: u64,
    threshold: u64,
    magic: u64,
    is_pow2: bool,
}

impl FastMod64 {
    #[inline]
    pub(crate) fn new(bound: u64) -> Self {
        debug_assert!(bound >= 1);
        let is_pow2 = bound.is_power_of_two();
        let threshold = bound.wrapping_neg() % bound;
        let magic = if bound >= 2 {
            ((1u128 << 64) / (bound as u128)) as u64
        } else {
            0
        };
        Self {
            bound,
            threshold,
            magic,
            is_pow2,
        }
    }

    #[inline]
    pub(crate) fn rem(&self, r: u64) -> usize {
        if self.is_pow2 {
            return (r & (self.bound - 1)) as usize;
        }
        // For all b >= 2 and all r: u64, floor(r * floor(2^64 / b) / 2^64) is in {r/b - 1, r/b},
        // so r - q * b lies in [0, 2b) and one subtract yields exact r % b.
        let q = ((r as u128 * self.magic as u128) >> 64) as u64;
        let mut rem = r.wrapping_sub(q.wrapping_mul(self.bound));
        if rem >= self.bound {
            rem -= self.bound;
        }
        rem as usize
    }
}

impl Xoshiro256PlusPlus {
    /// Constructs a new generator seeded via [`SplitMix64`].
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self {
            s,
            cached_normal: None,
        }
    }

    /// Derives an independent deterministic child stream for worker `stream_idx`.
    pub fn fork_stream(&self, stream_idx: u64) -> Self {
        let mixed = self.s[0]
            ^ self.s[1].rotate_left(17)
            ^ self.s[2].rotate_left(31)
            ^ self.s[3].rotate_left(47)
            ^ stream_idx.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        Self::from_seed(mixed)
    }

    /// Generates the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Generates a uniform IEEE-754 `f64` in `[0.0, 1.0)` with full 53-bit precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Generates a strictly positive uniform `f64` in `(0.0, 1.0)`.
    #[inline]
    fn next_open01(&mut self) -> f64 {
        loop {
            let u = self.next_f64();
            if u > 0.0 {
                return u;
            }
        }
    }

    /// Generates a standard normal variate `Z ~ N(0, 1)` using the polar Box-Muller transform.
    pub fn next_normal(&mut self) -> f64 {
        if let Some(z) = self.cached_normal.take() {
            return z;
        }
        loop {
            let u1 = 2.0 * self.next_f64() - 1.0;
            let u2 = 2.0 * self.next_f64() - 1.0;
            let s = u1 * u1 + u2 * u2;
            if s > 0.0 && s < 1.0 {
                let factor = (-2.0 * s.ln() / s).sqrt();
                self.cached_normal = Some(u2 * factor);
                return u1 * factor;
            }
        }
    }

    /// Generates a Gamma(`shape`, `scale`) variate using Marsaglia & Tsang (2000).
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(EventstudyError::InvalidParameter {
                name: "shape",
                message: format!("Gamma shape must be finite and > 0, got {shape}"),
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(EventstudyError::InvalidParameter {
                name: "scale",
                message: format!("Gamma scale must be finite and > 0, got {scale}"),
            });
        }
        if shape < 1.0 {
            let g = self.next_gamma(shape + 1.0, 1.0)?;
            let u = self.next_open01();
            return Ok(scale * g * u.powf(1.0 / shape));
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_normal();
            let v_base = 1.0 + c * x;
            if v_base <= 0.0 {
                continue;
            }
            let v = v_base * v_base * v_base;
            let u = self.next_open01();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(scale * d * v);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(scale * d * v);
            }
        }
    }

    /// Generates a Beta(`alpha`, `beta`) variate via independent Gamma draws.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let x = self.next_gamma(alpha, 1.0)?;
        let y = self.next_gamma(beta, 1.0)?;
        Ok(x / (x + y))
    }

    /// Generates a Student-t(`df`) variate via `Z / sqrt(Chi2(df) / df)`.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(EventstudyError::InvalidParameter {
                name: "df",
                message: format!("Student-t df must be finite and > 0, got {df}"),
            });
        }
        let z = self.next_normal();
        let chi2 = self.next_gamma(0.5 * df, 2.0)?;
        Ok(z / (chi2 / df).sqrt())
    }

    /// Generates a Dirichlet(`alphas`) probability vector summing to 1.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(EventstudyError::InvalidParameter {
                name: "alphas",
                message: "Dirichlet concentration vector must be non-empty".to_string(),
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut sum = 0.0_f64;
        for &a in alphas {
            let g = self.next_gamma(a, 1.0)?;
            draws.push(g);
            sum += g;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return Err(EventstudyError::DegenerateVariance {
                context: "rng::next_dirichlet".to_string(),
                value: sum,
            });
        }
        for d in &mut draws {
            *d /= sum;
        }
        Ok(draws)
    }

    /// Generates an unbiased uniform integer in `0..bound`.
    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> Result<usize> {
        if bound == 0 {
            return Err(EventstudyError::InvalidParameter {
                name: "bound",
                message: "upper bound for uniform integer sampling must be >= 1".to_string(),
            });
        }
        let fm = FastMod64::new(bound as u64);
        Ok(self.next_usize_fast(&fm))
    }

    /// Generates an unbiased uniform integer in `0..b` using a caller-hoisted
    /// [`FastMod64`] reciprocal reducer (bit-identical to [`Self::next_usize`]).
    #[inline]
    pub(crate) fn next_usize_fast(&mut self, fm: &FastMod64) -> usize {
        loop {
            let r = self.next_u64();
            if r >= fm.threshold {
                return fm.rem(r);
            }
        }
    }
}
