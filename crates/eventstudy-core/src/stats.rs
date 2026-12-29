//! Pure-Rust special functions, distribution CDFs/p-values, moments, and mid-ranks.
//!
//! Zero external crates; targets `< 1e-14` accuracy across IEEE-754 `f64` domains
//! using Cody (1969) `erfc`, Lanczos `ln_gamma`, and modified Lentz incomplete beta.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::error::{EventstudyError, Result};
use crate::linalg::{
    mean_two_pass_unrolled4, moments_2_3_centered_unrolled4, moments_from_approx_mean_unrolled4,
};

/// Summary of the first three sample moments of a cross-section.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleMoments {
    /// Sample size `n`.
    pub count: usize,
    /// Sample arithmetic mean.
    pub mean: f64,
    /// Unbiased sample variance `s^2` (denominator `n - 1`).
    pub variance: f64,
    /// Sample standard deviation `s = sqrt(s^2)`.
    pub std_dev: f64,
    /// Sample skewness `gamma_hat = sum((x_i - mean)^3) / (n * s^3)` per
    /// Lyon, Barber & Tsai (1999, Eq. 5).
    pub skewness_lbt: f64,
}

/// Evaluates `erf(x)` and `erfc(x)` via Cody's (1969) Chebyshev rational approximations
/// across three intervals (`|x| <= 0.46875`, `0.46875 < |x| <= 4.0`, `|x| > 4.0`).
///
/// Achieves `< 1e-15` relative precision over the full IEEE-754 `f64` domain.
#[allow(clippy::excessive_precision)]
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x.is_sign_positive() { 0.0 } else { 2.0 };
    }

    // Cody (1969), Mathematics of Computation 23(107), 631-637.
    const A: [f64; 5] = [
        3.16112374387056560e00,
        1.13864154151050156e02,
        3.77485237685302021e02,
        3.20937758913846947e03,
        1.85777706184603153e-1,
    ];
    const B: [f64; 4] = [
        2.36012909523441209e01,
        2.44024637934444173e02,
        1.28261652607737228e03,
        2.84423683343917062e03,
    ];
    const C: [f64; 9] = [
        5.64188496988670089e-1,
        8.88314979438837594e00,
        6.61191906371416295e01,
        2.98635138197400131e02,
        8.81952221241769090e02,
        1.71204761263407058e03,
        2.05107837782607147e03,
        1.23033935479799725e03,
        2.15311535474403846e-8,
    ];
    const D: [f64; 8] = [
        1.57449261107098347e01,
        1.17693950891312499e02,
        5.37181101862009858e02,
        1.62138957456669019e03,
        3.29079923573345963e03,
        4.36261909014324716e03,
        3.43936767414372164e03,
        1.23033935480374942e03,
    ];
    const P: [f64; 6] = [
        3.05326634961232344e-1,
        3.60344899949804439e-1,
        1.25781726111229246e-1,
        1.60837851487422766e-2,
        6.58749161529837803e-4,
        1.63153871373020978e-2,
    ];
    const Q: [f64; 5] = [
        2.56852019228982242e00,
        1.87295284992346047e00,
        5.27905102951428412e-1,
        6.05183413124413191e-2,
        2.33520497626869185e-3,
    ];
    const SQRPI: f64 = 5.6418958354775628695e-1; // 1 / sqrt(pi)
    const XBIG: f64 = 26.543;

    let y = x.abs();

    if y <= 0.46875 {
        let ysq = if y > 1.11e-16 { y * y } else { 0.0 };
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_val = x * (xnum + A[3]) / (xden + B[3]);
        return 1.0 - erf_val;
    }

    if y <= 4.0 {
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        let mut res = (xnum + C[7]) / (xden + D[7]);
        // Exact split of y^2 to minimize exp(-y^2) rounding error.
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        res *= (-ysq * ysq).exp() * (-del).exp();
        return if x < 0.0 { 2.0 - res } else { res };
    }

    // y > 4.0
    if y >= XBIG {
        return if x < 0.0 { 2.0 } else { 0.0 };
    }
    let ysq = 1.0 / (y * y);
    let mut xnum = P[5] * ysq;
    let mut xden = ysq;
    for i in 0..4 {
        xnum = (xnum + P[i]) * ysq;
        xden = (xden + Q[i]) * ysq;
    }
    let mut res = ysq * (xnum + P[4]) / (xden + Q[4]);
    res = (SQRPI - res) / y;
    let ysq_split = (y * 16.0).trunc() / 16.0;
    let del = (y - ysq_split) * (y + ysq_split);
    res *= (-ysq_split * ysq_split).exp() * (-del).exp();
    if x < 0.0 {
        2.0 - res
    } else {
        res
    }
}

/// Standard normal cumulative distribution function `Phi(z) = 0.5 * erfc(-z / sqrt(2))`.
#[inline]
pub fn normal_cdf(z: f64) -> f64 {
    0.5 * erfc(-z * FRAC_1_SQRT_2)
}

/// Two-sided p-value under `N(0, 1)`: `erfc(|z| / sqrt(2))`.
pub fn normal_two_sided_p(z: f64) -> Result<f64> {
    if !z.is_finite() {
        return Err(EventstudyError::NonFiniteInput {
            context: "stats::normal_two_sided_p".to_string(),
        });
    }
    Ok(erfc(z.abs() * FRAC_1_SQRT_2).clamp(0.0, 1.0))
}

/// Inverse standard normal CDF `Phi^(-1)(p)` for `p in (0, 1)`.
///
/// Uses Acklam's rational approximation followed by two Halley refinement iterations
/// against [`normal_cdf`] to reach machine precision (`< 1e-15`).
#[allow(clippy::excessive_precision)]
pub fn normal_inv_cdf(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(EventstudyError::InvalidParameter {
            name: "p",
            message: format!("probability must lie strictly in (0, 1), got {p}"),
        });
    }

    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Two Halley iterations for full 53-bit IEEE-754 accuracy.
    let inv_sqrt_2pi = 1.0 / (2.0 * PI).sqrt();
    for _ in 0..2 {
        let err = normal_cdf(x) - p;
        let pdf = inv_sqrt_2pi * (-0.5 * x * x).exp();
        if !pdf.is_finite() || pdf <= f64::MIN_POSITIVE {
            break;
        }
        let u = err / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }

    Ok(x)
}

/// Log-Gamma function `ln(Gamma(x))` via Lanczos approximation (`g = 7, n = 9`)
/// with Euler reflection for `x < 0.5`.
#[allow(clippy::excessive_precision)]
pub fn ln_gamma(x: f64) -> Result<f64> {
    if !x.is_finite() || x <= 0.0 {
        return Err(EventstudyError::InvalidParameter {
            name: "x",
            message: format!("ln_gamma requires finite x > 0, got {x}"),
        });
    }

    const G: f64 = 7.0;
    const COEFFS: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];

    if x < 0.5 {
        let sin_pi_x = (PI * x).sin();
        if sin_pi_x <= 0.0 {
            return Err(EventstudyError::InvalidParameter {
                name: "x",
                message: format!("ln_gamma reflection pole at x = {x}"),
            });
        }
        return Ok(PI.ln() - sin_pi_x.ln() - ln_gamma(1.0 - x)?);
    }

    let z = x - 1.0;
    let mut sum = COEFFS[0];
    for (idx, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + idx as f64);
    }
    let t = z + G + 0.5;
    let half_ln_2pi = 0.5 * (2.0 * PI).ln();
    Ok(half_ln_2pi + (z + 0.5) * t.ln() - t + sum.ln())
}

/// Cancellation-free `ln(Gamma(a + b) / Gamma(a))` for `a >= 0.5` and `b > 0`
/// using the exact Lanczos (`g = 7, n = 9`) difference identity.
///
/// Avoids catastrophic cancellation in `ln_gamma(a + b) - ln_gamma(a)` when `a >> b`.
#[allow(clippy::excessive_precision)]
fn ln_gamma_ratio_lanczos(a: f64, b: f64) -> f64 {
    const G: f64 = 7.0;
    const COEFFS: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];

    let z0 = a - 1.0;
    let z1 = a + b - 1.0;
    let mut s0 = COEFFS[0];
    let mut s1 = COEFFS[0];
    for (idx, &c) in COEFFS.iter().enumerate().skip(1) {
        let idx_f = idx as f64;
        s0 += c / (z0 + idx_f);
        s1 += c / (z1 + idx_f);
    }

    let t0 = a + G - 0.5;
    let u = b / t0;
    let log_part = if u.abs() < 0.01 {
        // Exact Horner evaluation of ln(1 + u) - u = -u^2/2 + u^3/3 - ...
        let ln1p_minus_u = u
            * u
            * (-0.5
                + u * ((1.0 / 3.0)
                    + u * (-0.25
                        + u * (0.2 + u * (-(1.0 / 6.0) + u * ((1.0 / 7.0) - u * 0.125))))));
        b * t0.ln() + t0 * ln1p_minus_u + (b - G) * u.ln_1p()
    } else {
        b * t0.ln() + (a + b - 0.5) * u.ln_1p() - b
    };
    log_part + (s1 / s0).ln()
}

/// Evaluates the regularized incomplete beta continued fraction using modified Lentz,
/// accepting both `x` and `omx = 1 - x` to prevent cancellation in the leading term.
fn betacf_pair(x: f64, omx: f64, a: f64, b: f64) -> Result<f64> {
    const MAX_ITER: usize = 2_000;
    const EPS: f64 = 1e-15;
    const FPMIN: f64 = 1e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;

    let mut c = 1.0_f64;
    // Algebraically identical to 1 - qab * x / qap, without subtracting near-equal terms.
    let mut d = (qap * omx + (1.0 - b) * x) / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;

        // Even step.
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        // Odd step.
        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;

        if (del - 1.0).abs() <= EPS {
            return Ok(h);
        }
    }

    Err(EventstudyError::ConvergenceFailure {
        routine: "stats::betacf",
        iterations: MAX_ITER,
    })
}

/// Regularized incomplete beta function `I_x(a, b)` via modified Lentz continued fraction.
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> Result<f64> {
    if !x.is_finite() || !a.is_finite() || !b.is_finite() {
        return Err(EventstudyError::NonFiniteInput {
            context: "stats::regularized_incomplete_beta".to_string(),
        });
    }
    if !(0.0..=1.0).contains(&x) {
        return Err(EventstudyError::InvalidParameter {
            name: "x",
            message: format!("x must lie in [0, 1], got {x}"),
        });
    }
    if a <= 0.0 || b <= 0.0 {
        return Err(EventstudyError::InvalidParameter {
            name: "a,b",
            message: format!("shape parameters must be > 0, got a={a}, b={b}"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }

    let omx = 1.0 - x;
    let ln_bt = ln_gamma(a + b)? - ln_gamma(a)? - ln_gamma(b)? + a * x.ln() + b * (-x).ln_1p();
    let bt = ln_bt.exp();

    if x < (a + 1.0) / (a + b + 2.0) {
        Ok((bt * betacf_pair(x, omx, a, b)? / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * betacf_pair(omx, x, b, a)? / b).clamp(0.0, 1.0))
    }
}

/// Exact two-sided Student-t p-value `I_{nu / (nu + t^2)}(nu / 2, 1 / 2)` for `nu > 0`.
pub fn student_t_two_sided_p(t: f64, df: f64) -> Result<f64> {
    if !t.is_finite() || !df.is_finite() {
        return Err(EventstudyError::NonFiniteInput {
            context: "stats::student_t_two_sided_p".to_string(),
        });
    }
    if df <= 0.0 {
        return Err(EventstudyError::InvalidParameter {
            name: "df",
            message: format!("Student-t degrees of freedom must be > 0, got {df}"),
        });
    }
    if t == 0.0 {
        return Ok(1.0);
    }

    let at = t.abs();
    let x2 = at * at;

    // For very large degrees of freedom with small t^4 / df, Fisher's (1925) /
    // Abramowitz & Stegun (26.7.5) 3-term asymptotic expansion achieves < 1e-14
    // accuracy without continued-fraction cancellation near x -> 1.
    if df >= 1e5 && x2.is_finite() && x2 * x2 < 0.01 * df {
        let p1 = at * (x2 + 1.0) * 0.25;
        let p2 = at * (((3.0 * x2 - 7.0) * x2 - 5.0) * x2 - 3.0) / 96.0;
        let p3 = at * (((((x2 - 11.0) * x2 + 14.0) * x2 + 6.0) * x2 - 3.0) * x2 - 15.0) / 384.0;
        let phi = (-0.5 * x2).exp() / (2.0 * PI).sqrt();
        let inv_df = 1.0 / df;
        let corr = 2.0 * phi * inv_df * (p1 + inv_df * (p2 + inv_df * p3));
        return Ok((erfc(at * FRAC_1_SQRT_2) + corr).clamp(0.0, 1.0));
    }

    // Cancellation-free evaluation of x = df / (df + t^2), omx = t^2 / (df + t^2),
    // ln(x), ln(omx), and ln(Gamma((df + 1)/2) / Gamma(df/2)).
    let ratio = at / df.sqrt();
    let r2 = ratio * ratio;
    if r2.is_infinite() {
        return Ok(0.0);
    }

    let (x, omx, ln_x, ln_omx) = if r2 <= 1.0 {
        let denom = 1.0 + r2;
        let l1p = r2.ln_1p();
        (1.0 / denom, r2 / denom, -l1p, 2.0 * at.ln() - df.ln() - l1p)
    } else {
        let inv_r2 = 1.0 / r2;
        let denom = 1.0 + inv_r2;
        let l1p = inv_r2.ln_1p();
        (
            inv_r2 / denom,
            1.0 / denom,
            df.ln() - 2.0 * at.ln() - l1p,
            -l1p,
        )
    };

    let a = 0.5 * df;
    let b = 0.5;
    let ln_gamma_diff = if a >= 0.5 {
        ln_gamma_ratio_lanczos(a, b)
    } else {
        ln_gamma(a + b)? - ln_gamma(a)?
    };
    let ln_bt = ln_gamma_diff - 0.5 * PI.ln() + a * ln_x + b * ln_omx;
    let bt = ln_bt.exp();

    if x < (a + 1.0) / (a + b + 2.0) {
        Ok((bt * betacf_pair(x, omx, a, b)? / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * betacf_pair(omx, x, b, a)? / b).clamp(0.0, 1.0))
    }
}

/// Exact Student-t cumulative distribution function `P(T <= t | df)` for `df > 0`.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64> {
    let p_two = student_t_two_sided_p(t, df)?;
    if t >= 0.0 {
        Ok(1.0 - 0.5 * p_two)
    } else {
        Ok(0.5 * p_two)
    }
}

/// Exact binomial lower tail probability `P(W <= k | n, p) = I_{1 - p}(n - k, k + 1)`.
pub fn binomial_cdf(k: usize, n: usize, p: f64) -> Result<f64> {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(EventstudyError::InvalidParameter {
            name: "p",
            message: format!("binomial probability must lie in [0, 1], got {p}"),
        });
    }
    if k >= n {
        return Ok(1.0);
    }
    if p == 0.0 {
        return Ok(1.0);
    }
    if p == 1.0 {
        return Ok(0.0);
    }
    regularized_incomplete_beta(1.0 - p, (n - k) as f64, (k + 1) as f64)
}

/// Exact two-sided binomial p-value for observing `w` successes in `n` trials under `p`.
///
/// Sums `P(W = k | n, p)` over all outcomes `k in 0..=n` with `P(W = k) <= P(W = w) * (1 + 1e-12)`.
pub fn binomial_two_sided_p(w: usize, n: usize, p: f64) -> Result<f64> {
    if w > n {
        return Err(EventstudyError::InvalidParameter {
            name: "w",
            message: format!("success count {w} exceeds trial count {n}"),
        });
    }
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(EventstudyError::InvalidParameter {
            name: "p",
            message: format!("binomial probability must lie in [0, 1], got {p}"),
        });
    }
    if n == 0 {
        return Ok(1.0);
    }
    if p == 0.0 {
        return Ok(if w == 0 { 1.0 } else { 0.0 });
    }
    if p == 1.0 {
        return Ok(if w == n { 1.0 } else { 0.0 });
    }

    let ln_n_fact = ln_gamma((n + 1) as f64)?;
    let ln_p = p.ln();
    let ln_q = (-p).ln_1p();
    let log_pmf = |k: usize| -> Result<f64> {
        let ln_c = ln_n_fact - ln_gamma((k + 1) as f64)? - ln_gamma((n - k + 1) as f64)?;
        Ok(ln_c + (k as f64) * ln_p + ((n - k) as f64) * ln_q)
    };

    let obs_lp = log_pmf(w)?;
    let threshold = obs_lp + 1e-12;

    // For large n, use unimodal binary search for the opposite tail cutoff plus exact
    // regularized incomplete beta tail probabilities: O(log n) instead of O(n) ln_gamma calls.
    if n > 256 {
        let k_mode = (((n + 1) as f64) * p).floor() as usize;
        let k_mode = k_mode.min(n);
        let mode_lp = log_pmf(k_mode)?;
        if mode_lp <= threshold {
            return Ok(1.0);
        }
        if w <= k_mode {
            let p_left = binomial_cdf(w, n, p)?;
            let mut lo = k_mode;
            let mut hi = n;
            let p_right = if log_pmf(n)? > threshold {
                0.0
            } else {
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if log_pmf(mid)? <= threshold {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                regularized_incomplete_beta(p, lo as f64, (n - lo + 1) as f64)?
            };
            return Ok((p_left + p_right).clamp(0.0, 1.0));
        } else {
            let p_right = regularized_incomplete_beta(p, w as f64, (n - w + 1) as f64)?;
            let mut lo = 0usize;
            let mut hi = k_mode;
            let p_left = if log_pmf(0)? > threshold {
                0.0
            } else {
                while lo < hi {
                    let mid = lo + (hi - lo).div_ceil(2);
                    if log_pmf(mid)? <= threshold {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                binomial_cdf(lo, n, p)?
            };
            return Ok((p_left + p_right).clamp(0.0, 1.0));
        }
    }

    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for k in 0..=n {
        let lp = log_pmf(k)?;
        if lp <= threshold {
            let prob = lp.exp();
            let t = sum + prob;
            if sum.abs() >= prob.abs() {
                comp += (sum - t) + prob;
            } else {
                comp += (prob - t) + sum;
            }
            sum = t;
        }
    }
    Ok((sum + comp).clamp(0.0, 1.0))
}

/// Assigns 1-based ascending ranks with exact average mid-ranks for ties.
pub fn mid_ranks(values: &[f64]) -> Result<Vec<f64>> {
    let n = values.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut pairs: Vec<(f64, usize)> = Vec::with_capacity(n);
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(EventstudyError::NonFiniteInput {
                context: "stats::mid_ranks".to_string(),
            });
        }
        pairs.push((v, idx));
    }

    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut ranks = vec![0.0_f64; n];
    let mut i = 0usize;
    while i < n {
        let val_i = pairs[i].0;
        let mut j = i + 1;
        while j < n && pairs[j].0 == val_i {
            j += 1;
        }
        // Tied group spans 1-based positions (i + 1) ..= j.
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        for &(_, orig_idx) in &pairs[i..j] {
            ranks[orig_idx] = avg_rank;
        }
        i = j;
    }
    Ok(ranks)
}

/// Fast single-pass sample moments on pre-validated finite observations (`n >= 2`)
/// when an approximate mean `m0` (e.g., accumulated during sample fill) is already known.
/// Falls back automatically to [`sample_moments_finite`] if cancellation exceeds 1 bit
/// or values lie outside unscaled floating-point bounds.
#[inline]
pub(crate) fn sample_moments_finite_with_approx_mean(values: &[f64], m0: f64) -> SampleMoments {
    if let Some((mean, m2, m3)) = moments_from_approx_mean_unrolled4(values, m0) {
        let n = values.len();
        let nf = n as f64;
        let variance = m2 / ((n - 1) as f64);
        let std_dev = variance.sqrt();
        if (1e-100..=1e100).contains(&std_dev) {
            let skewness_lbt = m3 / (nf * std_dev * std_dev * std_dev);
            return SampleMoments {
                count: n,
                mean,
                variance,
                std_dev,
                skewness_lbt,
            };
        }
    }
    sample_moments_finite(values)
}

/// Fast zero-allocation sample moments on pre-validated finite observations (`n >= 2`),
/// with automatic scale-invariant fallback preventing overflow/underflow in `m2`/`m3`/`s^3`.
#[inline]
pub(crate) fn sample_moments_finite(values: &[f64]) -> SampleMoments {
    let n = values.len();
    let nf = n as f64;
    let mean = mean_two_pass_unrolled4(values);
    let (m2, m3) = moments_2_3_centered_unrolled4(values, mean);
    let variance = m2 / ((n - 1) as f64);
    let std_dev = variance.sqrt();
    if m2 > 0.0 && m2.is_finite() && m3.is_finite() && (1e-100..=1e100).contains(&std_dev) {
        let skewness_lbt = m3 / (nf * std_dev * std_dev * std_dev);
        return SampleMoments {
            count: n,
            mean,
            variance,
            std_dev,
            skewness_lbt,
        };
    }

    // Scale-invariant fallback for constant, ultra-small (< 1e-100), or ultra-large (> 1e100) data.
    let mut max_abs_dev = 0.0_f64;
    for &v in values {
        let ad = (v - mean).abs();
        if !ad.is_finite() {
            return SampleMoments {
                count: n,
                mean,
                variance: f64::NAN,
                std_dev: f64::NAN,
                skewness_lbt: f64::NAN,
            };
        }
        if ad > max_abs_dev {
            max_abs_dev = ad;
        }
    }
    if max_abs_dev == 0.0 {
        return SampleMoments {
            count: n,
            mean,
            variance: 0.0,
            std_dev: 0.0,
            skewness_lbt: 0.0,
        };
    }
    let inv_scale = 1.0 / max_abs_dev;
    let mut u2 = 0.0_f64;
    let mut u3 = 0.0_f64;
    for &v in values {
        let u = (v - mean) * inv_scale;
        let q = u * u;
        u2 += q;
        u3 += q * u;
    }
    let s_scaled = (u2 / ((n - 1) as f64)).sqrt();
    let std_dev_rescaled = max_abs_dev * s_scaled;
    let var_rescaled = std_dev_rescaled * std_dev_rescaled;
    let skew_rescaled = if s_scaled > 0.0 {
        u3 / (nf * s_scaled * s_scaled * s_scaled)
    } else {
        0.0
    };
    SampleMoments {
        count: n,
        mean,
        variance: var_rescaled,
        std_dev: std_dev_rescaled,
        skewness_lbt: skew_rescaled,
    }
}

/// Computes compensated mean, unbiased variance, standard deviation, and
/// Lyon-Barber-Tsai (1999, Eq. 5) skewness over finite observations (`n >= 2`).
pub fn sample_moments(values: &[f64]) -> Result<SampleMoments> {
    let n = values.len();
    if n < 2 {
        return Err(EventstudyError::InsufficientObservations {
            context: "stats::sample_moments".to_string(),
            found: n,
            required: 2,
        });
    }
    let moments = sample_moments_finite(values);
    if (!moments.mean.is_finite() || !moments.std_dev.is_finite())
        && values.iter().any(|v| !v.is_finite())
    {
        return Err(EventstudyError::NonFiniteInput {
            context: "stats::sample_moments".to_string(),
        });
    }
    Ok(moments)
}
