//! Pure-Rust dense linear algebra, 4x-unrolled SIMD reductions, compensated summation,
//! and column-pivoted Householder QR / Cholesky / LU kernels with reusable workspaces.
//!
//! All solvers operate in IEEE-754 `f64` with zero external crates and return
//! `Result<T, EventstudyError>` on dimension mismatches or singular systems.

use crate::error::{EventstudyError, Result};

/// Row-major dense `f64` matrix (`nrows x ncols`).
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    nrows: usize,
    ncols: usize,
    pub(crate) data: Vec<f64>,
}

impl Matrix {
    /// Creates a zero-initialized matrix of shape `nrows x ncols`.
    pub fn zeros(nrows: usize, ncols: usize) -> Result<Self> {
        let len = nrows
            .checked_mul(ncols)
            .ok_or_else(|| EventstudyError::InvalidParameter {
                name: "Matrix::zeros",
                message: "nrows * ncols overflowed usize".to_string(),
            })?;
        Ok(Self {
            nrows,
            ncols,
            data: vec![0.0; len],
        })
    }

    /// Constructs a matrix from a flat row-major vector after verifying dimensions.
    pub fn from_row_major(nrows: usize, ncols: usize, data: Vec<f64>) -> Result<Self> {
        let expected =
            nrows
                .checked_mul(ncols)
                .ok_or_else(|| EventstudyError::InvalidParameter {
                    name: "Matrix::from_row_major",
                    message: "nrows * ncols overflowed usize".to_string(),
                })?;
        if data.len() != expected {
            return Err(EventstudyError::DimensionMismatch {
                expected: format!("{nrows}x{ncols} ({expected} elements)"),
                actual: format!("{} elements", data.len()),
            });
        }
        Ok(Self { nrows, ncols, data })
    }

    /// Creates an `n x n` identity matrix.
    pub fn identity(n: usize) -> Result<Self> {
        let mut m = Self::zeros(n, n)?;
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        Ok(m)
    }

    /// Number of rows.
    #[inline]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    #[inline]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Immutable view of the underlying row-major slice.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Mutable view of the underlying row-major slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Checked element lookup `(row, col)`.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.nrows {
            return Err(EventstudyError::IndexOutOfBounds {
                entity: "matrix row",
                index: row,
                len: self.nrows,
            });
        }
        if col >= self.ncols {
            return Err(EventstudyError::IndexOutOfBounds {
                entity: "matrix col",
                index: col,
                len: self.ncols,
            });
        }
        let idx = row * self.ncols + col;
        self.data
            .get(idx)
            .copied()
            .ok_or(EventstudyError::IndexOutOfBounds {
                entity: "matrix data",
                index: idx,
                len: self.data.len(),
            })
    }

    /// Checked element mutation `(row, col)`.
    #[inline]
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        if row >= self.nrows {
            return Err(EventstudyError::IndexOutOfBounds {
                entity: "matrix row",
                index: row,
                len: self.nrows,
            });
        }
        if col >= self.ncols {
            return Err(EventstudyError::IndexOutOfBounds {
                entity: "matrix col",
                index: col,
                len: self.ncols,
            });
        }
        let idx = row * self.ncols + col;
        let data_len = self.data.len();
        let slot = self
            .data
            .get_mut(idx)
            .ok_or(EventstudyError::IndexOutOfBounds {
                entity: "matrix data",
                index: idx,
                len: data_len,
            })?;
        *slot = value;
        Ok(())
    }

    /// Returns an immutable slice for row `row`.
    #[inline]
    pub fn row(&self, row: usize) -> Result<&[f64]> {
        if row >= self.nrows {
            return Err(EventstudyError::IndexOutOfBounds {
                entity: "matrix row",
                index: row,
                len: self.nrows,
            });
        }
        let start = row * self.ncols;
        let end = start + self.ncols;
        self.data
            .get(start..end)
            .ok_or(EventstudyError::IndexOutOfBounds {
                entity: "matrix row slice",
                index: end,
                len: self.data.len(),
            })
    }

    /// Returns the transpose `A^T` of shape `ncols x nrows`.
    pub fn transpose(&self) -> Result<Self> {
        let mut out = Self::zeros(self.ncols, self.nrows)?;
        for r in 0..self.nrows {
            let row_offset = r * self.ncols;
            for c in 0..self.ncols {
                out.data[c * self.nrows + r] = self.data[row_offset + c];
            }
        }
        Ok(out)
    }

    /// Computes matrix-vector product `y = A * x` with compensated summation.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.ncols {
            return Err(EventstudyError::DimensionMismatch {
                expected: format!("vector length {}", self.ncols),
                actual: format!("vector length {}", x.len()),
            });
        }
        let mut out = Vec::with_capacity(self.nrows);
        for r in 0..self.nrows {
            let row = self.row(r)?;
            out.push(dot_compensated(row, x)?);
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// 4x-Unrolled Auto-Vectorizing Kernels (AVX2 4xf64 & Apple Silicon NEON 2x2xf64)
// ---------------------------------------------------------------------------

/// Branch-free 4x-unrolled vector sum for auto-vectorization on AVX2 and NEON.
#[inline]
pub fn sum_unrolled4(xs: &[f64]) -> f64 {
    let (chunks, rem_slice) = xs.as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for &[x0, x1, x2, x3] in chunks {
        s0 += x0;
        s1 += x1;
        s2 += x2;
        s3 += x3;
    }
    let mut rem = 0.0_f64;
    for &v in rem_slice {
        rem += v;
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

/// Two-pass compensated mean using 4x-unrolled SIMD reductions (`O(eps)` accuracy, zero branches).
#[inline]
pub fn mean_two_pass_unrolled4(xs: &[f64]) -> f64 {
    let n = xs.len();
    if n == 0 {
        return 0.0;
    }
    let nf = n as f64;
    let m0 = sum_unrolled4(xs) / nf;
    let (chunks, rem_slice) = xs.as_chunks::<4>();
    let mut c0 = 0.0_f64;
    let mut c1 = 0.0_f64;
    let mut c2 = 0.0_f64;
    let mut c3 = 0.0_f64;
    for &[x0, x1, x2, x3] in chunks {
        c0 += x0 - m0;
        c1 += x1 - m0;
        c2 += x2 - m0;
        c3 += x3 - m0;
    }
    let mut rem = 0.0_f64;
    for &v in rem_slice {
        rem += v - m0;
    }
    m0 + (((c0 + c1) + (c2 + c3)) + rem) / nf
}

/// Branch-free 4x-unrolled inner product `a' b` over equal-length slices.
#[inline]
pub fn dot_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for (&[a0, a1, a2, a3], &[b0, b1, b2, b3]) in ca.iter().zip(cb.iter()) {
        s0 += a0 * b0;
        s1 += a1 * b1;
        s2 += a2 * b2;
        s3 += a3 * b3;
    }
    let mut rem = 0.0_f64;
    for (&xa, &xb) in ra.iter().zip(rb.iter()) {
        rem += xa * xb;
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

/// Branch-free 4x-unrolled squared Euclidean norm `sum(x_i^2)`.
#[inline]
pub fn sum_sq_unrolled4(xs: &[f64]) -> f64 {
    let (chunks, rem_slice) = xs.as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for &[x0, x1, x2, x3] in chunks {
        s0 += x0 * x0;
        s1 += x1 * x1;
        s2 += x2 * x2;
        s3 += x3 * x3;
    }
    let mut rem = 0.0_f64;
    for &v in rem_slice {
        rem += v * v;
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

/// Fused two-pass compensated mean and exact centered squared norm `(mean, sum((x_i - mean)^2))`
/// using only TWO 4x-unrolled passes over `xs` (exact parallel-axis correction of `O(eps^2)`).
#[inline]
pub fn mean_and_norm_sq_centered_unrolled4(xs: &[f64]) -> (f64, f64) {
    let n = xs.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let nf = n as f64;
    let m0 = sum_unrolled4(xs) / nf;

    let (chunks, rem_slice) = xs.as_chunks::<4>();
    let (mut c0, mut c1, mut c2, mut c3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for &[x0, x1, x2, x3] in chunks {
        let d0 = x0 - m0;
        let d1 = x1 - m0;
        let d2 = x2 - m0;
        let d3 = x3 - m0;
        c0 += d0;
        c1 += d1;
        c2 += d2;
        c3 += d3;
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    let mut rem_c = 0.0_f64;
    let mut rem_s = 0.0_f64;
    for &v in rem_slice {
        let d = v - m0;
        rem_c += d;
        rem_s += d * d;
    }
    let sum_d = ((c0 + c1) + (c2 + c3)) + rem_c;
    let sum_d2 = ((s0 + s1) + (s2 + s3)) + rem_s;
    let mean = m0 + sum_d / nf;
    let raw_norm_sq = sum_d2 - (sum_d * sum_d) / nf;
    let norm_sq = if raw_norm_sq < 0.0 { 0.0 } else { raw_norm_sq };
    (mean, norm_sq)
}

/// Branch-free 4x-unrolled centered sum of squares `sum((x_i - mean)^2)`.
#[inline]
pub fn norm_sq_centered_unrolled4(xs: &[f64], mean: f64) -> f64 {
    let (chunks, rem_slice) = xs.as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for &[x0, x1, x2, x3] in chunks {
        let d0 = x0 - mean;
        let d1 = x1 - mean;
        let d2 = x2 - mean;
        let d3 = x3 - mean;
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    let mut rem = 0.0_f64;
    for &v in rem_slice {
        let d = v - mean;
        rem += d * d;
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

/// Fused single-pass 4x-unrolled second and third central moments `(M2, M3)` around `mean`.
#[inline]
pub fn moments_2_3_centered_unrolled4(xs: &[f64], mean: f64) -> (f64, f64) {
    let (chunks, rem_slice) = xs.as_chunks::<4>();
    let (mut m2_0, mut m2_1, mut m2_2, mut m2_3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut m3_0, mut m3_1, mut m3_2, mut m3_3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for &[x0, x1, x2, x3] in chunks {
        let d0 = x0 - mean;
        let d1 = x1 - mean;
        let d2 = x2 - mean;
        let d3 = x3 - mean;
        let q0 = d0 * d0;
        let q1 = d1 * d1;
        let q2 = d2 * d2;
        let q3 = d3 * d3;
        m2_0 += q0;
        m2_1 += q1;
        m2_2 += q2;
        m2_3 += q3;
        m3_0 += q0 * d0;
        m3_1 += q1 * d1;
        m3_2 += q2 * d2;
        m3_3 += q3 * d3;
    }
    let mut rem2 = 0.0_f64;
    let mut rem3 = 0.0_f64;
    for &v in rem_slice {
        let d = v - mean;
        let q = d * d;
        rem2 += q;
        rem3 += q * d;
    }
    (
        ((m2_0 + m2_1) + (m2_2 + m2_3)) + rem2,
        ((m3_0 + m3_1) + (m3_2 + m3_3)) + rem3,
    )
}

/// Branch-free 4x-unrolled AXPY update `y[i] += alpha * x[i]`.
#[inline]
pub fn axpy_unrolled4(y: &mut [f64], alpha: f64, x: &[f64]) {
    debug_assert_eq!(y.len(), x.len());
    let (cy, ry) = y.as_chunks_mut::<4>();
    let (cx, rx) = x.as_chunks::<4>();
    for (yd, &[x0, x1, x2, x3]) in cy.iter_mut().zip(cx.iter()) {
        yd[0] += alpha * x0;
        yd[1] += alpha * x1;
        yd[2] += alpha * x2;
        yd[3] += alpha * x3;
    }
    for (yd, &xs) in ry.iter_mut().zip(rx.iter()) {
        *yd += alpha * xs;
    }
}

/// Branch-free 4x-unrolled centered AXPY update `y[i] += alpha * (x[i] - mean)`.
#[inline]
pub fn axpy_centered_unrolled4(y: &mut [f64], alpha: f64, x: &[f64], mean: f64) {
    debug_assert_eq!(y.len(), x.len());
    let (cy, ry) = y.as_chunks_mut::<4>();
    let (cx, rx) = x.as_chunks::<4>();
    for (yd, &[x0, x1, x2, x3]) in cy.iter_mut().zip(cx.iter()) {
        yd[0] += alpha * (x0 - mean);
        yd[1] += alpha * (x1 - mean);
        yd[2] += alpha * (x2 - mean);
        yd[3] += alpha * (x3 - mean);
    }
    for (yd, &xs) in ry.iter_mut().zip(rx.iter()) {
        *yd += alpha * (xs - mean);
    }
}

/// Branch-free 4x-unrolled IEEE-754 finiteness check (`false` on any `NaN` or `±inf`).
#[inline]
pub(crate) fn all_finite_unrolled4(xs: &[f64]) -> bool {
    const EXP_MASK: u64 = 0x7ff0_0000_0000_0000;
    let (chunks, rem) = xs.as_chunks::<4>();
    for &[x0, x1, x2, x3] in chunks {
        let bad = ((x0.to_bits() & EXP_MASK) == EXP_MASK)
            | ((x1.to_bits() & EXP_MASK) == EXP_MASK)
            | ((x2.to_bits() & EXP_MASK) == EXP_MASK)
            | ((x3.to_bits() & EXP_MASK) == EXP_MASK);
        if bad {
            return false;
        }
    }
    rem.iter().all(|x| (x.to_bits() & EXP_MASK) != EXP_MASK)
}

/// Branch-free 4x-unrolled in-place vector addition `y[i] += x[i]`.
#[inline]
pub fn add_unrolled4(y: &mut [f64], x: &[f64]) {
    debug_assert_eq!(y.len(), x.len());
    let (cy, ry) = y.as_chunks_mut::<4>();
    let (cx, rx) = x.as_chunks::<4>();
    for (yd, &[x0, x1, x2, x3]) in cy.iter_mut().zip(cx.iter()) {
        yd[0] += x0;
        yd[1] += x1;
        yd[2] += x2;
        yd[3] += x3;
    }
    for (yd, &xs) in ry.iter_mut().zip(rx.iter()) {
        *yd += xs;
    }
}

/// Fused single-pass 4x-unrolled `(sum(x_i), sum(x_i^2))`.
#[inline]
pub fn sum_and_sum_sq_unrolled4(xs: &[f64]) -> (f64, f64) {
    let (chunks, rem_slice) = xs.as_chunks::<4>();
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut q0, mut q1, mut q2, mut q3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for &[x0, x1, x2, x3] in chunks {
        s0 += x0;
        s1 += x1;
        s2 += x2;
        s3 += x3;
        q0 += x0 * x0;
        q1 += x1 * x1;
        q2 += x2 * x2;
        q3 += x3 * x3;
    }
    let mut rem_s = 0.0_f64;
    let mut rem_q = 0.0_f64;
    for &v in rem_slice {
        rem_s += v;
        rem_q += v * v;
    }
    (
        ((s0 + s1) + (s2 + s3)) + rem_s,
        ((q0 + q1) + (q2 + q3)) + rem_q,
    )
}

/// Single-pass 4x-unrolled shifted `(mean, M2, M3)` around an approximate mean `m0`
/// using exact parallel-axis identities, returning `None` if cancellation exceeds 1 bit
/// or values fall outside safe unscaled floating-point bounds.
#[inline]
pub fn moments_from_approx_mean_unrolled4(xs: &[f64], m0: f64) -> Option<(f64, f64, f64)> {
    let n = xs.len();
    if n < 2 || !m0.is_finite() {
        return None;
    }
    let nf = n as f64;
    let (chunks, rem_slice) = xs.as_chunks::<4>();
    let (mut c0, mut c1, mut c2, mut c3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut s2_0, mut s2_1, mut s2_2, mut s2_3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut s3_0, mut s3_1, mut s3_2, mut s3_3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for &[x0, x1, x2, x3] in chunks {
        let d0 = x0 - m0;
        let d1 = x1 - m0;
        let d2 = x2 - m0;
        let d3 = x3 - m0;
        c0 += d0;
        c1 += d1;
        c2 += d2;
        c3 += d3;
        let q0 = d0 * d0;
        let q1 = d1 * d1;
        let q2 = d2 * d2;
        let q3 = d3 * d3;
        s2_0 += q0;
        s2_1 += q1;
        s2_2 += q2;
        s2_3 += q3;
        s3_0 += q0 * d0;
        s3_1 += q1 * d1;
        s3_2 += q2 * d2;
        s3_3 += q3 * d3;
    }
    let (mut rem_c, mut rem_s2, mut rem_s3) = (0.0_f64, 0.0_f64, 0.0_f64);
    for &v in rem_slice {
        let d = v - m0;
        let q = d * d;
        rem_c += d;
        rem_s2 += q;
        rem_s3 += q * d;
    }
    let sum_d = ((c0 + c1) + (c2 + c3)) + rem_c;
    let sum_d2 = ((s2_0 + s2_1) + (s2_2 + s2_3)) + rem_s2;
    let sum_d3 = ((s3_0 + s3_1) + (s3_2 + s3_3)) + rem_s3;
    if !sum_d.is_finite() || !sum_d2.is_finite() || !sum_d3.is_finite() || sum_d2 <= 0.0 {
        return None;
    }
    let delta = sum_d / nf;
    let m2 = sum_d2 - sum_d * delta;
    if m2 <= 0.5 * sum_d2 {
        return None;
    }
    let mean = m0 + delta;
    let m3 = sum_d3 - 3.0 * delta * sum_d2 + 2.0 * nf * delta * delta * delta;
    if !mean.is_finite() || !m3.is_finite() {
        return None;
    }
    Some((mean, m2, m3))
}

/// Register-blocked 4-vector inner product `[a' y0, a' y1, a' y2, a' y3]` loading `a`
/// once per tile and issuing 4 independent FMA-friendly chains.
#[inline]
pub fn dot4_unrolled4(a: &[f64], y0: &[f64], y1: &[f64], y2: &[f64], y3: &[f64]) -> [f64; 4] {
    let n = a.len();
    debug_assert_eq!(y0.len(), n);
    debug_assert_eq!(y1.len(), n);
    debug_assert_eq!(y2.len(), n);
    debug_assert_eq!(y3.len(), n);
    let (ca, ra) = a.as_chunks::<4>();
    let (c0, r0) = y0.as_chunks::<4>();
    let (c1, r1) = y1.as_chunks::<4>();
    let (c2, r2) = y2.as_chunks::<4>();
    let (c3, r3) = y3.as_chunks::<4>();

    let (mut a0_0, mut a0_1, mut a0_2, mut a0_3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut a1_0, mut a1_1, mut a1_2, mut a1_3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut a2_0, mut a2_1, mut a2_2, mut a2_3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut a3_0, mut a3_1, mut a3_2, mut a3_3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

    for ((((av, v0), v1), v2), v3) in ca
        .iter()
        .zip(c0.iter())
        .zip(c1.iter())
        .zip(c2.iter())
        .zip(c3.iter())
    {
        a0_0 += av[0] * v0[0];
        a0_1 += av[1] * v0[1];
        a0_2 += av[2] * v0[2];
        a0_3 += av[3] * v0[3];

        a1_0 += av[0] * v1[0];
        a1_1 += av[1] * v1[1];
        a1_2 += av[2] * v1[2];
        a1_3 += av[3] * v1[3];

        a2_0 += av[0] * v2[0];
        a2_1 += av[1] * v2[1];
        a2_2 += av[2] * v2[2];
        a2_3 += av[3] * v2[3];

        a3_0 += av[0] * v3[0];
        a3_1 += av[1] * v3[1];
        a3_2 += av[2] * v3[2];
        a3_3 += av[3] * v3[3];
    }

    let (mut t0, mut t1, mut t2, mut t3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (i, &av) in ra.iter().enumerate() {
        t0 += av * r0[i];
        t1 += av * r1[i];
        t2 += av * r2[i];
        t3 += av * r3[i];
    }

    [
        ((a0_0 + a0_1) + (a0_2 + a0_3)) + t0,
        ((a1_0 + a1_1) + (a1_2 + a1_3)) + t1,
        ((a2_0 + a2_1) + (a2_2 + a2_3)) + t2,
        ((a3_0 + a3_1) + (a3_2 + a3_3)) + t3,
    ]
}

/// Register-blocked 4-vector AXPY update `y_e[i] += alpha_e * x[i]` loading `x` once per tile.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn axpy4_unrolled4(
    y0: &mut [f64],
    y1: &mut [f64],
    y2: &mut [f64],
    y3: &mut [f64],
    b0: f64,
    b1: f64,
    b2: f64,
    b3: f64,
    x: &[f64],
) {
    let n = x.len();
    debug_assert_eq!(y0.len(), n);
    debug_assert_eq!(y1.len(), n);
    debug_assert_eq!(y2.len(), n);
    debug_assert_eq!(y3.len(), n);
    let (cx, rx) = x.as_chunks::<4>();
    let (c0, r0) = y0.as_chunks_mut::<4>();
    let (c1, r1) = y1.as_chunks_mut::<4>();
    let (c2, r2) = y2.as_chunks_mut::<4>();
    let (c3, r3) = y3.as_chunks_mut::<4>();

    for ((((xv, v0), v1), v2), v3) in cx
        .iter()
        .zip(c0.iter_mut())
        .zip(c1.iter_mut())
        .zip(c2.iter_mut())
        .zip(c3.iter_mut())
    {
        v0[0] += b0 * xv[0];
        v0[1] += b0 * xv[1];
        v0[2] += b0 * xv[2];
        v0[3] += b0 * xv[3];

        v1[0] += b1 * xv[0];
        v1[1] += b1 * xv[1];
        v1[2] += b1 * xv[2];
        v1[3] += b1 * xv[3];

        v2[0] += b2 * xv[0];
        v2[1] += b2 * xv[1];
        v2[2] += b2 * xv[2];
        v2[3] += b2 * xv[3];

        v3[0] += b3 * xv[0];
        v3[1] += b3 * xv[1];
        v3[2] += b3 * xv[2];
        v3[3] += b3 * xv[3];
    }

    for (i, &xv) in rx.iter().enumerate() {
        r0[i] += b0 * xv;
        r1[i] += b1 * xv;
        r2[i] += b2 * xv;
        r3[i] += b3 * xv;
    }
}

/// Branch-free 4x-unrolled in-place vector scaling `y[i] *= alpha`.
#[inline]
pub fn scale_unrolled4(y: &mut [f64], alpha: f64) {
    let (cy, ry) = y.as_chunks_mut::<4>();
    for yd in cy.iter_mut() {
        yd[0] *= alpha;
        yd[1] *= alpha;
        yd[2] *= alpha;
        yd[3] *= alpha;
    }
    for yd in ry.iter_mut() {
        *yd *= alpha;
    }
}

/// Fused 4x-unrolled Pearson correlation over two equal-length contiguous slices.
#[inline]
pub fn pearson_corr_unrolled4(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let m = x.len();
    if m < 2 {
        return 0.0;
    }
    let mx = mean_two_pass_unrolled4(x);
    let my = mean_two_pass_unrolled4(y);

    let (cx, rx) = x.as_chunks::<4>();
    let (cy, ry) = y.as_chunks::<4>();
    let (mut c0, mut c1, mut c2, mut c3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut vx0, mut vx1, mut vx2, mut vx3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut vy0, mut vy1, mut vy2, mut vy3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

    for (&[x0, x1, x2, x3], &[y0, y1, y2, y3]) in cx.iter().zip(cy.iter()) {
        let dx0 = x0 - mx;
        let dx1 = x1 - mx;
        let dx2 = x2 - mx;
        let dx3 = x3 - mx;
        let dy0 = y0 - my;
        let dy1 = y1 - my;
        let dy2 = y2 - my;
        let dy3 = y3 - my;

        c0 += dx0 * dy0;
        c1 += dx1 * dy1;
        c2 += dx2 * dy2;
        c3 += dx3 * dy3;

        vx0 += dx0 * dx0;
        vx1 += dx1 * dx1;
        vx2 += dx2 * dx2;
        vx3 += dx3 * dx3;

        vy0 += dy0 * dy0;
        vy1 += dy1 * dy1;
        vy2 += dy2 * dy2;
        vy3 += dy3 * dy3;
    }

    let (mut crem, mut vxrem, mut vyrem) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&xv, &yv) in rx.iter().zip(ry.iter()) {
        let dx = xv - mx;
        let dy = yv - my;
        crem += dx * dy;
        vxrem += dx * dx;
        vyrem += dy * dy;
    }

    let cov = ((c0 + c1) + (c2 + c3)) + crem;
    let vx = ((vx0 + vx1) + (vx2 + vx3)) + vxrem;
    let vy = ((vy0 + vy1) + (vy2 + vy3)) + vyrem;
    if !vx.is_finite() || !vy.is_finite() || vx <= 0.0 || vy <= 0.0 {
        return 0.0;
    }
    let denom = vx.sqrt() * vy.sqrt();
    if !denom.is_finite() || denom <= 0.0 {
        return 0.0;
    }
    (cov / denom).clamp(-1.0, 1.0)
}

// ---------------------------------------------------------------------------
// QR Decomposition, OLS Solution, and Zero-Allocation Reusable OlsWorkspace
// ---------------------------------------------------------------------------

/// Result of a column-pivoted Householder QR factorization `X P = Q [R; 0]`.
#[derive(Debug, Clone)]
pub struct QrDecomposition {
    /// Number of rows `M` in the original design matrix `X`.
    pub nrows: usize,
    /// Number of columns `K` in the original design matrix `X`.
    pub ncols: usize,
    /// Upper-triangular factor `R` (`K x K`, row-major).
    pub r: Matrix,
    /// Column permutation vector `perm[j]` = original column index placed at position `j`.
    pub perm: Vec<usize>,
    /// Transformed right-hand-side storage / Householder reflectors (`M x K`) for applying `Q^T`.
    pub reflectors: Matrix,
    /// Householder scalar factors `tau` of length `K`.
    pub householder_taus: Vec<f64>,
    /// Estimated numerical rank detected under the configured tolerance.
    pub rank: usize,
    /// Ratio `|R_{0,0}| / |R_{K-1, K-1}|` as a diagnostic condition proxy.
    pub diag_condition_ratio: f64,
}

impl QrDecomposition {
    /// Applies `Q^T` to a vector `b` of length `M`, returning `Q^T b` of length `M`.
    pub fn apply_qt(&self, b: &[f64]) -> Result<Vec<f64>> {
        if b.len() != self.nrows {
            return Err(EventstudyError::DimensionMismatch {
                expected: format!("vector length {}", self.nrows),
                actual: format!("vector length {}", b.len()),
            });
        }
        let mut y = b.to_vec();
        let m = self.nrows;
        let k = self.ncols;
        for j in 0..k {
            let tau = self.householder_taus[j];
            if tau == 0.0 {
                continue;
            }
            let mut sum = y[j];
            let mut comp = 0.0_f64;
            for i in (j + 1)..m {
                let prod = self.reflectors.data[i * k + j] * y[i];
                let t = sum + prod;
                if sum.abs() >= prod.abs() {
                    comp += (sum - t) + prod;
                } else {
                    comp += (prod - t) + sum;
                }
                sum = t;
            }
            let dot = sum + comp;
            let scale = tau * dot;
            y[j] -= scale;
            for i in (j + 1)..m {
                y[i] -= scale * self.reflectors.data[i * k + j];
            }
        }
        Ok(y)
    }
}

/// Complete OLS regression output produced from a column-pivoted Householder QR solve.
#[derive(Debug, Clone)]
pub struct OlsSolution {
    /// Estimated parameter vector `theta_hat` of length `K` in original column order.
    pub coefficients: Vec<f64>,
    /// Residual vector `e_hat = y - X theta_hat` of length `M`.
    pub residuals: Vec<f64>,
    /// Sum of squared residuals `SSE = e_hat' e_hat`.
    pub sse: f64,
    /// Unbiased residual variance `sigma_hat^2 = SSE / (M - K)`.
    pub sigma_sq: f64,
    /// Coefficient of determination `R^2`.
    pub r_squared: f64,
    /// Adjusted `R^2`.
    pub adj_r_squared: f64,
    /// Exact inverse Gram matrix `(X' X)^(-1) = P R^(-1) R^(-T) P'` (`K x K`).
    pub xtx_inv: Matrix,
    /// Residual degrees of freedom `M - K`.
    pub dof: usize,
    /// Upper-triangular `R` from QR factorization for guaranteed-non-negative quadratic forms.
    pub qr_r: Matrix,
    /// Column permutation `P` matching `qr_r`.
    pub qr_perm: Vec<usize>,
    /// Diagonal condition proxy `|R_{0,0}| / |R_{K-1, K-1}|`.
    pub condition_proxy: f64,
}

/// Reusable factorized column-pivoted Householder QR basis for a cohort of events
/// sharing the exact same `m x k` estimation-window design matrix `X`.
///
/// Stores explicit thin orthonormal `Q` (`k * m`, column-major) and original `X` (`k * m`,
/// column-major) so batched OLS solves reduce from `O(m k^2)` Householder factorizations
/// to cache-blocked 4-event `Q^T Y` projections and `R` back-substitutions.
#[derive(Debug, Clone)]
pub(crate) struct CohortQrFactor {
    pub(crate) m: usize,
    pub(crate) k: usize,
    pub(crate) x_col: Vec<f64>,
    pub(crate) q_col: Vec<f64>,
    pub(crate) r_mat: Matrix,
    pub(crate) perm: Vec<usize>,
    pub(crate) xtx_inv: Matrix,
    pub(crate) condition_proxy: f64,
}

/// Per-batch reusable scratch buffers for [`CohortQrFactor`] solves (zero inner-loop allocations).
#[derive(Debug, Clone, Default)]
pub(crate) struct CohortSolveScratch {
    c: [Vec<f64>; 4],
    theta_perm: Vec<f64>,
}

impl CohortSolveScratch {
    pub(crate) fn with_capacity(k: usize) -> Self {
        Self {
            c: [vec![0.0; k], vec![0.0; k], vec![0.0; k], vec![0.0; k]],
            theta_perm: vec![0.0; k],
        }
    }

    #[inline]
    fn ensure_len(&mut self, k: usize) {
        if self.theta_perm.len() < k {
            for buf in &mut self.c {
                buf.resize(k, 0.0);
            }
            self.theta_perm.resize(k, 0.0);
        }
    }
}

/// Scalar summary fields computed by a batched [`CohortQrFactor`] solve.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CohortFitScalars {
    pub(crate) sse: f64,
    pub(crate) sigma_sq: f64,
    pub(crate) r_squared: f64,
    pub(crate) adj_r_squared: f64,
}

/// Computes `(X'X)^(-1) = P R^(-1) R^(-T) P'` using caller-provided workspace buffers.
fn invert_r_into_xtx_inv(
    r_data: &[f64],
    k: usize,
    perm: &[usize],
    r_inv_flat: &mut Vec<f64>,
    e_col: &mut Vec<f64>,
    sol_col: &mut Vec<f64>,
) -> Result<Matrix> {
    r_inv_flat.clear();
    r_inv_flat.resize(k * k, 0.0);
    e_col.clear();
    e_col.resize(k, 0.0);
    sol_col.clear();
    sol_col.resize(k, 0.0);

    for col in 0..k {
        e_col.fill(0.0);
        e_col[col] = 1.0;
        solve_upper_triangular_into(r_data, k, e_col, sol_col)?;
        for row in 0..=col {
            r_inv_flat[row * k + col] = sol_col[row];
        }
    }

    let mut xtx_inv = Matrix::zeros(k, k)?;
    for i in 0..k {
        let orig_i = perm[i];
        for j in i..k {
            let orig_j = perm[j];
            let val = dot_unrolled4(
                &r_inv_flat[i * k + j..i * k + k],
                &r_inv_flat[j * k + j..j * k + k],
            );
            xtx_inv.data[orig_i * k + orig_j] = val;
            xtx_inv.data[orig_j * k + orig_i] = val;
        }
    }
    Ok(xtx_inv)
}

/// Runs column-pivoted Householder QR in-place on `a_col` (`k * m`, column-major),
/// returning `(r_mat, perm, taus, diag_condition_ratio)`.
fn factor_pivoted_householder_col_major(
    a_col: &mut [f64],
    m: usize,
    k: usize,
    rank_tol: Option<f64>,
    col_norms_sq: &mut Vec<f64>,
    taus: &mut Vec<f64>,
    perm: &mut Vec<usize>,
) -> Result<(Matrix, f64)> {
    col_norms_sq.clear();
    col_norms_sq.resize(k, 0.0);
    taus.clear();
    taus.resize(k, 0.0);
    perm.clear();
    for c in 0..k {
        perm.push(c);
        col_norms_sq[c] = sum_sq_unrolled4(&a_col[c * m..(c + 1) * m]);
    }

    for j in 0..k {
        let mut pivot_col = j;
        let mut max_norm_sq = col_norms_sq[j];
        for (c, &nsq) in col_norms_sq.iter().enumerate().take(k).skip(j + 1) {
            if nsq > max_norm_sq {
                max_norm_sq = nsq;
                pivot_col = c;
            }
        }

        if pivot_col != j {
            perm.swap(j, pivot_col);
            col_norms_sq.swap(j, pivot_col);
            let (left, right) = a_col.split_at_mut(pivot_col * m);
            left[j * m..(j + 1) * m].swap_with_slice(&mut right[..m]);
        }

        let (up_to_j, trailing) = a_col.split_at_mut((j + 1) * m);
        let col_j = &mut up_to_j[j * m..(j + 1) * m];

        let mut max_abs = 0.0_f64;
        for &v in &col_j[j..m] {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }

        if max_abs == 0.0 {
            taus[j] = 0.0;
            continue;
        }

        let inv_max = 1.0 / max_abs;
        let (norm, is_tail_zero) = if (1e-100..=1e100).contains(&max_abs) {
            let tail_sq = sum_sq_unrolled4(&col_j[(j + 1)..m]);
            let x0 = col_j[j];
            ((x0 * x0 + tail_sq).sqrt(), tail_sq == 0.0)
        } else {
            let mut sigma_scaled = 0.0_f64;
            for &v in &col_j[(j + 1)..m] {
                let s = v * inv_max;
                sigma_scaled += s * s;
            }
            let x0_scaled = col_j[j] * inv_max;
            (
                max_abs * (x0_scaled * x0_scaled + sigma_scaled).sqrt(),
                sigma_scaled == 0.0,
            )
        };

        let x0 = col_j[j];
        if is_tail_zero {
            taus[j] = 0.0;
        } else {
            let alpha = if x0 <= 0.0 { norm } else { -norm };
            let v0 = x0 - alpha;
            let beta = -v0 / alpha;
            let inv_v0 = 1.0 / v0;

            taus[j] = beta;
            col_j[j] = alpha;
            scale_unrolled4(&mut col_j[(j + 1)..m], inv_v0);

            let v_tail = &col_j[(j + 1)..m];
            for offset_c in 0..(k - j - 1) {
                let col_c = &mut trailing[offset_c * m..(offset_c + 1) * m];
                let dot = col_c[j] + dot_unrolled4(v_tail, &col_c[(j + 1)..m]);
                let scale = beta * dot;
                col_c[j] -= scale;
                axpy_unrolled4(&mut col_c[(j + 1)..m], -scale, v_tail);
            }
        }

        for offset_c in 0..(k - j - 1) {
            let col_c = &trailing[offset_c * m..(offset_c + 1) * m];
            col_norms_sq[j + 1 + offset_c] = sum_sq_unrolled4(&col_c[(j + 1)..m]);
        }
    }

    let mut r_mat = Matrix::zeros(k, k)?;
    for col in 0..k {
        let col_slice = &a_col[col * m..col * m + k];
        for row in 0..=col {
            r_mat.data[row * k + col] = col_slice[row];
        }
    }

    let r00 = r_mat.data[0].abs();
    let r_last = r_mat.data[(k - 1) * k + (k - 1)].abs();
    let default_tol = (m.max(k) as f64) * f64::EPSILON * 100.0;
    let rel_tol = rank_tol.unwrap_or(default_tol);
    let abs_tol = rel_tol * r00;
    const MAX_COND_PROXY: f64 = 1e12;

    let mut rank = 0usize;
    if r00 > 0.0 {
        for j in 0..k {
            if r_mat.data[j * k + j].abs() > abs_tol {
                rank += 1;
            } else {
                break;
            }
        }
    }
    let diag_condition_ratio = if r00 == 0.0 || r_last == 0.0 {
        f64::INFINITY
    } else {
        r00 / r_last
    };

    if rank < k || r00 == 0.0 || (rank_tol.is_none() && diag_condition_ratio > MAX_COND_PROXY) {
        return Err(EventstudyError::SingularDesignMatrix {
            context: "linalg::solve_ols_qr".to_string(),
            min_pivot: r_last,
            tolerance: abs_tol,
        });
    }

    Ok((r_mat, diag_condition_ratio))
}

impl CohortQrFactor {
    /// Builds a reusable cohort QR factor with explicit thin orthonormal `Q` (`k * m`).
    pub(crate) fn from_col_major(
        x_col: Vec<f64>,
        m: usize,
        k: usize,
        rank_tol: Option<f64>,
    ) -> Result<Self> {
        if m <= k || k == 0 {
            return Err(EventstudyError::InsufficientObservations {
                context: "linalg::CohortQrFactor".to_string(),
                found: m,
                required: k + 1,
            });
        }
        let mut a_col = x_col.clone();
        let mut col_norms_sq = Vec::with_capacity(k);
        let mut taus = Vec::with_capacity(k);
        let mut perm = Vec::with_capacity(k);
        let (r_mat, condition_proxy) = factor_pivoted_householder_col_major(
            &mut a_col,
            m,
            k,
            rank_tol,
            &mut col_norms_sq,
            &mut taus,
            &mut perm,
        )?;

        // Accumulate explicit thin orthonormal Q = H_0 * H_1 * ... * H_{k-1} * [I_k; 0].
        let mut q_col = vec![0.0_f64; k * m];
        for col in 0..k {
            q_col[col * m + col] = 1.0;
        }
        for j in (0..k).rev() {
            let tau = taus[j];
            if tau == 0.0 {
                continue;
            }
            let v_tail = &a_col[j * m + j + 1..(j + 1) * m];
            for col in j..k {
                let qc = &mut q_col[col * m..(col + 1) * m];
                let dot = qc[j] + dot_unrolled4(v_tail, &qc[(j + 1)..m]);
                let scale = tau * dot;
                qc[j] -= scale;
                axpy_unrolled4(&mut qc[(j + 1)..m], -scale, v_tail);
            }
        }

        let mut r_inv_flat = Vec::with_capacity(k * k);
        let mut e_col = Vec::with_capacity(k);
        let mut sol_col = Vec::with_capacity(k);
        let xtx_inv = invert_r_into_xtx_inv(
            &r_mat.data,
            k,
            &perm,
            &mut r_inv_flat,
            &mut e_col,
            &mut sol_col,
        )?;

        Ok(Self {
            m,
            k,
            x_col,
            q_col,
            r_mat,
            perm,
            xtx_inv,
            condition_proxy,
        })
    }

    /// Solves 4 events sharing this design matrix in a single register-blocked tile.
    /// `y` contains the 4 response slices of length `m`; `betas` and `residuals` are populated.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_tile4(
        &self,
        y: [&[f64]; 4],
        betas: [&mut Vec<f64>; 4],
        residuals: [&mut Vec<f64>; 4],
        scratch: &mut CohortSolveScratch,
    ) -> Result<[CohortFitScalars; 4]> {
        let m = self.m;
        let k = self.k;
        scratch.ensure_len(k);

        for j in 0..k {
            let qj = &self.q_col[j * m..(j + 1) * m];
            let dots = dot4_unrolled4(qj, y[0], y[1], y[2], y[3]);
            scratch.c[0][j] = dots[0];
            scratch.c[1][j] = dots[1];
            scratch.c[2][j] = dots[2];
            scratch.c[3][j] = dots[3];
        }

        let [b0, b1, b2, b3] = betas;
        let [r0, r1, r2, r3] = residuals;

        let beta_sets: [&mut Vec<f64>; 4] = [b0, b1, b2, b3];
        for e in 0..4 {
            solve_upper_triangular_into(
                &self.r_mat.data,
                k,
                &scratch.c[e][..k],
                &mut scratch.theta_perm[..k],
            )?;
            beta_sets[e].clear();
            beta_sets[e].resize(k, 0.0);
            for (j, &orig_col) in self.perm.iter().enumerate() {
                beta_sets[e][orig_col] = scratch.theta_perm[j];
            }
        }

        r0.clear();
        r0.extend_from_slice(&y[0][..m]);
        r1.clear();
        r1.extend_from_slice(&y[1][..m]);
        r2.clear();
        r2.extend_from_slice(&y[2][..m]);
        r3.clear();
        r3.extend_from_slice(&y[3][..m]);

        for c in 0..k {
            let x_c = &self.x_col[c * m..(c + 1) * m];
            axpy4_unrolled4(
                r0,
                r1,
                r2,
                r3,
                -beta_sets[0][c],
                -beta_sets[1][c],
                -beta_sets[2][c],
                -beta_sets[3][c],
                x_c,
            );
        }

        let dof = m - k;
        let dof_f = dof as f64;
        let m_minus_1 = (m - 1) as f64;
        let res_refs: [&[f64]; 4] = [r0, r1, r2, r3];
        let mut out = [CohortFitScalars {
            sse: 0.0,
            sigma_sq: 0.0,
            r_squared: 0.0,
            adj_r_squared: 0.0,
        }; 4];

        for e in 0..4 {
            let sse = sum_sq_unrolled4(res_refs[e]);
            let sigma_sq = sse / dof_f;
            let (_, sst) = mean_and_norm_sq_centered_unrolled4(&y[e][..m]);
            let (r_squared, adj_r_squared) = if sst > 0.0 {
                let r2 = 1.0 - sse / sst;
                let adj = 1.0 - (1.0 - r2) * m_minus_1 / dof_f;
                (r2, adj)
            } else {
                (0.0, 0.0)
            };
            out[e] = CohortFitScalars {
                sse,
                sigma_sq,
                r_squared,
                adj_r_squared,
            };
        }

        Ok(out)
    }

    /// Solves a single event sharing this pre-factorized design matrix.
    pub(crate) fn solve_single(
        &self,
        y: &[f64],
        betas: &mut Vec<f64>,
        residuals: &mut Vec<f64>,
        scratch: &mut CohortSolveScratch,
    ) -> Result<CohortFitScalars> {
        let m = self.m;
        let k = self.k;
        scratch.ensure_len(k);

        for j in 0..k {
            let qj = &self.q_col[j * m..(j + 1) * m];
            scratch.c[0][j] = dot_unrolled4(qj, &y[..m]);
        }

        solve_upper_triangular_into(
            &self.r_mat.data,
            k,
            &scratch.c[0][..k],
            &mut scratch.theta_perm[..k],
        )?;
        betas.clear();
        betas.resize(k, 0.0);
        for (j, &orig_col) in self.perm.iter().enumerate() {
            betas[orig_col] = scratch.theta_perm[j];
        }

        residuals.clear();
        residuals.extend_from_slice(&y[..m]);
        for (c, &beta_c) in betas.iter().enumerate() {
            if beta_c != 0.0 {
                let x_c = &self.x_col[c * m..(c + 1) * m];
                axpy_unrolled4(residuals, -beta_c, x_c);
            }
        }

        let sse = sum_sq_unrolled4(residuals);
        let dof = m - k;
        let dof_f = dof as f64;
        let sigma_sq = sse / dof_f;
        let (_, sst) = mean_and_norm_sq_centered_unrolled4(&y[..m]);
        let (r_squared, adj_r_squared) = if sst > 0.0 {
            let r2 = 1.0 - sse / sst;
            let adj = 1.0 - (1.0 - r2) * ((m - 1) as f64) / dof_f;
            (r2, adj)
        } else {
            (0.0, 0.0)
        };
        Ok(CohortFitScalars {
            sse,
            sigma_sq,
            r_squared,
            adj_r_squared,
        })
    }
}

/// Reusable contiguous column-major workspace for zero-allocation per-event Householder QR OLS.
#[derive(Debug, Clone, Default)]
pub struct OlsWorkspace {
    /// Original design matrix `X` stored column-major (`k * m`).
    pub(crate) x_orig_col: Vec<f64>,
    /// In-place working copy of `X` transformed into Householder reflectors + `R` (`k * m`).
    a_col: Vec<f64>,
    /// Transformed response `Q^T y` (`m`).
    qty: Vec<f64>,
    /// Squared column norms (`k`).
    col_norms_sq: Vec<f64>,
    /// Householder scalar factors (`k`).
    taus: Vec<f64>,
    /// Column permutation scratch (`k`).
    perm_buf: Vec<usize>,
    /// Permuted parameter vector (`k`).
    theta_perm: Vec<f64>,
    /// Flat `K x K` upper-triangular inverse `R^(-1)`.
    r_inv_flat: Vec<f64>,
    /// Unit basis vector (`k`).
    e_col: Vec<f64>,
    /// Column solve scratch (`k`).
    sol_col: Vec<f64>,
}

impl OlsWorkspace {
    /// Creates a pre-sized workspace for nominal estimation length `max_m` and parameter count `k`.
    pub fn with_capacity(max_m: usize, k: usize) -> Self {
        let mk = max_m.saturating_mul(k);
        let kk = k.saturating_mul(k);
        Self {
            x_orig_col: Vec::with_capacity(mk),
            a_col: Vec::with_capacity(mk),
            qty: Vec::with_capacity(max_m),
            col_norms_sq: Vec::with_capacity(k),
            taus: Vec::with_capacity(k),
            perm_buf: Vec::with_capacity(k),
            theta_perm: Vec::with_capacity(k),
            r_inv_flat: Vec::with_capacity(kk),
            e_col: Vec::with_capacity(k),
            sol_col: Vec::with_capacity(k),
        }
    }

    /// Solves OLS from `self.x_orig_col[0 .. k * m]` (contiguous column-major) and `y[0 .. m]`
    /// without allocating any temporary heap buffers.
    pub(crate) fn solve_preloaded_col_major(
        &mut self,
        m: usize,
        k: usize,
        y: &[f64],
        rank_tol: Option<f64>,
    ) -> Result<OlsSolution> {
        if m <= k || k == 0 {
            return Err(EventstudyError::InsufficientObservations {
                context: "linalg::OlsWorkspace::solve".to_string(),
                found: m,
                required: k + 1,
            });
        }
        let mk = m * k;
        self.a_col.clear();
        self.a_col.extend_from_slice(&self.x_orig_col[..mk]);

        let (r_mat, diag_condition_ratio) = factor_pivoted_householder_col_major(
            &mut self.a_col[..mk],
            m,
            k,
            rank_tol,
            &mut self.col_norms_sq,
            &mut self.taus,
            &mut self.perm_buf,
        )?;
        let perm = self.perm_buf.clone();

        // Apply Q^T to y in-place using contiguous column-major Householder tails.
        self.qty.clear();
        self.qty.extend_from_slice(&y[..m]);
        for j in 0..k {
            let tau = self.taus[j];
            if tau == 0.0 {
                continue;
            }
            let v_tail = &self.a_col[j * m + j + 1..(j + 1) * m];
            let dot = self.qty[j] + dot_unrolled4(v_tail, &self.qty[(j + 1)..m]);
            let scale = tau * dot;
            self.qty[j] -= scale;
            axpy_unrolled4(&mut self.qty[(j + 1)..m], -scale, v_tail);
        }

        self.theta_perm.clear();
        self.theta_perm.resize(k, 0.0);
        solve_upper_triangular_into(&r_mat.data, k, &self.qty[..k], &mut self.theta_perm)?;

        let mut coefficients = vec![0.0_f64; k];
        for (j, &orig_col) in perm.iter().enumerate() {
            coefficients[orig_col] = self.theta_perm[j];
        }

        // Compute residuals e = y - sum_c beta_c * X_col[c] via contiguous 4x-unrolled SIMD AXPY.
        let mut residuals = Vec::with_capacity(m);
        residuals.extend_from_slice(&y[..m]);
        for (c, &beta_c) in coefficients.iter().enumerate() {
            if beta_c != 0.0 {
                let x_col = &self.x_orig_col[c * m..(c + 1) * m];
                axpy_unrolled4(&mut residuals, -beta_c, x_col);
            }
        }

        let sse = sum_sq_unrolled4(&residuals);
        let dof = m - k;
        let sigma_sq = sse / (dof as f64);

        let (_, sst) = mean_and_norm_sq_centered_unrolled4(&y[..m]);
        let (r_squared, adj_r_squared) = if sst > 0.0 {
            let r2 = 1.0 - sse / sst;
            let adj = 1.0 - (1.0 - r2) * ((m - 1) as f64) / (dof as f64);
            (r2, adj)
        } else {
            (0.0, 0.0)
        };

        let xtx_inv = invert_r_into_xtx_inv(
            &r_mat.data,
            k,
            &perm,
            &mut self.r_inv_flat,
            &mut self.e_col,
            &mut self.sol_col,
        )?;

        Ok(OlsSolution {
            coefficients,
            residuals,
            sse,
            sigma_sq,
            r_squared,
            adj_r_squared,
            xtx_inv,
            dof,
            qr_r: r_mat,
            qr_perm: perm,
            condition_proxy: diag_condition_ratio,
        })
    }
}

/// Running Welford online accumulator for numerically stable mean and variance.
#[derive(Debug, Clone, Copy, Default)]
pub struct WelfordStats {
    count: usize,
    mean: f64,
    m2: f64,
}

impl WelfordStats {
    /// Creates an empty accumulator.
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// Incorporates a finite observation into the accumulator.
    pub fn push(&mut self, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(EventstudyError::NonFiniteInput {
                context: "WelfordStats::push".to_string(),
            });
        }
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
        Ok(())
    }

    /// Number of observations accumulated.
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Sample mean, or `None` if empty.
    pub const fn mean(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean)
        }
    }

    /// Unbiased sample variance (`M2 / (n - 1)`), or `None` if `count < 2`.
    pub fn sample_variance(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some(self.m2 / ((self.count - 1) as f64))
        }
    }

    /// Population variance (`M2 / n`), or `None` if empty.
    pub fn population_variance(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.m2 / (self.count as f64))
        }
    }
}

/// Neumaier (1974) compensated summation over an iterator of `f64` values.
#[inline]
pub fn neumaier_sum<I: IntoIterator<Item = f64>>(values: I) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for x in values {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Single Neumaier compensated update `acc = (sum, comp) + x`.
#[inline]
pub(crate) fn neumaier_add(sum: &mut f64, comp: &mut f64, x: f64) {
    let t = *sum + x;
    if sum.abs() >= x.abs() {
        *comp += (*sum - t) + x;
    } else {
        *comp += (x - t) + *sum;
    }
    *sum = t;
}

/// Compensated inner product `a' b` of two equal-length slices.
pub fn dot_compensated(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("length {}", a.len()),
            actual: format!("length {}", b.len()),
        });
    }
    if a.len() <= 32 {
        Ok(dot_unrolled4(a, b))
    } else {
        Ok(neumaier_sum(a.iter().zip(b.iter()).map(|(&x, &y)| x * y)))
    }
}

/// In-place back-substitution solving `R x = b` for flat `k x k` upper-triangular `r_data`.
#[inline]
pub(crate) fn solve_upper_triangular_into(
    r_data: &[f64],
    k: usize,
    b: &[f64],
    x: &mut [f64],
) -> Result<()> {
    for i in (0..k).rev() {
        let diag = r_data[i * k + i];
        if !diag.is_finite() || diag == 0.0 {
            return Err(EventstudyError::SingularDesignMatrix {
                context: "solve_upper_triangular".to_string(),
                min_pivot: diag.abs(),
                tolerance: 0.0,
            });
        }
        let off_sum = if i + 1 < k {
            dot_unrolled4(&r_data[i * k + i + 1..i * k + k], &x[i + 1..k])
        } else {
            0.0
        };
        x[i] = (b[i] - off_sum) / diag;
    }
    Ok(())
}

/// In-place forward-substitution solving `R^T z = b` for flat `k x k` upper-triangular `r_data`.
#[inline]
pub(crate) fn solve_upper_transpose_triangular_into(
    r_data: &[f64],
    k: usize,
    b: &[f64],
    z: &mut [f64],
) -> Result<()> {
    for i in 0..k {
        let diag = r_data[i * k + i];
        if !diag.is_finite() || diag == 0.0 {
            return Err(EventstudyError::SingularDesignMatrix {
                context: "solve_upper_transpose_triangular".to_string(),
                min_pivot: diag.abs(),
                tolerance: 0.0,
            });
        }
        let mut sum = 0.0_f64;
        for j in 0..i {
            sum += r_data[j * k + i] * z[j];
        }
        z[i] = (b[i] - sum) / diag;
    }
    Ok(())
}

/// Solves an upper-triangular linear system `R x = b` via back-substitution.
pub fn solve_upper_triangular(r: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let k = r.nrows();
    if r.ncols() != k {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("square matrix {k}x{k}"),
            actual: format!("{}x{}", r.nrows(), r.ncols()),
        });
    }
    if b.len() != k {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("rhs length {k}"),
            actual: format!("rhs length {}", b.len()),
        });
    }
    let mut x = vec![0.0_f64; k];
    solve_upper_triangular_into(&r.data, k, b, &mut x)?;
    Ok(x)
}

/// Solves a transposed upper-triangular linear system `R^T z = b` via forward substitution.
pub fn solve_upper_transpose_triangular(r: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let k = r.nrows();
    if r.ncols() != k {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("square matrix {k}x{k}"),
            actual: format!("{}x{}", r.nrows(), r.ncols()),
        });
    }
    if b.len() != k {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("rhs length {k}"),
            actual: format!("rhs length {}", b.len()),
        });
    }
    let mut z = vec![0.0_f64; k];
    solve_upper_transpose_triangular_into(&r.data, k, b, &mut z)?;
    Ok(z)
}

/// Solves a lower-triangular linear system `L x = b` via forward substitution.
pub fn solve_lower_triangular(l: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let n = l.nrows();
    if l.ncols() != n {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("square matrix {n}x{n}"),
            actual: format!("{}x{}", l.nrows(), l.ncols()),
        });
    }
    if b.len() != n {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("rhs length {n}"),
            actual: format!("rhs length {}", b.len()),
        });
    }
    let mut x = vec![0.0_f64; n];
    for i in 0..n {
        let diag = l.data[i * n + i];
        if !diag.is_finite() || diag == 0.0 {
            return Err(EventstudyError::SingularDesignMatrix {
                context: "solve_lower_triangular".to_string(),
                min_pivot: diag.abs(),
                tolerance: 0.0,
            });
        }
        let off = if i > 0 {
            dot_unrolled4(&l.data[i * n..i * n + i], &x[..i])
        } else {
            0.0
        };
        x[i] = (b[i] - off) / diag;
    }
    Ok(x)
}

/// Performs column-pivoted Householder QR factorization `X P = Q [R; 0]`
/// (Golub & Van Loan, 2013, Algorithm 5.4.1) using contiguous column-major working storage.
pub fn qr_decompose_pivoted(x: &Matrix, rank_tol: Option<f64>) -> Result<QrDecomposition> {
    let m = x.nrows();
    let k = x.ncols();
    if m == 0 || k == 0 {
        return Err(EventstudyError::InsufficientObservations {
            context: "linalg::qr_decompose_pivoted".to_string(),
            found: m.min(k),
            required: 1,
        });
    }
    if m < k {
        return Err(EventstudyError::InsufficientObservations {
            context: "linalg::qr_decompose_pivoted".to_string(),
            found: m,
            required: k,
        });
    }
    if x.data.iter().any(|v| !v.is_finite()) {
        return Err(EventstudyError::NonFiniteInput {
            context: "linalg::qr_decompose_pivoted".to_string(),
        });
    }
    if let Some(tol) = rank_tol {
        if !tol.is_finite() || tol <= 0.0 {
            return Err(EventstudyError::InvalidParameter {
                name: "rank_tol",
                message: "rank tolerance must be strictly positive and finite".to_string(),
            });
        }
    }

    // Transpose X into contiguous column-major layout for cache-contiguous SIMD Householder updates.
    let mut a_col = vec![0.0_f64; m * k];
    for r in 0..m {
        let row_off = r * k;
        for c in 0..k {
            a_col[c * m + r] = x.data[row_off + c];
        }
    }

    let mut perm: Vec<usize> = (0..k).collect();
    let mut taus = vec![0.0_f64; k];
    let mut col_norms_sq = vec![0.0_f64; k];
    for c in 0..k {
        col_norms_sq[c] = sum_sq_unrolled4(&a_col[c * m..(c + 1) * m]);
    }

    for j in 0..k {
        let mut pivot_col = j;
        let mut max_norm_sq = col_norms_sq[j];
        for (c, &norm_sq) in col_norms_sq.iter().enumerate().skip(j + 1) {
            if norm_sq > max_norm_sq {
                max_norm_sq = norm_sq;
                pivot_col = c;
            }
        }

        if pivot_col != j {
            perm.swap(j, pivot_col);
            col_norms_sq.swap(j, pivot_col);
            let (left, right) = a_col.split_at_mut(pivot_col * m);
            left[j * m..(j + 1) * m].swap_with_slice(&mut right[..m]);
        }

        let (up_to_j, trailing) = a_col.split_at_mut((j + 1) * m);
        let col_j = &mut up_to_j[j * m..(j + 1) * m];

        let mut max_abs = 0.0_f64;
        for &v in &col_j[j..m] {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }

        if max_abs == 0.0 {
            taus[j] = 0.0;
            continue;
        }

        let inv_max = 1.0 / max_abs;
        let mut sigma_scaled = 0.0_f64;
        for &v in &col_j[(j + 1)..m] {
            let s = v * inv_max;
            sigma_scaled += s * s;
        }

        let x0 = col_j[j];
        if sigma_scaled == 0.0 {
            taus[j] = 0.0;
        } else {
            let x0_scaled = x0 * inv_max;
            let norm = max_abs * (x0_scaled * x0_scaled + sigma_scaled).sqrt();
            let alpha = if x0 <= 0.0 { norm } else { -norm };
            let v0 = x0 - alpha;
            let beta = -v0 / alpha;
            let inv_v0 = 1.0 / v0;

            taus[j] = beta;
            col_j[j] = alpha;
            scale_unrolled4(&mut col_j[(j + 1)..m], inv_v0);

            let v_tail = &col_j[(j + 1)..m];
            for offset_c in 0..(k - j - 1) {
                let col_c = &mut trailing[offset_c * m..(offset_c + 1) * m];
                let dot = col_c[j] + dot_unrolled4(v_tail, &col_c[(j + 1)..m]);
                let scale = beta * dot;
                col_c[j] -= scale;
                axpy_unrolled4(&mut col_c[(j + 1)..m], -scale, v_tail);
            }
        }

        for offset_c in 0..(k - j - 1) {
            let col_c = &trailing[offset_c * m..(offset_c + 1) * m];
            col_norms_sq[j + 1 + offset_c] = sum_sq_unrolled4(&col_c[(j + 1)..m]);
        }
    }

    let mut r_mat = Matrix::zeros(k, k)?;
    let mut reflectors = Matrix::zeros(m, k)?;
    for col in 0..k {
        let col_slice = &a_col[col * m..(col + 1) * m];
        for row in 0..=col {
            r_mat.data[row * k + col] = col_slice[row];
        }
        reflectors.data[col * k + col] = 1.0;
        for row in (col + 1)..m {
            reflectors.data[row * k + col] = col_slice[row];
        }
    }

    let r00 = r_mat.data[0].abs();
    let default_tol = (m.max(k) as f64) * f64::EPSILON * 100.0;
    let rel_tol = rank_tol.unwrap_or(default_tol);
    let abs_tol = rel_tol * r00;

    let mut rank = 0usize;
    if r00 > 0.0 {
        for j in 0..k {
            if r_mat.data[j * k + j].abs() > abs_tol {
                rank += 1;
            } else {
                break;
            }
        }
    }

    let r_last = r_mat.data[(k - 1) * k + (k - 1)].abs();
    let diag_condition_ratio = if r00 == 0.0 || r_last == 0.0 {
        f64::INFINITY
    } else {
        r00 / r_last
    };

    Ok(QrDecomposition {
        nrows: m,
        ncols: k,
        r: r_mat,
        perm,
        reflectors,
        householder_taus: taus,
        rank,
        diag_condition_ratio,
    })
}

/// Solves ordinary least squares `min_theta ||y - X theta||_2^2` via pivoted Householder QR.
pub fn solve_ols_qr(x: &Matrix, y: &[f64], rank_tol: Option<f64>) -> Result<OlsSolution> {
    let m = x.nrows();
    let k = x.ncols();
    if y.len() != m {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("y length {m}"),
            actual: format!("y length {}", y.len()),
        });
    }
    if x.data.iter().any(|v| !v.is_finite()) {
        return Err(EventstudyError::NonFiniteInput {
            context: "linalg::solve_ols_qr(x)".to_string(),
        });
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(EventstudyError::NonFiniteInput {
            context: "linalg::solve_ols_qr(y)".to_string(),
        });
    }
    if m <= k || k == 0 {
        return Err(EventstudyError::InsufficientObservations {
            context: "linalg::solve_ols_qr".to_string(),
            found: m,
            required: k + 1,
        });
    }
    if let Some(tol) = rank_tol {
        if !tol.is_finite() || tol <= 0.0 {
            return Err(EventstudyError::InvalidParameter {
                name: "rank_tol",
                message: "rank tolerance must be strictly positive and finite".to_string(),
            });
        }
    }

    let mut ws = OlsWorkspace::with_capacity(m, k);
    ws.x_orig_col.resize(m * k, 0.0);
    for r in 0..m {
        let row_off = r * k;
        for c in 0..k {
            ws.x_orig_col[c * m + r] = x.data[row_off + c];
        }
    }
    ws.solve_preloaded_col_major(m, k, y, rank_tol)
}

/// Zero-allocation helper evaluating `v' (X' X)^(-1) v = ||R^(-T) P' v||_2^2 >= 0`
/// using caller-provided scratch slices `pv_buf` and `z_buf` of length `K`.
#[inline]
pub(crate) fn quadratic_form_from_qr_with_buf(
    r: &Matrix,
    perm: &[usize],
    v: &[f64],
    pv_buf: &mut [f64],
    z_buf: &mut [f64],
) -> Result<f64> {
    let k = r.nrows();
    if k == 0 {
        return Ok(0.0);
    }
    for (j, &orig_idx) in perm.iter().enumerate() {
        let val = v[orig_idx];
        if !val.is_finite() {
            return Err(EventstudyError::NonFiniteInput {
                context: "linalg::quadratic_form_from_qr".to_string(),
            });
        }
        pv_buf[j] = val;
    }
    solve_upper_transpose_triangular_into(&r.data, k, &pv_buf[..k], &mut z_buf[..k])?;
    Ok(sum_sq_unrolled4(&z_buf[..k]))
}

/// Evaluates the exact quadratic form `v' (X' X)^(-1) v = ||R^(-T) P' v||_2^2 >= 0`
/// using the upper-triangular QR factor `R` and column permutation `perm`.
pub fn quadratic_form_from_qr(r: &Matrix, perm: &[usize], v: &[f64]) -> Result<f64> {
    let k = r.nrows();
    if r.ncols() != k || perm.len() != k || v.len() != k {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("R {k}x{k}, perm len {k}, v len {k}"),
            actual: format!(
                "R {}x{}, perm len {}, v len {}",
                r.nrows(),
                r.ncols(),
                perm.len(),
                v.len()
            ),
        });
    }
    if k == 0 {
        return Ok(0.0);
    }
    for &orig_idx in perm {
        if orig_idx >= k {
            return Err(EventstudyError::IndexOutOfBounds {
                entity: "qr_perm",
                index: orig_idx,
                len: k,
            });
        }
    }
    let mut stack_pv = [0.0_f64; 16];
    let mut stack_z = [0.0_f64; 16];
    if k <= 16 {
        quadratic_form_from_qr_with_buf(r, perm, v, &mut stack_pv[..k], &mut stack_z[..k])
    } else {
        let mut pv = vec![0.0_f64; k];
        let mut z = vec![0.0_f64; k];
        quadratic_form_from_qr_with_buf(r, perm, v, &mut pv, &mut z)
    }
}

/// Computes the lower-triangular Cholesky factor `L` such that `A = L L'` for an SPD matrix `A`.
pub fn cholesky_lower(a: &Matrix) -> Result<Matrix> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("square matrix {n}x{n}"),
            actual: format!("{}x{}", a.nrows(), a.ncols()),
        });
    }
    if n == 0 {
        return Matrix::zeros(0, 0);
    }
    if a.data.iter().any(|v| !v.is_finite()) {
        return Err(EventstudyError::NonFiniteInput {
            context: "linalg::cholesky_lower".to_string(),
        });
    }
    let mut l = Matrix::zeros(n, n)?;
    for i in 0..n {
        for j in 0..=i {
            let dot = if j > 0 {
                dot_unrolled4(&l.data[i * n..i * n + j], &l.data[j * n..j * n + j])
            } else {
                0.0
            };
            let diff = a.data[i * n + j] - dot;
            if i == j {
                if diff <= 0.0 || !diff.is_finite() {
                    return Err(EventstudyError::InvalidVariance {
                        context: format!("linalg::cholesky_lower pivot[{i}]"),
                        value: diff,
                    });
                }
                l.data[i * n + i] = diff.sqrt();
            } else {
                l.data[i * n + j] = diff / l.data[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Solves a square linear system `A x = b` via LU factorization with partial pivoting.
pub fn lu_solve(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("square matrix {n}x{n}"),
            actual: format!("{}x{}", a.nrows(), a.ncols()),
        });
    }
    if b.len() != n {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("rhs length {n}"),
            actual: format!("rhs length {}", b.len()),
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    if a.data.iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
        return Err(EventstudyError::NonFiniteInput {
            context: "linalg::lu_solve".to_string(),
        });
    }

    let mut lu = a.data.clone();
    let mut rhs = b.to_vec();
    let mut max_a = 0.0_f64;
    for &v in &lu {
        if v.abs() > max_a {
            max_a = v.abs();
        }
    }
    let tol = (n as f64) * f64::EPSILON * max_a * 100.0;

    for k in 0..n {
        let mut pivot_row = k;
        let mut max_val = lu[k * n + k].abs();
        for i in (k + 1)..n {
            let v = lu[i * n + k].abs();
            if v > max_val {
                max_val = v;
                pivot_row = i;
            }
        }
        if max_val <= tol || max_val == 0.0 {
            return Err(EventstudyError::SingularDesignMatrix {
                context: "linalg::lu_solve".to_string(),
                min_pivot: max_val,
                tolerance: tol,
            });
        }
        if pivot_row != k {
            for col in 0..n {
                lu.swap(k * n + col, pivot_row * n + col);
            }
            rhs.swap(k, pivot_row);
        }
        let pivot = lu[k * n + k];
        for i in (k + 1)..n {
            let factor = lu[i * n + k] / pivot;
            lu[i * n + k] = factor;
            let (top, bot) = lu.split_at_mut(i * n);
            let row_k = &top[k * n + k + 1..k * n + n];
            let row_i = &mut bot[k + 1..n];
            axpy_unrolled4(row_i, -factor, row_k);
            rhs[i] -= factor * rhs[k];
        }
    }

    let mut x = vec![0.0_f64; n];
    solve_upper_triangular_into(&lu, n, &rhs, &mut x)?;
    Ok(x)
}

/// Computes matrix multiplication `C = A * B` using 4x-unrolled / compensated inner products.
pub fn matmul(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if a.ncols() != b.nrows() {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("A.ncols ({}) == B.nrows", a.ncols()),
            actual: format!("B.nrows == {}", b.nrows()),
        });
    }
    let m = a.nrows();
    let p = a.ncols();
    let n = b.ncols();
    let mut c = Matrix::zeros(m, n)?;
    let bt = b.transpose()?;
    for i in 0..m {
        let a_row = &a.data[i * p..(i + 1) * p];
        for j in 0..n {
            let b_col = &bt.data[j * p..(j + 1) * p];
            c.data[i * n + j] = if p <= 64 {
                dot_unrolled4(a_row, b_col)
            } else {
                dot_compensated(a_row, b_col)?
            };
        }
    }
    Ok(c)
}
