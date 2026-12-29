//! Estimation-window OLS normal-return models, pre-extracted flat factor tables,
//! zero-allocation per-thread workspaces, and out-of-sample forecast covariance.
//!
//! Implements Market Model, Fama-French 3/5/6-Factor, Carhart 4-Factor, Constant Mean,
//! Market-Adjusted, and custom `p`-factor estimation via column-pivoted Householder QR.

use crate::error::{EventstudyError, Result};
use crate::linalg::{
    dot_unrolled4, mean_two_pass_unrolled4, norm_sq_centered_unrolled4, quadratic_form_from_qr,
    solve_upper_transpose_triangular_into, Matrix, OlsWorkspace,
};
use crate::types::{EstimationWindow, EventSpec, FactorModel, FactorPanel, ReturnPanel};

/// Complete estimation-window fit for a single corporate event `i`.
#[derive(Debug, Clone)]
pub struct EventEstimation {
    /// Event identifier copied from [`EventSpec::event_id`].
    pub event_id: String,
    /// Model used for estimation.
    pub model: FactorModel,
    /// Estimated parameter vector `theta_hat` of length `K` (`[alpha, beta_1, ...]`,
    /// empty for [`FactorModel::MarketAdjusted`]).
    pub betas: Vec<f64>,
    /// Number of valid finite observations `M_i` in the estimation window.
    pub n_est: usize,
    /// Residual degrees of freedom `nu_i = M_i - K` (or `M_i - 1` for Market-Adjusted).
    pub dof: usize,
    /// Unbiased estimation-window residual variance `sigma_hat_i^2 = SSE_i / dof`.
    pub sigma_sq: f64,
    /// Estimation-window residual standard deviation `sigma_hat_i = sqrt(sigma_hat_i^2)`.
    pub sigma: f64,
    /// Sum of squared estimation-window residuals `SSE_i`.
    pub sse: f64,
    /// Estimation-window coefficient of determination `R_i^2`.
    pub r_squared: f64,
    /// Adjusted `R_i^2`.
    pub adj_r_squared: f64,
    /// Calendar indices `t in E_i` corresponding 1-to-1 with `residuals`.
    pub est_calendar_indices: Vec<usize>,
    /// Estimation-window residuals `e_hat_{i,t}` for `t in E_i` (needed for exact
    /// Kolari-Pynnonen residual correlations, Corrado rank pool, Cowan sign, and CDA).
    pub residuals: Vec<f64>,
    /// Exact inverse Gram matrix `(X_i' X_i)^(-1)` (`K x K`, empty `0 x 0` when `K == 0`).
    pub xtx_inv: Matrix,
    /// Upper-triangular QR factor `R_i` (`K x K`) for guaranteed non-negative quadratic forms.
    pub qr_r: Matrix,
    /// Column permutation `P_i` corresponding to `qr_r`.
    pub qr_perm: Vec<usize>,
    /// Diagonal condition proxy `|R_{0,0}| / |R_{K-1, K-1}|`.
    pub condition_proxy: f64,
}

/// Extracted factor-panel values on a single calendar day `t`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DayFactorMeta {
    /// Risk-free rate `R_{f,t}` (or `0.0` for raw-return models).
    pub rf: f64,
    /// Raw market return `R_{m,t}` (populated for `MarketAdjusted`, else `0.0`).
    pub mkt_raw: f64,
}

/// Pre-validated, cache-contiguous flat calendar factor table (`T_cal x K`)
/// eliminating per-event validation and per-day `Option<Vec<f64>>` unwrapping.
#[derive(Debug, Clone)]
pub(crate) struct PreparedFactors {
    pub model: FactorModel,
    pub n_days: usize,
    pub k: usize,
    /// Contiguous row-major design rows of length `n_days * k` (`t * k .. (t + 1) * k`).
    pub x_rows: Vec<f64>,
    /// Contiguous column-major design columns of length `k * n_days` (`c * n_days .. (c + 1) * n_days`)
    /// for direct `memcpy` into column-major QR workspaces on contiguous estimation windows.
    pub x_cols: Vec<f64>,
    /// Risk-free rate `R_{f,t}` per day (`0.0` for raw-return models).
    pub rf: Vec<f64>,
    /// Raw market return `R_{m,t}` per day (`0.0` unless `MarketAdjusted`).
    pub mkt_raw: Vec<f64>,
    /// `1` if all required factor values on day `t` are finite, else `0`.
    pub valid: Vec<u8>,
    /// Inclusive prefix sum of `valid` (`len == n_days + 1`) for O(1) contiguous window checks.
    pub valid_prefix: Vec<u32>,
}

impl PreparedFactors {
    /// Validates `factors` against `model` once and packs all calendar days into flat buffers.
    pub(crate) fn build(model: FactorModel, factors: &FactorPanel) -> Result<Self> {
        factors.validate_for_model(model)?;
        let n_days = factors.n_days();
        let k = model.param_count();
        let mut x_rows = vec![0.0_f64; n_days * k];
        let mut x_cols = vec![0.0_f64; k * n_days];
        let mut rf = vec![0.0_f64; n_days];
        let mut mkt_raw = vec![0.0_f64; n_days];
        let mut valid = vec![0_u8; n_days];
        let mut valid_prefix = vec![0_u32; n_days + 1];
        let mut row_buf = Vec::with_capacity(k);

        for t in 0..n_days {
            if let Some(meta) = extract_factor_row(model, t, factors, &mut row_buf) {
                valid[t] = 1;
                valid_prefix[t + 1] = valid_prefix[t] + 1;
                rf[t] = meta.rf;
                mkt_raw[t] = meta.mkt_raw;
                if k > 0 {
                    x_rows[t * k..(t + 1) * k].copy_from_slice(&row_buf);
                    for (c, &xv) in row_buf.iter().enumerate() {
                        x_cols[c * n_days + t] = xv;
                    }
                }
            } else {
                valid_prefix[t + 1] = valid_prefix[t];
            }
        }

        Ok(Self {
            model,
            n_days,
            k,
            x_rows,
            x_cols,
            rf,
            mkt_raw,
            valid,
            valid_prefix,
        })
    }

    #[inline]
    pub(crate) fn all_valid(&self, start: usize, end_inclusive: usize) -> bool {
        let len = (end_inclusive - start + 1) as u32;
        self.valid_prefix[end_inclusive + 1] - self.valid_prefix[start] == len
    }

    #[inline]
    pub(crate) fn row(&self, day_idx: usize) -> &[f64] {
        let start = day_idx * self.k;
        &self.x_rows[start..start + self.k]
    }
}

/// Per-thread reusable scratch buffers for zero-allocation estimation-window OLS.
#[derive(Debug, Clone)]
pub(crate) struct EstimationWorkspace {
    pub y_buf: Vec<f64>,
    pub ols_ws: OlsWorkspace,
}

impl EstimationWorkspace {
    pub(crate) fn with_capacity(nominal_est_len: usize, k: usize) -> Self {
        Self {
            y_buf: Vec::with_capacity(nominal_est_len),
            ols_ws: OlsWorkspace::with_capacity(nominal_est_len, k),
        }
    }
}

/// Resolves raw market return `R_{m,t}` on day `day_idx`.
#[inline]
fn resolve_mkt_raw(factors: &FactorPanel, day_idx: usize) -> Option<f64> {
    if let Some(ref mkt) = factors.mkt_raw {
        let v = *mkt.get(day_idx)?;
        return v.is_finite().then_some(v);
    }
    let mkt_ex = *factors.mkt_excess.as_ref()?.get(day_idx)?;
    let rf = *factors.rf.as_ref()?.get(day_idx)?;
    let v = mkt_ex + rf;
    (mkt_ex.is_finite() && rf.is_finite() && v.is_finite()).then_some(v)
}

/// Resolves market excess return `MKT_t = R_{m,t} - R_{f,t}` on day `day_idx`.
#[inline]
fn resolve_mkt_excess(factors: &FactorPanel, day_idx: usize) -> Option<f64> {
    if let Some(ref mkt_ex) = factors.mkt_excess {
        let v = *mkt_ex.get(day_idx)?;
        return v.is_finite().then_some(v);
    }
    let mkt = *factors.mkt_raw.as_ref()?.get(day_idx)?;
    let rf = *factors.rf.as_ref()?.get(day_idx)?;
    let v = mkt - rf;
    (mkt.is_finite() && rf.is_finite() && v.is_finite()).then_some(v)
}

/// Populates `row_buf` with the length-`K` regressor row `x_{t}` for `model` on `day_idx`.
///
/// Returns `None` if any required factor or risk-free rate on `day_idx` is missing/non-finite.
pub(crate) fn extract_factor_row(
    model: FactorModel,
    day_idx: usize,
    factors: &FactorPanel,
    row_buf: &mut Vec<f64>,
) -> Option<DayFactorMeta> {
    row_buf.clear();
    let rf = if model.uses_excess_returns() {
        let v = *factors.rf.as_ref()?.get(day_idx)?;
        if !v.is_finite() {
            return None;
        }
        v
    } else {
        0.0
    };

    match model {
        FactorModel::MarketAdjusted => {
            let mkt = resolve_mkt_raw(factors, day_idx)?;
            Some(DayFactorMeta {
                rf: 0.0,
                mkt_raw: mkt,
            })
        }
        FactorModel::ConstantMean => {
            row_buf.push(1.0);
            Some(DayFactorMeta {
                rf: 0.0,
                mkt_raw: 0.0,
            })
        }
        FactorModel::MarketModel => {
            let mkt = resolve_mkt_raw(factors, day_idx)?;
            row_buf.push(1.0);
            row_buf.push(mkt);
            Some(DayFactorMeta {
                rf: 0.0,
                mkt_raw: mkt,
            })
        }
        FactorModel::MarketModelExcess => {
            let mkt_ex = resolve_mkt_excess(factors, day_idx)?;
            row_buf.push(1.0);
            row_buf.push(mkt_ex);
            Some(DayFactorMeta { rf, mkt_raw: 0.0 })
        }
        FactorModel::FamaFrench3 => {
            let mkt_ex = resolve_mkt_excess(factors, day_idx)?;
            let smb = *factors.smb.as_ref()?.get(day_idx)?;
            let hml = *factors.hml.as_ref()?.get(day_idx)?;
            if !smb.is_finite() || !hml.is_finite() {
                return None;
            }
            row_buf.extend_from_slice(&[1.0, mkt_ex, smb, hml]);
            Some(DayFactorMeta { rf, mkt_raw: 0.0 })
        }
        FactorModel::Carhart4 => {
            let mkt_ex = resolve_mkt_excess(factors, day_idx)?;
            let smb = *factors.smb.as_ref()?.get(day_idx)?;
            let hml = *factors.hml.as_ref()?.get(day_idx)?;
            let umd = *factors.umd.as_ref()?.get(day_idx)?;
            if !smb.is_finite() || !hml.is_finite() || !umd.is_finite() {
                return None;
            }
            row_buf.extend_from_slice(&[1.0, mkt_ex, smb, hml, umd]);
            Some(DayFactorMeta { rf, mkt_raw: 0.0 })
        }
        FactorModel::FamaFrench5 => {
            let mkt_ex = resolve_mkt_excess(factors, day_idx)?;
            let smb = *factors.smb.as_ref()?.get(day_idx)?;
            let hml = *factors.hml.as_ref()?.get(day_idx)?;
            let rmw = *factors.rmw.as_ref()?.get(day_idx)?;
            let cma = *factors.cma.as_ref()?.get(day_idx)?;
            if !smb.is_finite() || !hml.is_finite() || !rmw.is_finite() || !cma.is_finite() {
                return None;
            }
            row_buf.extend_from_slice(&[1.0, mkt_ex, smb, hml, rmw, cma]);
            Some(DayFactorMeta { rf, mkt_raw: 0.0 })
        }
        FactorModel::FamaFrench6 => {
            let mkt_ex = resolve_mkt_excess(factors, day_idx)?;
            let smb = *factors.smb.as_ref()?.get(day_idx)?;
            let hml = *factors.hml.as_ref()?.get(day_idx)?;
            let rmw = *factors.rmw.as_ref()?.get(day_idx)?;
            let cma = *factors.cma.as_ref()?.get(day_idx)?;
            let umd = *factors.umd.as_ref()?.get(day_idx)?;
            if !smb.is_finite()
                || !hml.is_finite()
                || !rmw.is_finite()
                || !cma.is_finite()
                || !umd.is_finite()
            {
                return None;
            }
            row_buf.extend_from_slice(&[1.0, mkt_ex, smb, hml, rmw, cma, umd]);
            Some(DayFactorMeta { rf, mkt_raw: 0.0 })
        }
        FactorModel::Custom { factor_count, .. } => {
            if factors.custom_factors.len() < factor_count {
                return None;
            }
            row_buf.push(1.0);
            for factor_col in factors.custom_factors.iter().take(factor_count) {
                let v = *factor_col.get(day_idx)?;
                if !v.is_finite() {
                    return None;
                }
                row_buf.push(v);
            }
            Some(DayFactorMeta { rf, mkt_raw: 0.0 })
        }
    }
}

/// Fast zero-allocation estimation path using pre-validated [`PreparedFactors`] and per-thread [`EstimationWorkspace`].
pub(crate) fn estimate_event_prepared(
    event: &EventSpec,
    default_est_window: EstimationWindow,
    returns: &ReturnPanel,
    prepared: &PreparedFactors,
    qr_rank_tol: Option<f64>,
    ws: &mut EstimationWorkspace,
) -> Result<EventEstimation> {
    let model = prepared.model;
    let est_win = match event.estimation_window {
        Some(custom) => {
            custom.validate(model)?;
            custom
        }
        None => default_est_window,
    };

    if event.security_idx >= returns.n_securities() {
        return Err(EventstudyError::IndexOutOfBounds {
            entity: "security_idx",
            index: event.security_idx,
            len: returns.n_securities(),
        });
    }
    if event.event_day_idx >= prepared.n_days {
        return Err(EventstudyError::IndexOutOfBounds {
            entity: "event_day_idx",
            index: event.event_day_idx,
            len: prepared.n_days,
        });
    }

    let sec_row = returns.security_row(event.security_idx)?;
    let n_days = prepared.n_days;
    let k = prepared.k;
    let nominal = est_win.nominal_len();
    let uses_excess = model.uses_excess_returns();
    let is_market_adj = model == FactorModel::MarketAdjusted;

    let mut est_calendar_indices = Vec::with_capacity(nominal);
    ws.y_buf.clear();

    let raw_start = (event.event_day_idx as isize) + est_win.start;
    let raw_end = (event.event_day_idx as isize) + est_win.end;
    let mut cal_span = (0usize, 0usize);
    if raw_end >= 0 && raw_start < (n_days as isize) {
        let cal_start = raw_start.max(0) as usize;
        let cal_end = (raw_end as usize).min(n_days - 1);
        cal_span = (cal_start, cal_end);
        for cal_idx in cal_start..=cal_end {
            if prepared.valid[cal_idx] == 0 {
                continue;
            }
            let r_it = sec_row[cal_idx];
            if !r_it.is_finite() {
                continue;
            }
            let y_val = if is_market_adj {
                r_it - prepared.mkt_raw[cal_idx]
            } else if uses_excess {
                r_it - prepared.rf[cal_idx]
            } else {
                r_it
            };
            if !y_val.is_finite() {
                continue;
            }
            est_calendar_indices.push(cal_idx);
            ws.y_buf.push(y_val);
        }
    }

    let m = est_calendar_indices.len();
    let min_required = if k == 0 {
        est_win.min_observations.max(2)
    } else {
        est_win.min_observations.max(k + 1)
    };
    if m < min_required {
        return Err(EventstudyError::InsufficientObservations {
            context: format!("estimation window for event '{}'", event.event_id),
            found: m,
            required: min_required,
        });
    }

    if k == 0 {
        let mean_ar = mean_two_pass_unrolled4(&ws.y_buf);
        let sse = norm_sq_centered_unrolled4(&ws.y_buf, mean_ar);
        let dof = m - 1;
        let sigma_sq = sse / (dof as f64);
        let sigma = sigma_sq.sqrt();
        return Ok(EventEstimation {
            event_id: event.event_id.clone(),
            model,
            betas: Vec::new(),
            n_est: m,
            dof,
            sigma_sq,
            sigma,
            sse,
            r_squared: 0.0,
            adj_r_squared: 0.0,
            est_calendar_indices,
            residuals: ws.y_buf.clone(),
            xtx_inv: Matrix::zeros(0, 0)?,
            qr_r: Matrix::zeros(0, 0)?,
            qr_perm: Vec::new(),
            condition_proxy: 1.0,
        });
    }

    // Load M x K column-major design matrix directly from PreparedFactors::x_cols.
    // Fast contiguous memcpy when no missing days occur in [cal_start..=cal_end].
    ws.ols_ws.x_orig_col.clear();
    ws.ols_ws.x_orig_col.resize(m * k, 0.0);
    let (cal_start, cal_end) = cal_span;
    if m == cal_end - cal_start + 1 {
        for c in 0..k {
            let src = &prepared.x_cols[c * n_days + cal_start..c * n_days + cal_end + 1];
            ws.ols_ws.x_orig_col[c * m..(c + 1) * m].copy_from_slice(src);
        }
    } else {
        for c in 0..k {
            let src_col = &prepared.x_cols[c * n_days..(c + 1) * n_days];
            let dst_col = &mut ws.ols_ws.x_orig_col[c * m..(c + 1) * m];
            for (r, &cal_idx) in est_calendar_indices.iter().enumerate() {
                dst_col[r] = src_col[cal_idx];
            }
        }
    }

    let sol = ws
        .ols_ws
        .solve_preloaded_col_major(m, k, &ws.y_buf, qr_rank_tol)
        .map_err(|err| match err {
            EventstudyError::SingularDesignMatrix {
                min_pivot,
                tolerance,
                ..
            } => EventstudyError::SingularDesignMatrix {
                context: format!("event '{}'", event.event_id),
                min_pivot,
                tolerance,
            },
            other => other,
        })?;

    Ok(EventEstimation {
        event_id: event.event_id.clone(),
        model,
        betas: sol.coefficients,
        n_est: m,
        dof: sol.dof,
        sigma_sq: sol.sigma_sq,
        sigma: sol.sigma_sq.sqrt(),
        sse: sol.sse,
        r_squared: sol.r_squared,
        adj_r_squared: sol.adj_r_squared,
        est_calendar_indices,
        residuals: sol.residuals,
        xtx_inv: sol.xtx_inv,
        qr_r: sol.qr_r,
        qr_perm: sol.qr_perm,
        condition_proxy: sol.condition_proxy,
    })
}

/// Estimates the normal-return model for a single event over its estimation window.
pub fn estimate_event_model(
    event: &EventSpec,
    model: FactorModel,
    default_est_window: EstimationWindow,
    returns: &ReturnPanel,
    factors: &FactorPanel,
    qr_rank_tol: Option<f64>,
) -> Result<EventEstimation> {
    let est_win = event.estimation_window.unwrap_or(default_est_window);
    est_win.validate(model)?;
    returns.validate(factors.n_days())?;
    let prepared = PreparedFactors::build(model, factors)?;
    let mut ws = EstimationWorkspace::with_capacity(est_win.nominal_len(), model.param_count());
    estimate_event_prepared(
        event,
        default_est_window,
        returns,
        &prepared,
        qr_rank_tol,
        &mut ws,
    )
}

/// Computes the single-day out-of-sample forecast-error variance inflation factor
/// `C_{i,tau} = 1 + x_{i,tau}' (X_i' X_i)^(-1) x_{i,tau} >= 1`.
pub fn forecast_variance_factor(est: &EventEstimation, x_tau: &[f64]) -> Result<f64> {
    let k = est.model.param_count();
    if x_tau.len() != k {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("x_tau length {k}"),
            actual: format!("x_tau length {}", x_tau.len()),
        });
    }
    if k == 0 {
        return Ok(1.0);
    }
    let qf = quadratic_form_from_qr(&est.qr_r, &est.qr_perm, x_tau)?;
    Ok(1.0 + qf)
}

/// Computes the exact multi-period cumulative forecast-error variance factor
/// `C_i^CAR = W_i + s_i' (X_i' X_i)^(-1) s_i`, where `s_i = sum_{tau in W_i} x_{i,tau}`.
pub fn cumulative_variance_factor(
    est: &EventEstimation,
    w_len: usize,
    x_event_sum: &[f64],
) -> Result<f64> {
    if w_len == 0 {
        return Err(EventstudyError::EmptyEventWindow {
            event_id: est.event_id.clone(),
        });
    }
    let k = est.model.param_count();
    if x_event_sum.len() != k {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("x_event_sum length {k}"),
            actual: format!("x_event_sum length {}", x_event_sum.len()),
        });
    }
    if k == 0 {
        return Ok(w_len as f64);
    }
    let qf = quadratic_form_from_qr(&est.qr_r, &est.qr_perm, x_event_sum)?;
    Ok((w_len as f64) + qf)
}

/// Computes the exact `W_i x W_i` conditional event-window abnormal-return covariance matrix
/// `V_i = sigma_hat_i^2 * (I + X_i^* (X_i' X_i)^(-1) X_i^{*'})` (MacKinlay 1997, Eq. 11-13).
pub fn event_window_covariance(est: &EventEstimation, x_event: &Matrix) -> Result<Matrix> {
    let w = x_event.nrows();
    let k = est.model.param_count();
    if x_event.ncols() != k {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("x_event ncols {k}"),
            actual: format!("x_event ncols {}", x_event.ncols()),
        });
    }
    let mut cov = Matrix::zeros(w, w)?;
    if w == 0 {
        return Ok(cov);
    }
    if k == 0 {
        for i in 0..w {
            cov.data[i * w + i] = est.sigma_sq;
        }
        return Ok(cov);
    }

    // Store transformed rows R^(-T) P^T x_r in a single flat contiguous buffer (w * k),
    // avoiding Vec<Vec<f64>> allocations.
    let mut z_flat = vec![0.0_f64; w * k];
    let mut pv = vec![0.0_f64; k];
    for r in 0..w {
        let row = x_event.row(r)?;
        for (j, &orig_col) in est.qr_perm.iter().enumerate() {
            let val = row[orig_col];
            if !val.is_finite() {
                return Err(EventstudyError::NonFiniteInput {
                    context: format!("event_window_covariance for '{}'", est.event_id),
                });
            }
            pv[j] = val;
        }
        solve_upper_transpose_triangular_into(
            &est.qr_r.data,
            k,
            &pv,
            &mut z_flat[r * k..(r + 1) * k],
        )?;
    }

    for a in 0..w {
        let za = &z_flat[a * k..(a + 1) * k];
        for b in a..w {
            let zb = &z_flat[b * k..(b + 1) * k];
            let q = dot_unrolled4(za, zb);
            let val = est.sigma_sq * (if a == b { 1.0 + q } else { q });
            cov.data[a * w + b] = val;
            if a != b {
                cov.data[b * w + a] = val;
            }
        }
    }
    Ok(cov)
}
