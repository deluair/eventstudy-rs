//! Calendar-Time Portfolio Alpha (Fama 1998; Mitchell & Stafford 2000).
//!
//! Aggregates active event firms on each calendar date into an Equal-Weighted (EW)
//! or Value-Weighted (VW) portfolio and regresses excess returns on factor benchmarks
//! via OLS or WLS with Classical or Newey-West (1987) HAC standard errors.

use crate::error::{EventstudyError, Result};
use crate::linalg::{dot_unrolled4, matmul, neumaier_sum, solve_ols_qr, Matrix};
use crate::ols::PreparedFactors;
use crate::stats::{normal_two_sided_p, student_t_two_sided_p};
use crate::types::{
    CalendarTimeRegression, CovarianceEstimator, EventSpec, EventWindow, FactorModel, FactorPanel,
    PortfolioWeighting, ReturnPanel, TestStatistic,
};

/// Configuration for a Calendar-Time Portfolio Alpha analysis.
#[derive(Debug, Clone)]
pub struct CalendarTimeConfig {
    /// Factor model used for the portfolio time-series regression (typically FF3, Carhart4, or FF5).
    pub model: FactorModel,
    /// Holding window `[tau_1, tau_2]` during which an event firm remains in the portfolio.
    pub holding_window: EventWindow,
    /// Equal-weighted or value-weighted portfolio formation.
    pub weighting: PortfolioWeighting,
    /// OLS or WLS (`N_t` or `sqrt(N_t)`) time-series regression weighting.
    pub regression: CalendarTimeRegression,
    /// Classical or Newey-West (1987) HAC covariance estimator.
    pub covariance: CovarianceEstimator,
    /// Minimum active firms `N_min` required for a calendar date to enter the regression.
    pub min_active_firms: usize,
    /// Relative pivot tolerance for rank-revealing QR (`None` uses machine default).
    pub qr_rank_tol: Option<f64>,
}

impl Default for CalendarTimeConfig {
    fn default() -> Self {
        Self {
            model: FactorModel::FamaFrench5,
            holding_window: EventWindow::new(0, 250, 1),
            weighting: PortfolioWeighting::EqualWeighted,
            regression: CalendarTimeRegression::Ols,
            covariance: CovarianceEstimator::NeweyWest { max_lag: None },
            min_active_firms: 1,
            qr_rank_tol: None,
        }
    }
}

/// Single active calendar period in the constructed calendar-time event portfolio.
#[derive(Debug, Clone, PartialEq)]
pub struct CalendarTimePeriod {
    /// Calendar-day index `t` into [`FactorPanel::dates`].
    pub calendar_day_idx: usize,
    /// Number of active event firms `N_t` on date `t`.
    pub active_firms: usize,
    /// Portfolio raw return `R_{p,t}`.
    pub portfolio_return: f64,
    /// Portfolio excess return `R_{p,t} - R_{f,t}` (or `R_{p,t}` for raw-return models).
    pub excess_return: f64,
}

/// Complete Calendar-Time Portfolio Alpha regression output.
#[derive(Debug, Clone)]
pub struct CalendarTimeResult {
    /// Estimated intercept (abnormal return per period) `alpha_p`.
    pub alpha: f64,
    /// Standard error of `alpha_p` under the selected [`CovarianceEstimator`].
    pub alpha_std_error: f64,
    /// Inference summary for `H_0: alpha_p = 0`.
    pub alpha_test: TestStatistic,
    /// Full parameter vector `[alpha_p, beta_1, ..., beta_p]`.
    pub coefficients: Vec<f64>,
    /// Parameter standard errors matching `coefficients`.
    pub std_errors: Vec<f64>,
    /// Parameter t-statistics matching `coefficients`.
    pub t_stats: Vec<f64>,
    /// Full `K x K` parameter covariance matrix (Classical or Newey-West HAC).
    pub covariance_matrix: Matrix,
    /// Newey-West Bartlett lag truncation `L` used (`None` if Classical covariance).
    pub newey_west_lag: Option<usize>,
    /// Regression `R^2` and adjusted `R^2`.
    pub r_squared: f64,
    /// Adjusted `R^2`.
    pub adj_r_squared: f64,
    /// Number of active calendar periods `T_p` retained (`N_t >= min_active_firms`).
    pub n_periods: usize,
    /// Residual degrees of freedom `T_p - K`.
    pub dof: usize,
    /// Active calendar-time portfolio series.
    pub periods: Vec<CalendarTimePeriod>,
}

/// Neumaier running accumulator per calendar day.
#[derive(Debug, Clone, Copy, Default)]
struct DayAccumulator {
    num_sum: f64,
    num_comp: f64,
    den_sum: f64,
    den_comp: f64,
    count: usize,
}

impl DayAccumulator {
    #[inline]
    fn push(&mut self, weight: f64, ret: f64) {
        let wr = weight * ret;
        let t1 = self.num_sum + wr;
        if self.num_sum.abs() >= wr.abs() {
            self.num_comp += (self.num_sum - t1) + wr;
        } else {
            self.num_comp += (wr - t1) + self.num_sum;
        }
        self.num_sum = t1;

        let t2 = self.den_sum + weight;
        if self.den_sum.abs() >= weight.abs() {
            self.den_comp += (self.den_sum - t2) + weight;
        } else {
            self.den_comp += (weight - t2) + self.den_sum;
        }
        self.den_sum = t2;

        self.count += 1;
    }

    #[inline]
    fn weighted_return(&self) -> f64 {
        (self.num_sum + self.num_comp) / (self.den_sum + self.den_comp)
    }
}

/// Constructs the active calendar-time portfolio return series from event specs and returns
/// using pre-extracted [`PreparedFactors`].
fn build_calendar_time_portfolio_prepared(
    events: &[EventSpec],
    returns: &ReturnPanel,
    prepared: &PreparedFactors,
    config: &CalendarTimeConfig,
) -> Result<Vec<CalendarTimePeriod>> {
    if config.model == FactorModel::MarketAdjusted {
        return Err(EventstudyError::InvalidParameter {
            name: "model",
            message:
                "Calendar-Time Portfolio Alpha requires a factor model with an intercept (K >= 1)"
                    .to_string(),
        });
    }
    if config.holding_window.end < config.holding_window.start {
        return Err(EventstudyError::InvalidWindowSpec {
            message: format!(
                "holding window end ({}) precedes start ({})",
                config.holding_window.end, config.holding_window.start
            ),
        });
    }
    if config.min_active_firms == 0 {
        return Err(EventstudyError::InvalidParameter {
            name: "min_active_firms",
            message: "min_active_firms must be >= 1".to_string(),
        });
    }
    returns.validate(prepared.n_days)?;

    let n_days = prepared.n_days;
    let mut accumulators = vec![DayAccumulator::default(); n_days];

    for ev in events {
        if ev.security_idx >= returns.n_securities() {
            return Err(EventstudyError::IndexOutOfBounds {
                entity: "security_idx",
                index: ev.security_idx,
                len: returns.n_securities(),
            });
        }
        if ev.event_day_idx >= n_days {
            return Err(EventstudyError::IndexOutOfBounds {
                entity: "event_day_idx",
                index: ev.event_day_idx,
                len: n_days,
            });
        }

        let sec_row = returns.security_row(ev.security_idx)?;
        let cap_offset = ev.security_idx * n_days;

        let start_raw = (ev.event_day_idx as isize) + config.holding_window.start;
        let end_raw = (ev.event_day_idx as isize) + config.holding_window.end;
        if end_raw < 0 || start_raw >= (n_days as isize) {
            continue;
        }
        let start_t = start_raw.max(0) as usize;
        let end_t = (end_raw as usize).min(n_days - 1);

        for t in start_t..=end_t {
            let r_it = sec_row[t];
            if !r_it.is_finite() {
                continue;
            }
            let w = match config.weighting {
                PortfolioWeighting::EqualWeighted => 1.0,
                PortfolioWeighting::ValueWeighted => {
                    if let Some(ev_w) = ev.weight {
                        if !ev_w.is_finite() || ev_w <= 0.0 {
                            return Err(EventstudyError::InvalidParameter {
                                name: "EventSpec.weight",
                                message: format!(
                                    "event '{}' weight must be finite and > 0, got {ev_w}",
                                    ev.event_id
                                ),
                            });
                        }
                        ev_w
                    } else if let Some(ref caps) = returns.market_caps {
                        let cap =
                            *caps
                                .get(cap_offset + t)
                                .ok_or(EventstudyError::IndexOutOfBounds {
                                    entity: "market_caps",
                                    index: cap_offset + t,
                                    len: caps.len(),
                                })?;
                        if !cap.is_finite() || cap <= 0.0 {
                            continue;
                        }
                        cap
                    } else {
                        return Err(EventstudyError::InvalidParameter {
                            name: "weighting",
                            message: "ValueWeighted calendar-time portfolio requires EventSpec.weight or ReturnPanel.market_caps".to_string(),
                        });
                    }
                }
            };
            accumulators[t].push(w, r_it);
        }
    }

    let uses_excess = config.model.uses_excess_returns();
    let mut periods = Vec::new();
    for (t, acc) in accumulators.iter().enumerate() {
        if acc.count < config.min_active_firms || prepared.valid[t] == 0 {
            continue;
        }
        let portfolio_return = acc.weighted_return();
        if !portfolio_return.is_finite() {
            continue;
        }
        let excess_return = if uses_excess {
            portfolio_return - prepared.rf[t]
        } else {
            portfolio_return
        };
        periods.push(CalendarTimePeriod {
            calendar_day_idx: t,
            active_firms: acc.count,
            portfolio_return,
            excess_return,
        });
    }

    Ok(periods)
}

/// Constructs the active calendar-time portfolio return series from event specs and returns.
pub fn build_calendar_time_portfolio(
    events: &[EventSpec],
    returns: &ReturnPanel,
    factors: &FactorPanel,
    config: &CalendarTimeConfig,
) -> Result<Vec<CalendarTimePeriod>> {
    let prepared = PreparedFactors::build(config.model, factors)?;
    build_calendar_time_portfolio_prepared(events, returns, &prepared, config)
}

/// Runs the full Calendar-Time Portfolio Alpha factor regression with OLS/WLS and
/// Classical or Newey-West (1987) HAC standard errors.
pub fn run_calendar_time_alpha(
    events: &[EventSpec],
    returns: &ReturnPanel,
    factors: &FactorPanel,
    config: &CalendarTimeConfig,
) -> Result<CalendarTimeResult> {
    let prepared = PreparedFactors::build(config.model, factors)?;
    let periods = build_calendar_time_portfolio_prepared(events, returns, &prepared, config)?;
    let t_p = periods.len();
    let k = config.model.param_count();
    if t_p <= k {
        return Err(EventstudyError::InsufficientObservations {
            context: "calendar_time::run_calendar_time_alpha".to_string(),
            found: t_p,
            required: k + 1,
        });
    }

    let mut z_tilde_data = Vec::with_capacity(t_p * k);
    let mut y_tilde = Vec::with_capacity(t_p);
    let mut y_raw = Vec::with_capacity(t_p);
    let mut omegas = Vec::with_capacity(t_p);

    for p in &periods {
        let omega = match config.regression {
            CalendarTimeRegression::Ols => 1.0,
            CalendarTimeRegression::WlsCount => p.active_firms as f64,
            CalendarTimeRegression::WlsSqrtCount => (p.active_firms as f64).sqrt(),
        };
        let sqrt_omega = omega.sqrt();
        if prepared.valid[p.calendar_day_idx] == 0 {
            return Err(EventstudyError::NonFiniteInput {
                context: format!("calendar-time factor row at day {}", p.calendar_day_idx),
            });
        }
        let z_row = prepared.row(p.calendar_day_idx);
        for &zv in z_row {
            z_tilde_data.push(sqrt_omega * zv);
        }
        y_tilde.push(sqrt_omega * p.excess_return);
        y_raw.push(p.excess_return);
        omegas.push(omega);
    }

    let z_tilde = Matrix::from_row_major(t_p, k, z_tilde_data)?;
    let sol = solve_ols_qr(&z_tilde, &y_tilde, config.qr_rank_tol)?;
    let dof = sol.dof;

    // Exact weighted R^2 around the weighted mean of y_p (reduces to standard R^2 for OLS).
    let w_sum = neumaier_sum(omegas.iter().copied());
    let y_mean_w = neumaier_sum(omegas.iter().zip(y_raw.iter()).map(|(&w, &y)| w * y)) / w_sum;
    let sst_w = neumaier_sum(omegas.iter().zip(y_raw.iter()).map(|(&w, &y)| {
        let d = y - y_mean_w;
        w * d * d
    }));
    let (r_squared, adj_r_squared) = if sst_w > 0.0 {
        let r2 = 1.0 - sol.sse / sst_w;
        let adj = 1.0 - (1.0 - r2) * ((t_p - 1) as f64) / (dof as f64);
        (r2, adj)
    } else {
        (0.0, 0.0)
    };

    let (covariance_matrix, newey_west_lag) = match config.covariance {
        CovarianceEstimator::Classical => {
            let mut cov = Matrix::zeros(k, k)?;
            for i in 0..k {
                for j in 0..k {
                    cov.set(i, j, sol.sigma_sq * sol.xtx_inv.get(i, j)?)?;
                }
            }
            (cov, None)
        }
        CovarianceEstimator::NeweyWest { max_lag } => {
            let auto_lag = (4.0 * ((t_p as f64) / 100.0).powf(2.0 / 9.0)).floor() as usize;
            let lag = max_lag.unwrap_or(auto_lag).min(t_p.saturating_sub(1));

            // Flat column-major score matrix (k * t_p): scores_col[a * t_p + t] = u_tilde_t * z_tilde_{t,a}.
            // Zero Vec<Vec<f64>> allocations; enables 4x-unrolled SIMD dot products across lags.
            let mut scores_col = vec![0.0_f64; k * t_p];
            for (t, &u_tilde) in sol.residuals.iter().enumerate() {
                let z_row = z_tilde.row(t)?;
                for (a, &zv) in z_row.iter().enumerate() {
                    scores_col[a * t_p + t] = u_tilde * zv;
                }
            }

            let mut s_l = Matrix::zeros(k, k)?;
            // Lag 0: sum_t g_t g_t'.
            for a in 0..k {
                let ga = &scores_col[a * t_p..(a + 1) * t_p];
                for b in a..k {
                    let gb = &scores_col[b * t_p..(b + 1) * t_p];
                    let v0 = dot_unrolled4(ga, gb);
                    s_l.set(a, b, v0)?;
                    if a != b {
                        s_l.set(b, a, v0)?;
                    }
                }
            }

            // Bartlett-weighted autocovariance terms l = 1..=L.
            for l in 1..=lag {
                let weight = 1.0 - (l as f64) / ((lag + 1) as f64);
                for a in 0..k {
                    let ga_hi = &scores_col[a * t_p + l..(a + 1) * t_p];
                    let ga_lo = &scores_col[a * t_p..(a + 1) * t_p - l];
                    for b in a..k {
                        let gb_hi = &scores_col[b * t_p + l..(b + 1) * t_p];
                        let gb_lo = &scores_col[b * t_p..(b + 1) * t_p - l];
                        let cross = dot_unrolled4(ga_hi, gb_lo) + dot_unrolled4(ga_lo, gb_hi);
                        let prev = s_l.get(a, b)?;
                        let next = prev + weight * cross;
                        s_l.set(a, b, next)?;
                        if a != b {
                            s_l.set(b, a, next)?;
                        }
                    }
                }
            }

            let tmp = matmul(&sol.xtx_inv, &s_l)?;
            let raw_cov = matmul(&tmp, &sol.xtx_inv)?;
            let dof_scale = (t_p as f64) / (dof as f64);
            let mut cov = Matrix::zeros(k, k)?;
            for i in 0..k {
                for j in i..k {
                    let sym = 0.5 * (raw_cov.get(i, j)? + raw_cov.get(j, i)?) * dof_scale;
                    cov.set(i, j, sym)?;
                    if i != j {
                        cov.set(j, i, sym)?;
                    }
                }
            }
            (cov, Some(lag))
        }
    };

    let mut std_errors = Vec::with_capacity(k);
    let mut t_stats = Vec::with_capacity(k);
    for (j, &coef) in sol.coefficients.iter().enumerate() {
        let var_j = covariance_matrix.get(j, j)?;
        if !var_j.is_finite() || var_j < 0.0 {
            return Err(EventstudyError::InvalidVariance {
                context: format!("calendar-time covariance diagonal[{j}]"),
                value: var_j,
            });
        }
        let se = var_j.sqrt();
        std_errors.push(se);
        let t_val = if se > 0.0 {
            coef / se
        } else {
            return Err(EventstudyError::DegenerateVariance {
                context: format!("calendar-time std error[{j}]"),
                value: var_j,
            });
        };
        t_stats.push(t_val);
    }

    let alpha = sol.coefficients[0];
    let alpha_std_error = std_errors[0];
    let alpha_t = t_stats[0];
    let dof_f = dof as f64;
    let alpha_p = student_t_two_sided_p(alpha_t, dof_f)?;
    let alpha_p_norm = normal_two_sided_p(alpha_t)?;

    let alpha_test = TestStatistic {
        name: "calendar_time_alpha_t",
        statistic: alpha_t,
        p_value: alpha_p,
        p_value_normal: alpha_p_norm,
        degrees_of_freedom: Some(dof_f),
        n_events: events.len(),
    };

    Ok(CalendarTimeResult {
        alpha,
        alpha_std_error,
        alpha_test,
        coefficients: sol.coefficients,
        std_errors,
        t_stats,
        covariance_matrix,
        newey_west_lag,
        r_squared,
        adj_r_squared,
        n_periods: t_p,
        dof,
        periods,
    })
}
