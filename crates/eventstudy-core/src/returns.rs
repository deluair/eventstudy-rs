//! Abnormal returns (`AR`, `CAR`, `AAR`, `CAAR`, `SAR`, `SCAR`) and Buy-and-Hold
//! Abnormal Returns (`BHAR`).

use crate::error::{EventstudyError, Result};
use crate::linalg::{dot_unrolled4, neumaier_add, quadratic_form_from_qr_with_buf};
use crate::ols::{EventEstimation, PreparedFactors};
use crate::types::{
    BharBenchmark, EventSpec, EventWindow, FactorModel, FactorPanel, ReturnPanel, ScarMethod,
};

/// Event-window abnormal return series and cumulative statistics for one event `i`.
#[derive(Debug, Clone)]
pub struct EventReturnSeries {
    /// Event identifier.
    pub event_id: String,
    /// Calendar indices `t in W_i` of valid event-window trading days.
    pub event_calendar_indices: Vec<usize>,
    /// Relative event days `tau = t - t_i^*` aligned 1-to-1 with `abnormal_returns`.
    pub relative_days: Vec<isize>,
    /// Observed security raw returns `R_{i,tau}` for `t in W_i`.
    pub realized_returns: Vec<f64>,
    /// Model-expected raw normal returns `E[R_{i,tau}]` for `t in W_i`.
    pub expected_returns: Vec<f64>,
    /// Daily abnormal returns `AR_{i,tau}` for `t in W_i`.
    pub abnormal_returns: Vec<f64>,
    /// Daily forecast-error variance inflation factors `C_{i,tau} >= 1`.
    pub variance_factors: Vec<f64>,
    /// Daily standardized abnormal returns `SAR_{i,tau} = AR_{i,tau} / (sigma_i * sqrt(C_{i,tau}))`.
    pub standardized_ar: Vec<f64>,
    /// Cumulative Abnormal Return `CAR_i = sum_{tau in W_i} AR_{i,tau}`.
    pub car: f64,
    /// Exact multi-period CAR variance factor `C_i^CAR = W_i + s_i' (X_i' X_i)^(-1) s_i`.
    pub car_variance_factor: f64,
    /// Standard error of `CAR_i`: `sigma_i * sqrt(C_i^CAR)`.
    pub car_std_error: f64,
    /// Standardized Cumulative Abnormal Return (`SCAR_i`) under the configured [`ScarMethod`].
    pub scar: f64,
    /// Unit-variance DOF-adjusted `SCAR_i^* = SCAR_i * sqrt((M_i - K - 2) / (M_i - K))`
    /// (`None` if `M_i - K <= 2`).
    pub scar_dof_rescaled: Option<f64>,
}

/// Cross-sectional average abnormal return (`AAR`) on a single relative event day `tau`.
#[derive(Debug, Clone, PartialEq)]
pub struct DailyAggregate {
    /// Relative event day `tau`.
    pub relative_day: isize,
    /// Number of events `N_tau` with finite observations on relative day `tau`.
    pub n_events: usize,
    /// Cross-sectional Average Abnormal Return `AAR_tau`.
    pub aar: f64,
    /// Cumulative sum of `AAR` from `tau_1` through `tau`.
    pub cumulative_aar: f64,
    /// Cross-sectional standard deviation of `AR_{i,tau}`.
    pub cross_sectional_std: f64,
    /// Mean daily standardized abnormal return `mean(SAR_{i,tau})`.
    pub mean_sar: f64,
}

/// Per-event Buy-and-Hold Abnormal Return (Barber & Lyon 1997; Lyon, Barber & Tsai 1999).
#[derive(Debug, Clone, PartialEq)]
pub struct BharEventResult {
    /// Event identifier.
    pub event_id: String,
    /// Number of valid compounded trading days `W_i`.
    pub n_days: usize,
    /// Compounded firm gross return `prod(1 + R_{i,t})`.
    pub firm_gross_return: f64,
    /// Compounded benchmark gross return `prod(1 + E[R_{i,t}])`.
    pub benchmark_gross_return: f64,
    /// Buy-and-Hold Abnormal Return `firm_gross_return - benchmark_gross_return`.
    pub bhar: f64,
}

/// Cross-sectional BHAR summary including conventional and skewness-adjusted inference.
#[derive(Debug, Clone, PartialEq)]
pub struct BharSummary {
    /// Number of events `N`.
    pub n_events: usize,
    /// Cross-sectional mean `BHAR`.
    pub mean_bhar: f64,
    /// Cross-sectional median `BHAR`.
    pub median_bhar: f64,
    /// Cross-sectional sample standard deviation `s_BHAR` (`N - 1` denominator).
    pub std_bhar: f64,
    /// Lyon-Barber-Tsai (1999, Eq. 5) sample skewness `gamma_hat`.
    pub skewness: f64,
    /// Conventional unadjusted cross-sectional t-statistic `sqrt(N) * mean_bhar / std_bhar`.
    pub t_unadjusted: f64,
    /// Johnson (1978) / Lyon-Barber-Tsai (1999, Eq. 5) skewness-adjusted t-statistic `t_sa`.
    pub t_skewness_adjusted: f64,
    /// Asymptotic / Student-t(N-1) two-sided p-value for `t_skewness_adjusted`.
    pub p_value_parametric: f64,
    /// Empirical two-sided bootstrap p-value from Lyon-Barber-Tsai (1999) resampling
    /// (`None` when `bhar_bootstrap_reps == 0`).
    pub p_value_bootstrap: Option<f64>,
    /// Per-event BHAR values.
    pub events: Vec<BharEventResult>,
}

/// Per-thread reusable scratch buffers for zero-allocation event-window abnormal returns.
#[derive(Debug, Clone)]
pub(crate) struct EventReturnWorkspace {
    x_sum: Vec<f64>,
    x_comp: Vec<f64>,
    pv_buf: Vec<f64>,
    z_buf: Vec<f64>,
}

impl EventReturnWorkspace {
    pub(crate) fn with_capacity(k: usize) -> Self {
        Self {
            x_sum: vec![0.0_f64; k],
            x_comp: vec![0.0_f64; k],
            pv_buf: vec![0.0_f64; k],
            z_buf: vec![0.0_f64; k],
        }
    }
}

/// Fast zero-allocation event-window `AR`/`CAR`/`SAR`/`SCAR` evaluation using
/// pre-extracted [`PreparedFactors`] and per-thread [`EventReturnWorkspace`].
pub(crate) fn compute_event_returns_prepared(
    event: &EventSpec,
    est: &EventEstimation,
    default_event_window: EventWindow,
    scar_method: ScarMethod,
    returns: &ReturnPanel,
    prepared: &PreparedFactors,
    ws: &mut EventReturnWorkspace,
) -> Result<EventReturnSeries> {
    let model = prepared.model;
    if est.model != model {
        return Err(EventstudyError::InvalidParameter {
            name: "model",
            message: format!(
                "estimation model '{}' does not match requested model '{}'",
                est.model.name(),
                model.name()
            ),
        });
    }
    if !est.sigma_sq.is_finite()
        || est.sigma_sq <= 0.0
        || !est.sigma.is_finite()
        || est.sigma <= 0.0
    {
        return Err(EventstudyError::DegenerateVariance {
            context: format!("estimation sigma for event '{}'", event.event_id),
            value: est.sigma_sq,
        });
    }

    let ev_win = event.event_window.unwrap_or(default_event_window);
    if ev_win.end < ev_win.start {
        return Err(EventstudyError::InvalidWindowSpec {
            message: format!(
                "event window end ({}) precedes start ({})",
                ev_win.end, ev_win.start
            ),
        });
    }
    let nominal = ev_win.nominal_len();
    if ev_win.min_observations == 0 || ev_win.min_observations > nominal {
        return Err(EventstudyError::InvalidWindowSpec {
            message: format!(
                "event window min_observations ({}) must be in 1..={nominal}",
                ev_win.min_observations
            ),
        });
    }
    if let Some(custom_est) = event.estimation_window {
        ev_win.validate(custom_est)?;
    }

    let sec_row = returns.security_row(event.security_idx)?;
    let n_days = prepared.n_days;
    let k = prepared.k;
    let uses_excess = model.uses_excess_returns();
    let is_market_adj = model == FactorModel::MarketAdjusted;

    let mut event_calendar_indices = Vec::with_capacity(nominal);
    let mut relative_days = Vec::with_capacity(nominal);
    let mut realized_returns = Vec::with_capacity(nominal);
    let mut expected_returns = Vec::with_capacity(nominal);
    let mut abnormal_returns = Vec::with_capacity(nominal);
    let mut variance_factors = Vec::with_capacity(nominal);
    let mut standardized_ar = Vec::with_capacity(nominal);

    if ws.x_sum.len() < k {
        ws.x_sum.resize(k, 0.0);
        ws.x_comp.resize(k, 0.0);
        ws.pv_buf.resize(k, 0.0);
        ws.z_buf.resize(k, 0.0);
    }
    ws.x_sum[..k].fill(0.0);
    ws.x_comp[..k].fill(0.0);

    let mut car_sum = 0.0_f64;
    let mut car_comp = 0.0_f64;
    let mut sar_sum = 0.0_f64;
    let mut sar_comp = 0.0_f64;

    let raw_start = (event.event_day_idx as isize) + ev_win.start;
    let raw_end = (event.event_day_idx as isize) + ev_win.end;
    if raw_end >= 0 && raw_start < (n_days as isize) {
        let cal_start = raw_start.max(0) as usize;
        let cal_end = (raw_end as usize).min(n_days - 1);
        for cal_idx in cal_start..=cal_end {
            if prepared.valid[cal_idx] == 0 {
                continue;
            }
            let r_it = sec_row[cal_idx];
            if !r_it.is_finite() {
                continue;
            }
            let x_row = prepared.row(cal_idx);
            let (expected_raw, ar) = if is_market_adj {
                let mkt = prepared.mkt_raw[cal_idx];
                (mkt, r_it - mkt)
            } else if uses_excess {
                let rf = prepared.rf[cal_idx];
                let fitted_excess = dot_unrolled4(x_row, &est.betas);
                let y_excess = r_it - rf;
                (rf + fitted_excess, y_excess - fitted_excess)
            } else {
                let fitted = dot_unrolled4(x_row, &est.betas);
                (fitted, r_it - fitted)
            };

            let c_tau = if k == 0 {
                1.0
            } else {
                1.0 + quadratic_form_from_qr_with_buf(
                    &est.qr_r,
                    &est.qr_perm,
                    x_row,
                    &mut ws.pv_buf[..k],
                    &mut ws.z_buf[..k],
                )?
            };
            let sar = ar / (est.sigma * c_tau.sqrt());

            event_calendar_indices.push(cal_idx);
            relative_days.push((cal_idx as isize) - (event.event_day_idx as isize));
            realized_returns.push(r_it);
            expected_returns.push(expected_raw);
            abnormal_returns.push(ar);
            variance_factors.push(c_tau);
            standardized_ar.push(sar);

            neumaier_add(&mut car_sum, &mut car_comp, ar);
            neumaier_add(&mut sar_sum, &mut sar_comp, sar);
            for (c, &xv) in x_row.iter().enumerate() {
                neumaier_add(&mut ws.x_sum[c], &mut ws.x_comp[c], xv);
            }
        }
    }

    let w_len = event_calendar_indices.len();
    if w_len == 0 {
        return Err(EventstudyError::EmptyEventWindow {
            event_id: event.event_id.clone(),
        });
    }
    if let (Some(&est_last), Some(&ev_first)) = (
        est.est_calendar_indices.last(),
        event_calendar_indices.first(),
    ) {
        if est_last >= ev_first {
            return Err(EventstudyError::InvalidWindowSpec {
                message: format!(
                    "event '{}' estimation window (last cal idx {est_last}) overlaps event window (first cal idx {ev_first})",
                    event.event_id
                ),
            });
        }
    }
    if w_len < ev_win.min_observations {
        return Err(EventstudyError::InsufficientObservations {
            context: format!("event window for event '{}'", event.event_id),
            found: w_len,
            required: ev_win.min_observations,
        });
    }

    for c in 0..k {
        ws.x_sum[c] += ws.x_comp[c];
    }

    let car = car_sum + car_comp;
    let car_variance_factor = if k == 0 {
        w_len as f64
    } else {
        (w_len as f64)
            + quadratic_form_from_qr_with_buf(
                &est.qr_r,
                &est.qr_perm,
                &ws.x_sum[..k],
                &mut ws.pv_buf[..k],
                &mut ws.z_buf[..k],
            )?
    };
    let car_std_error = est.sigma * car_variance_factor.sqrt();
    if !car_std_error.is_finite() || car_std_error <= 0.0 {
        return Err(EventstudyError::DegenerateVariance {
            context: format!("CAR std error for event '{}'", event.event_id),
            value: car_std_error,
        });
    }

    let scar = match scar_method {
        ScarMethod::ExactCovariance => car / car_std_error,
        ScarMethod::SumOfSar => (sar_sum + sar_comp) / (w_len as f64).sqrt(),
    };

    let scar_dof_rescaled = if est.dof > 2 {
        Some(scar * (((est.dof - 2) as f64) / (est.dof as f64)).sqrt())
    } else {
        None
    };

    Ok(EventReturnSeries {
        event_id: event.event_id.clone(),
        event_calendar_indices,
        relative_days,
        realized_returns,
        expected_returns,
        abnormal_returns,
        variance_factors,
        standardized_ar,
        car,
        car_variance_factor,
        car_std_error,
        scar,
        scar_dof_rescaled,
    })
}

/// Evaluates event-window `AR`, `CAR`, `SAR`, and `SCAR` for one estimated event.
pub fn compute_event_returns(
    event: &EventSpec,
    est: &EventEstimation,
    model: FactorModel,
    default_event_window: EventWindow,
    scar_method: ScarMethod,
    returns: &ReturnPanel,
    factors: &FactorPanel,
) -> Result<EventReturnSeries> {
    let prepared = PreparedFactors::build(model, factors)?;
    let mut ws = EventReturnWorkspace::with_capacity(model.param_count());
    compute_event_returns_prepared(
        event,
        est,
        default_event_window,
        scar_method,
        returns,
        &prepared,
        &mut ws,
    )
}

/// Computes daily cross-sectional `AAR_tau` and cumulative `CAAR` across all event results.
///
/// Returns `(daily_aggregates, caar_mean_of_cars, caar_sum_of_aars)`.
pub fn aggregate_aar_caar(
    event_returns: &[EventReturnSeries],
    event_window: EventWindow,
) -> Result<(Vec<DailyAggregate>, f64, f64)> {
    if event_returns.is_empty() {
        return Err(EventstudyError::InsufficientEvents {
            found: 0,
            required: 1,
        });
    }
    if event_window.end < event_window.start {
        return Err(EventstudyError::InvalidWindowSpec {
            message: format!(
                "event window end ({}) precedes start ({})",
                event_window.end, event_window.start
            ),
        });
    }

    let n_days = event_window.nominal_len();
    let mut ar_sum = vec![0.0_f64; n_days];
    let mut ar_comp = vec![0.0_f64; n_days];
    let mut sar_sum = vec![0.0_f64; n_days];
    let mut sar_comp = vec![0.0_f64; n_days];
    let mut counts = vec![0usize; n_days];

    // Pass 1: compensated sums in O(n_days) flat memory (zero Vec<Vec<f64>>).
    // Uses block-level Neumaier compensation across 128-event batches to eliminate inner branches.
    const BLOCK: usize = 128;
    let mut car_sum = 0.0_f64;
    let mut car_comp = 0.0_f64;
    let mut ar_blk = vec![0.0_f64; n_days];
    let mut sar_blk = vec![0.0_f64; n_days];

    for chunk in event_returns.chunks(BLOCK) {
        ar_blk.fill(0.0);
        sar_blk.fill(0.0);
        let mut car_blk = 0.0_f64;
        for ev in chunk {
            car_blk += ev.car;
            let is_full_contig = ev.relative_days.len() == n_days
                && ev.relative_days[0] == event_window.start
                && ev.relative_days[n_days - 1] == event_window.end;
            if is_full_contig {
                for idx in 0..n_days {
                    ar_blk[idx] += ev.abnormal_returns[idx];
                    sar_blk[idx] += ev.standardized_ar[idx];
                    counts[idx] += 1;
                }
            } else {
                for ((&tau, &ar), &sar) in ev
                    .relative_days
                    .iter()
                    .zip(ev.abnormal_returns.iter())
                    .zip(ev.standardized_ar.iter())
                {
                    if tau >= event_window.start && tau <= event_window.end {
                        let idx = (tau - event_window.start) as usize;
                        ar_blk[idx] += ar;
                        sar_blk[idx] += sar;
                        counts[idx] += 1;
                    }
                }
            }
        }
        neumaier_add(&mut car_sum, &mut car_comp, car_blk);
        for idx in 0..n_days {
            neumaier_add(&mut ar_sum[idx], &mut ar_comp[idx], ar_blk[idx]);
            neumaier_add(&mut sar_sum[idx], &mut sar_comp[idx], sar_blk[idx]);
        }
    }

    let mut aars = vec![f64::NAN; n_days];
    let mut mean_sars = vec![f64::NAN; n_days];
    for idx in 0..n_days {
        if counts[idx] > 0 {
            let cf = counts[idx] as f64;
            aars[idx] = (ar_sum[idx] + ar_comp[idx]) / cf;
            mean_sars[idx] = (sar_sum[idx] + sar_comp[idx]) / cf;
        }
    }

    // Pass 2: compensated centered sum of squares for cross-sectional std dev.
    let mut ss_sum = vec![0.0_f64; n_days];
    let mut ss_comp = vec![0.0_f64; n_days];
    let mut ss_blk = vec![0.0_f64; n_days];
    for chunk in event_returns.chunks(BLOCK) {
        ss_blk.fill(0.0);
        for ev in chunk {
            let is_full_contig = ev.relative_days.len() == n_days
                && ev.relative_days[0] == event_window.start
                && ev.relative_days[n_days - 1] == event_window.end;
            if is_full_contig {
                for idx in 0..n_days {
                    let d = ev.abnormal_returns[idx] - aars[idx];
                    ss_blk[idx] += d * d;
                }
            } else {
                for (&tau, &ar) in ev.relative_days.iter().zip(ev.abnormal_returns.iter()) {
                    if tau >= event_window.start && tau <= event_window.end {
                        let idx = (tau - event_window.start) as usize;
                        let d = ar - aars[idx];
                        ss_blk[idx] += d * d;
                    }
                }
            }
        }
        for idx in 0..n_days {
            neumaier_add(&mut ss_sum[idx], &mut ss_comp[idx], ss_blk[idx]);
        }
    }

    let mut daily = Vec::with_capacity(n_days);
    let mut cum_sum = 0.0_f64;
    let mut cum_comp = 0.0_f64;

    for offset in 0..n_days {
        let tau = event_window.start + (offset as isize);
        let count = counts[offset];
        if count == 0 {
            daily.push(DailyAggregate {
                relative_day: tau,
                n_events: 0,
                aar: f64::NAN,
                cumulative_aar: cum_sum + cum_comp,
                cross_sectional_std: f64::NAN,
                mean_sar: f64::NAN,
            });
            continue;
        }
        let aar = aars[offset];
        let mean_sar = mean_sars[offset];
        let std = if count >= 2 {
            ((ss_sum[offset] + ss_comp[offset]) / ((count - 1) as f64)).sqrt()
        } else {
            0.0
        };
        neumaier_add(&mut cum_sum, &mut cum_comp, aar);
        daily.push(DailyAggregate {
            relative_day: tau,
            n_events: count,
            aar,
            cumulative_aar: cum_sum + cum_comp,
            cross_sectional_std: std,
            mean_sar,
        });
    }

    let caar_mean_of_cars = (car_sum + car_comp) / (event_returns.len() as f64);
    let caar_sum_of_aars = cum_sum + cum_comp;

    Ok((daily, caar_mean_of_cars, caar_sum_of_aars))
}

/// Computes compounded gross return `prod(1 + r_t)` using compensated `expm1(sum(ln1p(r_t)))`
/// when all `1 + r_t > 0`, with exact multiplication fallback if any `r_t <= -1.0`.
pub fn compound_gross_return(period_returns: &[f64]) -> Result<f64> {
    if period_returns.is_empty() {
        return Ok(1.0);
    }
    let mut log_sum = 0.0_f64;
    let mut log_comp = 0.0_f64;
    let mut hit_floor = false;
    for &r in period_returns {
        if !r.is_finite() {
            return Err(EventstudyError::NonFiniteInput {
                context: "returns::compound_gross_return".to_string(),
            });
        }
        if r <= -1.0 {
            hit_floor = true;
        } else if !hit_floor {
            neumaier_add(&mut log_sum, &mut log_comp, r.ln_1p());
        }
    }

    if !hit_floor {
        Ok(1.0 + (log_sum + log_comp).exp_m1())
    } else {
        let mut prod = 1.0_f64;
        for &r in period_returns {
            prod *= 1.0 + r;
        }
        Ok(prod)
    }
}

/// Computes per-event Buy-and-Hold Abnormal Returns (`BHAR_i`) over the event window.
pub fn compute_bhar(
    events: &[EventSpec],
    event_returns: &[EventReturnSeries],
    benchmark_mode: BharBenchmark,
    returns: &ReturnPanel,
) -> Result<Vec<BharEventResult>> {
    if events.len() != event_returns.len() {
        return Err(EventstudyError::DimensionMismatch {
            expected: format!("events.len() == {}", events.len()),
            actual: format!("event_returns.len() == {}", event_returns.len()),
        });
    }

    let matched = match benchmark_mode {
        BharBenchmark::ModelExpected => None,
        BharBenchmark::MatchedSeries => {
            let buf = returns.matched_benchmarks.as_ref().ok_or_else(|| {
                EventstudyError::InvalidParameter {
                    name: "matched_benchmarks",
                    message: "BharBenchmark::MatchedSeries requires ReturnPanel.matched_benchmarks"
                        .to_string(),
                }
            })?;
            Some(buf)
        }
    };

    let mut out = Vec::with_capacity(events.len());
    let mut bench_returns = Vec::new();
    for (ev_spec, ev_ret) in events.iter().zip(event_returns.iter()) {
        let firm_gross = compound_gross_return(&ev_ret.realized_returns)?;
        let bench_gross = match matched {
            None => compound_gross_return(&ev_ret.expected_returns)?,
            Some(bench_buf) => {
                if ev_spec.security_idx >= returns.n_securities() {
                    return Err(EventstudyError::IndexOutOfBounds {
                        entity: "security_idx",
                        index: ev_spec.security_idx,
                        len: returns.n_securities(),
                    });
                }
                let row_offset = ev_spec.security_idx * returns.n_days;
                bench_returns.clear();
                for &cal_idx in &ev_ret.event_calendar_indices {
                    let b = *bench_buf.get(row_offset + cal_idx).ok_or(
                        EventstudyError::IndexOutOfBounds {
                            entity: "matched_benchmarks",
                            index: row_offset + cal_idx,
                            len: bench_buf.len(),
                        },
                    )?;
                    if !b.is_finite() {
                        return Err(EventstudyError::NonFiniteInput {
                            context: format!(
                                "matched benchmark for event '{}' at day {cal_idx}",
                                ev_spec.event_id
                            ),
                        });
                    }
                    bench_returns.push(b);
                }
                compound_gross_return(&bench_returns)?
            }
        };
        out.push(BharEventResult {
            event_id: ev_ret.event_id.clone(),
            n_days: ev_ret.realized_returns.len(),
            firm_gross_return: firm_gross,
            benchmark_gross_return: bench_gross,
            bhar: firm_gross - bench_gross,
        });
    }
    Ok(out)
}
