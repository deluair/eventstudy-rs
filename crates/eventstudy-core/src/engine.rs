//! High-throughput multi-core [`EventStudyEngine`] orchestrating estimation,
//! abnormal returns, BHAR, parametric/non-parametric test batteries, and
//! Calendar-Time Portfolio Alpha using `std::thread::scope`.

use crate::calendar_time::{run_calendar_time_alpha, CalendarTimeConfig, CalendarTimeResult};
use crate::error::{EventstudyError, Result};
use crate::linalg::{
    all_finite_unrolled4, dot_unrolled4, neumaier_add, quadratic_form_from_qr_with_buf,
    CohortFitScalars, CohortQrFactor, CohortSolveScratch,
};
use crate::ols::{estimate_event_prepared, EstimationWorkspace, EventEstimation, PreparedFactors};
use crate::returns::{
    aggregate_aar_caar, compute_bhar, compute_event_returns_prepared, BharSummary, DailyAggregate,
    EventReturnSeries, EventReturnWorkspace,
};
use crate::stats::sample_moments;
use crate::tests_nonparametric::{
    corrado_rank_test, cowan_generalized_sign_test_with_threads, NonParametricTestBattery,
};
use crate::tests_parametric::{
    bhar_skewness_adjusted_summary, run_parametric_tests, ParametricTestBattery,
};
use crate::types::{EventSpec, FactorPanel, ReturnPanel, ScarMethod, StudyConfig};

/// Complete end-to-end event study output report.
#[derive(Debug, Clone)]
pub struct EventStudyReport {
    /// Configuration under which the study was executed.
    pub config: StudyConfig,
    /// Number of input events requested.
    pub n_requested: usize,
    /// Number of events successfully estimated and included in cross-sectional tests.
    pub n_included: usize,
    /// Cumulative Average Abnormal Return computed as the cross-sectional mean of `CAR_i`.
    pub caar: f64,
    /// Sum of daily `AAR_tau` across `[tau_1, tau_2]` (equals `caar` for balanced windows).
    pub sum_of_aar: f64,
    /// Cross-sectional standard deviation of `CAR_i`.
    pub car_std_dev: f64,
    /// Per-event estimation-window OLS outputs.
    pub estimations: Vec<EventEstimation>,
    /// Per-event abnormal return series (`AR`, `CAR`, `SAR`, `SCAR`).
    pub event_returns: Vec<EventReturnSeries>,
    /// Daily cross-sectional aggregates (`AAR_tau`, cumulative `AAR`).
    pub daily_aggregates: Vec<DailyAggregate>,
    /// Full parametric test battery (CS t, CDA t, Patell Z, BMP t, Kolari-Pynnonen).
    pub parametric: ParametricTestBattery,
    /// Full non-parametric test battery (Corrado rank Z, Cowan generalized sign Z).
    pub nonparametric: NonParametricTestBattery,
    /// Buy-and-Hold Abnormal Return (BHAR) summary with skewness-adjusted & bootstrap inference.
    pub bhar: BharSummary,
    /// Optional Calendar-Time Portfolio Alpha report when requested.
    pub calendar_time: Option<CalendarTimeResult>,
}

/// High-throughput corporate finance event study engine.
#[derive(Debug, Clone)]
pub struct EventStudyEngine {
    config: StudyConfig,
    calendar_time_config: Option<CalendarTimeConfig>,
}

impl EventStudyEngine {
    /// Creates a new engine after validating [`StudyConfig`].
    pub fn new(config: StudyConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            calendar_time_config: None,
        })
    }

    /// Attaches an optional [`CalendarTimeConfig`] to run alongside the event-time study.
    pub fn with_calendar_time(mut self, ct_config: CalendarTimeConfig) -> Self {
        self.calendar_time_config = Some(ct_config);
        self
    }

    /// Returns a reference to the validated [`StudyConfig`].
    pub fn config(&self) -> &StudyConfig {
        &self.config
    }

    /// Resolves the worker thread count (`config.num_threads` or `std::thread::available_parallelism`).
    pub fn resolved_threads(&self) -> usize {
        match self.config.num_threads {
            Some(n) if n >= 1 => n,
            _ => match std::thread::available_parallelism() {
                Ok(n) => n.get(),
                Err(_) => 1,
            },
        }
    }

    /// Executes the complete event study pipeline in parallel across available CPU cores.
    pub fn run(
        &self,
        events: &[EventSpec],
        returns: &ReturnPanel,
        factors: &FactorPanel,
    ) -> Result<EventStudyReport> {
        self.config.validate()?;
        factors.validate_for_model(self.config.model)?;
        returns.validate(factors.n_days())?;

        let n_requested = events.len();
        if n_requested < 2 {
            return Err(EventstudyError::InsufficientEvents {
                found: n_requested,
                required: 2,
            });
        }

        let num_threads = self.resolved_threads();
        let workers = num_threads.min(n_requested);

        // Pre-extract flat contiguous row-major & column-major factor tables once.
        let prepared = PreparedFactors::build(self.config.model, factors)?;
        let nominal_est = self.config.estimation_window.nominal_len();
        let nominal_ev = self.config.event_window.nominal_len();
        let k = self.config.model.param_count();
        let cfg = &self.config;
        let n_days = prepared.n_days;
        let uses_excess = cfg.model.uses_excess_returns();
        let can_batch_qr = k > 0 && k.saturating_mul(nominal_est) <= 65_536;

        // Stage 1: Group eligible default-window events by exact event_day_idx so cohorts
        // sharing the same design matrix factor Householder QR and forecast variance factors
        // ONCE, then solve 4-event register-blocked tiles in parallel across worker threads.
        let mut eligible: Vec<(usize, usize)> = if can_batch_qr {
            Vec::with_capacity(n_requested)
        } else {
            Vec::new()
        };
        let mut fallback_indices: Vec<usize> = Vec::new();

        for (orig_idx, ev) in events.iter().enumerate() {
            if can_batch_qr
                && ev.estimation_window.is_none()
                && ev.event_window.is_none()
                && ev.security_idx < returns.n_securities()
                && ev.event_day_idx < n_days
            {
                let es0_raw = (ev.event_day_idx as isize) + cfg.estimation_window.start;
                let es1_raw = (ev.event_day_idx as isize) + cfg.estimation_window.end;
                let ev0_raw = (ev.event_day_idx as isize) + cfg.event_window.start;
                let ev1_raw = (ev.event_day_idx as isize) + cfg.event_window.end;
                if es0_raw >= 0
                    && es1_raw < (n_days as isize)
                    && ev0_raw >= 0
                    && ev1_raw < (n_days as isize)
                    && prepared.all_valid(es0_raw as usize, es1_raw as usize)
                    && prepared.all_valid(ev0_raw as usize, ev1_raw as usize)
                {
                    eligible.push((ev.event_day_idx, orig_idx));
                    continue;
                }
            }
            fallback_indices.push(orig_idx);
        }

        let mut cohorts: Vec<(usize, Vec<usize>)> = Vec::new();
        if !eligible.is_empty() {
            eligible.sort_unstable_by_key(|&(day_idx, orig_idx)| (day_idx, orig_idx));
            let mut i = 0usize;
            while i < eligible.len() {
                let day_idx = eligible[i].0;
                let mut j = i + 1;
                while j < eligible.len() && eligible[j].0 == day_idx {
                    j += 1;
                }
                if j - i >= 2 {
                    let members: Vec<usize> = eligible[i..j]
                        .iter()
                        .map(|&(_, orig_idx)| orig_idx)
                        .collect();
                    cohorts.push((day_idx, members));
                } else {
                    fallback_indices.push(eligible[i].1);
                }
                i = j;
            }
        }

        // Greedy LPT assignment across workers balances skewed and uniform cohorts deterministically.
        cohorts.sort_unstable_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
        let active_workers = workers.min((cohorts.len() + fallback_indices.len()).max(1));
        let mut worker_cohorts: Vec<Vec<(usize, Vec<usize>)>> =
            (0..active_workers).map(|_| Vec::new()).collect();
        let mut worker_loads = vec![0usize; active_workers];
        for cohort in cohorts {
            let mut best = 0usize;
            for w in 1..active_workers {
                if worker_loads[w] < worker_loads[best] {
                    best = w;
                }
            }
            worker_loads[best] += cohort.1.len();
            worker_cohorts[best].push(cohort);
        }
        let mut worker_fallbacks: Vec<Vec<usize>> =
            (0..active_workers).map(|_| Vec::new()).collect();
        if !fallback_indices.is_empty() {
            for orig_idx in fallback_indices {
                let mut best = 0usize;
                for w in 1..active_workers {
                    if worker_loads[w] < worker_loads[best] {
                        best = w;
                    }
                }
                worker_loads[best] += 1;
                worker_fallbacks[best].push(orig_idx);
            }
        }

        let build_ev_return_from_cached = |ev: &EventSpec,
                                           betas: &[f64],
                                           sigma: f64,
                                           sigma_sq: f64,
                                           dof: usize,
                                           r_ev: &[f64],
                                           rf_ev: &[f64],
                                           x_ev_rows: &[f64],
                                           ev_cal_template: &[usize],
                                           ev_rel_template: &[isize],
                                           c_tau_template: &[f64],
                                           inv_sqrt_c_tau: &[f64],
                                           car_vf: f64,
                                           sqrt_car_vf: f64|
         -> Result<EventReturnSeries> {
            if !sigma_sq.is_finite() || sigma_sq <= 0.0 || !sigma.is_finite() || sigma <= 0.0 {
                return Err(EventstudyError::DegenerateVariance {
                    context: format!("estimation sigma for event '{}'", ev.event_id),
                    value: sigma_sq,
                });
            }
            let inv_sigma = 1.0 / sigma;
            let mut expected_returns = Vec::with_capacity(nominal_ev);
            let mut abnormal_returns = Vec::with_capacity(nominal_ev);
            let mut standardized_ar = Vec::with_capacity(nominal_ev);
            let mut car_sum = 0.0_f64;
            let mut car_comp = 0.0_f64;
            let mut sar_sum = 0.0_f64;
            let mut sar_comp = 0.0_f64;
            for t in 0..nominal_ev {
                let x_row = &x_ev_rows[t * k..(t + 1) * k];
                let r_it = r_ev[t];
                let fitted = dot_unrolled4(x_row, betas);
                let (exp_raw, ar) = if uses_excess {
                    let rf_t = rf_ev[t];
                    (rf_t + fitted, (r_it - rf_t) - fitted)
                } else {
                    (fitted, r_it - fitted)
                };
                let sar = ar * inv_sigma * inv_sqrt_c_tau[t];
                expected_returns.push(exp_raw);
                abnormal_returns.push(ar);
                standardized_ar.push(sar);
                neumaier_add(&mut car_sum, &mut car_comp, ar);
                neumaier_add(&mut sar_sum, &mut sar_comp, sar);
            }
            let car = car_sum + car_comp;
            let car_std_error = sigma * sqrt_car_vf;
            if !car_std_error.is_finite() || car_std_error <= 0.0 {
                return Err(EventstudyError::DegenerateVariance {
                    context: format!("CAR std error for event '{}'", ev.event_id),
                    value: car_std_error,
                });
            }
            let scar = match cfg.scar_method {
                ScarMethod::ExactCovariance => car / car_std_error,
                ScarMethod::SumOfSar => (sar_sum + sar_comp) / (nominal_ev as f64).sqrt(),
            };
            let scar_dof_rescaled = if dof > 2 {
                Some(scar * (((dof - 2) as f64) / (dof as f64)).sqrt())
            } else {
                None
            };
            Ok(EventReturnSeries {
                event_id: ev.event_id.clone(),
                event_calendar_indices: ev_cal_template.to_vec(),
                relative_days: ev_rel_template.to_vec(),
                realized_returns: r_ev.to_vec(),
                expected_returns,
                abnormal_returns,
                variance_factors: c_tau_template.to_vec(),
                standardized_ar,
                car,
                car_variance_factor: car_vf,
                car_std_error,
                scar,
                scar_dof_rescaled,
            })
        };

        let fill_y_est = |dst: &mut Vec<f64>, r_est: &[f64], rf_est: &[f64]| {
            dst.clear();
            if uses_excess {
                dst.reserve(nominal_est.saturating_sub(dst.capacity()));
                for (&r, &rf_t) in r_est.iter().zip(rf_est.iter()) {
                    dst.push(r - rf_t);
                }
            } else {
                dst.extend_from_slice(r_est);
            }
        };

        type WorkerOut = Vec<(usize, EventEstimation, EventReturnSeries)>;
        let chunk_results: Result<Vec<WorkerOut>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(active_workers);
            let prepared_ref = &prepared;
            for (my_cohorts, my_fallbacks) in worker_cohorts.into_iter().zip(worker_fallbacks) {
                let build_ev_ret = &build_ev_return_from_cached;
                let fill_y = &fill_y_est;
                handles.push(scope.spawn(move || -> Result<WorkerOut> {
                    let est_cap: usize =
                        my_cohorts.iter().map(|(_, m)| m.len()).sum::<usize>() + my_fallbacks.len();
                    let mut out = Vec::with_capacity(est_cap);
                    let mut est_ws = EstimationWorkspace::with_capacity(nominal_est, k);
                    let mut ret_ws = EventReturnWorkspace::with_capacity(k);
                    let mut cohort_scratch = CohortSolveScratch::with_capacity(k);
                    let mut y_tile: [Vec<f64>; 4] = [
                        Vec::with_capacity(nominal_est),
                        Vec::with_capacity(nominal_est),
                        Vec::with_capacity(nominal_est),
                        Vec::with_capacity(nominal_est),
                    ];
                    let mut pv_buf = vec![0.0_f64; k];
                    let mut z_buf = vec![0.0_f64; k];
                    let mut x_ev_sum = vec![0.0_f64; k];
                    let mut x_ev_comp = vec![0.0_f64; k];
                    let mut complete = Vec::new();

                    let run_single_fallback = |orig_idx: usize,
                                               est_ws: &mut EstimationWorkspace,
                                               ret_ws: &mut EventReturnWorkspace|
                     -> Result<(
                        usize,
                        EventEstimation,
                        EventReturnSeries,
                    )> {
                        let ev = &events[orig_idx];
                        if ev.estimation_window.is_some() || ev.event_window.is_some() {
                            let est_w = ev.estimation_window.unwrap_or(cfg.estimation_window);
                            let ev_w = ev.event_window.unwrap_or(cfg.event_window);
                            est_w.validate(cfg.model)?;
                            ev_w.validate(est_w)?;
                        }
                        let est = estimate_event_prepared(
                            ev,
                            cfg.estimation_window,
                            returns,
                            prepared_ref,
                            cfg.qr_rank_tol,
                            est_ws,
                        )?;
                        let ret = compute_event_returns_prepared(
                            ev,
                            &est,
                            cfg.event_window,
                            cfg.scar_method,
                            returns,
                            prepared_ref,
                            ret_ws,
                        )?;
                        Ok((orig_idx, est, ret))
                    };

                    for (day_idx, members) in my_cohorts {
                        let es0 = ((day_idx as isize) + cfg.estimation_window.start) as usize;
                        let es1 = ((day_idx as isize) + cfg.estimation_window.end) as usize;
                        let ev0 = ((day_idx as isize) + cfg.event_window.start) as usize;
                        let ev1 = ((day_idx as isize) + cfg.event_window.end) as usize;

                        let mut x_col = Vec::with_capacity(k * nominal_est);
                        for c in 0..k {
                            let src = &prepared_ref.x_cols[c * n_days + es0..c * n_days + es1 + 1];
                            x_col.extend_from_slice(src);
                        }
                        let factor = match CohortQrFactor::from_col_major(
                            x_col,
                            nominal_est,
                            k,
                            cfg.qr_rank_tol,
                        ) {
                            Ok(f) => f,
                            Err(_) => {
                                // Delegate to single-event path for event-specific error context.
                                for orig_idx in members {
                                    out.push(run_single_fallback(
                                        orig_idx,
                                        &mut est_ws,
                                        &mut ret_ws,
                                    )?);
                                }
                                continue;
                            }
                        };

                        let rf_est = &prepared_ref.rf[es0..=es1];
                        let rf_ev = &prepared_ref.rf[ev0..=ev1];
                        let x_ev_rows = &prepared_ref.x_rows[ev0 * k..(ev1 + 1) * k];
                        let est_days_template: Vec<usize> = (es0..=es1).collect();
                        let ev_cal_template: Vec<usize> = (ev0..=ev1).collect();
                        let ev_rel_template: Vec<isize> =
                            (cfg.event_window.start..=cfg.event_window.end).collect();

                        x_ev_sum.fill(0.0);
                        x_ev_comp.fill(0.0);
                        let mut c_tau_template = Vec::with_capacity(nominal_ev);
                        let mut inv_sqrt_c_tau = Vec::with_capacity(nominal_ev);
                        for t in 0..nominal_ev {
                            let x_row = &x_ev_rows[t * k..(t + 1) * k];
                            let c_tau = 1.0
                                + quadratic_form_from_qr_with_buf(
                                    &factor.r_mat,
                                    &factor.perm,
                                    x_row,
                                    &mut pv_buf,
                                    &mut z_buf,
                                )?;
                            c_tau_template.push(c_tau);
                            inv_sqrt_c_tau.push(1.0 / c_tau.sqrt());
                            for (c, &xv) in x_row.iter().enumerate() {
                                neumaier_add(&mut x_ev_sum[c], &mut x_ev_comp[c], xv);
                            }
                        }
                        for c in 0..k {
                            x_ev_sum[c] += x_ev_comp[c];
                        }
                        let car_vf = (nominal_ev as f64)
                            + quadratic_form_from_qr_with_buf(
                                &factor.r_mat,
                                &factor.perm,
                                &x_ev_sum,
                                &mut pv_buf,
                                &mut z_buf,
                            )?;
                        let sqrt_car_vf = car_vf.sqrt();
                        let dof = nominal_est - k;

                        complete.clear();
                        for orig_idx in members {
                            let ev = &events[orig_idx];
                            let sec_row = returns.security_row(ev.security_idx)?;
                            if all_finite_unrolled4(&sec_row[es0..=es1])
                                && all_finite_unrolled4(&sec_row[ev0..=ev1])
                            {
                                complete.push(orig_idx);
                            } else {
                                out.push(run_single_fallback(orig_idx, &mut est_ws, &mut ret_ws)?);
                            }
                        }

                        let mut idx_pos = 0usize;
                        while idx_pos + 4 <= complete.len() {
                            let tile = [
                                complete[idx_pos],
                                complete[idx_pos + 1],
                                complete[idx_pos + 2],
                                complete[idx_pos + 3],
                            ];
                            idx_pos += 4;
                            let mut r_ev_slices: [&[f64]; 4] = [&[]; 4];
                            for e in 0..4 {
                                let sec_row = returns.security_row(events[tile[e]].security_idx)?;
                                fill_y(&mut y_tile[e], &sec_row[es0..=es1], rf_est);
                                r_ev_slices[e] = &sec_row[ev0..=ev1];
                            }

                            let mut b0 = Vec::with_capacity(k);
                            let mut b1 = Vec::with_capacity(k);
                            let mut b2 = Vec::with_capacity(k);
                            let mut b3 = Vec::with_capacity(k);
                            let mut res0 = Vec::with_capacity(nominal_est);
                            let mut res1 = Vec::with_capacity(nominal_est);
                            let mut res2 = Vec::with_capacity(nominal_est);
                            let mut res3 = Vec::with_capacity(nominal_est);

                            let fits: [CohortFitScalars; 4] = factor.solve_tile4(
                                [&y_tile[0], &y_tile[1], &y_tile[2], &y_tile[3]],
                                [&mut b0, &mut b1, &mut b2, &mut b3],
                                [&mut res0, &mut res1, &mut res2, &mut res3],
                                &mut cohort_scratch,
                            )?;

                            let betas_arr = [b0, b1, b2, b3];
                            let res_arr = [res0, res1, res2, res3];
                            for (((e, orig_idx), betas), residuals) in
                                tile.iter().copied().enumerate().zip(betas_arr).zip(res_arr)
                            {
                                let ev = &events[orig_idx];
                                let fit = fits[e];
                                let sigma = fit.sigma_sq.sqrt();
                                let ret = build_ev_ret(
                                    ev,
                                    &betas,
                                    sigma,
                                    fit.sigma_sq,
                                    dof,
                                    r_ev_slices[e],
                                    rf_ev,
                                    x_ev_rows,
                                    &ev_cal_template,
                                    &ev_rel_template,
                                    &c_tau_template,
                                    &inv_sqrt_c_tau,
                                    car_vf,
                                    sqrt_car_vf,
                                )?;
                                let est = EventEstimation {
                                    event_id: ev.event_id.clone(),
                                    model: cfg.model,
                                    betas,
                                    n_est: nominal_est,
                                    dof,
                                    sigma_sq: fit.sigma_sq,
                                    sigma,
                                    sse: fit.sse,
                                    r_squared: fit.r_squared,
                                    adj_r_squared: fit.adj_r_squared,
                                    est_calendar_indices: est_days_template.clone(),
                                    residuals,
                                    xtx_inv: factor.xtx_inv.clone(),
                                    qr_r: factor.r_mat.clone(),
                                    qr_perm: factor.perm.clone(),
                                    condition_proxy: factor.condition_proxy,
                                };
                                out.push((orig_idx, est, ret));
                            }
                        }

                        for &orig_idx in &complete[idx_pos..] {
                            let ev = &events[orig_idx];
                            let sec_row = returns.security_row(ev.security_idx)?;
                            fill_y(&mut y_tile[0], &sec_row[es0..=es1], rf_est);
                            let mut betas = Vec::with_capacity(k);
                            let mut residuals = Vec::with_capacity(nominal_est);
                            let fit = factor.solve_single(
                                &y_tile[0],
                                &mut betas,
                                &mut residuals,
                                &mut cohort_scratch,
                            )?;
                            let sigma = fit.sigma_sq.sqrt();
                            let ret = build_ev_ret(
                                ev,
                                &betas,
                                sigma,
                                fit.sigma_sq,
                                dof,
                                &sec_row[ev0..=ev1],
                                rf_ev,
                                x_ev_rows,
                                &ev_cal_template,
                                &ev_rel_template,
                                &c_tau_template,
                                &inv_sqrt_c_tau,
                                car_vf,
                                sqrt_car_vf,
                            )?;
                            let est = EventEstimation {
                                event_id: ev.event_id.clone(),
                                model: cfg.model,
                                betas,
                                n_est: nominal_est,
                                dof,
                                sigma_sq: fit.sigma_sq,
                                sigma,
                                sse: fit.sse,
                                r_squared: fit.r_squared,
                                adj_r_squared: fit.adj_r_squared,
                                est_calendar_indices: est_days_template.clone(),
                                residuals,
                                xtx_inv: factor.xtx_inv.clone(),
                                qr_r: factor.r_mat.clone(),
                                qr_perm: factor.perm.clone(),
                                condition_proxy: factor.condition_proxy,
                            };
                            out.push((orig_idx, est, ret));
                        }
                    }

                    for orig_idx in my_fallbacks {
                        out.push(run_single_fallback(orig_idx, &mut est_ws, &mut ret_ws)?);
                    }
                    Ok(out)
                }));
            }

            let mut collected = Vec::with_capacity(handles.len());
            for handle in handles {
                let res = handle
                    .join()
                    .map_err(|_| EventstudyError::InvalidParameter {
                        name: "event_estimation_worker",
                        message: "worker thread panicked during event estimation".to_string(),
                    })??;
                collected.push(res);
            }
            Ok(collected)
        });

        let mut est_slots: Vec<Option<EventEstimation>> = (0..n_requested).map(|_| None).collect();
        let mut ret_slots: Vec<Option<EventReturnSeries>> =
            (0..n_requested).map(|_| None).collect();
        for chunk in chunk_results? {
            for (orig_idx, est, ret) in chunk {
                est_slots[orig_idx] = Some(est);
                ret_slots[orig_idx] = Some(ret);
            }
        }
        let estimations: Vec<EventEstimation> = est_slots
            .into_iter()
            .enumerate()
            .map(|(i, x)| {
                x.ok_or_else(|| EventstudyError::InvalidParameter {
                    name: "event_estimation_worker",
                    message: format!("missing estimation output for event index {i}"),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let event_returns: Vec<EventReturnSeries> = ret_slots
            .into_iter()
            .enumerate()
            .map(|(i, x)| {
                x.ok_or_else(|| EventstudyError::InvalidParameter {
                    name: "event_estimation_worker",
                    message: format!("missing event-return output for event index {i}"),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let n_included = estimations.len();

        // Stage 2: Cross-sectional aggregation (AAR / CAAR).
        let (daily_aggregates, caar, sum_of_aar) =
            aggregate_aar_caar(&event_returns, self.config.event_window)?;
        let cars: Vec<f64> = event_returns.iter().map(|ev| ev.car).collect();
        let car_std_dev = sample_moments(&cars)?.std_dev;

        // Stage 3: Parametric test battery (CS t, CDA, Patell, BMP, Kolari-Pynnonen).
        let parametric = run_parametric_tests(&estimations, &event_returns, &self.config)?;

        // Stage 4: Non-parametric test battery (Corrado rank + Cowan generalized sign).
        let corrado_rank = corrado_rank_test(
            &estimations,
            &event_returns,
            self.config.event_window,
            num_threads,
        )?;
        let cowan_gsign = cowan_generalized_sign_test_with_threads(
            &estimations,
            &event_returns,
            self.config.event_window,
            num_threads,
        )?;
        let nonparametric = NonParametricTestBattery {
            corrado_rank,
            cowan_gsign,
        };

        // Stage 5: Buy-and-Hold Abnormal Returns (BHAR) + skewness-adjusted / bootstrap t.
        let bhar_events =
            compute_bhar(events, &event_returns, self.config.bhar_benchmark, returns)?;
        let bhar = bhar_skewness_adjusted_summary(
            bhar_events,
            self.config.bhar_bootstrap_reps,
            self.config.bhar_bootstrap_subsample_ratio,
            self.config.bhar_seed,
            num_threads,
        )?;

        // Stage 6: Optional Calendar-Time Portfolio Alpha.
        let calendar_time = match self.calendar_time_config {
            Some(ref ct_cfg) => Some(run_calendar_time_alpha(events, returns, factors, ct_cfg)?),
            None => None,
        };

        Ok(EventStudyReport {
            config: self.config.clone(),
            n_requested,
            n_included,
            caar,
            sum_of_aar,
            car_std_dev,
            estimations,
            event_returns,
            daily_aggregates,
            parametric,
            nonparametric,
            bhar,
            calendar_time,
        })
    }
}
