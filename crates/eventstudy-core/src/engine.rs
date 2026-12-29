//! High-throughput multi-core [`EventStudyEngine`] orchestrating estimation,
//! abnormal returns, BHAR, parametric/non-parametric test batteries, and
//! Calendar-Time Portfolio Alpha using `std::thread::scope`.

use crate::calendar_time::{run_calendar_time_alpha, CalendarTimeConfig, CalendarTimeResult};
use crate::error::{EventstudyError, Result};
use crate::ols::{estimate_event_prepared, EstimationWorkspace, EventEstimation, PreparedFactors};
use crate::returns::{
    aggregate_aar_caar, compute_bhar, compute_event_returns_prepared, BharSummary, DailyAggregate,
    EventReturnSeries, EventReturnWorkspace,
};
use crate::stats::sample_moments;
use crate::tests_nonparametric::{
    corrado_rank_test, cowan_generalized_sign_test, NonParametricTestBattery,
};
use crate::tests_parametric::{
    bhar_skewness_adjusted_summary, run_parametric_tests, ParametricTestBattery,
};
use crate::types::{EventSpec, FactorPanel, ReturnPanel, StudyConfig};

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
        let chunk_size = n_requested.div_ceil(workers);

        // Pre-extract flat contiguous row-major & column-major factor tables once.
        let prepared = PreparedFactors::build(self.config.model, factors)?;
        let nominal_est = self.config.estimation_window.nominal_len();
        let k = self.config.model.param_count();

        // Stage 1: Parallel per-event OLS estimation and event-window AR/CAR/SAR/SCAR
        // with one reused EstimationWorkspace + EventReturnWorkspace per worker thread.
        let chunk_results: Result<Vec<Vec<(EventEstimation, EventReturnSeries)>>> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                let prepared_ref = &prepared;
                for chunk in events.chunks(chunk_size) {
                    let cfg = &self.config;
                    handles.push(scope.spawn(
                        move || -> Result<Vec<(EventEstimation, EventReturnSeries)>> {
                            let mut est_ws = EstimationWorkspace::with_capacity(nominal_est, k);
                            let mut ret_ws = EventReturnWorkspace::with_capacity(k);
                            let mut out = Vec::with_capacity(chunk.len());
                            for ev in chunk {
                                if ev.estimation_window.is_some() || ev.event_window.is_some() {
                                    let est_w =
                                        ev.estimation_window.unwrap_or(cfg.estimation_window);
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
                                    &mut est_ws,
                                )?;
                                let ret = compute_event_returns_prepared(
                                    ev,
                                    &est,
                                    cfg.event_window,
                                    cfg.scar_method,
                                    returns,
                                    prepared_ref,
                                    &mut ret_ws,
                                )?;
                                out.push((est, ret));
                            }
                            Ok(out)
                        },
                    ));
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

        let mut estimations = Vec::with_capacity(n_requested);
        let mut event_returns = Vec::with_capacity(n_requested);
        for chunk in chunk_results? {
            for (est, ret) in chunk {
                estimations.push(est);
                event_returns.push(ret);
            }
        }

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
        let cowan_gsign =
            cowan_generalized_sign_test(&estimations, &event_returns, self.config.event_window)?;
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
