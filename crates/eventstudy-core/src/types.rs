//! Core domain types, model enums, panel containers, and study configuration.

use crate::error::{EventstudyError, Result};

/// Normal-return benchmark model specification for estimation-window OLS.
///
/// See `docs/MATH_SPEC.md` Section 2.1 for exact dependent variables, regressor
/// design matrices, and parameter dimensions `K`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FactorModel {
    /// Market-Adjusted Model (`K = 0`): `AR_{i,t} = R_{i,t} - R_{m,t}` with no
    /// estimated parameters (`alpha = 0, beta = 1` imposed).
    MarketAdjusted,
    /// Constant Mean Return Model (`K = 1`): `R_{i,t} = mu_i + eps_{i,t}`.
    ConstantMean,
    /// Raw-return Market Model (`K = 2`): `R_{i,t} = alpha_i + beta_i R_{m,t} + eps_{i,t}`.
    MarketModel,
    /// Excess-return Market Model (`K = 2`): `R_{i,t} - R_{f,t} = alpha_i + beta_i (R_{m,t} - R_{f,t}) + eps_{i,t}`.
    MarketModelExcess,
    /// Fama-French 3-Factor Model (`K = 4`): intercept + `[MKT, SMB, HML]` on excess returns.
    FamaFrench3,
    /// Carhart 4-Factor Model (`K = 5`): intercept + `[MKT, SMB, HML, UMD]` on excess returns.
    Carhart4,
    /// Fama-French 5-Factor Model (`K = 6`): intercept + `[MKT, SMB, HML, RMW, CMA]` on excess returns.
    FamaFrench5,
    /// Fama-French 6-Factor Model (`K = 7`): intercept + `[MKT, SMB, HML, RMW, CMA, UMD]` on excess returns.
    FamaFrench6,
    /// Arbitrary `p`-factor linear model (`K = p + 1` including intercept).
    Custom {
        /// Number of slope factors `p >= 1`.
        factor_count: usize,
        /// If `true`, regresses `R_{i,t} - R_{f,t}`; otherwise regresses raw `R_{i,t}`.
        use_excess_returns: bool,
    },
}

impl FactorModel {
    /// Number of estimated OLS parameters `K` (including intercept).
    pub const fn param_count(&self) -> usize {
        match self {
            Self::MarketAdjusted => 0,
            Self::ConstantMean => 1,
            Self::MarketModel | Self::MarketModelExcess => 2,
            Self::FamaFrench3 => 4,
            Self::Carhart4 => 5,
            Self::FamaFrench5 => 6,
            Self::FamaFrench6 => 7,
            Self::Custom { factor_count, .. } => *factor_count + 1,
        }
    }

    /// Number of non-intercept risk factors `p`.
    pub const fn factor_count(&self) -> usize {
        match self {
            Self::MarketAdjusted | Self::ConstantMean => 0,
            Self::MarketModel | Self::MarketModelExcess => 1,
            Self::FamaFrench3 => 3,
            Self::Carhart4 => 4,
            Self::FamaFrench5 => 5,
            Self::FamaFrench6 => 6,
            Self::Custom { factor_count, .. } => *factor_count,
        }
    }

    /// Whether the dependent variable subtracts the risk-free rate `R_{f,t}`.
    pub const fn uses_excess_returns(&self) -> bool {
        match self {
            Self::MarketAdjusted | Self::ConstantMean | Self::MarketModel => false,
            Self::MarketModelExcess
            | Self::FamaFrench3
            | Self::Carhart4
            | Self::FamaFrench5
            | Self::FamaFrench6 => true,
            Self::Custom {
                use_excess_returns, ..
            } => *use_excess_returns,
        }
    }

    /// Short canonical identifier string for reporting and CLI flags.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::MarketAdjusted => "market_adjusted",
            Self::ConstantMean => "constant_mean",
            Self::MarketModel => "market_model",
            Self::MarketModelExcess => "market_model_excess",
            Self::FamaFrench3 => "ff3",
            Self::Carhart4 => "carhart4",
            Self::FamaFrench5 => "ff5",
            Self::FamaFrench6 => "ff6",
            Self::Custom { .. } => "custom",
        }
    }
}

/// Relative-time estimation window `[start, end]` inclusive (typically negative offsets,
/// e.g. `start = -250, end = -11`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EstimationWindow {
    /// First relative trading day (inclusive, e.g. `-250`).
    pub start: isize,
    /// Last relative trading day (inclusive, e.g. `-11`).
    pub end: isize,
    /// Minimum required count of finite paired observations `M_i`.
    pub min_observations: usize,
}

impl EstimationWindow {
    /// Constructs a new estimation window specification.
    pub const fn new(start: isize, end: isize, min_observations: usize) -> Self {
        Self {
            start,
            end,
            min_observations,
        }
    }

    /// Nominal trading-day length `L_1 = end - start + 1`, or `0` if inverted.
    pub const fn nominal_len(&self) -> usize {
        if self.end < self.start {
            0
        } else {
            (self.end - self.start + 1) as usize
        }
    }

    /// Validates that the estimation window is non-empty and meets model DOF bounds.
    pub fn validate(&self, model: FactorModel) -> Result<()> {
        if self.end < self.start {
            return Err(EventstudyError::InvalidWindowSpec {
                message: format!(
                    "estimation window end ({}) precedes start ({})",
                    self.end, self.start
                ),
            });
        }
        let len = self.nominal_len();
        let min_dof_obs = (model.param_count() + 1).max(2);
        if self.min_observations < min_dof_obs {
            return Err(EventstudyError::InvalidWindowSpec {
                message: format!(
                    "min_observations ({}) must be at least max(K + 1, 2) ({min_dof_obs}) for model '{}'",
                    self.min_observations,
                    model.name()
                ),
            });
        }
        if self.min_observations > len {
            return Err(EventstudyError::InvalidWindowSpec {
                message: format!(
                    "min_observations ({}) exceeds nominal estimation length ({len})",
                    self.min_observations
                ),
            });
        }
        Ok(())
    }
}

/// Relative-time event window `[start, end]` inclusive (e.g. `[-5, +5]` or `[-1, +1]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EventWindow {
    /// First relative trading day of the event window (inclusive).
    pub start: isize,
    /// Last relative trading day of the event window (inclusive).
    pub end: isize,
    /// Minimum required finite observations `W_i` within the event window.
    pub min_observations: usize,
}

impl EventWindow {
    /// Constructs a new event window specification.
    pub const fn new(start: isize, end: isize, min_observations: usize) -> Self {
        Self {
            start,
            end,
            min_observations,
        }
    }

    /// Nominal trading-day length `L_2 = end - start + 1`, or `0` if inverted.
    pub const fn nominal_len(&self) -> usize {
        if self.end < self.start {
            0
        } else {
            (self.end - self.start + 1) as usize
        }
    }

    /// Validates that the event window is well-formed and strictly follows the
    /// estimation window without overlap.
    pub fn validate(&self, estimation: EstimationWindow) -> Result<()> {
        if self.end < self.start {
            return Err(EventstudyError::InvalidWindowSpec {
                message: format!(
                    "event window end ({}) precedes start ({})",
                    self.end, self.start
                ),
            });
        }
        if estimation.end >= self.start {
            return Err(EventstudyError::InvalidWindowSpec {
                message: format!(
                    "estimation window end ({}) overlaps or touches event window start ({})",
                    estimation.end, self.start
                ),
            });
        }
        let len = self.nominal_len();
        if self.min_observations == 0 || self.min_observations > len {
            return Err(EventstudyError::InvalidWindowSpec {
                message: format!(
                    "event window min_observations ({}) must be in 1..={len}",
                    self.min_observations
                ),
            });
        }
        Ok(())
    }
}

/// Specification of a single corporate event in calendar-day index space.
#[derive(Debug, Clone, PartialEq)]
pub struct EventSpec {
    /// Unique identifier for the event (e.g., ticker + date or FDIC cert + date).
    pub event_id: String,
    /// Row index into [`ReturnPanel`] identifying the affected security.
    pub security_idx: usize,
    /// Column index into [`FactorPanel`] / [`ReturnPanel`] identifying event day `tau = 0`.
    pub event_day_idx: usize,
    /// Optional per-event override for the estimation window.
    pub estimation_window: Option<EstimationWindow>,
    /// Optional per-event override for the event window.
    pub event_window: Option<EventWindow>,
    /// Optional positive economic weight (e.g., pre-event market capitalization for VW portfolios).
    pub weight: Option<f64>,
}

/// Daily or monthly calendar factor panel aligned on a shared trading-day axis.
///
/// Every present factor vector must have length equal to `dates.len()`.
/// Missing values are represented as `f64::NAN`.
#[derive(Debug, Clone)]
pub struct FactorPanel {
    /// Strictly increasing ISO-8601 date labels (`YYYY-MM-DD`) of length `T_cal`.
    pub dates: Vec<String>,
    /// Risk-free rate `R_{f,t}` (per-period return, not annualized).
    pub rf: Option<Vec<f64>>,
    /// Market return `R_{m,t}` (raw market return; for excess-return models,
    /// `MKT_t` is taken from `mkt_excess` if present, otherwise `R_{m,t} - R_{f,t}`).
    pub mkt_raw: Option<Vec<f64>>,
    /// Market excess return `MKT_t = R_{m,t} - R_{f,t}`.
    pub mkt_excess: Option<Vec<f64>>,
    /// Fama-French Size factor (`SMB_t`).
    pub smb: Option<Vec<f64>>,
    /// Fama-French Value factor (`HML_t`).
    pub hml: Option<Vec<f64>>,
    /// Fama-French Profitability factor (`RMW_t`).
    pub rmw: Option<Vec<f64>>,
    /// Fama-French Investment factor (`CMA_t`).
    pub cma: Option<Vec<f64>>,
    /// Carhart Momentum factor (`UMD_t` / `MOM_t`).
    pub umd: Option<Vec<f64>>,
    /// Additional user-defined factor series for [`FactorModel::Custom`].
    pub custom_factors: Vec<Vec<f64>>,
}

impl FactorPanel {
    /// Number of calendar periods `T_cal`.
    pub fn n_days(&self) -> usize {
        self.dates.len()
    }

    /// Validates that all populated factor series match `dates.len()` and that
    /// all series required by `model` are present.
    pub fn validate_for_model(&self, model: FactorModel) -> Result<()> {
        let n = self.dates.len();
        if n == 0 {
            return Err(EventstudyError::InsufficientObservations {
                context: "FactorPanel.dates".to_string(),
                found: 0,
                required: 1,
            });
        }
        let check_opt = |opt: &Option<Vec<f64>>, label: &str| -> Result<()> {
            if let Some(v) = opt {
                if v.len() != n {
                    return Err(EventstudyError::DimensionMismatch {
                        expected: format!("{label} length {n}"),
                        actual: format!("{}", v.len()),
                    });
                }
            }
            Ok(())
        };
        check_opt(&self.rf, "rf")?;
        check_opt(&self.mkt_raw, "mkt_raw")?;
        check_opt(&self.mkt_excess, "mkt_excess")?;
        check_opt(&self.smb, "smb")?;
        check_opt(&self.hml, "hml")?;
        check_opt(&self.rmw, "rmw")?;
        check_opt(&self.cma, "cma")?;
        check_opt(&self.umd, "umd")?;
        for (idx, cf) in self.custom_factors.iter().enumerate() {
            if cf.len() != n {
                return Err(EventstudyError::DimensionMismatch {
                    expected: format!("custom_factors[{idx}] length {n}"),
                    actual: format!("{}", cf.len()),
                });
            }
        }

        if model.uses_excess_returns() && self.rf.is_none() {
            return Err(EventstudyError::MissingFactorSeries { factor_name: "RF" });
        }
        match model {
            FactorModel::MarketAdjusted | FactorModel::MarketModel => {
                if self.mkt_raw.is_none() && (self.mkt_excess.is_none() || self.rf.is_none()) {
                    return Err(EventstudyError::MissingFactorSeries {
                        factor_name: "MKT_RAW",
                    });
                }
            }
            FactorModel::ConstantMean => {}
            FactorModel::MarketModelExcess => {
                if self.mkt_excess.is_none() && self.mkt_raw.is_none() {
                    return Err(EventstudyError::MissingFactorSeries {
                        factor_name: "MKT_EXCESS",
                    });
                }
            }
            FactorModel::FamaFrench3 => {
                self.require_mkt_excess()?;
                self.require_series(&self.smb, "SMB")?;
                self.require_series(&self.hml, "HML")?;
            }
            FactorModel::Carhart4 => {
                self.require_mkt_excess()?;
                self.require_series(&self.smb, "SMB")?;
                self.require_series(&self.hml, "HML")?;
                self.require_series(&self.umd, "UMD")?;
            }
            FactorModel::FamaFrench5 => {
                self.require_mkt_excess()?;
                self.require_series(&self.smb, "SMB")?;
                self.require_series(&self.hml, "HML")?;
                self.require_series(&self.rmw, "RMW")?;
                self.require_series(&self.cma, "CMA")?;
            }
            FactorModel::FamaFrench6 => {
                self.require_mkt_excess()?;
                self.require_series(&self.smb, "SMB")?;
                self.require_series(&self.hml, "HML")?;
                self.require_series(&self.rmw, "RMW")?;
                self.require_series(&self.cma, "CMA")?;
                self.require_series(&self.umd, "UMD")?;
            }
            FactorModel::Custom { factor_count, .. } => {
                if factor_count == 0 {
                    return Err(EventstudyError::InvalidParameter {
                        name: "factor_count",
                        message: "custom factor model requires factor_count >= 1".to_string(),
                    });
                }
                if self.custom_factors.len() < factor_count {
                    return Err(EventstudyError::DimensionMismatch {
                        expected: format!("at least {factor_count} custom factor columns"),
                        actual: format!("{}", self.custom_factors.len()),
                    });
                }
            }
        }
        Ok(())
    }

    fn require_mkt_excess(&self) -> Result<()> {
        if self.mkt_excess.is_none() && (self.mkt_raw.is_none() || self.rf.is_none()) {
            return Err(EventstudyError::MissingFactorSeries {
                factor_name: "MKT_EXCESS",
            });
        }
        Ok(())
    }

    fn require_series(&self, opt: &Option<Vec<f64>>, name: &'static str) -> Result<()> {
        if opt.is_none() {
            return Err(EventstudyError::MissingFactorSeries { factor_name: name });
        }
        Ok(())
    }
}

/// Dense security-by-calendar-day return panel stored in row-major order.
///
/// Row `s` stores the return history of security `s` across all `n_days` calendar
/// dates, with missing observations encoded as `f64::NAN`.
#[derive(Debug, Clone)]
pub struct ReturnPanel {
    /// Security identifiers (tickers, PERMNOs, or FDIC CERTs) of length `S`.
    pub security_ids: Vec<String>,
    /// Number of calendar periods `T_cal`.
    pub n_days: usize,
    /// Row-major security returns of length `security_ids.len() * n_days`.
    pub returns: Vec<f64>,
    /// Optional row-major matched benchmark / control-firm returns of identical shape
    /// for matched-portfolio BHAR calculation.
    pub matched_benchmarks: Option<Vec<f64>>,
    /// Optional row-major security weights (e.g., lagged market capitalization) of
    /// identical shape for value-weighted Calendar-Time Portfolio Alpha.
    pub market_caps: Option<Vec<f64>>,
}

impl ReturnPanel {
    /// Number of securities `S` in the panel.
    pub fn n_securities(&self) -> usize {
        self.security_ids.len()
    }

    /// Validates internal buffer dimensions against `n_securities * n_days`.
    pub fn validate(&self, expected_days: usize) -> Result<()> {
        if self.n_days != expected_days {
            return Err(EventstudyError::DimensionMismatch {
                expected: format!("ReturnPanel.n_days == {expected_days}"),
                actual: format!("{}", self.n_days),
            });
        }
        let expected_len = self
            .security_ids
            .len()
            .checked_mul(self.n_days)
            .ok_or_else(|| EventstudyError::InvalidParameter {
                name: "ReturnPanel",
                message: "security_ids.len() * n_days overflowed usize".to_string(),
            })?;
        if self.returns.len() != expected_len {
            return Err(EventstudyError::DimensionMismatch {
                expected: format!("returns length {expected_len}"),
                actual: format!("{}", self.returns.len()),
            });
        }
        if let Some(ref bench) = self.matched_benchmarks {
            if bench.len() != expected_len {
                return Err(EventstudyError::DimensionMismatch {
                    expected: format!("matched_benchmarks length {expected_len}"),
                    actual: format!("{}", bench.len()),
                });
            }
        }
        if let Some(ref caps) = self.market_caps {
            if caps.len() != expected_len {
                return Err(EventstudyError::DimensionMismatch {
                    expected: format!("market_caps length {expected_len}"),
                    actual: format!("{}", caps.len()),
                });
            }
        }
        Ok(())
    }

    /// Returns the return value `R_{s, t}` with bounds checking.
    pub fn get_return(&self, security_idx: usize, day_idx: usize) -> Result<f64> {
        if security_idx >= self.security_ids.len() {
            return Err(EventstudyError::IndexOutOfBounds {
                entity: "security_idx",
                index: security_idx,
                len: self.security_ids.len(),
            });
        }
        if day_idx >= self.n_days {
            return Err(EventstudyError::IndexOutOfBounds {
                entity: "day_idx",
                index: day_idx,
                len: self.n_days,
            });
        }
        let offset = security_idx * self.n_days + day_idx;
        self.returns
            .get(offset)
            .copied()
            .ok_or(EventstudyError::IndexOutOfBounds {
                entity: "returns",
                index: offset,
                len: self.returns.len(),
            })
    }

    /// Returns the return slice for a single security across all calendar days.
    pub fn security_row(&self, security_idx: usize) -> Result<&[f64]> {
        if security_idx >= self.security_ids.len() {
            return Err(EventstudyError::IndexOutOfBounds {
                entity: "security_idx",
                index: security_idx,
                len: self.security_ids.len(),
            });
        }
        let start = security_idx * self.n_days;
        let end = start + self.n_days;
        self.returns
            .get(start..end)
            .ok_or(EventstudyError::IndexOutOfBounds {
                entity: "returns",
                index: end,
                len: self.returns.len(),
            })
    }
}

/// Method for computing multi-day Standardized Cumulative Abnormal Returns (`SCAR`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScarMethod {
    /// Exact multi-period forecast-error covariance (Mikkelson & Partch 1988;
    /// Salinger 1992; Kolari & Pynnonen 2010 Eq. 4):
    /// `SCAR_i = CAR_i / (sigma_i * sqrt(W_i + s_i' (X'X)^(-1) s_i))`.
    ExactCovariance,
    /// Classical Patell (1976 Eq. 11) sum of daily standardized abnormal returns:
    /// `CSAR_i = (1 / sqrt(W_i)) * sum_tau SAR_{i,tau}`.
    SumOfSar,
}

/// Finite-sample Student-t variance scaling convention for Patell (1976).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatellScaling {
    /// Patell (1976 Eq. 9 & 12): `sum(SCAR_i) / sqrt(sum((M_i - K) / (M_i - K - 2)))`.
    SumVariance,
    /// Kolari & Pynnonen (2010 Eq. 5-6) unit-variance rescaling:
    /// `(1 / sqrt(N)) * sum(SCAR_i * sqrt((M_i - K - 2) / (M_i - K)))`.
    UnitRescaled,
}

/// Overlap weighting convention for the Kolari & Pynnonen (2010) residual correlation matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KpOverlapWeighting {
    /// Standard Kolari & Pynnonen (2010, RFS) estimation-window residual correlation
    /// `rho_ij = corr(e_i, e_j)` over `E_i ∩ E_j` (0 if overlap `< min_overlap`).
    EstimationOnly,
    /// Staggered multi-date extension weighting each pairwise residual correlation by
    /// event-window calendar overlap `|W_i ∩ W_j| / sqrt(W_i * W_j)`.
    EventWindowOverlap,
}

/// Benchmark return definition for Buy-and-Hold Abnormal Returns (BHAR).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BharBenchmark {
    /// Compounded model-expected normal return `prod(1 + E[R_{i,t}])`.
    ModelExpected,
    /// Compounded matched control-firm / reference-portfolio return from
    /// [`ReturnPanel::matched_benchmarks`].
    MatchedSeries,
}

/// Portfolio weighting scheme for Calendar-Time Portfolio Alpha.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortfolioWeighting {
    /// Equal-weighted average across active event firms on each calendar date.
    EqualWeighted,
    /// Value-weighted average using [`EventSpec::weight`] or [`ReturnPanel::market_caps`].
    ValueWeighted,
}

/// Time-series regression weighting scheme for Calendar-Time Portfolio Alpha.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalendarTimeRegression {
    /// Ordinary Least Squares (`omega_t = 1`).
    Ols,
    /// Weighted Least Squares proportional to active event count (`omega_t = N_t`,
    /// Mitchell & Stafford 2000).
    WlsCount,
    /// Weighted Least Squares proportional to `sqrt(N_t)`.
    WlsSqrtCount,
}

/// Standard-error covariance estimator for time-series factor regressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CovarianceEstimator {
    /// Classical homoskedastic OLS/WLS covariance `sigma^2 (Z' W Z)^(-1)`.
    Classical,
    /// Newey-West (1987) HAC covariance with Bartlett kernel and optional lag `L`
    /// (`None` selects automatic Newey-West 1994 bandwidth `floor(4 * (T/100)^(2/9))`).
    NeweyWest {
        /// Optional explicit Bartlett lag truncation `L`.
        max_lag: Option<usize>,
    },
}

/// Complete configuration for an event study run.
#[derive(Debug, Clone)]
pub struct StudyConfig {
    /// Normal-return factor model.
    pub model: FactorModel,
    /// Default estimation window (unless overridden per event).
    pub estimation_window: EstimationWindow,
    /// Default event window (unless overridden per event).
    pub event_window: EventWindow,
    /// Multi-day SCAR definition.
    pub scar_method: ScarMethod,
    /// Patell finite-sample scaling convention.
    pub patell_scaling: PatellScaling,
    /// Whether BMP uses DOF-rescaled `SCAR_i^*` (Kolari-Pynnonen 2010 Eq. 7) vs raw `SCAR_i`
    /// (Boehmer-Musumeci-Poulsen 1991 Eq. 3). Identical when all `M_i` are equal.
    pub bmp_dof_rescale: bool,
    /// Kolari-Pynnonen cross-sectional residual correlation weighting mode.
    pub kp_overlap_weighting: KpOverlapWeighting,
    /// Minimum overlapping estimation-window calendar days `m_min >= 2` required
    /// to compute a non-zero pairwise correlation `rho_ij`.
    pub kp_min_overlap: usize,
    /// Whether to materialize the full dense `N x N` residual correlation matrix
    /// (recommended only for `N <= 2000`; `r_bar` is always computed exactly via cohort-sum).
    pub compute_full_correlation_matrix: bool,
    /// Benchmark return source for BHAR.
    pub bhar_benchmark: BharBenchmark,
    /// Number of bootstrap replications `B` for Lyon-Barber-Tsai (1999) BHAR test (`0` disables).
    pub bhar_bootstrap_reps: usize,
    /// Subsample fraction `n_b / N` for BHAR bootstrap (default `0.25` per Lyon-Barber-Tsai 1999).
    pub bhar_bootstrap_subsample_ratio: f64,
    /// Deterministic PRNG seed for BHAR bootstrap resampling.
    pub bhar_seed: u64,
    /// Optional worker thread count for `std::thread::scope` (`None` uses hardware parallelism).
    pub num_threads: Option<usize>,
    /// Relative pivot tolerance for rank-revealing Householder QR (`None` uses machine default).
    pub qr_rank_tol: Option<f64>,
}

impl Default for StudyConfig {
    fn default() -> Self {
        Self {
            model: FactorModel::FamaFrench5,
            estimation_window: EstimationWindow::new(-250, -11, 60),
            event_window: EventWindow::new(-5, 5, 1),
            scar_method: ScarMethod::ExactCovariance,
            patell_scaling: PatellScaling::SumVariance,
            bmp_dof_rescale: false,
            kp_overlap_weighting: KpOverlapWeighting::EstimationOnly,
            kp_min_overlap: 2,
            compute_full_correlation_matrix: false,
            bhar_benchmark: BharBenchmark::ModelExpected,
            bhar_bootstrap_reps: 2_000,
            bhar_bootstrap_subsample_ratio: 0.25,
            bhar_seed: 20_260_101,
            num_threads: None,
            qr_rank_tol: None,
        }
    }
}

impl StudyConfig {
    /// Validates all study configuration parameters and window bounds.
    pub fn validate(&self) -> Result<()> {
        self.estimation_window.validate(self.model)?;
        self.event_window.validate(self.estimation_window)?;
        if self.kp_min_overlap < 2 {
            return Err(EventstudyError::InvalidParameter {
                name: "kp_min_overlap",
                message: "minimum overlap must be at least 2 days to define correlation"
                    .to_string(),
            });
        }
        if !self.bhar_bootstrap_subsample_ratio.is_finite()
            || self.bhar_bootstrap_subsample_ratio <= 0.0
            || self.bhar_bootstrap_subsample_ratio > 1.0
        {
            return Err(EventstudyError::InvalidParameter {
                name: "bhar_bootstrap_subsample_ratio",
                message: "bootstrap subsample ratio must lie in (0, 1]".to_string(),
            });
        }
        if let Some(tol) = self.qr_rank_tol {
            if !tol.is_finite() || tol <= 0.0 {
                return Err(EventstudyError::InvalidParameter {
                    name: "qr_rank_tol",
                    message: "QR rank tolerance must be strictly positive and finite".to_string(),
                });
            }
        }
        Ok(())
    }
}

/// Standardized summary of a hypothesis test statistic and two-sided p-value.
#[derive(Debug, Clone, PartialEq)]
pub struct TestStatistic {
    /// Canonical statistic identifier (e.g. `"patell_z"`, `"bmp_t"`, `"kp_bmp_t"`, `"corrado_rank_z"`).
    pub name: &'static str,
    /// Computed test statistic (`Z` or `t`).
    pub statistic: f64,
    /// Primary two-sided p-value (exact Student-t for `t`-tests, normal for `Z`-tests,
    /// or empirical bootstrap p-value where applicable).
    pub p_value: f64,
    /// Asymptotic standard-normal two-sided p-value `erfc(|stat| / sqrt(2))`.
    pub p_value_normal: f64,
    /// Finite-sample degrees of freedom when applicable (`None` for asymptotic `Z`-tests).
    pub degrees_of_freedom: Option<f64>,
    /// Number of events entering the test statistic.
    pub n_events: usize,
}
