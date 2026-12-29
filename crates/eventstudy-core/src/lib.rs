//! # `eventstudy-core`
//!
//! High-throughput corporate finance event study engine implemented in pure base Rust
//! (`std` only, zero external crates, strict IEEE-754 `f64` numerical stability).
//!
//! ## Core Methodology
//! - **Normal-Return Benchmarks (`ols`):** Market Model, Fama-French 3/5/6-Factor,
//!   Carhart 4-Factor, Constant Mean Return, Market-Adjusted, and Custom `p`-Factor OLS
//!   via column-pivoted Householder QR factorization.
//! - **Abnormal Returns (`returns`):** `AR`, `CAR`, `AAR`, `CAAR`, `SAR`, `SCAR`
//!   (exact multi-period forecast-error covariance and Patell cumulative SAR), and
//!   Buy-and-Hold Abnormal Returns (`BHAR`).
//! - **Parametric Tests (`tests_parametric`):** Cross-Sectional `t`, Brown-Warner CDA `t`,
//!   Patell (1976) `Z`, Boehmer-Musumeci-Poulsen (1991, BMP) `t`, Kolari-Pynnonen (2010, RFS)
//!   exact residual correlation adjustment (`t_KP-BMP`, `Z_KP-Patell`), and Lyon-Barber-Tsai
//!   (1999) skewness-adjusted & bootstrapped BHAR `t`.
//! - **Non-Parametric Tests (`tests_nonparametric`):** Corrado (1989) / Corrado-Zivney (1992)
//!   rank test with exact mid-ranks and Cowan (1992) generalized sign test.
//! - **Calendar-Time Portfolio Alpha (`calendar_time`):** Equal- and Value-Weighted calendar
//!   portfolios with OLS/WLS factor regressions and Newey-West (1987) HAC standard errors.
//!
//! See `docs/MATH_SPEC.md` for complete equations, degrees-of-freedom conventions, edge cases,
//! and academic references.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod calendar_time;
pub mod engine;
pub mod error;
pub mod io;
pub mod linalg;
pub mod ols;
pub mod returns;
pub mod rng;
pub mod stats;
pub mod tests_nonparametric;
pub mod tests_parametric;
pub mod types;

pub use calendar_time::{
    run_calendar_time_alpha, CalendarTimeConfig, CalendarTimePeriod, CalendarTimeResult,
};
pub use engine::{EventStudyEngine, EventStudyReport};
pub use error::{EventstudyError, Result};
pub use linalg::{Matrix, OlsSolution, QrDecomposition, WelfordStats};
pub use ols::EventEstimation;
pub use returns::{BharEventResult, BharSummary, DailyAggregate, EventReturnSeries};
pub use rng::{SplitMix64, Xoshiro256PlusPlus};
pub use tests_nonparametric::{CorradoRankResult, GeneralizedSignResult, NonParametricTestBattery};
pub use tests_parametric::{CorrelationMatrixSummary, DailyParametricTests, ParametricTestBattery};
pub use types::{
    BharBenchmark, CalendarTimeRegression, CovarianceEstimator, EstimationWindow, EventSpec,
    EventWindow, FactorModel, FactorPanel, KpOverlapWeighting, PatellScaling, PortfolioWeighting,
    ReturnPanel, ScarMethod, StudyConfig, TestStatistic,
};
