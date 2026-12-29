//! Error types and checked result alias for `eventstudy-core`.

use std::fmt;

/// Convenience result alias for all fallible operations in `eventstudy-core`.
pub type Result<T> = std::result::Result<T, EventstudyError>;

/// Structured error variants covering validation, numerical stability, and I/O.
#[derive(Debug)]
pub enum EventstudyError {
    /// Invalid study configuration or window specification (for example,
    /// overlapping estimation and event windows).
    InvalidWindowSpec {
        /// Human-readable description of the violated invariant.
        message: String,
    },
    /// Dimension mismatch between matrices, vectors, or panels.
    DimensionMismatch {
        /// Expected dimension or shape description.
        expected: String,
        /// Observed dimension or shape description.
        actual: String,
    },
    /// Index out of bounds for a security, calendar day, or matrix element.
    IndexOutOfBounds {
        /// Name of the indexed entity (e.g. `security_idx`, `event_day_idx`).
        entity: &'static str,
        /// Requested index.
        index: usize,
        /// Valid upper bound (exclusive).
        len: usize,
    },
    /// Insufficient valid observations for regression or aggregation.
    InsufficientObservations {
        /// Context or event identifier.
        context: String,
        /// Observed count of finite observations.
        found: usize,
        /// Minimum count required by the estimator.
        required: usize,
    },
    /// Insufficient residual degrees of freedom (e.g. `M_i - K <= 2` for Patell).
    InsufficientDegreesOfFreedom {
        /// Context or event identifier.
        context: String,
        /// Observed degrees of freedom `M_i - K`.
        dof: isize,
        /// Minimum degrees of freedom required.
        required: isize,
    },
    /// Insufficient number of events for cross-sectional inference (`N < 2`).
    InsufficientEvents {
        /// Observed valid event count.
        found: usize,
        /// Minimum required event count.
        required: usize,
    },
    /// Event window contains zero valid non-missing observations.
    EmptyEventWindow {
        /// Identifier of the affected event.
        event_id: String,
    },
    /// Rank-deficient or severely ill-conditioned OLS design matrix.
    SingularDesignMatrix {
        /// Context or event identifier.
        context: String,
        /// Estimated reciprocal condition ratio or minimum diagonal magnitude.
        min_pivot: f64,
        /// Numerical tolerance threshold used to reject rank deficiency.
        tolerance: f64,
    },
    /// Zero or non-positive variance encountered where a strictly positive
    /// scale is required (e.g., standardization, BMP, Corrado, Cowan, or KP).
    DegenerateVariance {
        /// Name of the statistic or estimator encountering zero variance.
        context: String,
        /// Computed variance or scale value.
        value: f64,
    },
    /// Invalid negative or non-finite variance factor (e.g., `1 + (N - 1) * r_bar <= 0`
    /// in Kolari-Pynnonen under non-PSD partial overlap).
    InvalidVariance {
        /// Context describing the affected statistic.
        context: String,
        /// Invalid variance expression value.
        value: f64,
    },
    /// Non-finite (`NaN` or infinite) numerical input where finite `f64` is required.
    NonFiniteInput {
        /// Field or routine rejecting the value.
        context: String,
    },
    /// Required factor series missing from [`crate::types::FactorPanel`] for the
    /// requested [`crate::types::FactorModel`].
    MissingFactorSeries {
        /// Name of the missing factor column (e.g. `SMB`, `HML`, `RMW`, `CMA`, `UMD`, `RF`).
        factor_name: &'static str,
    },
    /// Invalid numerical parameter (e.g., out-of-range probability or non-positive weight).
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Description of the invalid value or domain constraint.
        message: String,
    },
    /// Convergence failure in an iterative numerical routine (e.g., continued fraction).
    ConvergenceFailure {
        /// Routine name.
        routine: &'static str,
        /// Number of iterations attempted.
        iterations: usize,
    },
    /// Malformed CSV, JSON, or date input during parsing.
    ParseError {
        /// Line number (1-indexed) if applicable.
        line: Option<usize>,
        /// Description of the parse failure.
        message: String,
    },
    /// Underlying filesystem or stream I/O error.
    Io(std::io::Error),
    /// Placeholder error for Stage 2 kernel routines not yet implemented in Stage 1.
    NotImplemented {
        /// Name of the routine scheduled for Stage 2 implementation.
        routine: &'static str,
    },
}

impl fmt::Display for EventstudyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWindowSpec { message } => {
                write!(f, "invalid window specification: {message}")
            }
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::IndexOutOfBounds { entity, index, len } => {
                write!(f, "{entity} index {index} out of bounds for length {len}")
            }
            Self::InsufficientObservations {
                context,
                found,
                required,
            } => write!(
                f,
                "insufficient observations in {context}: found {found}, required at least {required}"
            ),
            Self::InsufficientDegreesOfFreedom {
                context,
                dof,
                required,
            } => write!(
                f,
                "insufficient degrees of freedom in {context}: found {dof}, required at least {required}"
            ),
            Self::InsufficientEvents { found, required } => write!(
                f,
                "insufficient events: found {found}, required at least {required}"
            ),
            Self::EmptyEventWindow { event_id } => {
                write!(f, "event '{event_id}' has zero valid observations in event window")
            }
            Self::SingularDesignMatrix {
                context,
                min_pivot,
                tolerance,
            } => write!(
                f,
                "singular or ill-conditioned design matrix in {context} (min pivot {min_pivot:.3e} <= tol {tolerance:.3e})"
            ),
            Self::DegenerateVariance { context, value } => {
                write!(f, "degenerate variance in {context}: {value:.6e}")
            }
            Self::InvalidVariance { context, value } => {
                write!(f, "invalid variance factor in {context}: {value:.6e}")
            }
            Self::NonFiniteInput { context } => {
                write!(f, "non-finite floating-point value in {context}")
            }
            Self::MissingFactorSeries { factor_name } => {
                write!(f, "missing required factor series '{factor_name}' in FactorPanel")
            }
            Self::InvalidParameter { name, message } => {
                write!(f, "invalid parameter '{name}': {message}")
            }
            Self::ConvergenceFailure {
                routine,
                iterations,
            } => write!(
                f,
                "numerical routine '{routine}' failed to converge after {iterations} iterations"
            ),
            Self::ParseError { line, message } => match line {
                Some(ln) => write!(f, "parse error at line {ln}: {message}"),
                None => write!(f, "parse error: {message}"),
            },
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::NotImplemented { routine } => {
                write!(f, "routine '{routine}' is scaffolded for Stage 2 implementation")
            }
        }
    }
}

impl std::error::Error for EventstudyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for EventstudyError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}
