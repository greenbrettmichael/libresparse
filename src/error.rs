//! Error types for `libresparse`.

use thiserror::Error;

/// Error type returned by `libresparse` operations.
#[derive(Debug, Error)]
pub enum LibreSparseError {
    /// Vector or matrix dimensions do not match the operation's requirements.
    #[error("dimension mismatch in {context}: expected {expected}, got {actual}")]
    DimensionMismatch {
        context: &'static str,
        expected: usize,
        actual: usize,
    },

    /// CSR matrix arrays failed structural validation.
    #[error("invalid CSR matrix: {0}")]
    InvalidCsr(String),

    /// Solver or preconditioner configuration is invalid.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    /// Operation does not accept an empty vector or matrix.
    #[error("empty input for {0}")]
    EmptyInput(&'static str),

    /// Numerical breakdown (e.g. non-positive curvature, NaN/Inf, or zero diagonal).
    #[error("numerical breakdown at iteration {iteration}: {reason}")]
    NumericalBreakdown { iteration: usize, reason: String },

    /// Iterative solver failed to converge within the iteration limit.
    #[error("solver did not converge within {iterations} iterations (residual norm = {residual_norm:e})")]
    NonConvergence {
        iterations: usize,
        residual_norm: f64,
    },

    /// Dense matrix failed structural or leading-dimension validation.
    #[error("invalid dense matrix: {0}")]
    InvalidMatrix(String),

    /// Symmetric matrix is not positive definite (detected during Cholesky factorization).
    #[error("matrix is not positive definite (leading minor of order {pivot} is not positive)")]
    NotPositiveDefinite {
        /// 1-based index of the first non-positive pivot (matching LAPACK `info > 0`).
        pivot: usize,
    },

    /// Backend device execution or host/device transfer failure.
    #[error("device error: {0}")]
    DeviceError(String),
}

/// Convenient result alias for `libresparse`.
pub type Result<T> = core::result::Result<T, LibreSparseError>;
