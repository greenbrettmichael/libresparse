//! Error types and result alias for `libresparse`.
//!
//! All fallible operations in `libresparse` return [`Result`], which uses
//! [`LibreSparseError`] as its error type. Structural and shape checks fail eagerly on the
//! host before launching GPU kernels; numerical breakdowns (such as non-positive pivots during
//! Cholesky factorization or zero pivots during LU factorization) follow LAPACK's 1-based
//! `info > 0` pivot indexing convention.

use thiserror::Error;

/// Unified error type returned by fallible `libresparse` operations.
///
/// Commonly matched by callers to distinguish structural input mistakes
/// ([`DimensionMismatch`](Self::DimensionMismatch), [`InvalidCsr`](Self::InvalidCsr),
/// [`InvalidMatrix`](Self::InvalidMatrix), [`InvalidConfig`](Self::InvalidConfig)),
/// factorization/solver preconditions ([`NotFactorized`](Self::NotFactorized),
/// [`NotPositiveDefinite`](Self::NotPositiveDefinite),
/// [`SingularMatrix`](Self::SingularMatrix)), iterative solver termination issues
/// ([`NumericalBreakdown`](Self::NumericalBreakdown), [`NonConvergence`](Self::NonConvergence)),
/// and GPU runtime or transfer failures ([`DeviceError`](Self::DeviceError)).
///
/// Marked `#[non_exhaustive]` so additional failure modes can be introduced without breaking
/// downstream `match` expressions.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum LibreSparseError {
    /// Vector, matrix, or submatrix dimensions do not satisfy the operation's shape contract.
    #[error("dimension mismatch in {context}: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Short static identifier naming the operation and mismatched dimension.
        context: &'static str,
        /// Required length, row/column count, or total element count.
        expected: usize,
        /// Actual length, row/column count, or total element count supplied by the caller.
        actual: usize,
    },

    /// Sparse CSR, CSC, BSR, or COO arrays failed structural validation (e.g., non-monotonic
    /// `row_ptr`, out-of-range column indices, length mismatch, or 32-bit index overflow).
    #[error("invalid CSR matrix: {0}")]
    InvalidCsr(String),

    /// Solver, preconditioner, ordering, or file-format configuration is invalid (e.g.,
    /// negative tolerance, zero restart length, or malformed Matrix Market input).
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    /// Operation requires at least one row, column, or element, but received an empty input.
    ///
    /// Carries a static identifier naming the rejecting operation.
    #[error("empty input for {0}")]
    EmptyInput(&'static str),

    /// A direct solver's `solve` or `solve_mat` method was invoked before a valid numeric
    /// factorization succeeded (or after a failed factorization invalidated the factors).
    ///
    /// Carries a static identifier naming the solver method that was called.
    #[error("{0} called before a successful numeric factorization")]
    NotFactorized(&'static str),

    /// Numerical breakdown encountered during iterative or algorithmic execution (e.g.,
    /// non-positive curvature `pᵀ A p ≤ 0` in PCG, zero diagonal pivot, or `NaN`/`Inf`).
    #[error("numerical breakdown at iteration {iteration}: {reason}")]
    NumericalBreakdown {
        /// 0-based or 1-based iteration index at which the breakdown was detected.
        iteration: usize,
        /// Human-readable description of the numerical failure.
        reason: String,
    },

    /// Iterative solver or matrix-function routine failed to reach the target tolerance within
    /// the configured iteration limit.
    #[error(
        "solver did not converge within {iterations} iterations (residual norm = {residual_norm:e})"
    )]
    NonConvergence {
        /// Total number of iterations executed before aborting.
        iterations: usize,
        /// Final relative or absolute residual norm observed at termination.
        residual_norm: f64,
    },

    /// Dense or batched matrix failed structural validation (e.g., leading dimension `ld < nrows`
    /// or dimension overflow).
    #[error("invalid dense matrix: {0}")]
    InvalidMatrix(String),

    /// Symmetric or Hermitian matrix is not positive definite (detected during Cholesky
    /// factorization `A = L Lᵀ` or `A = Uᵀ U`).
    #[error("matrix is not positive definite (leading minor of order {pivot} is not positive)")]
    NotPositiveDefinite {
        /// 1-based index of the first non-positive pivot (matching LAPACK `info > 0`).
        pivot: usize,
    },

    /// One or more matrices in a batched Cholesky factorization are not positive definite.
    #[error(
        "batch matrix {batch} is not positive definite (leading minor of order {pivot} is not positive)"
    )]
    BatchedNotPositiveDefinite {
        /// 0-based index of the first failing matrix in the batch.
        batch: usize,
        /// 1-based index of the first non-positive pivot (matching LAPACK `info > 0`).
        pivot: usize,
    },

    /// Matrix is numerically or structurally singular (e.g., exact zero pivot encountered during
    /// LU, LDLᵀ, or triangular solve).
    #[error("matrix is singular (zero pivot at 1-based column {pivot})")]
    SingularMatrix {
        /// 1-based index of the first zero pivot (matching LAPACK `info > 0`).
        pivot: usize,
    },

    /// Requested scalar precision (such as `f64` or `Complex<f64>`) or hardware feature is not
    /// supported by the active GPU device or backend (e.g., Vulkan adapters without
    /// `shaderFloat64`, Apple Metal, or WebGPU/WGSL).
    #[error("unsupported precision on device: {0}")]
    UnsupportedPrecision(String),

    /// Underlying GPU runtime execution, synchronization, host-device transfer, or external
    /// CUDA/WGPU/Vulkan driver interoperability failure.
    #[error("device error: {0}")]
    DeviceError(String),
}

/// Convenience result alias for `libresparse` operations, equivalent to
/// `core::result::Result<T, LibreSparseError>`.
pub type Result<T> = core::result::Result<T, LibreSparseError>;
