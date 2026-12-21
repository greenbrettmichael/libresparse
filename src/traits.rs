//! Core operator and preconditioner traits for iterative solvers.
//!
//! All traits in this module are object-safe (`dyn LinearOperator`, `dyn Preconditioner`,
//! `dyn RectangularOperator`) and depend only on public container types.

use cubecl::prelude::*;

use crate::dense::DenseMatrix;
use crate::error::Result;
use crate::types::{CsrMatrix, DeviceVec};

/// Square linear operator `y <- A * x` usable by iterative solvers.
pub trait LinearOperator<R: Runtime, F: Float> {
    /// Dimension `n` of the square `n x n` operator.
    fn nrows(&self) -> usize;

    /// Apply the operator: overwrite `y` with `A * x`.
    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()>;

    /// Internal fast-path hook allowing PCG to fuse `SpMV + dot` for [`CsrMatrix`] operators.
    #[doc(hidden)]
    fn as_csr(&self) -> Option<&CsrMatrix<R, F>> {
        None
    }
}

/// Preconditioner `z <- M^{-1} * r` usable by iterative solvers.
pub trait Preconditioner<R: Runtime, F: Float> {
    /// Apply the preconditioner: overwrite `z` with `M^{-1} * r`.
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()>;

    /// Internal fast-path hook allowing PCG to fuse `(x, r, z, rho)` updates for the identity
    /// preconditioner.
    #[doc(hidden)]
    fn is_identity(&self) -> bool {
        false
    }

    /// Internal fast-path hook allowing PCG to fuse `(x, r, z, rho)` updates for Jacobi
    /// preconditioners.
    #[doc(hidden)]
    fn jacobi_inv_diag(&self) -> Option<&DeviceVec<R, F>> {
        None
    }
}

/// Rectangular linear operator supporting both forward ($A x$) and transpose ($A^T y$) action.
pub trait RectangularOperator<R: Runtime, F: Float> {
    /// Number of rows `m` of `A`.
    fn nrows(&self) -> usize;

    /// Number of columns `n` of `A`.
    fn ncols(&self) -> usize;

    /// Forward action: overwrite `y` (length `m`) with `A * x` (length `n`).
    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()>;

    /// Transpose action: overwrite `y` (length `n`) with `A^T * x` (length `m`).
    fn apply_transpose(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()>;
}

/// Unified, object-safe interface for factorized direct linear solvers (`SparseCholesky`,
/// `SparseLdlt`, `DenseCholesky`, `DenseLu`).
///
/// Allows downstream optimization and simulation code to swap direct solver backends generically
/// (including via `&mut dyn DirectSolver<R, F>`) while keeping out-of-place solve semantics and
/// [`NotFactorized`](crate::LibreSparseError::NotFactorized) safety guarantees uniform.
pub trait DirectSolver<R: Runtime, F: Float> {
    /// Dimension `n` of the square `n x n` linear system.
    fn dim(&self) -> usize;

    /// Returns `true` if valid numeric factors are currently populated.
    fn is_factorized(&self) -> bool;

    /// Solve `A * x = b` for a single right-hand side `b`, writing the solution into `x`.
    fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()>;

    /// Solve `A * X = B` for multiple column-major right-hand sides `B`, writing the solution
    /// into `X`.
    fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()>;
}
