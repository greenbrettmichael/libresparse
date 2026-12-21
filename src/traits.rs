//! Core operator and preconditioner traits for iterative solvers.
//!
//! All traits in this module are object-safe (`dyn LinearOperator`, `dyn Preconditioner`,
//! `dyn RectangularOperator`) and depend only on public container types.

use cubecl::prelude::*;

use crate::dense::DenseMatrix;
use crate::error::{LibreSparseError, Result};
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

    /// Apply the operator to a block of column vectors: overwrite `y` with `A * x`.
    ///
    /// The default implementation applies [`LinearOperator::apply`] column-by-column on device.
    /// Matrix containers (`CsrMatrix`, `BsrMatrix`, `DenseMatrix`) override this with BLAS-3
    /// `SpMM` / `GEMM`.
    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        x: &DenseMatrix<R, F>,
        y: &mut DenseMatrix<R, F>,
    ) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
        let n = self.nrows();
        if x.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LinearOperator::apply_mat (x.nrows)",
                expected: n,
                actual: x.nrows(),
            });
        }
        if y.nrows() != n || y.ncols() != x.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LinearOperator::apply_mat (y shape)",
                expected: n * x.ncols(),
                actual: y.nrows() * y.ncols(),
            });
        }
        if n == 0 || x.ncols() == 0 {
            return Ok(());
        }
        let mut x_col = DeviceVec::<R, F>::uninit(client, n);
        let mut y_col = DeviceVec::<R, F>::uninit(client, n);
        for j in 0..x.ncols() {
            x.copy_col_to_vec(client, j, &mut x_col)?;
            self.apply(client, &x_col, &mut y_col)?;
            y.copy_vec_to_col(client, j, &y_col)?;
        }
        Ok(())
    }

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

    /// Apply the preconditioner to a block of column vectors: overwrite `z` with `M^{-1} * r`.
    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        r: &DenseMatrix<R, F>,
        z: &mut DenseMatrix<R, F>,
    ) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
        if z.nrows() != r.nrows() || z.ncols() != r.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "Preconditioner::apply_mat (z shape)",
                expected: r.nrows() * r.ncols(),
                actual: z.nrows() * z.ncols(),
            });
        }
        if r.nrows() == 0 || r.ncols() == 0 {
            return Ok(());
        }
        let mut r_col = DeviceVec::<R, F>::uninit(client, r.nrows());
        let mut z_col = DeviceVec::<R, F>::uninit(client, r.nrows());
        for j in 0..r.ncols() {
            r.copy_col_to_vec(client, j, &mut r_col)?;
            self.apply(client, &r_col, &mut z_col)?;
            z.copy_vec_to_col(client, j, &z_col)?;
        }
        Ok(())
    }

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

    /// Forward block action: overwrite `y` (`m x k`) with `A * x` (`n x k`).
    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        x: &DenseMatrix<R, F>,
        y: &mut DenseMatrix<R, F>,
    ) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
        if x.nrows() != self.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "RectangularOperator::apply_mat (x.nrows)",
                expected: self.ncols(),
                actual: x.nrows(),
            });
        }
        if y.nrows() != self.nrows() || y.ncols() != x.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "RectangularOperator::apply_mat (y shape)",
                expected: self.nrows() * x.ncols(),
                actual: y.nrows() * y.ncols(),
            });
        }
        if self.nrows() == 0 || x.ncols() == 0 {
            return Ok(());
        }
        let mut x_col = DeviceVec::<R, F>::uninit(client, self.ncols());
        let mut y_col = DeviceVec::<R, F>::uninit(client, self.nrows());
        for j in 0..x.ncols() {
            x.copy_col_to_vec(client, j, &mut x_col)?;
            self.apply(client, &x_col, &mut y_col)?;
            y.copy_vec_to_col(client, j, &y_col)?;
        }
        Ok(())
    }

    /// Transpose block action: overwrite `y` (`n x k`) with `A^T * x` (`m x k`).
    fn apply_transpose_mat(
        &self,
        client: &ComputeClient<R>,
        x: &DenseMatrix<R, F>,
        y: &mut DenseMatrix<R, F>,
    ) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
        if x.nrows() != self.nrows() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "RectangularOperator::apply_transpose_mat (x.nrows)",
                expected: self.nrows(),
                actual: x.nrows(),
            });
        }
        if y.nrows() != self.ncols() || y.ncols() != x.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "RectangularOperator::apply_transpose_mat (y shape)",
                expected: self.ncols() * x.ncols(),
                actual: y.nrows() * y.ncols(),
            });
        }
        if self.ncols() == 0 || x.ncols() == 0 {
            return Ok(());
        }
        let mut x_col = DeviceVec::<R, F>::uninit(client, self.nrows());
        let mut y_col = DeviceVec::<R, F>::uninit(client, self.ncols());
        for j in 0..x.ncols() {
            x.copy_col_to_vec(client, j, &mut x_col)?;
            self.apply_transpose(client, &x_col, &mut y_col)?;
            y.copy_vec_to_col(client, j, &y_col)?;
        }
        Ok(())
    }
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
