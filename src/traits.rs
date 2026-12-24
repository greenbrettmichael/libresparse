//! Core linear-operator, preconditioner, and direct-solver traits for solver composability.
//!
//! All traits in this module are object-safe (`dyn LinearOperator<R, F>`,
//! `dyn Preconditioner<R, F>`, `dyn RectangularOperator<R, F>`, `dyn DirectSolver<R, F>`)
//! and depend only on public GPU container types ([`DeviceVec`] and [`DenseMatrix`]).
//!
//! Implementing these traits allows callers to plug arbitrary GPU matrix formats (CSR, BSR,
//! VBSR, SELL-C-σ, Blocked-ELL, dense) as well as **matrix-free** operators (finite-element
//! stencils, Schur complements, shift-invert operators, Jacobian-vector products) directly
//! into `libresparse`'s Krylov solvers, eigensolvers, randomized factorizations, stochastic
//! trace estimators, and nonlinear optimization routines.

use cubecl::prelude::*;

use crate::dense::DenseMatrix;
use crate::error::{LibreSparseError, Result};
use crate::types::{CsrMatrix, DeviceVec};

/// Square linear operator `y ← A x` usable by iterative solvers, eigensolvers, and trace
/// estimators.
///
/// Commonly implemented by GPU matrix containers (`CsrMatrix`, `BsrMatrix`, `VbsrMatrix`,
/// `SellCsMatrix`, `BlockedEllMatrix`, `DenseMatrix`) and by matrix-free wrappers such as
/// Schur-complement operators, shifted operators, and PDE stencil evaluators. Passed into
/// Krylov solvers (`PcgSolver`, `GmresSolver`, `FgmresSolver`, `BiCgStabSolver`,
/// `MinresSolver`, `IdrsSolver`), sparse eigensolvers (`lanczos_eig`, `arnoldi_eig`,
/// `lobpcg_solve`), matrix-exponential actions (`expmv`), and trace estimators
/// (`hutchpp_trace`, `xtrace`).
pub trait LinearOperator<R: Runtime, F: Float> {
    /// Returns the dimension `n` of the square `n × n` linear operator.
    fn nrows(&self) -> usize;

    /// Apply the operator to a single device vector, overwriting `y` with `A x`.
    ///
    /// Callers must pass distinct device buffers for `x` and `y` unless a concrete
    /// implementation explicitly supports in-place aliasing.
    ///
    /// # Parameters
    /// - `self`: Operator representing `A` of dimension `n × n`.
    /// - `client`: CubeCL [`ComputeClient`] used to enqueue GPU kernels.
    /// - `x`: Input [`DeviceVec`] of length `n` residing in device memory.
    /// - `y`: Output [`DeviceVec`] of length `n` in device memory, overwritten with `A x`.
    ///
    /// # Returns
    /// `Ok(())` after enqueuing the GPU operator action.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `x.len() != self.nrows()` or
    /// `y.len() != self.nrows()`, or another [`LibreSparseError`] variant if an underlying
    /// kernel or device operation fails.
    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()>;

    /// Apply the operator to a column-major block of vectors, overwriting `y` with `A X`.
    ///
    /// The default implementation iterates over columns of `x`, copying each column into a
    /// temporary [`DeviceVec`], invoking [`LinearOperator::apply`], and writing the result
    /// back into `y` entirely on device. Matrix containers (`CsrMatrix`, `BsrMatrix`,
    /// `DenseMatrix`, etc.) override this method with BLAS-3 `SpMM` or `GEMM` kernels for
    /// higher arithmetic intensity in block Krylov, LOBPCG, randomized SVD, and Hutch++
    /// workloads.
    ///
    /// # Parameters
    /// - `self`: Operator representing `A` of dimension `n × n`.
    /// - `client`: CubeCL [`ComputeClient`] used to enqueue GPU kernels.
    /// - `x`: Input column-major [`DenseMatrix`] of shape `n × k` in device memory.
    /// - `y`: Output column-major [`DenseMatrix`] of shape `n × k` in device memory,
    ///   overwritten with `A X`.
    ///
    /// # Returns
    /// `Ok(())` after enqueuing the block operator action (a no-op when `n == 0` or `k == 0`).
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `x.nrows() != self.nrows()`,
    ///   `y.nrows() != self.nrows()`, or `y.ncols() != x.ncols()`.
    /// - Any error propagated by [`LinearOperator::apply`].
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

/// Linear preconditioner `z ← M⁻¹ r` usable by iterative solvers and preconditioned
/// eigensolvers.
///
/// Commonly implemented by `IdentityPreconditioner`, `JacobiPreconditioner`,
/// `BlockJacobiPreconditioner`, incomplete factorizations (`Ic0Preconditioner`,
/// `Ilu0Preconditioner`, `ParIc0Preconditioner`, `ParIlu0Preconditioner`, `IckPreconditioner`,
/// `IlukPreconditioner`, `IlutPreconditioner`), sparse approximate inverses
/// (`SpaiPreconditioner`, `AinvPreconditioner`), algebraic multigrid (`AmgPreconditioner`),
/// overlapping domain decomposition (`AdditiveSchwarzPreconditioner`), and randomized
/// `NystromPreconditioner`.
pub trait Preconditioner<R: Runtime, F: Float> {
    /// Apply the preconditioner to a single residual vector, overwriting `z` with `M⁻¹ r`.
    ///
    /// Callers must pass distinct device buffers for `r` and `z`.
    ///
    /// # Parameters
    /// - `self`: Preconditioner representing `M⁻¹`.
    /// - `client`: CubeCL [`ComputeClient`] used to enqueue GPU kernels.
    /// - `r`: Input residual [`DeviceVec`] of length `n` in device memory.
    /// - `z`: Output preconditioned [`DeviceVec`] of length `n` in device memory, overwritten
    ///   with `M⁻¹ r`.
    ///
    /// # Returns
    /// `Ok(())` after enqueuing the preconditioner application.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `r` or `z` does not match the
    /// preconditioner's dimension, or another [`LibreSparseError`] variant if an internal
    /// solve or device kernel fails.
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()>;

    /// Apply the preconditioner to a column-major block of vectors, overwriting `z` with
    /// `M⁻¹ R`.
    ///
    /// The default implementation applies [`Preconditioner::apply`] column-by-column on
    /// device. Preconditioners with native multi-RHS kernels (such as `SpSM`, batched
    /// diagonal scaling, or matrix-product approximate inverses) may override this method for
    /// higher throughput in block solvers like LOBPCG.
    ///
    /// # Parameters
    /// - `self`: Preconditioner representing `M⁻¹`.
    /// - `client`: CubeCL [`ComputeClient`] used to enqueue GPU kernels.
    /// - `r`: Input column-major [`DenseMatrix`] of shape `n × k` in device memory.
    /// - `z`: Output column-major [`DenseMatrix`] of shape `n × k` in device memory,
    ///   overwritten with `M⁻¹ R`.
    ///
    /// # Returns
    /// `Ok(())` after enqueuing the block preconditioner application (a no-op when `n == 0`
    /// or `k == 0`).
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `z.nrows() != r.nrows()` or
    ///   `z.ncols() != r.ncols()`.
    /// - Any error propagated by [`Preconditioner::apply`].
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

/// Rectangular linear operator supporting both forward (`y ← A x`) and transpose (`y ← Aᵀ x`)
/// actions.
///
/// Commonly implemented by rectangular sparse or dense matrices (such as `CsrTransposePair`,
/// `DenseMatrix`, or matrix-free Jacobian operators) for least-squares Krylov solvers
/// (`CgnrSolver`, `LsqrSolver`, `LsmrSolver`) and randomized truncated SVD (`rsvd_operator`).
pub trait RectangularOperator<R: Runtime, F: Float> {
    /// Returns the number of rows `m` of `A` (output dimension of [`Self::apply`] and input
    /// dimension of [`Self::apply_transpose`]).
    fn nrows(&self) -> usize;

    /// Returns the number of columns `n` of `A` (input dimension of [`Self::apply`] and output
    /// dimension of [`Self::apply_transpose`]).
    fn ncols(&self) -> usize;

    /// Forward action: overwrite `y` (length `m`) with `A x` (where `x` has length `n`).
    ///
    /// # Parameters
    /// - `self`: Rectangular operator `A` of shape `m × n`.
    /// - `client`: CubeCL [`ComputeClient`] used to enqueue GPU kernels.
    /// - `x`: Input [`DeviceVec`] of length `n` in device memory.
    /// - `y`: Output [`DeviceVec`] of length `m` in device memory, overwritten with `A x`.
    ///
    /// # Returns
    /// `Ok(())` after enqueuing the forward operator action.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `x.len() != self.ncols()` or
    /// `y.len() != self.nrows()`, or another [`LibreSparseError`] variant on device failure.
    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()>;

    /// Transpose action: overwrite `y` (length `n`) with `Aᵀ x` (where `x` has length `m`).
    ///
    /// # Parameters
    /// - `self`: Rectangular operator `A` of shape `m × n`.
    /// - `client`: CubeCL [`ComputeClient`] used to enqueue GPU kernels.
    /// - `x`: Input [`DeviceVec`] of length `m` in device memory.
    /// - `y`: Output [`DeviceVec`] of length `n` in device memory, overwritten with `Aᵀ x`.
    ///
    /// # Returns
    /// `Ok(())` after enqueuing the transpose operator action.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `x.len() != self.nrows()` or
    /// `y.len() != self.ncols()`, or another [`LibreSparseError`] variant on device failure.
    fn apply_transpose(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()>;

    /// Forward block action: overwrite `y` (`m × k`) with `A X` (`X` is `n × k`).
    ///
    /// The default implementation applies [`RectangularOperator::apply`] column-by-column on
    /// device; matrix containers override this with BLAS-3 `SpMM` / `GEMM` for higher
    /// throughput in randomized range finding and multi-RHS solves.
    ///
    /// # Parameters
    /// - `self`: Rectangular operator `A` of shape `m × n`.
    /// - `client`: CubeCL [`ComputeClient`] used to enqueue GPU kernels.
    /// - `x`: Input column-major [`DenseMatrix`] of shape `n × k` in device memory.
    /// - `y`: Output column-major [`DenseMatrix`] of shape `m × k` in device memory,
    ///   overwritten with `A X`.
    ///
    /// # Returns
    /// `Ok(())` after enqueuing the forward block action (a no-op when `m == 0` or `k == 0`).
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `x.nrows() != self.ncols()`,
    ///   `y.nrows() != self.nrows()`, or `y.ncols() != x.ncols()`.
    /// - Any error propagated by [`RectangularOperator::apply`].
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

    /// Transpose block action: overwrite `y` (`n × k`) with `Aᵀ X` (`X` is `m × k`).
    ///
    /// The default implementation applies [`RectangularOperator::apply_transpose`]
    /// column-by-column on device; matrix containers override this with BLAS-3 `SpMM` / `GEMM`.
    ///
    /// # Parameters
    /// - `self`: Rectangular operator `A` of shape `m × n`.
    /// - `client`: CubeCL [`ComputeClient`] used to enqueue GPU kernels.
    /// - `x`: Input column-major [`DenseMatrix`] of shape `m × k` in device memory.
    /// - `y`: Output column-major [`DenseMatrix`] of shape `n × k` in device memory,
    ///   overwritten with `Aᵀ X`.
    ///
    /// # Returns
    /// `Ok(())` after enqueuing the transpose block action (a no-op when `n == 0` or `k == 0`).
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `x.nrows() != self.nrows()`,
    ///   `y.nrows() != self.ncols()`, or `y.ncols() != x.ncols()`.
    /// - Any error propagated by [`RectangularOperator::apply_transpose`].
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
/// `SparseLdlt`, `SparseLu`, `DenseCholesky`, `DenseLdlt`, `DenseLu`, etc.).
///
/// Commonly used by optimization loops, nonlinear Newton/LM solvers, time-stepping
/// integrators, and shift-invert eigensolvers to swap between sparse and dense direct
/// factorization backends generically (including via `&mut dyn DirectSolver<R, F>`) while
/// maintaining uniform out-of-place solve semantics and
/// [`LibreSparseError::NotFactorized`] safety guarantees.
pub trait DirectSolver<R: Runtime, F: Float> {
    /// Returns the dimension `n` of the square `n × n` linear system.
    fn dim(&self) -> usize;

    /// Returns `true` if valid numeric factors are currently populated and ready for
    /// [`Self::solve`] / [`Self::solve_mat`].
    fn is_factorized(&self) -> bool;

    /// Solve `A x = b` for a single right-hand side `b`, writing the solution into `x`.
    ///
    /// Leaves `b` unmodified; uses `&mut self` so implementations can reuse internal device
    /// permutation/solve scratch buffers without reallocating between solves.
    ///
    /// # Parameters
    /// - `self`: Factorized direct solver holding valid numeric factors for `A`.
    /// - `client`: CubeCL [`ComputeClient`] used to enqueue GPU solve kernels.
    /// - `b`: Right-hand side [`DeviceVec`] of length `self.dim()` in device memory.
    /// - `x`: Output solution [`DeviceVec`] of length `self.dim()` in device memory.
    ///
    /// # Returns
    /// `Ok(())` after writing the solution `x` on device.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::is_factorized`] is `false`.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != self.dim()` or
    ///   `x.len() != self.dim()`.
    /// - [`LibreSparseError::SingularMatrix`] or [`LibreSparseError::DeviceError`] if the
    ///   triangular solve encounters a zero pivot or device failure.
    fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()>;

    /// Solve `A X = B` for multiple column-major right-hand sides `B`, writing the solution
    /// into `X`.
    ///
    /// Leaves `B` unmodified; uses `&mut self` to reuse internal workspace allocations across
    /// repeated multi-RHS solves.
    ///
    /// # Parameters
    /// - `self`: Factorized direct solver holding valid numeric factors for `A`.
    /// - `client`: CubeCL [`ComputeClient`] used to enqueue GPU solve kernels.
    /// - `b`: Right-hand side column-major [`DenseMatrix`] of shape `n × k` in device memory.
    /// - `x`: Output solution column-major [`DenseMatrix`] of shape `n × k` in device memory.
    ///
    /// # Returns
    /// `Ok(())` after writing the solution matrix `X` on device.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if [`Self::is_factorized`] is `false`.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != self.dim()`,
    ///   `x.nrows() != self.dim()`, or `x.ncols() != b.ncols()`.
    /// - [`LibreSparseError::SingularMatrix`] or [`LibreSparseError::DeviceError`] if the
    ///   triangular solve encounters a zero pivot or device failure.
    fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()>;
}
