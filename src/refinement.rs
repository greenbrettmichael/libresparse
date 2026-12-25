//! Mixed-precision (`f32` factorization + `f64` residual correction) iterative refinement
//! for dense and sparse linear systems.
//!
//! # Overview
//!
//! Performing the dominant `O(n³)` dense or multifrontal sparse factorization in single
//! precision (`f32`) and refining the solution using double-precision (`f64`) residual
//! evaluations (`r = b - A x`) recovers full `f64` accuracy while exploiting consumer and
//! datacenter GPUs' much higher FP32 throughput and halved factor memory bandwidth (similar
//! to Ceres Solver's `use_mixed_precision_solves` and MAGMA/cuSOLVER mixed-precision
//! solvers).
//!
//! Two families of refinement are provided:
//! - **Classical stationary iterative refinement** (`f32` triangular solve on `f64` residual,
//!   accumulated into `x` in `f64`): [`mixed_precision_dense_cholesky_solve`],
//!   [`mixed_precision_dense_lu_solve`], [`mixed_precision_sparse_cholesky_refine`],
//!   [`mixed_precision_sparse_cholesky_solve`], [`mixed_precision_sparse_ldlt_refine`],
//!   [`mixed_precision_sparse_ldlt_solve`], [`mixed_precision_sparse_lu_refine`], and
//!   [`mixed_precision_sparse_lu_solve`]. Converges rapidly when `κ(A) ≲ 10⁷`.
//! - **GMRES-based iterative refinement (GMRES-IR)** (Carson & Higham, 2017, 2018):
//!   [`mixed_precision_gmres_ir_refine`], using any `f32` [`DirectSolver`] as a right
//!   preconditioner inside `f64` Flexible GMRES. Extends reliable convergence to much worse-
//!   conditioned systems (`κ(A)` up to `~10¹¹`).
//!
//! # References
//!
//! - Carson, E., & Higham, N. J. (2017). A new analysis of iterative refinement and its
//!   application to accurate solution of ill-conditioned sparse linear systems. *SIAM J.
//!   Sci. Comput.*, 39(6), A2834–A2856.
//! - Carson, E., & Higham, N. J. (2018). Accelerating the solution of linear systems by
//!   iterative refinement in three precisions. *SIAM J. Sci. Comput.*, 40(2), A817–A847.
//! - Buttari, A., Dongarra, J., Langou, J., Langou, J., Luszczek, P., & Kurzak, J. (2007).
//!   Mixed precision iterative refinement techniques for the solution of dense linear
//!   systems. *Int. J. High Perform. Comput. Appl.*, 21(4), 457–466.
//! - Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.),
//!   Chapter 12. SIAM.

use std::cell::RefCell;

use cubecl::prelude::*;

use crate::blas1::{cast_vec_into, nrm2};
use crate::blas2::gemv;
use crate::cholesky::{potrf, potrs_vec};
use crate::dense::{DenseMatrix, cast_dense};
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::krylov::GmresConfig;
use crate::krylov_ext::fgmres_solve;
use crate::lu::{getrf, getrs_vec};
use crate::sparse_cholesky::SparseCholesky;
use crate::sparse_ldlt::SparseLdlt;
use crate::sparse_lu::SparseLu;
use crate::spmv::csr_spmv;
use crate::traits::{DirectSolver, LinearOperator, Preconditioner};
use crate::types::{CsrMatrix, DeviceVec, csr_cast_values, launch_config_1d};

/// Stopping criteria and iteration budget for mixed-precision iterative refinement.
///
/// Passed to all `mixed_precision_*` solvers and refinement routines in this module.
/// Refinement terminates as soon as the `f64` Euclidean residual norm satisfies
/// `||b - A x||_2 <= max(atol, rtol * ||b||_2)` or `max_iters` correction steps have been
/// executed.
///
/// Defaults (`RefinementConfig::default()`): `max_iters = 10`, `rtol = 1e-12`, `atol = 0.0`.
#[derive(Debug, Clone, Copy)]
pub struct RefinementConfig {
    /// Maximum number of correction steps after the initial `f32` solve (for classical IR,
    /// typically 2–5 steps suffice on well-conditioned problems; for [`mixed_precision_gmres_ir_refine`],
    /// controls the maximum FGMRES iterations).
    pub max_iters: usize,
    /// Target relative residual tolerance in `f64`: convergence requires
    /// `||b - A x||_2 <= max(atol, rtol * ||b||_2)`.
    pub rtol: f64,
    /// Absolute residual tolerance floor in `f64` (useful when `||b||_2` is zero or very small).
    pub atol: f64,
}

impl Default for RefinementConfig {
    fn default() -> Self {
        Self {
            max_iters: 10,
            rtol: 1e-12,
            atol: 0.0,
        }
    }
}

/// Diagnostic convergence summary returned by mixed-precision iterative refinement routines.
///
/// Reports the number of refinement iterations performed, final absolute and relative `f64`
/// residual norms, and whether the stopping criterion in [`RefinementConfig`] was satisfied.
/// Call [`RefinementReport::into_result`] to treat non-convergence as an error.
#[must_use = "check report.converged or call .into_result()?"]
#[derive(Debug, Clone, Copy)]
pub struct RefinementReport {
    /// Number of correction iterations applied after the initial `f32` solve (for
    /// [`mixed_precision_gmres_ir_refine`], the number of FGMRES iterations performed).
    pub iterations: usize,
    /// Final `f64` Euclidean residual norm `||b - A x||_2`.
    pub residual_norm: f64,
    /// Final `f64` relative residual norm `||b - A x||_2 / ||b||_2` (equals `residual_norm`
    /// when `||b||_2 == 0`).
    pub relative_residual: f64,
    /// `true` if `residual_norm <= max(atol, rtol * ||b||_2)` was reached within `max_iters`.
    pub converged: bool,
}

impl RefinementReport {
    /// Converts this report into a [`Result`], turning non-convergence into
    /// [`LibreSparseError::NonConvergence`].
    ///
    /// # Parameters
    ///
    /// - `self`: The refinement report to validate.
    ///
    /// # Returns
    ///
    /// `Ok(self)` if `self.converged` is `true`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NonConvergence`] if `self.converged` is `false`, carrying
    ///   `self.iterations` and `self.residual_norm`.
    ///
    /// # References
    ///
    /// - Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.),
    ///   Chapter 12. SIAM.
    pub fn into_result(self) -> Result<Self> {
        if self.converged {
            Ok(self)
        } else {
            Err(LibreSparseError::NonConvergence {
                iterations: self.iterations,
                residual_norm: self.residual_norm,
            })
        }
    }
}

#[cube(launch_unchecked)]
fn add_f32_to_f64_kernel(dx: &[f32], x: &mut [f64], n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        x[i] += f64::cast_from(dx[i]);
        i += stride;
    }
}

/// Solves an `f64` dense symmetric positive-definite (SPD) linear system `A x = b` using an
/// `f32` Cholesky factorization followed by `f64`-residual iterative refinement.
///
/// Casts `a` to single precision (`f32`), computes its lower-triangular Cholesky factor
/// `L_32` (`A_32 = L_32 L_32ᵀ`) via [`potrf`], obtains an initial solution `x_0` via
/// [`potrs_vec`], and iteratively computes the double-precision residual `r_k = b - A x_k`
/// via `f64` [`gemv`], solves `L_32 L_32ᵀ d_k = r_k` in `f32`, and accumulates
/// `x_{k+1} = x_k + d_k` in `f64` until `||r_k||_2 <= max(atol, rtol * ||b||_2)` or
/// `config.max_iters` steps have elapsed.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to allocate buffers and launch kernels.
/// - `a`: Square `n × n` column-major `f64` SPD coefficient matrix on device (not modified;
///   only the lower triangle is referenced by `potrf`, while the full matrix is used by
///   `f64` `gemv` to form residuals, so `a` must store both triangles symmetrically).
/// - `b`: Device right-hand-side vector of length `n` in `f64` (not modified).
/// - `x`: Device solution vector of length `n` in `f64`; overwritten in place with the
///   refined solution.
/// - `config`: Stopping tolerances (`rtol`, `atol`) and maximum refinement iterations.
///
/// # Returns
///
/// A [`RefinementReport`] summarizing the number of correction iterations, final `f64`
/// residual norm, relative residual norm, and convergence flag.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `b.len() != n` or
///   `x.len() != n`.
/// - [`LibreSparseError::EmptyInput`] if `n == 0`.
/// - [`LibreSparseError::NotPositiveDefinite`] if the `f32` Cholesky factorization fails
///   because `A` (rounded to `f32`) is not positive definite.
/// - [`LibreSparseError::DeviceError`] if reading scalar norms or factorization status from
///   device memory fails.
///
/// # References
///
/// - Buttari, A., Dongarra, J., Langou, J., Langou, J., Luszczek, P., & Kurzak, J. (2007).
///   Mixed precision iterative refinement techniques for the solution of dense linear
///   systems. *Int. J. High Perform. Comput. Appl.*, 21(4), 457–466.
/// - Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.),
///   Chapter 12. SIAM.
/// - Carson, E., & Higham, N. J. (2018). Accelerating the solution of linear systems by
///   iterative refinement in three precisions. *SIAM J. Sci. Comput.*, 40(2), A817–A847.
pub fn mixed_precision_dense_cholesky_solve(
    client: &Client,
    a: &DenseMatrix<f64>,
    b: &DeviceVec<f64>,
    x: &mut DeviceVec<f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport> {
    crate::context::require_float_support::<f64>(client, "mixed_precision_dense_cholesky_solve")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "mixed_precision_dense_cholesky_solve (A must be square)",
            expected: n,
            actual: a.ncols(),
        });
    }
    if b.len() != n || x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "mixed_precision_dense_cholesky_solve vector length",
            expected: n,
            actual: if b.len() != n { b.len() } else { x.len() },
        });
    }
    if n == 0 {
        return Err(LibreSparseError::EmptyInput(
            "mixed_precision_dense_cholesky_solve",
        ));
    }

    // 1. Cast A to f32 and compute fast f32 Cholesky factor L_32.
    let mut l_f32 = cast_dense::<f64, f32>(client, a);
    potrf(client, &mut l_f32)?;

    let b_norm = nrm2(client, b)?;
    let tol = config.atol.max(config.rtol * b_norm);

    let mut r_f64 = DeviceVec::<f64>::uninit(client, n);
    let mut d_f32 = DeviceVec::<f32>::uninit(client, n);
    let (cc, cd) = launch_config_1d(n);

    // 2. Initial f32 solve -> cast into x (f64).
    cast_vec_into(client, b, &mut d_f32)?;
    potrs_vec(client, &l_f32, &mut d_f32)?;
    cast_vec_into(client, &d_f32, x)?;

    // 3. Iterative refinement in f64 residual + f32 triangular solve.
    let mut last_resid = f64::INFINITY;
    for iter in 0..=config.max_iters {
        // r = b - A * x  (exact f64 GEMV).
        r_f64.copy_from(client, b)?;
        gemv(
            client,
            Transpose::NoTrans,
            -1.0f64,
            a,
            x,
            1.0f64,
            &mut r_f64,
        )?;
        let r_norm = nrm2(client, &r_f64)?;
        last_resid = r_norm;
        if r_norm <= tol || iter == config.max_iters {
            let rel = if b_norm > 0.0 {
                r_norm / b_norm
            } else {
                r_norm
            };
            return Ok(RefinementReport {
                iterations: iter,
                residual_norm: r_norm,
                relative_residual: rel,
                converged: r_norm <= tol,
            });
        }

        // Solve L_32 L_32^T dx = cast_f32(r), then x += cast_f64(dx).
        cast_vec_into(client, &r_f64, &mut d_f32)?;
        potrs_vec(client, &l_f32, &mut d_f32)?;
        unsafe {
            add_f32_to_f64_kernel::launch_unchecked(
                client,
                cc.clone(),
                cd,
                d_f32.as_array_arg(),
                x.as_array_arg(),
                n as u32,
            );
        }
    }

    let rel = if b_norm > 0.0 {
        last_resid / b_norm
    } else {
        last_resid
    };
    Ok(RefinementReport {
        iterations: config.max_iters,
        residual_norm: last_resid,
        relative_residual: rel,
        converged: false,
    })
}

/// Refines an `f64` sparse SPD linear system `A x = b` using an already-factorized `f32`
/// [`SparseCholesky`] solver and `f64` sparse matrix-vector residuals.
///
/// Useful when the same `f32` factorization is reused across multiple right-hand sides `b`.
/// Computes an initial solution `x_0` by casting `b` to `f32` and solving with `solver_f32`,
/// then iteratively evaluates `r_k = b - A x_k` in `f64` via [`csr_spmv`], solves for the
/// correction `d_k` in `f32` using `solver_f32`, and accumulates `x_{k+1} = x_k + d_k` in
/// `f64` until convergence or `config.max_iters`.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to allocate buffers and launch kernels.
/// - `a`: Square `n × n` sparse SPD matrix in CSR format with `f64` values on device (full
///   symmetric pattern required for [`csr_spmv`] residual evaluation; not modified).
/// - `solver_f32`: Pre-factorized [`SparseCholesky`] solver in `f32` matching `a`'s
///   dimension `n`.
/// - `b`: Device right-hand-side vector of length `n` in `f64` (not modified).
/// - `x`: Device solution vector of length `n` in `f64`; overwritten in place with the
///   refined solution.
/// - `config`: Stopping tolerances (`rtol`, `atol`) and maximum refinement iterations.
///
/// # Returns
///
/// A [`RefinementReport`] summarizing the number of correction iterations, final `f64`
/// residual norm, relative residual norm, and convergence flag.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square, `solver_f32.dim() != n`,
///   `b.len() != n`, or `x.len() != n`.
/// - [`LibreSparseError::EmptyInput`] if `n == 0`.
/// - Any error returned by `solver_f32.solve` (for example,
///   [`LibreSparseError::NotFactorized`] if `solver_f32` has not been factorized yet) or
///   [`LibreSparseError::DeviceError`] on norm readback failure.
///
/// # References
///
/// - Buttari, A., Dongarra, J., Kurzak, J., Luszczek, P., & Tomov, S. (2008). Using mixed
///   precision for sparse matrix computations to enhance the performance while achieving
///   64-bit accuracy. *ACM Trans. Math. Softw.*, 34(4), Article 17.
/// - Carson, E., & Higham, N. J. (2018). Accelerating the solution of linear systems by
///   iterative refinement in three precisions. *SIAM J. Sci. Comput.*, 40(2), A817–A847.
/// - Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.),
///   Chapter 12. SIAM.
pub fn mixed_precision_sparse_cholesky_refine(
    client: &Client,
    a: &CsrMatrix<f64>,
    solver_f32: &mut SparseCholesky<f32>,
    b: &DeviceVec<f64>,
    x: &mut DeviceVec<f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport> {
    crate::context::require_float_support::<f64>(client, "mixed_precision_sparse_cholesky_refine")?;
    let n = a.nrows();
    if a.ncols() != n || solver_f32.dim() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "mixed_precision_sparse_cholesky_refine",
            expected: n,
            actual: if a.ncols() != n {
                a.ncols()
            } else {
                solver_f32.dim()
            },
        });
    }
    if b.len() != n || x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "mixed_precision_sparse_cholesky_refine vector length",
            expected: n,
            actual: if b.len() != n { b.len() } else { x.len() },
        });
    }
    if n == 0 {
        return Err(LibreSparseError::EmptyInput(
            "mixed_precision_sparse_cholesky_refine",
        ));
    }

    let b_norm = nrm2(client, b)?;
    let tol = config.atol.max(config.rtol * b_norm);

    let mut r_f64 = DeviceVec::<f64>::uninit(client, n);
    let mut r_f32 = DeviceVec::<f32>::uninit(client, n);
    let mut d_f32 = DeviceVec::<f32>::uninit(client, n);
    let (cc, cd) = launch_config_1d(n);

    // Initial f32 solve -> cast into x (f64).
    cast_vec_into(client, b, &mut r_f32)?;
    solver_f32.solve(client, &r_f32, &mut d_f32)?;
    cast_vec_into(client, &d_f32, x)?;

    let mut last_resid = f64::INFINITY;
    for iter in 0..=config.max_iters {
        // r = b - A * x in f64.
        r_f64.copy_from(client, b)?;
        csr_spmv(client, -1.0f64, a, x, 1.0f64, &mut r_f64)?;
        let r_norm = nrm2(client, &r_f64)?;
        last_resid = r_norm;
        if r_norm <= tol || iter == config.max_iters {
            let rel = if b_norm > 0.0 {
                r_norm / b_norm
            } else {
                r_norm
            };
            return Ok(RefinementReport {
                iterations: iter,
                residual_norm: r_norm,
                relative_residual: rel,
                converged: r_norm <= tol,
            });
        }

        cast_vec_into(client, &r_f64, &mut r_f32)?;
        solver_f32.solve(client, &r_f32, &mut d_f32)?;
        unsafe {
            add_f32_to_f64_kernel::launch_unchecked(
                client,
                cc.clone(),
                cd,
                d_f32.as_array_arg(),
                x.as_array_arg(),
                n as u32,
            );
        }
    }

    let rel = if b_norm > 0.0 {
        last_resid / b_norm
    } else {
        last_resid
    };
    Ok(RefinementReport {
        iterations: config.max_iters,
        residual_norm: last_resid,
        relative_residual: rel,
        converged: false,
    })
}

/// Factorizes an `f64` sparse SPD matrix in `f32` via a pre-analyzed [`SparseCholesky`]
/// solver and solves `A x = b` to full `f64` precision via iterative refinement.
///
/// Casts the nonzero values of `a` from `f64` to `f32` on device (sharing `row_ptr` and
/// `col_ind` buffers with zero index copy via [`csr_cast_values`]), calls
/// `solver_f32.factorize`, and then delegates to [`mixed_precision_sparse_cholesky_refine`]
/// using `f64` sparse residuals.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to allocate buffers and launch kernels.
/// - `a`: Square `n × n` sparse SPD matrix in CSR format with `f64` values on device (full
///   symmetric pattern required for [`csr_spmv`] residual evaluation; not modified).
/// - `solver_f32`: Pre-analyzed [`SparseCholesky`] solver in `f32` matching `a`'s sparsity
///   pattern; its numerical factors are computed in place.
/// - `b`: Device right-hand-side vector of length `n` in `f64` (not modified).
/// - `x`: Device solution vector of length `n` in `f64`; overwritten in place with the
///   refined solution.
/// - `config`: Stopping tolerances (`rtol`, `atol`) and maximum refinement iterations.
///
/// # Returns
///
/// A [`RefinementReport`] summarizing the number of correction iterations, final `f64`
/// residual norm, relative residual norm, and convergence flag.
///
/// # Errors
///
/// - [`LibreSparseError::NotPositiveDefinite`] or any factorization error returned by
///   `solver_f32.factorize`.
/// - [`LibreSparseError::DimensionMismatch`] or [`LibreSparseError::EmptyInput`] from
///   [`mixed_precision_sparse_cholesky_refine`].
/// - [`LibreSparseError::DeviceError`] on device readback failure.
///
/// # References
///
/// - Buttari, A., Dongarra, J., Kurzak, J., Luszczek, P., & Tomov, S. (2008). Using mixed
///   precision for sparse matrix computations to enhance the performance while achieving
///   64-bit accuracy. *ACM Trans. Math. Softw.*, 34(4), Article 17.
/// - Carson, E., & Higham, N. J. (2018). Accelerating the solution of linear systems by
///   iterative refinement in three precisions. *SIAM J. Sci. Comput.*, 40(2), A817–A847.
/// - Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.),
///   Chapter 12. SIAM.
pub fn mixed_precision_sparse_cholesky_solve(
    client: &Client,
    a: &CsrMatrix<f64>,
    solver_f32: &mut SparseCholesky<f32>,
    b: &DeviceVec<f64>,
    x: &mut DeviceVec<f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport> {
    crate::context::require_float_support::<f64>(client, "mixed_precision_sparse_cholesky_solve")?;
    let a_f32 = csr_cast_values::<f64, f32>(client, a);
    solver_f32.factorize(client, &a_f32)?;
    mixed_precision_sparse_cholesky_refine(client, a, solver_f32, b, x, config)
}

/// Solves an `f64` general square dense linear system `A x = b` using an `f32` LU
/// factorization with partial pivoting followed by `f64`-residual iterative refinement.
///
/// Casts `a` to single precision (`f32`), computes `P A_32 = L_32 U_32` via [`getrf`],
/// obtains an initial solution `x_0` via [`getrs_vec`], and iteratively computes the
/// double-precision residual `r_k = b - A x_k` via `f64` [`gemv`], solves
/// `P⁻¹ L_32 U_32 d_k = r_k` in `f32`, and accumulates `x_{k+1} = x_k + d_k` in `f64` until
/// `||r_k||_2 <= max(atol, rtol * ||b||_2)` or `config.max_iters` steps have elapsed.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to allocate buffers and launch kernels.
/// - `a`: Square `n × n` column-major `f64` coefficient matrix on device (not modified).
/// - `b`: Device right-hand-side vector of length `n` in `f64` (not modified).
/// - `x`: Device solution vector of length `n` in `f64`; overwritten in place with the
///   refined solution.
/// - `config`: Stopping tolerances (`rtol`, `atol`) and maximum refinement iterations.
///
/// # Returns
///
/// A [`RefinementReport`] summarizing the number of correction iterations, final `f64`
/// residual norm, relative residual norm, and convergence flag.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `b.len() != n` or
///   `x.len() != n`.
/// - [`LibreSparseError::EmptyInput`] if `n == 0`.
/// - [`LibreSparseError::SingularMatrix`] if the `f32` LU factorization encounters a zero
///   pivot.
/// - [`LibreSparseError::DeviceError`] if reading scalar norms or factorization status from
///   device memory fails.
///
/// # References
///
/// - Buttari, A., Dongarra, J., Langou, J., Langou, J., Luszczek, P., & Kurzak, J. (2007).
///   Mixed precision iterative refinement techniques for the solution of dense linear
///   systems. *Int. J. High Perform. Comput. Appl.*, 21(4), 457–466.
/// - Carson, E., & Higham, N. J. (2018). Accelerating the solution of linear systems by
///   iterative refinement in three precisions. *SIAM J. Sci. Comput.*, 40(2), A817–A847.
/// - Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.),
///   Chapter 12. SIAM.
pub fn mixed_precision_dense_lu_solve(
    client: &Client,
    a: &DenseMatrix<f64>,
    b: &DeviceVec<f64>,
    x: &mut DeviceVec<f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport> {
    crate::context::require_float_support::<f64>(client, "mixed_precision_dense_lu_solve")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "mixed_precision_dense_lu_solve (A must be square)",
            expected: n,
            actual: a.ncols(),
        });
    }
    if b.len() != n || x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "mixed_precision_dense_lu_solve vector length",
            expected: n,
            actual: if b.len() != n { b.len() } else { x.len() },
        });
    }
    if n == 0 {
        return Err(LibreSparseError::EmptyInput(
            "mixed_precision_dense_lu_solve",
        ));
    }

    let mut lu_f32 = cast_dense::<f64, f32>(client, a);
    let pivots = getrf(client, &mut lu_f32)?;

    let b_norm = nrm2(client, b)?;
    let tol = config.atol.max(config.rtol * b_norm);

    let mut r_f64 = DeviceVec::<f64>::uninit(client, n);
    let mut d_f32 = DeviceVec::<f32>::uninit(client, n);
    let (cc, cd) = launch_config_1d(n);

    cast_vec_into(client, b, &mut d_f32)?;
    getrs_vec(client, Transpose::NoTrans, &lu_f32, &pivots, &mut d_f32)?;
    cast_vec_into(client, &d_f32, x)?;

    let mut last_resid = f64::INFINITY;
    for iter in 0..=config.max_iters {
        r_f64.copy_from(client, b)?;
        gemv(
            client,
            Transpose::NoTrans,
            -1.0f64,
            a,
            x,
            1.0f64,
            &mut r_f64,
        )?;
        let r_norm = nrm2(client, &r_f64)?;
        last_resid = r_norm;
        if r_norm <= tol || iter == config.max_iters {
            let rel = if b_norm > 0.0 {
                r_norm / b_norm
            } else {
                r_norm
            };
            return Ok(RefinementReport {
                iterations: iter,
                residual_norm: r_norm,
                relative_residual: rel,
                converged: r_norm <= tol,
            });
        }

        cast_vec_into(client, &r_f64, &mut d_f32)?;
        getrs_vec(client, Transpose::NoTrans, &lu_f32, &pivots, &mut d_f32)?;
        unsafe {
            add_f32_to_f64_kernel::launch_unchecked(
                client,
                cc.clone(),
                cd,
                d_f32.as_array_arg(),
                x.as_array_arg(),
                n as u32,
            );
        }
    }

    let rel = if b_norm > 0.0 {
        last_resid / b_norm
    } else {
        last_resid
    };
    Ok(RefinementReport {
        iterations: config.max_iters,
        residual_norm: last_resid,
        relative_residual: rel,
        converged: false,
    })
}

/// Shared classic `f32`-factor / `f64`-residual iterative refinement loop for any sparse
/// `DirectSolver<R, f32>`.
fn refine_sparse_direct_f32<S: DirectSolver<f32> + ?Sized>(
    client: &Client,
    context: &'static str,
    a: &CsrMatrix<f64>,
    solver_f32: &mut S,
    b: &DeviceVec<f64>,
    x: &mut DeviceVec<f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport> {
    let n = a.nrows();
    if a.ncols() != n || solver_f32.dim() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context,
            expected: n,
            actual: if a.ncols() != n {
                a.ncols()
            } else {
                solver_f32.dim()
            },
        });
    }
    if b.len() != n || x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context,
            expected: n,
            actual: if b.len() != n { b.len() } else { x.len() },
        });
    }
    if n == 0 {
        return Err(LibreSparseError::EmptyInput(context));
    }

    let b_norm = nrm2(client, b)?;
    let tol = config.atol.max(config.rtol * b_norm);

    let mut r_f64 = DeviceVec::<f64>::uninit(client, n);
    let mut r_f32 = DeviceVec::<f32>::uninit(client, n);
    let mut d_f32 = DeviceVec::<f32>::uninit(client, n);
    let (cc, cd) = launch_config_1d(n);

    cast_vec_into(client, b, &mut r_f32)?;
    solver_f32.solve(client, &r_f32, &mut d_f32)?;
    cast_vec_into(client, &d_f32, x)?;

    let mut last_resid = f64::INFINITY;
    for iter in 0..=config.max_iters {
        r_f64.copy_from(client, b)?;
        csr_spmv(client, -1.0f64, a, x, 1.0f64, &mut r_f64)?;
        let r_norm = nrm2(client, &r_f64)?;
        last_resid = r_norm;
        if r_norm <= tol || iter == config.max_iters {
            let rel = if b_norm > 0.0 {
                r_norm / b_norm
            } else {
                r_norm
            };
            return Ok(RefinementReport {
                iterations: iter,
                residual_norm: r_norm,
                relative_residual: rel,
                converged: r_norm <= tol,
            });
        }

        cast_vec_into(client, &r_f64, &mut r_f32)?;
        solver_f32.solve(client, &r_f32, &mut d_f32)?;
        unsafe {
            add_f32_to_f64_kernel::launch_unchecked(
                client,
                cc.clone(),
                cd,
                d_f32.as_array_arg(),
                x.as_array_arg(),
                n as u32,
            );
        }
    }

    let rel = if b_norm > 0.0 {
        last_resid / b_norm
    } else {
        last_resid
    };
    Ok(RefinementReport {
        iterations: config.max_iters,
        residual_norm: last_resid,
        relative_residual: rel,
        converged: false,
    })
}

/// Refines an `f64` sparse symmetric indefinite linear system `A x = b` using an
/// already-factorized `f32` [`SparseLdlt`] solver and `f64` sparse matrix-vector residuals.
///
/// Computes an initial solution `x_0` by casting `b` to `f32` and solving with `solver_f32`,
/// then iteratively evaluates `r_k = b - A x_k` in `f64` via [`csr_spmv`], solves for the
/// correction `d_k` in `f32` using `solver_f32`, and accumulates `x_{k+1} = x_k + d_k` in
/// `f64` until `||r_k||_2 <= max(atol, rtol * ||b||_2)` or `config.max_iters`.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to allocate buffers and launch kernels.
/// - `a`: Square `n × n` symmetric sparse matrix in CSR format with `f64` values on device
///   (full symmetric pattern required for [`csr_spmv`] residual evaluation; not modified).
/// - `solver_f32`: Pre-factorized [`SparseLdlt`] solver in `f32` matching `a`'s dimension `n`.
/// - `b`: Device right-hand-side vector of length `n` in `f64` (not modified).
/// - `x`: Device solution vector of length `n` in `f64`; overwritten in place with the
///   refined solution.
/// - `config`: Stopping tolerances (`rtol`, `atol`) and maximum refinement iterations.
///
/// # Returns
///
/// A [`RefinementReport`] summarizing the number of correction iterations, final `f64`
/// residual norm, relative residual norm, and convergence flag.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square, `solver_f32.dim() != n`,
///   `b.len() != n`, or `x.len() != n`.
/// - [`LibreSparseError::EmptyInput`] if `n == 0`.
/// - Any error returned by `solver_f32.solve` (for example,
///   [`LibreSparseError::NotFactorized`]) or [`LibreSparseError::DeviceError`] on norm
///   readback failure.
///
/// # References
///
/// - Carson, E., & Higham, N. J. (2017). A new analysis of iterative refinement and its
///   application to accurate solution of ill-conditioned sparse linear systems. *SIAM J.
///   Sci. Comput.*, 39(6), A2834–A2856.
/// - Carson, E., & Higham, N. J. (2018). Accelerating the solution of linear systems by
///   iterative refinement in three precisions. *SIAM J. Sci. Comput.*, 40(2), A817–A847.
/// - Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.),
///   Chapter 12. SIAM.
pub fn mixed_precision_sparse_ldlt_refine(
    client: &Client,
    a: &CsrMatrix<f64>,
    solver_f32: &mut SparseLdlt<f32>,
    b: &DeviceVec<f64>,
    x: &mut DeviceVec<f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport> {
    crate::context::require_float_support::<f64>(client, "mixed_precision_sparse_ldlt_refine")?;
    refine_sparse_direct_f32(
        client,
        "mixed_precision_sparse_ldlt_refine",
        a,
        solver_f32,
        b,
        x,
        config,
    )
}

/// Factorizes an `f64` sparse symmetric indefinite matrix in `f32` via a pre-analyzed
/// [`SparseLdlt`] solver and solves `A x = b` to full `f64` precision via iterative
/// refinement.
///
/// Casts the nonzero values of `a` from `f64` to `f32` on device (sharing `row_ptr` and
/// `col_ind` buffers with zero index copy via [`csr_cast_values`]), calls
/// `solver_f32.factorize`, and then delegates to [`mixed_precision_sparse_ldlt_refine`]
/// using `f64` sparse residuals.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to allocate buffers and launch kernels.
/// - `a`: Square `n × n` symmetric sparse matrix in CSR format with `f64` values on device
///   (full symmetric pattern required for [`csr_spmv`] residual evaluation; not modified).
/// - `solver_f32`: Pre-analyzed [`SparseLdlt`] solver in `f32` matching `a`'s sparsity
///   pattern; its numerical factors are computed in place.
/// - `b`: Device right-hand-side vector of length `n` in `f64` (not modified).
/// - `x`: Device solution vector of length `n` in `f64`; overwritten in place with the
///   refined solution.
/// - `config`: Stopping tolerances (`rtol`, `atol`) and maximum refinement iterations.
///
/// # Returns
///
/// A [`RefinementReport`] summarizing the number of correction iterations, final `f64`
/// residual norm, relative residual norm, and convergence flag.
///
/// # Errors
///
/// - [`LibreSparseError::SingularMatrix`] or any factorization error returned by
///   `solver_f32.factorize`.
/// - [`LibreSparseError::DimensionMismatch`] or [`LibreSparseError::EmptyInput`] from
///   [`mixed_precision_sparse_ldlt_refine`].
/// - [`LibreSparseError::DeviceError`] on device readback failure.
///
/// # References
///
/// - Carson, E., & Higham, N. J. (2017). A new analysis of iterative refinement and its
///   application to accurate solution of ill-conditioned sparse linear systems. *SIAM J.
///   Sci. Comput.*, 39(6), A2834–A2856.
/// - Carson, E., & Higham, N. J. (2018). Accelerating the solution of linear systems by
///   iterative refinement in three precisions. *SIAM J. Sci. Comput.*, 40(2), A817–A847.
/// - Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.),
///   Chapter 12. SIAM.
pub fn mixed_precision_sparse_ldlt_solve(
    client: &Client,
    a: &CsrMatrix<f64>,
    solver_f32: &mut SparseLdlt<f32>,
    b: &DeviceVec<f64>,
    x: &mut DeviceVec<f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport> {
    crate::context::require_float_support::<f64>(client, "mixed_precision_sparse_ldlt_solve")?;
    let a_f32 = csr_cast_values::<f64, f32>(client, a);
    solver_f32.factorize(client, &a_f32)?;
    mixed_precision_sparse_ldlt_refine(client, a, solver_f32, b, x, config)
}

/// Refines an `f64` sparse general unsymmetric linear system `A x = b` using an
/// already-factorized `f32` [`SparseLu`] solver and `f64` sparse matrix-vector residuals.
///
/// Computes an initial solution `x_0` by casting `b` to `f32` and solving with `solver_f32`,
/// then iteratively evaluates `r_k = b - A x_k` in `f64` via [`csr_spmv`], solves for the
/// correction `d_k` in `f32` using `solver_f32`, and accumulates `x_{k+1} = x_k + d_k` in
/// `f64` until `||r_k||_2 <= max(atol, rtol * ||b||_2)` or `config.max_iters`.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to allocate buffers and launch kernels.
/// - `a`: Square `n × n` general sparse matrix in CSR format with `f64` values on device
///   (not modified).
/// - `solver_f32`: Pre-factorized [`SparseLu`] solver in `f32` matching `a`'s dimension `n`.
/// - `b`: Device right-hand-side vector of length `n` in `f64` (not modified).
/// - `x`: Device solution vector of length `n` in `f64`; overwritten in place with the
///   refined solution.
/// - `config`: Stopping tolerances (`rtol`, `atol`) and maximum refinement iterations.
///
/// # Returns
///
/// A [`RefinementReport`] summarizing the number of correction iterations, final `f64`
/// residual norm, relative residual norm, and convergence flag.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square, `solver_f32.dim() != n`,
///   `b.len() != n`, or `x.len() != n`.
/// - [`LibreSparseError::EmptyInput`] if `n == 0`.
/// - Any error returned by `solver_f32.solve` (for example,
///   [`LibreSparseError::NotFactorized`]) or [`LibreSparseError::DeviceError`] on norm
///   readback failure.
///
/// # References
///
/// - Buttari, A., Dongarra, J., Kurzak, J., Luszczek, P., & Tomov, S. (2008). Using mixed
///   precision for sparse matrix computations to enhance the performance while achieving
///   64-bit accuracy. *ACM Trans. Math. Softw.*, 34(4), Article 17.
/// - Carson, E., & Higham, N. J. (2018). Accelerating the solution of linear systems by
///   iterative refinement in three precisions. *SIAM J. Sci. Comput.*, 40(2), A817–A847.
/// - Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.),
///   Chapter 12. SIAM.
pub fn mixed_precision_sparse_lu_refine(
    client: &Client,
    a: &CsrMatrix<f64>,
    solver_f32: &mut SparseLu<f32>,
    b: &DeviceVec<f64>,
    x: &mut DeviceVec<f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport> {
    crate::context::require_float_support::<f64>(client, "mixed_precision_sparse_lu_refine")?;
    refine_sparse_direct_f32(
        client,
        "mixed_precision_sparse_lu_refine",
        a,
        solver_f32,
        b,
        x,
        config,
    )
}

/// Factorizes an `f64` sparse general unsymmetric matrix in `f32` via a pre-analyzed
/// [`SparseLu`] solver and solves `A x = b` to full `f64` precision via iterative
/// refinement.
///
/// Casts the nonzero values of `a` from `f64` to `f32` on device (sharing `row_ptr` and
/// `col_ind` buffers with zero index copy via [`csr_cast_values`]), calls
/// `solver_f32.factorize`, and then delegates to [`mixed_precision_sparse_lu_refine`] using
/// `f64` sparse residuals.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to allocate buffers and launch kernels.
/// - `a`: Square `n × n` general sparse matrix in CSR format with `f64` values on device
///   (not modified).
/// - `solver_f32`: Pre-analyzed [`SparseLu`] solver in `f32` matching `a`'s sparsity
///   pattern; its numerical factors are computed in place.
/// - `b`: Device right-hand-side vector of length `n` in `f64` (not modified).
/// - `x`: Device solution vector of length `n` in `f64`; overwritten in place with the
///   refined solution.
/// - `config`: Stopping tolerances (`rtol`, `atol`) and maximum refinement iterations.
///
/// # Returns
///
/// A [`RefinementReport`] summarizing the number of correction iterations, final `f64`
/// residual norm, relative residual norm, and convergence flag.
///
/// # Errors
///
/// - [`LibreSparseError::SingularMatrix`] or any factorization error returned by
///   `solver_f32.factorize`.
/// - [`LibreSparseError::DimensionMismatch`] or [`LibreSparseError::EmptyInput`] from
///   [`mixed_precision_sparse_lu_refine`].
/// - [`LibreSparseError::DeviceError`] on device readback failure.
///
/// # References
///
/// - Buttari, A., Dongarra, J., Kurzak, J., Luszczek, P., & Tomov, S. (2008). Using mixed
///   precision for sparse matrix computations to enhance the performance while achieving
///   64-bit accuracy. *ACM Trans. Math. Softw.*, 34(4), Article 17.
/// - Carson, E., & Higham, N. J. (2018). Accelerating the solution of linear systems by
///   iterative refinement in three precisions. *SIAM J. Sci. Comput.*, 40(2), A817–A847.
/// - Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.),
///   Chapter 12. SIAM.
pub fn mixed_precision_sparse_lu_solve(
    client: &Client,
    a: &CsrMatrix<f64>,
    solver_f32: &mut SparseLu<f32>,
    b: &DeviceVec<f64>,
    x: &mut DeviceVec<f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport> {
    crate::context::require_float_support::<f64>(client, "mixed_precision_sparse_lu_solve")?;
    let a_f32 = csr_cast_values::<f64, f32>(client, a);
    solver_f32.factorize(client, &a_f32)?;
    mixed_precision_sparse_lu_refine(client, a, solver_f32, b, x, config)
}

/// Adapter exposing any factorized `DirectSolver<R, f32>` as an `f64` [`Preconditioner`] for
/// Carson–Higham **GMRES-IR**.
struct F32DirectPreconditioner<'a, S: DirectSolver<f32> + ?Sized> {
    solver: RefCell<&'a mut S>,
    r_f32: RefCell<DeviceVec<f32>>,
    z_f32: RefCell<DeviceVec<f32>>,
}

impl<S: DirectSolver<f32> + ?Sized> Preconditioner<f64> for F32DirectPreconditioner<'_, S> {
    fn apply(&self, client: &Client, r: &DeviceVec<f64>, z: &mut DeviceVec<f64>) -> Result<()> {
        crate::context::require_float_support::<f64>(client, "apply")?;
        let mut r32 = self.r_f32.borrow_mut();
        let mut z32 = self.z_f32.borrow_mut();
        cast_vec_into(client, r, &mut r32)?;
        self.solver.borrow_mut().solve(client, &r32, &mut z32)?;
        cast_vec_into(client, &z32, z)
    }
}

/// Refines an `f64` linear system `A x = b` using Carson–Higham **GMRES-IR**
/// (GMRES-based mixed-precision iterative refinement).
///
/// Seeds `x` with an initial `f32` direct solve via `solver_f32`, then runs `f64` Flexible
/// GMRES ([`fgmres_solve`]) with reorthogonalization on `op_f64` using the factorized `f32`
/// [`DirectSolver`] (`DenseCholesky`, `DenseLu`, `SparseCholesky`, `SparseLdlt`, `SparseLu`,
/// `SparseQr`, etc.) as a right preconditioner.
///
/// Unlike classical stationary iterative refinement (which requires `κ(A) ≲ 10⁷` when using
/// `f32` factors), GMRES-IR reliably converges to full `f64` accuracy (`~1e-13`) on much
/// worse-conditioned matrices (`κ(A)` up to `~10¹¹`).
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to allocate buffers and launch kernels.
/// - `op_f64`: Square `n × n` linear operator in `f64` implementing [`LinearOperator`]
///   (e.g., `&DenseMatrix<R, f64>` or `&CsrMatrix<R, f64>`) used to evaluate exact `f64`
///   matrix-vector products.
/// - `solver_f32`: Pre-factorized `f32` solver implementing [`DirectSolver`] with matching
///   dimension `n`.
/// - `b`: Device right-hand-side vector of length `n` in `f64` (not modified).
/// - `x`: Device solution vector of length `n` in `f64`; overwritten in place with the
///   refined solution.
/// - `config`: Stopping tolerances (`rtol`, `atol`) and maximum FGMRES iterations
///   (`restart` is chosen as `config.max_iters.clamp(1, 30).min(n)`).
///
/// # Returns
///
/// A [`RefinementReport`] reporting the number of FGMRES iterations performed, final `f64`
/// residual norm, relative residual norm, and convergence flag.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `solver_f32.dim() != n`, `b.len() != n`, or
///   `x.len() != n`.
/// - [`LibreSparseError::EmptyInput`] if `n == 0`.
/// - Any error propagated from `solver_f32.solve` (such as
///   [`LibreSparseError::NotFactorized`]), `op_f64.apply`, or [`fgmres_solve`].
///
/// # References
///
/// - Carson, E., & Higham, N. J. (2017). A new analysis of iterative refinement and its
///   application to accurate solution of ill-conditioned sparse linear systems. *SIAM J.
///   Sci. Comput.*, 39(6), A2834–A2856.
/// - Carson, E., & Higham, N. J. (2018). Accelerating the solution of linear systems by
///   iterative refinement in three precisions. *SIAM J. Sci. Comput.*, 40(2), A817–A847.
/// - Saad, Y. (1993). A flexible inner-outer preconditioned GMRES algorithm. *SIAM J. Sci.
///   Comput.*, 14(2), 461–469.
pub fn mixed_precision_gmres_ir_refine<A, S>(
    client: &Client,
    op_f64: &A,
    solver_f32: &mut S,
    b: &DeviceVec<f64>,
    x: &mut DeviceVec<f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport>
where
    A: LinearOperator<f64> + ?Sized,
    S: DirectSolver<f32> + ?Sized,
{
    crate::context::require_float_support::<f64>(client, "mixed_precision_gmres_ir_refine")?;
    let n = op_f64.nrows();
    if solver_f32.dim() != n || b.len() != n || x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "mixed_precision_gmres_ir_refine",
            expected: n,
            actual: if solver_f32.dim() != n {
                solver_f32.dim()
            } else if b.len() != n {
                b.len()
            } else {
                x.len()
            },
        });
    }
    if n == 0 {
        return Err(LibreSparseError::EmptyInput(
            "mixed_precision_gmres_ir_refine",
        ));
    }

    // Seed x with the initial f32 direct solve so GMRES-IR refines only the error.
    let mut r_f32 = DeviceVec::<f32>::uninit(client, n);
    let mut z_f32 = DeviceVec::<f32>::uninit(client, n);
    cast_vec_into(client, b, &mut r_f32)?;
    solver_f32.solve(client, &r_f32, &mut z_f32)?;
    cast_vec_into(client, &z_f32, x)?;

    let precond = F32DirectPreconditioner {
        solver: RefCell::new(solver_f32),
        r_f32: RefCell::new(r_f32),
        z_f32: RefCell::new(z_f32),
    };
    let gmres_cfg = GmresConfig {
        max_iters: config.max_iters.max(1),
        restart: config.max_iters.clamp(1, 30).min(n),
        rtol: config.rtol,
        atol: config.atol,
        reorthogonalize: true,
    };
    let rep = fgmres_solve(client, op_f64, &precond, b, x, &gmres_cfg)?;
    Ok(RefinementReport {
        iterations: rep.iterations,
        residual_norm: rep.residual_norm,
        relative_residual: rep.relative_residual,
        converged: rep.converged,
    })
}
