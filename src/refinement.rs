//! Mixed-precision (`f32` factorization + `f64` residual correction) iterative refinement for
//! dense and sparse SPD Cholesky solves.
//!
//! Mirrors Ceres Solver's `use_mixed_precision_solves` strategy: performs the $O(n^3)$ / multifrontal
//! factorization in `f32` (3×–10× faster on consumer GPUs with high FP32:FP64 throughput ratios)
//! and refines the solution with `f64` residual evaluations to full double-precision accuracy.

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

/// Configuration for mixed-precision iterative refinement.
#[derive(Debug, Clone, Copy)]
pub struct RefinementConfig {
    /// Maximum number of refinement correction steps (typically 2–5 suffice for well-conditioned SPD).
    pub max_iters: usize,
    /// Target relative residual tolerance in `f64`: `||b - A x||_2 <= max(atol, rtol * ||b||_2)`.
    pub rtol: f64,
    /// Absolute residual tolerance floor in `f64`.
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

/// Convergence report from mixed-precision iterative refinement.
#[must_use = "check report.converged or call .into_result()?"]
#[derive(Debug, Clone, Copy)]
pub struct RefinementReport {
    /// Number of `f32` correction solves applied after the initial solve.
    pub iterations: usize,
    /// Final `f64` Euclidean residual norm `||b - A x||_2`.
    pub residual_norm: f64,
    /// Final `f64` relative residual norm `||b - A x||_2 / ||b||_2`.
    pub relative_residual: f64,
    /// Whether the target tolerance was reached.
    pub converged: bool,
}

impl RefinementReport {
    /// Convert a non-converged refinement report into [`LibreSparseError::NonConvergence`].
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
fn add_f32_to_f64_kernel(dx: &Array<f32>, x: &mut Array<f64>, n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        x[i] += f64::cast_from(dx[i]);
        i += stride;
    }
}

/// Solve an `f64` dense SPD system `A x = b` using `f32` Cholesky factorization followed by
/// `f64`-residual iterative refinement.
pub fn mixed_precision_dense_cholesky_solve<R: Runtime>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, f64>,
    b: &DeviceVec<R, f64>,
    x: &mut DeviceVec<R, f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport> {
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
    let mut l_f32 = cast_dense::<R, f64, f32>(client, a);
    potrf(client, &mut l_f32)?;

    let b_norm = nrm2(client, b)?;
    let tol = config.atol.max(config.rtol * b_norm);

    let mut r_f64 = DeviceVec::<R, f64>::uninit(client, n);
    let mut d_f32 = DeviceVec::<R, f32>::uninit(client, n);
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
        gemv(client, Transpose::NoTrans, -1.0f64, a, x, 1.0f64, &mut r_f64)?;
        let r_norm = nrm2(client, &r_f64)?;
        last_resid = r_norm;
        if r_norm <= tol || iter == config.max_iters {
            let rel = if b_norm > 0.0 { r_norm / b_norm } else { r_norm };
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
            add_f32_to_f64_kernel::launch_unchecked::<R>(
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

/// Refine an `f64` sparse SPD solve `A x = b` using an already-factored `f32` [`SparseCholesky`]
/// solver and `f64` [`csr_spmv`] residuals.
pub fn mixed_precision_sparse_cholesky_refine<R: Runtime>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, f64>,
    solver_f32: &mut SparseCholesky<R, f32>,
    b: &DeviceVec<R, f64>,
    x: &mut DeviceVec<R, f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport> {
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

    let mut r_f64 = DeviceVec::<R, f64>::uninit(client, n);
    let mut r_f32 = DeviceVec::<R, f32>::uninit(client, n);
    let mut d_f32 = DeviceVec::<R, f32>::uninit(client, n);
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
            let rel = if b_norm > 0.0 { r_norm / b_norm } else { r_norm };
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
            add_f32_to_f64_kernel::launch_unchecked::<R>(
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

/// Factor an `f64` sparse SPD matrix in `f32` via a pre-analyzed [`SparseCholesky<R, f32>`]
/// (sharing `row_ptr`/`col_ind` on device with zero index copy) and solve `A x = b` to full `f64`
/// precision via iterative refinement.
pub fn mixed_precision_sparse_cholesky_solve<R: Runtime>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, f64>,
    solver_f32: &mut SparseCholesky<R, f32>,
    b: &DeviceVec<R, f64>,
    x: &mut DeviceVec<R, f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport> {
    let a_f32 = csr_cast_values::<R, f64, f32>(client, a);
    solver_f32.factorize(client, &a_f32)?;
    mixed_precision_sparse_cholesky_refine(client, a, solver_f32, b, x, config)
}

/// Solve an `f64` general square dense system `A x = b` using `f32` LU factorization ([`getrf`])
/// followed by `f64`-residual iterative refinement.
pub fn mixed_precision_dense_lu_solve<R: Runtime>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, f64>,
    b: &DeviceVec<R, f64>,
    x: &mut DeviceVec<R, f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport> {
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

    let mut lu_f32 = cast_dense::<R, f64, f32>(client, a);
    let pivots = getrf(client, &mut lu_f32)?;

    let b_norm = nrm2(client, b)?;
    let tol = config.atol.max(config.rtol * b_norm);

    let mut r_f64 = DeviceVec::<R, f64>::uninit(client, n);
    let mut d_f32 = DeviceVec::<R, f32>::uninit(client, n);
    let (cc, cd) = launch_config_1d(n);

    cast_vec_into(client, b, &mut d_f32)?;
    getrs_vec(client, Transpose::NoTrans, &lu_f32, &pivots, &mut d_f32)?;
    cast_vec_into(client, &d_f32, x)?;

    let mut last_resid = f64::INFINITY;
    for iter in 0..=config.max_iters {
        r_f64.copy_from(client, b)?;
        gemv(client, Transpose::NoTrans, -1.0f64, a, x, 1.0f64, &mut r_f64)?;
        let r_norm = nrm2(client, &r_f64)?;
        last_resid = r_norm;
        if r_norm <= tol || iter == config.max_iters {
            let rel = if b_norm > 0.0 { r_norm / b_norm } else { r_norm };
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
            add_f32_to_f64_kernel::launch_unchecked::<R>(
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
fn refine_sparse_direct_f32<R: Runtime, S: DirectSolver<R, f32> + ?Sized>(
    client: &ComputeClient<R>,
    context: &'static str,
    a: &CsrMatrix<R, f64>,
    solver_f32: &mut S,
    b: &DeviceVec<R, f64>,
    x: &mut DeviceVec<R, f64>,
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

    let mut r_f64 = DeviceVec::<R, f64>::uninit(client, n);
    let mut r_f32 = DeviceVec::<R, f32>::uninit(client, n);
    let mut d_f32 = DeviceVec::<R, f32>::uninit(client, n);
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
            let rel = if b_norm > 0.0 { r_norm / b_norm } else { r_norm };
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
            add_f32_to_f64_kernel::launch_unchecked::<R>(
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

/// Refine an `f64` sparse symmetric indefinite solve `A x = b` using an already-factored `f32`
/// [`SparseLdlt`] solver and `f64` [`csr_spmv`] residuals.
pub fn mixed_precision_sparse_ldlt_refine<R: Runtime>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, f64>,
    solver_f32: &mut SparseLdlt<R, f32>,
    b: &DeviceVec<R, f64>,
    x: &mut DeviceVec<R, f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport> {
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

/// Factor an `f64` sparse symmetric indefinite matrix in `f32` via a pre-analyzed
/// [`SparseLdlt<R, f32>`] and solve `A x = b` to full `f64` precision via iterative refinement.
pub fn mixed_precision_sparse_ldlt_solve<R: Runtime>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, f64>,
    solver_f32: &mut SparseLdlt<R, f32>,
    b: &DeviceVec<R, f64>,
    x: &mut DeviceVec<R, f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport> {
    let a_f32 = csr_cast_values::<R, f64, f32>(client, a);
    solver_f32.factorize(client, &a_f32)?;
    mixed_precision_sparse_ldlt_refine(client, a, solver_f32, b, x, config)
}

/// Refine an `f64` sparse general unsymmetric solve `A x = b` using an already-factored `f32`
/// [`SparseLu`] solver and `f64` [`csr_spmv`] residuals.
pub fn mixed_precision_sparse_lu_refine<R: Runtime>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, f64>,
    solver_f32: &mut SparseLu<R, f32>,
    b: &DeviceVec<R, f64>,
    x: &mut DeviceVec<R, f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport> {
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

/// Factor an `f64` sparse general unsymmetric matrix in `f32` via a pre-analyzed
/// [`SparseLu<R, f32>`] and solve `A x = b` to full `f64` precision via iterative refinement.
pub fn mixed_precision_sparse_lu_solve<R: Runtime>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, f64>,
    solver_f32: &mut SparseLu<R, f32>,
    b: &DeviceVec<R, f64>,
    x: &mut DeviceVec<R, f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport> {
    let a_f32 = csr_cast_values::<R, f64, f32>(client, a);
    solver_f32.factorize(client, &a_f32)?;
    mixed_precision_sparse_lu_refine(client, a, solver_f32, b, x, config)
}

/// Adapter exposing any factorized `DirectSolver<R, f32>` as an `f64` [`Preconditioner`] for
/// Carson–Higham **GMRES-IR**.
struct F32DirectPreconditioner<'a, R: Runtime, S: DirectSolver<R, f32> + ?Sized> {
    solver: RefCell<&'a mut S>,
    r_f32: RefCell<DeviceVec<R, f32>>,
    z_f32: RefCell<DeviceVec<R, f32>>,
}

impl<R: Runtime, S: DirectSolver<R, f32> + ?Sized> Preconditioner<R, f64>
    for F32DirectPreconditioner<'_, R, S>
{
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, f64>,
        z: &mut DeviceVec<R, f64>,
    ) -> Result<()> {
        let mut r32 = self.r_f32.borrow_mut();
        let mut z32 = self.z_f32.borrow_mut();
        cast_vec_into(client, r, &mut r32)?;
        self.solver.borrow_mut().solve(client, &r32, &mut z32)?;
        cast_vec_into(client, &z32, z)
    }
}

/// Carson–Higham **GMRES-IR** mixed-precision iterative refinement: uses any factorized `f32`
/// [`DirectSolver`] (`DenseCholesky`, `DenseLu`, `SparseCholesky`, `SparseLdlt`, `SparseLu`,
/// `SparseQr`) as a right preconditioner inside `f64` Flexible GMRES on `op_f64`.
///
/// Unlike classical stationary iterative refinement (which requires $\kappa(A) \lesssim 10^7$ for
/// `f32` factors), GMRES-IR reliably converges to full `f64` accuracy (`~1e-13`) on much worse-
/// conditioned matrices ($\kappa(A)$ up to $\sim 10^{11}$).
pub fn mixed_precision_gmres_ir_refine<R, A, S>(
    client: &ComputeClient<R>,
    op_f64: &A,
    solver_f32: &mut S,
    b: &DeviceVec<R, f64>,
    x: &mut DeviceVec<R, f64>,
    config: &RefinementConfig,
) -> Result<RefinementReport>
where
    R: Runtime,
    A: LinearOperator<R, f64> + ?Sized,
    S: DirectSolver<R, f32> + ?Sized,
{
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
    let mut r_f32 = DeviceVec::<R, f32>::uninit(client, n);
    let mut z_f32 = DeviceVec::<R, f32>::uninit(client, n);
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

