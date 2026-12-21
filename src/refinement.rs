//! Mixed-precision (`f32` factorization + `f64` residual correction) iterative refinement for
//! dense and sparse SPD Cholesky solves.
//!
//! Mirrors Ceres Solver's `use_mixed_precision_solves` strategy: performs the $O(n^3)$ / multifrontal
//! factorization in `f32` (3×–10× faster on consumer GPUs with high FP32:FP64 throughput ratios)
//! and refines the solution with `f64` residual evaluations to full double-precision accuracy.

use cubecl::prelude::*;

use crate::blas1::{cast_vec_into, nrm2};
use crate::blas2::gemv;
use crate::cholesky::{potrf, potrs_vec};
use crate::dense::{DenseMatrix, cast_dense};
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::sparse_cholesky::SparseCholesky;
use crate::spmv::csr_spmv;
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
