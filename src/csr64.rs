//! Full 64-bit index (`i64`) sparse linear algebra and direct solver pipeline for
//! [`CsrMatrix64`].
//!
//! Standard 32-bit CSR containers (`i32` row pointers and column indices) overflow once a sparse
//! matrix exceeds `2³¹ - 1 ≈ 2.14 × 10⁹` nonzeros or dimension bounds—a threshold routinely
//! crossed in large-scale 3D finite-element meshes, power-grid and circuit simulations,
//! seismic/reservoir models, billion-edge web/social graphs, and `cuSPARSE`
//! `CUSPARSE_INDEX_64I` interoperability pipelines. This module extends [`CsrMatrix64`] beyond
//! basic [`csr_spmv_i64`] with a complete 64-bit sparse ecosystem:
//!
//! - **Krylov & Eigensolver Integration**: [`CsrMatrix64`] implements
//!   [`crate::traits::LinearOperator`] so 64-bit matrices plug directly into iterative solvers
//!   (`pcg_solve`, `gmres_solve`, `bicgstab_solve`, `minres_solve`), eigensolvers
//!   (`lobpcg_solve`, `lanczos_eig`, `arnoldi_eig`), and matrix-function routines (`expmv`).
//! - **High-Throughput 64-bit SpMV**: [`csr_spmv_op_i64`] computes `y ← α op(A) x + β y` for
//!   both `NoTrans` and `Trans`, automatically selecting a warp-per-row subgroup reduction kernel
//!   when hardware plane reductions are available and average row degree is at least 6.
//! - **Register-Tiled 64-bit SpMM**: [`csr_spmm_i64`] computes `Y ← α op(A) X + β Y` using
//!   4-column register tiling across dense right-hand sides.
//! - **64-bit CSR Structure & Algebra**: deterministic sorted transpose ([`csr_transpose_i64`]),
//!   sparse linear combination ([`csr_geam_i64`]), and Gustavson sparse-sparse matrix
//!   multiplication ([`csr_spgemm_i64`]).
//! - **Wavefront Level-Scheduled 64-bit Triangular Solve**: [`CsrTriangularAnalysis64`] paired
//!   with [`csr_sptrsv_i64`] schedules DAG wavefront levels into fused single-workgroup runs and
//!   multi-block wide levels.
//! - **Zero-Copy-Value-Sharing 64-bit Direct Solvers**: [`SparseCholesky64`], [`SparseLdlt64`],
//!   [`SparseLu64`], and [`SparseQr64`] cache the analyzed sparsity pattern and share the GPU
//!   value buffer directly across repeated numeric refactorizations with zero host transfers.
//!
//! # Portability of 64-bit Indexing
//!
//! All GPU kernels read raw little-endian `i64` index buffers via split `(lo, hi)` `u32` pairs.
//! This keeps every shader 100% portable to WebGPU/WGSL (`wide_index == false`, where native
//! 64-bit integers are unavailable) while automatically enabling full 64-bit addressing
//! (`wide_index == true`) on CUDA and Vulkan SPIR-V whenever `nnz > u32::MAX` or
//! `ncols > u32::MAX`.
//!
//! # References
//!
//! - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
//! - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006.
//! - I. S. Duff, R. G. Grimes, and J. G. Lewis, "Sparse Matrix Test Problems," *ACM Trans. Math.
//!   Softw.* 15(1):1–14, 1989.

use core::marker::PhantomData;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::dense::DenseMatrix;
use crate::descriptors::{Diag, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::ordering::Ordering;
use crate::sparse_cholesky::SparseCholesky;
use crate::sparse_ldlt::{Inertia, LdltConfig, SparseLdlt};
use crate::sparse_lu::{SparseLu, SparseLuConfig};
use crate::sparse_qr::SparseQr;
use crate::spmv::csr_spmv_i64;
use crate::sptrsv::WavefrontGroup;
use crate::symbolic::SupernodeConfig;
use crate::traits::DirectSolver;
use crate::types::{
    CsrMatrix, CsrMatrix64, DeviceVec, WORKGROUP_SIZE, launch_config_1d, max_fused_workgroup_size,
    plane_reduction_dim,
};

// ============================================================================
// High-Throughput 64-bit SpMV (Warp-per-Row + Transpose + LinearOperator)
// ============================================================================

/// Warp-per-row deterministic 64-bit CSR SpMV using `plane_sum` reduction across each row's
/// nonzeros (reads split `(lo, hi)` `u32` pairs from raw `i64` buffers).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_spmv_i64_warp_kernel<F: Float + CubeElement>(
    row_ptr_u32: &[u32],
    col_ind_u32: &[u32],
    values: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nrows_u32: u32,
    #[comptime] beta_is_zero: bool,
    #[comptime] wide_index: bool,
    #[comptime] plane_dim: u32,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let warps_per_cta = (CUBE_DIM_X / plane_dim) as usize;
    let warp_in_cta = (UNIT_POS_X / plane_dim) as usize;
    let lane = (UNIT_POS_X % plane_dim) as usize;
    let total_warps = (CUBE_COUNT_X as usize) * warps_per_cta;
    let nrows = nrows_u32 as usize;

    let mut row = (CUBE_POS_X as usize) * warps_per_cta + warp_in_cta;
    while row < nrows {
        let start = if comptime!(wide_index) {
            let lo = row_ptr_u32[row * 2] as u64;
            let hi = row_ptr_u32[row * 2 + 1] as u64;
            ((hi << 32u64) | lo) as usize
        } else {
            row_ptr_u32[row * 2] as usize
        };
        let end = if comptime!(wide_index) {
            let lo = row_ptr_u32[(row + 1) * 2] as u64;
            let hi = row_ptr_u32[(row + 1) * 2 + 1] as u64;
            ((hi << 32u64) | lo) as usize
        } else {
            row_ptr_u32[(row + 1) * 2] as usize
        };

        let mut acc = F::new(0.0_f32);
        let mut idx = start + lane;
        while idx < end {
            let col = if comptime!(wide_index) {
                let lo = col_ind_u32[idx * 2] as u64;
                let hi = col_ind_u32[idx * 2 + 1] as u64;
                ((hi << 32u64) | lo) as usize
            } else {
                col_ind_u32[idx * 2] as usize
            };
            acc += values[idx] * x[col];
            idx += plane_dim as usize;
        }

        let sum = plane_sum(acc);
        if lane == 0 {
            if comptime!(beta_is_zero) {
                y[row] = alpha * sum;
            } else {
                y[row] = alpha * sum + beta * y[row];
            }
        }
        row += total_warps;
    }
}

/// Compute a 64-bit CSR sparse matrix-vector product supporting both `NoTrans` and `Trans`:
/// `y ← α op(A) x + β y`.
///
/// Designed for large-scale sparse matrices stored in 0-based 64-bit CSR format ([`CsrMatrix64`]),
/// including billion-edge graphs and 3D finite-element discretizations where `nnz > 2³¹ - 1`.
///
/// # Algorithm
///
/// - For [`Transpose::NoTrans`], computes the average number of nonzeros per row
///   `avg_nnz = nnz / max(nrows, 1)`. When `avg_nnz ≥ 6` and the active GPU backend supports
///   hardware subgroup/plane reductions, dispatches a deterministic warp-per-row kernel using
///   `plane_sum` reduction across each row's nonzeros with split `(lo, hi)` `u32` limb loads for
///   `i64` index buffers. Otherwise, falls back to the portable 1-thread-per-row [`csr_spmv_i64`]
///   kernel. When `beta == 0`, overwrites `y` directly without reading its prior contents
///   (BLAS-compliant `NaN`-safe overwrite semantics).
/// - For [`Transpose::Trans`], explicitly forms the deterministic sorted 64-bit transpose `Aᵀ` via
///   [`csr_transpose_i64`] and invokes the `NoTrans` path.
///
/// # References
///
/// - N. Bell and M. Garland, "Implementing Sparse Matrix-Vector Multiplication on
///   Throughput-Oriented Processors," *SC '09*, 2009.
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `trans`: Operation selector — [`Transpose::NoTrans`] computes `A x`; [`Transpose::Trans`]
///   computes `Aᵀ x`.
/// - `alpha`: Scalar multiplier applied to `op(A) x`.
/// - `a`: Device-resident 0-based 64-bit CSR matrix of shape `m × n` (`i64` `row_ptr` and
///   `col_ind`).
/// - `x`: Input dense device vector of length `n` (`NoTrans`) or `m` (`Trans`).
/// - `beta`: Scalar multiplier applied to the existing contents of `y` (`beta == 0` overwrites
///   `y` without reading it).
/// - `y`: In-place output dense device vector of length `m` (`NoTrans`) or `n` (`Trans`).
///
/// # Returns
///
/// `Ok(())` after enqueueing the GPU SpMV computation on `client`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `x.len()` or `y.len()` does not match the
///   dimensions of `op(A)`.
/// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if transposing `a`
///   under [`Transpose::Trans`] fails during host readback or re-upload.
pub fn csr_spmv_op_i64<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans: Transpose,
    alpha: F,
    a: &CsrMatrix64<F>,
    x: &DeviceVec<F>,
    beta: F,
    y: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "csr_spmv_op_i64")?;
    match trans {
        Transpose::NoTrans => {
            if x.len() != a.ncols() {
                return Err(LibreSparseError::DimensionMismatch {
                    context: "csr_spmv_op_i64 (x vs A.ncols)",
                    expected: a.ncols(),
                    actual: x.len(),
                });
            }
            if y.len() != a.nrows() {
                return Err(LibreSparseError::DimensionMismatch {
                    context: "csr_spmv_op_i64 (y vs A.nrows)",
                    expected: a.nrows(),
                    actual: y.len(),
                });
            }
            if a.nrows() == 0 {
                return Ok(());
            }

            let avg_nnz = a.nnz() / a.nrows().max(1);
            if avg_nnz >= 6
                && let Some(plane_dim) = plane_reduction_dim(client)
            {
                let warps_per_cta = WORKGROUP_SIZE / plane_dim;
                let blocks = (a.nrows() as u32).div_ceil(warps_per_cta).clamp(1, 65535);
                let beta_is_zero = beta == F::new(0.0);
                let wide_index = a.nnz() > u32::MAX as usize || a.ncols() > u32::MAX as usize;
                unsafe {
                    csr_spmv_i64_warp_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks, 1, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        a.row_ptr_u32_arg(),
                        a.col_ind_u32_arg(),
                        a.values_arg(),
                        x.as_array_arg(),
                        y.as_array_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        a.nrows() as u32,
                        beta_is_zero,
                        wide_index,
                        plane_dim,
                    );
                }
                return Ok(());
            }

            csr_spmv_i64(client, alpha, a, x, beta, y)
        }
        Transpose::Trans => {
            if x.len() != a.nrows() {
                return Err(LibreSparseError::DimensionMismatch {
                    context: "csr_spmv_op_i64 Trans (x vs A.nrows)",
                    expected: a.nrows(),
                    actual: x.len(),
                });
            }
            if y.len() != a.ncols() {
                return Err(LibreSparseError::DimensionMismatch {
                    context: "csr_spmv_op_i64 Trans (y vs A.ncols)",
                    expected: a.ncols(),
                    actual: y.len(),
                });
            }
            let at = csr_transpose_i64(client, a)?;
            csr_spmv_op_i64(client, Transpose::NoTrans, alpha, &at, x, beta, y)
        }
    }
}

// ============================================================================
// 64-bit GPU CSR × Dense SpMM (`csr_spmm_i64`)
// ============================================================================

/// Portable 64-bit CSR × Dense SpMM (`Y <- alpha * A * X + beta * Y`) with 4-column register
/// tiling across RHS columns (reads `row_ptr`/`col_ind` via split `(lo, hi)` `u32` pairs).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_spmm_i64_kernel<F: Float + CubeElement>(
    row_ptr_u32: &[u32],
    col_ind_u32: &[u32],
    values: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nrows_u32: u32,
    ncols_a_u32: u32,
    nrhs_u32: u32,
    #[comptime] beta_is_zero: bool,
    #[comptime] wide_index: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    let ncols_a = ncols_a_u32 as usize;
    let nrhs = nrhs_u32 as usize;

    while row < nrows {
        let start = if comptime!(wide_index) {
            let lo = row_ptr_u32[row * 2] as u64;
            let hi = row_ptr_u32[row * 2 + 1] as u64;
            ((hi << 32u64) | lo) as usize
        } else {
            row_ptr_u32[row * 2] as usize
        };
        let end = if comptime!(wide_index) {
            let lo = row_ptr_u32[(row + 1) * 2] as u64;
            let hi = row_ptr_u32[(row + 1) * 2 + 1] as u64;
            ((hi << 32u64) | lo) as usize
        } else {
            row_ptr_u32[(row + 1) * 2] as usize
        };

        let mut c = 0usize;
        while c + 4 <= nrhs {
            let mut a0 = F::new(0.0_f32);
            let mut a1 = F::new(0.0_f32);
            let mut a2 = F::new(0.0_f32);
            let mut a3 = F::new(0.0_f32);
            let base0 = c * ncols_a;
            let base1 = (c + 1) * ncols_a;
            let base2 = (c + 2) * ncols_a;
            let base3 = (c + 3) * ncols_a;

            let mut k = start;
            while k < end {
                let col = if comptime!(wide_index) {
                    let lo = col_ind_u32[k * 2] as u64;
                    let hi = col_ind_u32[k * 2 + 1] as u64;
                    ((hi << 32u64) | lo) as usize
                } else {
                    col_ind_u32[k * 2] as usize
                };
                let v = values[k];
                a0 += v * x[base0 + col];
                a1 += v * x[base1 + col];
                a2 += v * x[base2 + col];
                a3 += v * x[base3 + col];
                k += 1;
            }

            let y0 = c * nrows + row;
            let y1 = (c + 1) * nrows + row;
            let y2 = (c + 2) * nrows + row;
            let y3 = (c + 3) * nrows + row;
            if comptime!(beta_is_zero) {
                y[y0] = alpha * a0;
                y[y1] = alpha * a1;
                y[y2] = alpha * a2;
                y[y3] = alpha * a3;
            } else {
                y[y0] = alpha * a0 + beta * y[y0];
                y[y1] = alpha * a1 + beta * y[y1];
                y[y2] = alpha * a2 + beta * y[y2];
                y[y3] = alpha * a3 + beta * y[y3];
            }
            c += 4;
        }

        while c < nrhs {
            let mut acc = F::new(0.0_f32);
            let x_base = c * ncols_a;
            let mut k = start;
            while k < end {
                let col = if comptime!(wide_index) {
                    let lo = col_ind_u32[k * 2] as u64;
                    let hi = col_ind_u32[k * 2 + 1] as u64;
                    ((hi << 32u64) | lo) as usize
                } else {
                    col_ind_u32[k * 2] as usize
                };
                acc += values[k] * x[x_base + col];
                k += 1;
            }
            let y_idx = c * nrows + row;
            if comptime!(beta_is_zero) {
                y[y_idx] = alpha * acc;
            } else {
                y[y_idx] = alpha * acc + beta * y[y_idx];
            }
            c += 1;
        }

        row += stride;
    }
}

/// Compute 64-bit GPU CSR × Dense sparse-dense matrix multiplication:
/// `Y ← α op(A) X + β Y`.
///
/// Commonly used in block Krylov solvers, LOBPCG/Lanczos block eigensolvers, and graph neural
/// network (GNN) message-passing layers on billion-edge graphs where `i32` CSR pointers overflow
/// (`nnz > 2³¹ - 1`).
///
/// # Algorithm
///
/// - For [`Transpose::NoTrans`], assigns one GPU thread per matrix row in a grid-stride loop and
///   tiles across the columns of `X` and `Y` in 4-column register tiles (plus a scalar remainder
///   loop when `nrhs % 4 ≠ 0`), amortizing 64-bit CSR index and value loads 4× across right-hand
///   sides. The `i64` `row_ptr` and `col_ind` buffers are read via split `(lo, hi)` `u32` limb
///   pairs (`wide_index = nnz > u32::MAX || ncols > u32::MAX`) for full WebGPU/WGSL, Vulkan, and
///   CUDA portability. When `beta == 0`, `Y` is overwritten without reading its prior contents.
/// - For [`Transpose::Trans`], computes the sorted 64-bit transpose `Aᵀ` via [`csr_transpose_i64`]
///   and dispatches the `NoTrans` kernel.
///
/// # References
///
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
/// - T. Gale, M. Zaharia, C. Young, and E. Elsen, "Sparse GPU Kernels for Deep Learning," *SC20*,
///   2020.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `trans`: Operation selector — [`Transpose::NoTrans`] computes `A X`; [`Transpose::Trans`]
///   computes `Aᵀ X`.
/// - `alpha`: Scalar multiplier applied to `op(A) X`.
/// - `a`: Device-resident 0-based 64-bit CSR matrix of shape `m × k`.
/// - `x`: Column-major dense input matrix ([`DenseMatrix`]) of shape `k × nrhs` (`NoTrans`) or
///   `m × nrhs` (`Trans`).
/// - `beta`: Scalar multiplier applied to the prior contents of `y` (`beta == 0` overwrites `y`
///   without reading it).
/// - `y`: In-place column-major dense output matrix ([`DenseMatrix`]) of shape `m × nrhs`
///   (`NoTrans`) or `k × nrhs` (`Trans`).
///
/// # Returns
///
/// `Ok(())` after enqueueing the 64-bit SpMM computation on `client`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `x.nrows()`, `y.nrows()`, or `y.ncols()` is
///   incompatible with `op(A)` and `x.ncols()`.
/// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if transposing `a`
///   under [`Transpose::Trans`] fails.
pub fn csr_spmm_i64<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans: Transpose,
    alpha: F,
    a: &CsrMatrix64<F>,
    x: &DenseMatrix<F>,
    beta: F,
    y: &mut DenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "csr_spmm_i64")?;
    match trans {
        Transpose::NoTrans => {
            if x.nrows() != a.ncols() {
                return Err(LibreSparseError::DimensionMismatch {
                    context: "csr_spmm_i64 (X.nrows vs A.ncols)",
                    expected: a.ncols(),
                    actual: x.nrows(),
                });
            }
            if y.nrows() != a.nrows() {
                return Err(LibreSparseError::DimensionMismatch {
                    context: "csr_spmm_i64 (Y.nrows vs A.nrows)",
                    expected: a.nrows(),
                    actual: y.nrows(),
                });
            }
            if y.ncols() != x.ncols() {
                return Err(LibreSparseError::DimensionMismatch {
                    context: "csr_spmm_i64 (Y.ncols vs X.ncols)",
                    expected: x.ncols(),
                    actual: y.ncols(),
                });
            }
            if a.nrows() == 0 || x.ncols() == 0 {
                return Ok(());
            }

            let beta_is_zero = beta == F::new(0.0);
            let wide_index = a.nnz() > u32::MAX as usize || a.ncols() > u32::MAX as usize;
            let (cc, cd) = launch_config_1d(a.nrows());
            unsafe {
                csr_spmm_i64_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    a.row_ptr_u32_arg(),
                    a.col_ind_u32_arg(),
                    a.values_arg(),
                    x.as_array_arg(),
                    y.as_array_arg(),
                    InputScalar::new(alpha, F::elem_type_native()),
                    InputScalar::new(beta, F::elem_type_native()),
                    a.nrows() as u32,
                    a.ncols() as u32,
                    x.ncols() as u32,
                    beta_is_zero,
                    wide_index,
                );
            }
            Ok(())
        }
        Transpose::Trans => {
            let at = csr_transpose_i64(client, a)?;
            csr_spmm_i64(client, Transpose::NoTrans, alpha, &at, x, beta, y)
        }
    }
}

// ============================================================================
// 64-bit CSR Transpose, GEAM (`alpha*A + beta*B`), and SpGEMM (`A * B`)
// ============================================================================

/// Compute the deterministic sorted 64-bit CSR transpose `Aᵀ` producing a [`CsrMatrix64`].
///
/// # Algorithm
///
/// Performs a classic two-pass linear-time counting transpose (`O(nrows + ncols + nnz)`) with
/// 64-bit `i64` offsets:
/// 1. Counts nonzeros per column of `A` and computes an exclusive prefix sum to form the
///    transposed `row_ptr` of length `ncols + 1`.
/// 2. Iterates rows `r = 0..nrows` in ascending order and scatters `(r, values[k])` into row `c`
///    of `Aᵀ`. Because source rows are visited monotonically, every row of `Aᵀ` is guaranteed to
///    have strictly ascending column indices without requiring a separate sort pass.
///
/// # References
///
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006 (Chapter 2, `cs_transpose`).
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `a`: Device-resident 0-based 64-bit CSR matrix of shape `m × n`.
///
/// # Returns
///
/// A new device-resident, row-sorted [`CsrMatrix64`] of shape `n × m` representing `Aᵀ`.
///
/// # Errors
///
/// - [`LibreSparseError::DeviceError`] if reading `a` from the GPU fails.
/// - [`LibreSparseError::InvalidCsr`] if validating or uploading the transposed 64-bit CSR arrays
///   fails.
pub fn csr_transpose_i64<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &CsrMatrix64<F>,
) -> Result<CsrMatrix64<F>> {
    crate::context::require_float_support::<F>(client, "csr_transpose_i64")?;
    let nrows = a.nrows();
    let ncols = a.ncols();
    let nnz = a.nnz();
    if nnz == 0 {
        return CsrMatrix64::from_host(client, ncols, nrows, &vec![0i64; ncols + 1], &[], &[]);
    }

    let (rp, ci, vals) = a.to_host(client)?;
    let mut t_rp = vec![0i64; ncols + 1];
    for &c in &ci {
        t_rp[c as usize + 1] += 1;
    }
    for c in 0..ncols {
        t_rp[c + 1] += t_rp[c];
    }
    let mut write_pos = t_rp.clone();
    let mut t_ci = vec![0i64; nnz];
    let mut t_vals = vec![F::new(0.0); nnz];
    for r in 0..nrows {
        let start = rp[r] as usize;
        let end = rp[r + 1] as usize;
        for k in start..end {
            let c = ci[k] as usize;
            let dst = write_pos[c] as usize;
            write_pos[c] += 1;
            t_ci[dst] = r as i64;
            t_vals[dst] = vals[k];
        }
    }

    CsrMatrix64::from_host(client, ncols, nrows, &t_rp, &t_ci, &t_vals)
}

/// Compute the 64-bit sparse matrix linear combination `C = α A + β B`, producing a sorted
/// [`CsrMatrix64`].
///
/// # Algorithm
///
/// Uses a row-wise sparse accumulator (SPA) with a timestamp marker array of length `ncols`
/// (avoiding `O(ncols)` clearing between rows). For each row `r`, entries from `A` scaled by
/// `alpha` and entries from `B` scaled by `beta` are merged into the accumulator, the active
/// column indices are sorted in ascending order, and the resulting entries are appended to the
/// 64-bit CSR buffers (`i64` `row_ptr` and `col_ind`). Explicit numerical zeros arising from
/// cancellation are retained in the structural union of `spy(A) ∪ spy(B)`.
///
/// # References
///
/// - J. R. Gilbert, C. Moler, and R. Schreiber, "Sparse Matrices in MATLAB: Design and
///   Implementation," *SIAM J. Matrix Anal. Appl.* 13(1):333–356, 1992.
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006 (Chapter 2, `cs_add`).
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `alpha`: Scalar multiplier applied to `a`.
/// - `a`: First device-resident 0-based 64-bit CSR matrix of shape `m × n`.
/// - `beta`: Scalar multiplier applied to `b`.
/// - `b`: Second device-resident 0-based 64-bit CSR matrix of shape `m × n`.
///
/// # Returns
///
/// A new device-resident, row-sorted [`CsrMatrix64`] of shape `m × n` representing `α A + β B`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` and `b` do not have identical shapes.
/// - [`LibreSparseError::DeviceError`] if reading `a` or `b` from the GPU fails.
/// - [`LibreSparseError::InvalidCsr`] if constructing the output [`CsrMatrix64`] fails validation.
pub fn csr_geam_i64<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    alpha: F,
    a: &CsrMatrix64<F>,
    beta: F,
    b: &CsrMatrix64<F>,
) -> Result<CsrMatrix64<F>> {
    crate::context::require_float_support::<F>(client, "csr_geam_i64")?;
    if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_geam_i64 (A vs B shape)",
            expected: a.nrows(),
            actual: b.nrows(),
        });
    }
    let nrows = a.nrows();
    let ncols = a.ncols();
    let (arp, aci, aval) = a.to_host(client)?;
    let (brp, bci, bval) = b.to_host(client)?;

    let mut marker = vec![usize::MAX; ncols];
    let mut acc = vec![F::new(0.0); ncols];
    let mut row_cols: Vec<usize> = Vec::new();

    let mut crp = vec![0i64; nrows + 1];
    let mut cci: Vec<i64> = Vec::with_capacity(a.nnz() + b.nnz());
    let mut cval: Vec<F> = Vec::with_capacity(a.nnz() + b.nnz());

    for r in 0..nrows {
        row_cols.clear();
        for k in (arp[r] as usize)..(arp[r + 1] as usize) {
            let c = aci[k] as usize;
            if marker[c] != r {
                marker[c] = r;
                acc[c] = alpha * aval[k];
                row_cols.push(c);
            } else {
                acc[c] += alpha * aval[k];
            }
        }
        for k in (brp[r] as usize)..(brp[r + 1] as usize) {
            let c = bci[k] as usize;
            if marker[c] != r {
                marker[c] = r;
                acc[c] = beta * bval[k];
                row_cols.push(c);
            } else {
                acc[c] += beta * bval[k];
            }
        }
        row_cols.sort_unstable();
        for &c in &row_cols {
            cci.push(c as i64);
            cval.push(acc[c]);
        }
        crp[r + 1] = cci.len() as i64;
    }

    CsrMatrix64::from_host(client, nrows, ncols, &crp, &cci, &cval)
}

/// Compute 64-bit sparse-sparse matrix multiplication `C = A · B` using Gustavson's row-wise
/// algorithm with `i64` offsets and sorted output column indices, returning a [`CsrMatrix64`].
///
/// Essential for Galerkin coarse-grid assembly (`Pᵀ A P`) in algebraic multigrid (AMG),
/// multi-hop graph adjacency products, and sparse matrix squaring on huge graphs where the
/// product's nonzero count can exceed `2³¹ - 1`.
///
/// # Algorithm
///
/// Implements Gustavson's row-by-row CSR SpGEMM with a dense sparse accumulator (SPA) and
/// row-stamped marker array of length `n = B.ncols()`. For each row `i` of `A`, iterates over
/// nonzeros `(k, A[i, k])` and accumulates `A[i, k] · B[k, j]` into `acc[j]` for every nonzero
/// `(j, B[k, j])` in row `k` of `B`. The discovered column list is sorted in ascending order and
/// emitted into 64-bit `i64` CSR buffers. Total work is `O(flops + m + nnz(C) log deg(C))`.
///
/// # References
///
/// - F. G. Gustavson, "Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
///   Transposition," *ACM Trans. Math. Softw.* 4(3):250–269, 1978.
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006 (Chapter 2, `cs_multiply`).
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `a`: Left device-resident 0-based 64-bit CSR matrix of shape `m × k`.
/// - `b`: Right device-resident 0-based 64-bit CSR matrix of shape `k × n`.
///
/// # Returns
///
/// A new device-resident, row-sorted [`CsrMatrix64`] of shape `m × n` representing `A · B`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a.ncols() != b.nrows()`.
/// - [`LibreSparseError::DeviceError`] if reading `a` or `b` from the GPU fails.
/// - [`LibreSparseError::InvalidCsr`] if constructing the output [`CsrMatrix64`] fails validation.
pub fn csr_spgemm_i64<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &CsrMatrix64<F>,
    b: &CsrMatrix64<F>,
) -> Result<CsrMatrix64<F>> {
    crate::context::require_float_support::<F>(client, "csr_spgemm_i64")?;
    if a.ncols() != b.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_spgemm_i64 (A.ncols vs B.nrows)",
            expected: a.ncols(),
            actual: b.nrows(),
        });
    }
    let m = a.nrows();
    let n = b.ncols();
    if m == 0 || n == 0 || a.nnz() == 0 || b.nnz() == 0 {
        return CsrMatrix64::from_host(client, m, n, &vec![0i64; m + 1], &[], &[]);
    }

    let (arp, aci, aval) = a.to_host(client)?;
    let (brp, bci, bval) = b.to_host(client)?;

    let mut marker = vec![usize::MAX; n];
    let mut acc = vec![F::new(0.0); n];
    let mut row_cols: Vec<usize> = Vec::new();

    let mut crp = vec![0i64; m + 1];
    let mut cci: Vec<i64> = Vec::with_capacity((a.nnz() + b.nnz()).max(m));
    let mut cval: Vec<F> = Vec::with_capacity((a.nnz() + b.nnz()).max(m));

    for i in 0..m {
        row_cols.clear();
        let a_start = arp[i] as usize;
        let a_end = arp[i + 1] as usize;
        for ka in a_start..a_end {
            let k = aci[ka] as usize;
            let aik = aval[ka];
            let b_start = brp[k] as usize;
            let b_end = brp[k + 1] as usize;
            for kb in b_start..b_end {
                let j = bci[kb] as usize;
                let prod = aik * bval[kb];
                if marker[j] != i {
                    marker[j] = i;
                    acc[j] = prod;
                    row_cols.push(j);
                } else {
                    acc[j] += prod;
                }
            }
        }
        row_cols.sort_unstable();
        for &j in &row_cols {
            cci.push(j as i64);
            cval.push(acc[j]);
        }
        crp[i + 1] = cci.len() as i64;
    }

    CsrMatrix64::from_host(client, m, n, &crp, &cci, &cval)
}

// ============================================================================
// 64-bit Wavefront GPU Sparse Triangular Solve (`CsrTriangularAnalysis64` + `csr_sptrsv_i64`)
// ============================================================================

const FUSED_LEVEL_MAX_WIDTH_64: usize = 1024;

/// Wide-level GPU wavefront kernel for 64-bit CSR triangular solve (`i64` buffers read as
/// split `(lo, hi)` `u32` pairs for 100% WGSL portability).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_sptrsv_i64_wide_kernel<F: Float + CubeElement>(
    row_ptr_u32: &[u32],
    col_ind_u32: &[u32],
    values: &[F],
    level_rows: &[u32],
    b: &[F],
    x: &mut [F],
    level_start_u32: u32,
    level_count_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
    #[comptime] wide_index: bool,
) {
    let mut local = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let level_start = level_start_u32 as usize;
    let level_count = level_count_u32 as usize;

    while local < level_count {
        let row = level_rows[level_start + local] as usize;
        let start = if comptime!(wide_index) {
            let lo = row_ptr_u32[row * 2] as u64;
            let hi = row_ptr_u32[row * 2 + 1] as u64;
            ((hi << 32u64) | lo) as usize
        } else {
            row_ptr_u32[row * 2] as usize
        };
        let end = if comptime!(wide_index) {
            let lo = row_ptr_u32[(row + 1) * 2] as u64;
            let hi = row_ptr_u32[(row + 1) * 2 + 1] as u64;
            ((hi << 32u64) | lo) as usize
        } else {
            row_ptr_u32[(row + 1) * 2] as usize
        };

        let mut sum = b[row];
        let mut diag_val = F::new(1.0_f32);
        let mut idx = start;
        while idx < end {
            let col = if comptime!(wide_index) {
                let lo = col_ind_u32[idx * 2] as u64;
                let hi = col_ind_u32[idx * 2 + 1] as u64;
                ((hi << 32u64) | lo) as usize
            } else {
                col_ind_u32[idx * 2] as usize
            };
            if col == row {
                if comptime!(!is_unit) {
                    diag_val = values[idx];
                }
            } else if comptime!(is_lower) {
                if col < row {
                    sum -= values[idx] * x[col];
                }
            } else if col > row {
                sum -= values[idx] * x[col];
            }
            idx += 1;
        }

        if comptime!(is_unit) {
            x[row] = sum;
        } else {
            x[row] = sum / diag_val;
        }

        local += stride;
    }
}

/// Fused single-CTA super-level kernel for narrow/medium 64-bit wavefront levels synchronized via
/// `sync_storage()`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_sptrsv_i64_fused_kernel<F: Float + CubeElement>(
    row_ptr_u32: &[u32],
    col_ind_u32: &[u32],
    values: &[F],
    level_rows: &[u32],
    level_offsets: &[u32],
    b: &[F],
    x: &mut [F],
    lvl_start_u32: u32,
    lvl_end_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
    #[comptime] wide_index: bool,
) {
    let tid = UNIT_POS_X as usize;
    let nthreads = CUBE_DIM_X as usize;
    let mut lvl = lvl_start_u32 as usize;
    let lvl_end = lvl_end_u32 as usize;

    while lvl < lvl_end {
        let off_start = level_offsets[lvl] as usize;
        let off_end = level_offsets[lvl + 1] as usize;
        let count = off_end - off_start;

        let mut local = tid;
        while local < count {
            let row = level_rows[off_start + local] as usize;
            let start = if comptime!(wide_index) {
                let lo = row_ptr_u32[row * 2] as u64;
                let hi = row_ptr_u32[row * 2 + 1] as u64;
                ((hi << 32u64) | lo) as usize
            } else {
                row_ptr_u32[row * 2] as usize
            };
            let end = if comptime!(wide_index) {
                let lo = row_ptr_u32[(row + 1) * 2] as u64;
                let hi = row_ptr_u32[(row + 1) * 2 + 1] as u64;
                ((hi << 32u64) | lo) as usize
            } else {
                row_ptr_u32[(row + 1) * 2] as usize
            };

            let mut sum = b[row];
            let mut diag_val = F::new(1.0_f32);
            let mut idx = start;
            while idx < end {
                let col = if comptime!(wide_index) {
                    let lo = col_ind_u32[idx * 2] as u64;
                    let hi = col_ind_u32[idx * 2 + 1] as u64;
                    ((hi << 32u64) | lo) as usize
                } else {
                    col_ind_u32[idx * 2] as usize
                };
                if col == row {
                    if comptime!(!is_unit) {
                        diag_val = values[idx];
                    }
                } else if comptime!(is_lower) {
                    if col < row {
                        sum -= values[idx] * x[col];
                    }
                } else if col > row {
                    sum -= values[idx] * x[col];
                }
                idx += 1;
            }

            if comptime!(is_unit) {
                x[row] = sum;
            } else {
                x[row] = sum / diag_val;
            }
            local += nthreads;
        }
        sync_storage();
        lvl += 1;
    }
}

/// Precomputed DAG wavefront schedule for 64-bit GPU CSR sparse triangular solves
/// ([`csr_sptrsv_i64`], [`crate::sparse_ops::csr_spsm_i64`], and complex 64-bit triangular solves).
///
/// # Common Use Cases
///
/// Used in large-scale 3D finite-element meshes, power-grid/circuit simulations, and billion-edge
/// graph systems where 32-bit CSR pointers overflow (`nnz > 2³¹ - 1`) or `cuSPARSE`
/// `CUSPARSE_INDEX_64I` compatibility is required. Computing the level-set dependency schedule
/// once during analysis allows repeated triangular solves (e.g., ILU/IC preconditioning inside
/// Krylov iterations or Newton-Raphson time-stepping with fixed sparsity pattern) to run purely on
/// the GPU without re-analyzing the DAG.
///
/// # Algorithm
///
/// Builds the directed acyclic dependency graph induced by the lower (`col < row`) or upper
/// (`col > row`) triangle, partitions rows into independent wavefront levels where all rows in a
/// level can be solved in parallel, and merges consecutive narrow levels (`width ≤ 1024`) into
/// fused single-workgroup runs synchronized via `sync_storage()` while keeping wide levels as
/// multi-block dispatches.
///
/// # References
///
/// - M. Naumov, "Parallel Solution of Sparse Triangular Linear Systems in the Preconditioned
///   Iterative Methods on the GPU," NVIDIA Technical Report NVR-2011-001, 2011.
/// - W. Liu, A. Li, J. Hogg, I. S. Duff, and B. Vinter, "A Synchronization-Free Algorithm for
///   Parallel Sparse Triangular Solves," *Euro-Par 2016*, LNCS 9833, pp. 617–630, 2016.
pub struct CsrTriangularAnalysis64 {
    pub(crate) n: usize,
    pub(crate) uplo: Uplo,
    pub(crate) num_levels: usize,
    pub(crate) expected_pattern_id: Option<u64>,
    pub(crate) level_rows: Handle,
    pub(crate) level_offsets_dev: Handle,
    pub(crate) groups: Vec<WavefrontGroup>,
    _marker: PhantomData<()>,
}

impl CsrTriangularAnalysis64 {
    /// Analyze a device-resident square [`CsrMatrix64`] to build a reusable GPU wavefront
    /// schedule for lower or upper triangular solves.
    ///
    /// Records the matrix's `pattern_id` so subsequent calls to [`csr_sptrsv_i64`] or
    /// [`crate::sparse_ops::csr_spsm_i64`] reject matrices with mismatched sparsity patterns.
    ///
    /// # Algorithm
    ///
    /// Downloads only the sparsity pattern `(row_ptr, col_ind)` from device memory and delegates
    /// to [`Self::analyze_i64`] to compute topological level sets and fused/wide wavefront groups.
    ///
    /// # References
    ///
    /// - M. Naumov, NVIDIA Technical Report NVR-2011-001, 2011.
    /// - W. Liu, A. Li, J. Hogg, I. S. Duff, and B. Vinter, *Euro-Par 2016*, pp. 617–630, 2016.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Square device-resident 0-based 64-bit CSR matrix (`nrows == ncols`). Only the
    ///   strict triangle selected by `uplo` affects the dependency DAG.
    /// - `uplo`: Triangle selector — [`Uplo::Lower`] analyzes forward substitution (`L x = b`);
    ///   [`Uplo::Upper`] analyzes backward substitution (`U x = b`).
    ///
    /// # Returns
    ///
    /// A device-resident [`CsrTriangularAnalysis64`] bound to `a`'s sparsity pattern.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::DeviceError`] if downloading `a`'s index arrays fails.
    /// - [`LibreSparseError::InvalidCsr`] if the downloaded CSR pattern fails structural checks.
    pub fn analyze_csr64<F: Float + CubeElement>(
        client: &Client,
        a: &CsrMatrix64<F>,
        uplo: Uplo,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr64")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CsrTriangularAnalysis64::analyze_csr64 (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let (row_ptr, col_ind) = a.pattern_to_host(client)?;
        let mut analysis = Self::analyze_i64(client, a.nrows(), &row_ptr, &col_ind, uplo)?;
        analysis.expected_pattern_id = Some(a.pattern_id());
        Ok(analysis)
    }

    /// Analyze a host 0-based 64-bit CSR sparsity pattern `(n, row_ptr, col_ind)` to construct a
    /// reusable GPU wavefront schedule for lower or upper triangular solves.
    ///
    /// # Algorithm
    ///
    /// Computes the longest-path DAG depth `level[i]` for every row `i ∈ [0, n)` in `O(n + nnz)`
    /// time (scanning forward for [`Uplo::Lower`] over `col < i`, or backward for [`Uplo::Upper`]
    /// over `col > i`), buckets rows by level into `level_rows` and `level_offsets`, and groups
    /// runs of consecutive levels with `width ≤ 1024` into single-CTA fused batches to minimize
    /// kernel-launch overhead on deep narrow DAGs.
    ///
    /// # References
    ///
    /// - M. Naumov, NVIDIA Technical Report NVR-2011-001, 2011.
    /// - W. Liu, A. Li, J. Hogg, I. S. Duff, and B. Vinter, *Euro-Par 2016*, pp. 617–630, 2016.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client used to upload the schedule buffers.
    /// - `n`: Matrix dimension (number of rows and columns).
    /// - `row_ptr`: 0-based 64-bit CSR row pointer array of length `n + 1`.
    /// - `col_ind`: 0-based 64-bit CSR column index array of length `row_ptr[n]`.
    /// - `uplo`: Triangle selector — [`Uplo::Lower`] for lower-triangular forward substitution or
    ///   [`Uplo::Upper`] for upper-triangular backward substitution.
    ///
    /// # Returns
    ///
    /// A [`CsrTriangularAnalysis64`] whose device buffers hold the computed wavefront schedule
    /// (with `expected_pattern_id = None`, allowing reuse across compatible matrices of dimension
    /// `n`).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `row_ptr.len() != n + 1`.
    pub fn analyze_i64(
        client: &Client,
        n: usize,
        row_ptr: &[i64],
        col_ind: &[i64],
        uplo: Uplo,
    ) -> Result<Self> {
        if row_ptr.len() != n + 1 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "CsrTriangularAnalysis64: row_ptr len {} != n + 1 ({})",
                row_ptr.len(),
                n + 1
            )));
        }
        if n == 0 {
            let dummy = client.create_from_slice(u32::as_bytes(&[0u32]));
            return Ok(Self {
                n: 0,
                uplo,
                num_levels: 0,
                expected_pattern_id: None,
                level_rows: dummy.clone(),
                level_offsets_dev: dummy,
                groups: Vec::new(),
                _marker: PhantomData,
            });
        }

        let mut levels = vec![0usize; n];
        let mut max_lvl = 0usize;
        match uplo {
            Uplo::Lower => {
                for i in 0..n {
                    let mut lvl = 0usize;
                    for &col in &col_ind[(row_ptr[i] as usize)..(row_ptr[i + 1] as usize)] {
                        let c = col as usize;
                        if c < i {
                            lvl = lvl.max(levels[c] + 1);
                        }
                    }
                    levels[i] = lvl;
                    max_lvl = max_lvl.max(lvl);
                }
            }
            Uplo::Upper => {
                for i in (0..n).rev() {
                    let mut lvl = 0usize;
                    for &col in &col_ind[(row_ptr[i] as usize)..(row_ptr[i + 1] as usize)] {
                        let c = col as usize;
                        if c > i {
                            lvl = lvl.max(levels[c] + 1);
                        }
                    }
                    levels[i] = lvl;
                    max_lvl = max_lvl.max(lvl);
                }
            }
        }

        let num_levels = max_lvl + 1;
        let mut counts = vec![0usize; num_levels];
        for &l in &levels {
            counts[l] += 1;
        }
        let mut level_offsets = vec![0u32; num_levels + 1];
        for l in 0..num_levels {
            level_offsets[l + 1] = level_offsets[l] + counts[l] as u32;
        }
        let mut cursor = level_offsets.clone();
        let mut level_rows_host = vec![0u32; n];
        for (row, &l) in levels.iter().enumerate() {
            let pos = cursor[l] as usize;
            cursor[l] += 1;
            level_rows_host[pos] = row as u32;
        }

        let max_wg = max_fused_workgroup_size(client);
        let mut groups = Vec::new();
        let mut l = 0usize;
        while l < num_levels {
            let count = counts[l];
            if count <= FUSED_LEVEL_MAX_WIDTH_64 {
                let start_l = l;
                let mut max_w = count;
                l += 1;
                while l < num_levels && counts[l] <= FUSED_LEVEL_MAX_WIDTH_64 {
                    max_w = max_w.max(counts[l]);
                    l += 1;
                }
                let threads = (max_w as u32).next_power_of_two().clamp(32, max_wg);
                groups.push(WavefrontGroup::Fused {
                    lvl_start: start_l,
                    lvl_end: l,
                    threads,
                });
            } else {
                groups.push(WavefrontGroup::Wide {
                    start: level_offsets[l] as usize,
                    count,
                });
                l += 1;
            }
        }

        let level_rows = client.create_from_slice(u32::as_bytes(&level_rows_host));
        let level_offsets_dev = client.create_from_slice(u32::as_bytes(&level_offsets));

        Ok(Self {
            n,
            uplo,
            num_levels,
            expected_pattern_id: None,
            level_rows,
            level_offsets_dev,
            groups,
            _marker: PhantomData,
        })
    }

    /// Return the square matrix dimension `n` for which this wavefront schedule was built.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Return the triangular part ([`Uplo::Lower`] or [`Uplo::Upper`]) represented by this
    /// schedule.
    #[inline]
    pub fn uplo(&self) -> Uplo {
        self.uplo
    }

    /// Return the number of topological wavefront levels (critical-path length of the triangular
    /// dependency DAG).
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.num_levels
    }
}

/// Execute a level-scheduled GPU 64-bit sparse triangular solve `L x = b` or `U x = b` on a
/// [`CsrMatrix64`].
///
/// # Algorithm
///
/// Replays the precomputed wavefront schedule stored in `analysis`:
/// - Consecutive narrow levels (`width ≤ 1024`) are executed in a single workgroup via a fused
///   GPU kernel synchronized with `sync_storage()` between levels, eliminating per-level kernel
///   launch overhead.
/// - Wide levels (`width > 1024`) are dispatched across multiple 1D workgroups so all independent
///   rows in the level solve concurrently.
///
/// Both kernels read `i64` `row_ptr` and `col_ind` buffers as split `(lo, hi)` `u32` pairs for
/// portable WebGPU/WGSL execution and full 64-bit addressing on CUDA/Vulkan when
/// `nnz > u32::MAX` or `ncols > u32::MAX`. Entries outside the selected triangle are ignored.
///
/// # References
///
/// - M. Naumov, "Parallel Solution of Sparse Triangular Linear Systems in the Preconditioned
///   Iterative Methods on the GPU," NVIDIA Technical Report NVR-2011-001, 2011.
/// - W. Liu, A. Li, J. Hogg, I. S. Duff, and B. Vinter, "A Synchronization-Free Algorithm for
///   Parallel Sparse Triangular Solves," *Euro-Par 2016*, LNCS 9833, pp. 617–630, 2016.
///
/// # Parameters
///
/// - `client`: Active CubeCL GPU compute client.
/// - `analysis`: Precomputed [`CsrTriangularAnalysis64`] for `a`'s sparsity pattern and triangle
///   (`Uplo::Lower` or `Uplo::Upper`).
/// - `diag`: Diagonal convention — [`Diag::Unit`] assumes unit diagonal `1` (ignoring stored
///   diagonal entries); [`Diag::NonUnit`] divides each row sum by the explicit diagonal entry
///   `A[i, i]`.
/// - `a`: Square device-resident 0-based 64-bit CSR matrix of shape `n × n`.
/// - `b`: Input right-hand-side dense device vector of length `n`.
/// - `x`: Output solution dense device vector of length `n` (must not alias `b` when out-of-place
///   semantics are expected).
///
/// # Returns
///
/// `Ok(())` after enqueueing all wavefront solve dispatches on `client`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not `n × n` or if `b.len() != n` or
///   `x.len() != n`.
/// - [`LibreSparseError::InvalidCsr`] if `analysis` was built from a specific [`CsrMatrix64`]
///   whose `pattern_id` differs from `a.pattern_id()`.
pub fn csr_sptrsv_i64<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    analysis: &CsrTriangularAnalysis64,
    diag: Diag,
    a: &CsrMatrix64<F>,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "csr_sptrsv_i64")?;
    let n = analysis.n;
    if a.nrows() != n || a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_sptrsv_i64 (A vs analysis)",
            expected: n,
            actual: a.nrows(),
        });
    }
    if let Some(expected_id) = analysis.expected_pattern_id
        && a.pattern_id() != expected_id
    {
        return Err(LibreSparseError::InvalidCsr(
            "csr_sptrsv_i64: CsrMatrix64 sparsity pattern does not match CsrTriangularAnalysis64"
                .into(),
        ));
    }
    if b.len() != n || x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_sptrsv_i64 (b/x vs n)",
            expected: n,
            actual: b.len(),
        });
    }
    if n == 0 {
        return Ok(());
    }

    let is_lower = matches!(analysis.uplo, Uplo::Lower);
    let is_unit = matches!(diag, Diag::Unit);
    let wide_index = a.nnz() > u32::MAX as usize || a.ncols() > u32::MAX as usize;

    for &grp in &analysis.groups {
        let level_rows_arg =
            unsafe { BufferArg::from_raw_parts(analysis.level_rows.clone(), n.max(1)) };
        match grp {
            WavefrontGroup::Fused {
                lvl_start,
                lvl_end,
                threads,
            } => {
                let level_offsets_arg = unsafe {
                    BufferArg::from_raw_parts(
                        analysis.level_offsets_dev.clone(),
                        analysis.num_levels + 1,
                    )
                };
                unsafe {
                    csr_sptrsv_i64_fused_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(threads),
                        a.row_ptr_u32_arg(),
                        a.col_ind_u32_arg(),
                        a.values_arg(),
                        level_rows_arg,
                        level_offsets_arg,
                        b.as_array_arg(),
                        x.as_array_arg(),
                        lvl_start as u32,
                        lvl_end as u32,
                        is_lower,
                        is_unit,
                        wide_index,
                    );
                }
            }
            WavefrontGroup::Wide { start, count } => {
                let (cc, cd) = launch_config_1d(count);
                unsafe {
                    csr_sptrsv_i64_wide_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        a.row_ptr_u32_arg(),
                        a.col_ind_u32_arg(),
                        a.values_arg(),
                        level_rows_arg,
                        b.as_array_arg(),
                        x.as_array_arg(),
                        start as u32,
                        count as u32,
                        is_lower,
                        is_unit,
                        wide_index,
                    );
                }
            }
        }
    }

    Ok(())
}

// ============================================================================
// 64-bit Sparse Direct Solvers (`SparseCholesky64`, `SparseLdlt64`, `SparseLu64`, `SparseQr64`)
// ============================================================================

/// Cached 32-bit pattern projection for zero-copy value sharing during repeated numerical
/// factorizations of a [`CsrMatrix64`].
struct Csr64PatternBridge {
    nrows: usize,
    ncols: usize,
    nnz: usize,
    is_sorted: bool,
    pattern_id_64: u64,
    pattern_id_32: u64,
    row_ptr_32: Handle,
    col_ind_32: Handle,
}

impl Csr64PatternBridge {
    fn from_csr64<F: Float + CubeElement>(
        client: &Client,
        a: &CsrMatrix64<F>,
        context: &'static str,
    ) -> Result<(Self, Vec<i32>, Vec<i32>)> {
        let max_i32 = i32::MAX as usize;
        if a.nrows() > max_i32 || a.ncols() > max_i32 || a.nnz() > max_i32 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "{context}: CsrMatrix64 ({}x{}, nnz={}) exceeds 32-bit GPU supernodal factor index limit ({max_i32})",
                a.nrows(),
                a.ncols(),
                a.nnz()
            )));
        }
        let (rp64, ci64) = a.pattern_to_host(client)?;
        let rp32: Vec<i32> = rp64.into_iter().map(|v| v as i32).collect();
        let ci32: Vec<i32> = ci64.into_iter().map(|v| v as i32).collect();

        let rp_handle = client.create_from_slice(i32::as_bytes(&rp32));
        let ci_handle = if ci32.is_empty() {
            client.create_from_slice(i32::as_bytes(&[0i32]))
        } else {
            client.create_from_slice(i32::as_bytes(&ci32))
        };
        let bridge = Self {
            nrows: a.nrows(),
            ncols: a.ncols(),
            nnz: a.nnz(),
            is_sorted: a.is_sorted(),
            pattern_id_64: a.pattern_id(),
            pattern_id_32: a.pattern_id(),
            row_ptr_32: rp_handle,
            col_ind_32: ci_handle,
        };
        Ok((bridge, rp32, ci32))
    }

    /// Zero-copy view wrapping `a.values_handle()` with the cached 32-bit pattern handles.
    fn borrow_values_as_csr32<F: Float + CubeElement>(
        &self,
        a: &CsrMatrix64<F>,
        context: &'static str,
    ) -> Result<CsrMatrix<F>> {
        if a.nrows() != self.nrows
            || a.ncols() != self.ncols
            || a.nnz() != self.nnz
            || a.pattern_id() != self.pattern_id_64
        {
            return Err(LibreSparseError::InvalidCsr(format!(
                "{context}: CsrMatrix64 sparsity pattern does not match analyzed pattern"
            )));
        }
        Ok(CsrMatrix::from_raw_parts_with_meta(
            self.nrows,
            self.ncols,
            self.nnz,
            self.pattern_id_32,
            self.is_sorted,
            self.row_ptr_32.clone(),
            self.col_ind_32.clone(),
            a.values_handle().clone(),
        ))
    }
}

/// 64-bit-index GPU supernodal Sparse Cholesky solver (`P A Pᵀ = L Lᵀ`) for symmetric positive
/// definite [`CsrMatrix64`] systems.
///
/// # Common Use Cases
///
/// Designed for large-scale 3D finite-element elasticity/thermal meshes, structural mechanics,
/// interior-point optimization normal equations, and `cuSPARSE` `CUSPARSE_INDEX_64I` workflows
/// whose matrices are maintained in 64-bit CSR format ([`CsrMatrix64`]). Separating symbolic
/// analysis from numerical factorization enables repeated nonlinear Newton or time-stepping
/// refactorizations with **zero host transfers** by sharing `a.values` directly on the GPU.
///
/// Implements [`DirectSolver`] so it can be used polymorphically wherever a real direct solver is
/// expected.
///
/// # Algorithm
///
/// During symbolic analysis, projects the 64-bit CSR sparsity pattern to a cached GPU pattern
/// bridge, computes the fill-reducing permutation `P` according to [`Ordering`], builds the
/// elimination tree and supernodal partition, and preallocates the factor storage. During
/// [`factorize`](Self::factorize), wraps `a`'s device value buffer zero-copy and executes a
/// left-looking / multifrontal supernodal GPU Cholesky factorization `P A Pᵀ = L Lᵀ`.
///
/// # References
///
/// - J. W. H. Liu, "The Multifrontal Method for Sparse Matrix Solution: Theory and Practice,"
///   *SIAM Review* 34(1):82–109, 1992.
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006.
/// - E. G. Ng and B. W. Peyton, "Block Sparse Cholesky Algorithms on Advanced Uniprocessor
///   Computers," *SIAM J. Sci. Comput.* 14(5):1034–1056, 1993.
pub struct SparseCholesky64<F: Float + CubeElement> {
    inner: SparseCholesky<F>,
    bridge: Csr64PatternBridge,
}

impl<F: Float + CubeElement + num_traits::Float> SparseCholesky64<F> {
    /// Perform fill-reducing ordering and supernodal symbolic analysis on a 64-bit symmetric
    /// positive definite [`CsrMatrix64`] using the default [`SupernodeConfig`].
    ///
    /// # Algorithm
    ///
    /// Delegates to [`Self::analyze_csr64_with_config`] with `SupernodeConfig::default()`.
    ///
    /// # References
    ///
    /// - J. W. H. Liu, *SIAM Review* 34(1):82–109, 1992.
    /// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Square symmetric positive definite [`CsrMatrix64`] (`n × n`, 0-based `i64` CSR).
    /// - `ordering`: Fill-reducing symmetric permutation strategy (e.g., `Ordering::Amd`,
    ///   `Ordering::NestedDissection`, `Ordering::Natural`).
    ///
    /// # Returns
    ///
    /// An analyzed (not yet numerically factorized) [`SparseCholesky64`] solver ready for
    /// [`Self::factorize`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s dimensions or `nnz` exceed the 32-bit
    ///   supernodal factor index limit (`i32::MAX`) or fail CSR structural validation.
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::DeviceError`] if reading `a`'s sparsity pattern from the GPU fails.
    pub fn analyze_csr64(client: &Client, a: &CsrMatrix64<F>, ordering: Ordering) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr64")?;
        Self::analyze_csr64_with_config(client, a, ordering, SupernodeConfig::default())
    }

    /// Perform symbolic ordering and supernodal analysis on a 64-bit SPD [`CsrMatrix64`] with an
    /// explicit [`SupernodeConfig`].
    ///
    /// # Algorithm
    ///
    /// Extracts the 64-bit CSR sparsity pattern once to build a cached device pattern bridge,
    /// computes the fill-reducing ordering `P`, elimination tree, column counts, and relaxed
    /// supernodes controlled by `config`, and allocates GPU factor buffers.
    ///
    /// # References
    ///
    /// - J. W. H. Liu, *SIAM Review* 34(1):82–109, 1992.
    /// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Square symmetric positive definite [`CsrMatrix64`] (`n × n`, 0-based `i64` CSR).
    /// - `ordering`: Fill-reducing symmetric permutation strategy.
    /// - `config`: Supernode amalgamation and relaxation configuration ([`SupernodeConfig`]).
    ///
    /// # Returns
    ///
    /// An analyzed [`SparseCholesky64`] instance bound to `a`'s sparsity pattern (`pattern_id`).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s dimensions or `nnz` exceed `i32::MAX` or fail
    ///   CSR validation.
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::InvalidConfig`] if `config` contains invalid parameters.
    /// - [`LibreSparseError::DeviceError`] if GPU pattern transfer fails.
    pub fn analyze_csr64_with_config(
        client: &Client,
        a: &CsrMatrix64<F>,
        ordering: Ordering,
        config: SupernodeConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr64_with_config")?;
        let (bridge, rp32, ci32) =
            Csr64PatternBridge::from_csr64(client, a, "SparseCholesky64::analyze_csr64")?;
        let inner =
            SparseCholesky::analyze_with_config(client, a.nrows(), &rp32, &ci32, ordering, config)?;
        Ok(Self { inner, bridge })
    }

    /// Numerically factorize a [`CsrMatrix64`] sharing the analyzed sparsity pattern (`P A Pᵀ = L Lᵀ`)
    /// entirely on the GPU with zero host value transfers.
    ///
    /// # Algorithm
    ///
    /// Verifies that `a` matches the analyzed dimensions, `nnz`, and `pattern_id`, borrows
    /// `a.values` directly on device through the cached pattern bridge, and executes the GPU
    /// supernodal Cholesky factorization.
    ///
    /// # References
    ///
    /// - J. W. H. Liu, *SIAM Review* 34(1):82–109, 1992.
    /// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Symmetric positive definite [`CsrMatrix64`] with the exact same `pattern_id` as the
    ///   matrix passed to [`Self::analyze_csr64`].
    ///
    /// # Returns
    ///
    /// `Ok(())` once the Cholesky factor `L` is populated on device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s shape, `nnz`, or `pattern_id` does not match
    ///   the analyzed pattern.
    /// - [`LibreSparseError::NotPositiveDefinite`] if a non-positive diagonal pivot is encountered
    ///   during factorization.
    /// - [`LibreSparseError::DeviceError`] if a GPU execution or synchronization failure occurs.
    pub fn factorize(&mut self, client: &Client, a: &CsrMatrix64<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        let view = self
            .bridge
            .borrow_values_as_csr32(a, "SparseCholesky64::factorize")?;
        self.inner.factorize(client, &view)
    }

    /// Solve the symmetric positive definite linear system `A x = b` using the factorized
    /// Cholesky factor `L`.
    ///
    /// # Algorithm
    ///
    /// Permutes `b` by `P`, performs supernodal forward substitution `L y = P b` and backward
    /// substitution `Lᵀ z = y`, and applies the inverse permutation `x = Pᵀ z` on the GPU.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `b`: Right-hand-side dense device vector of length `self.dim()`.
    /// - `x`: Output solution dense device vector of length `self.dim()`.
    ///
    /// # Returns
    ///
    /// `Ok(())` after computing `x = A⁻¹ b` on device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not yet succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len()` or `x.len()` does not equal
    ///   `self.dim()`.
    pub fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        self.inner.solve(client, b, x)
    }

    /// Solve `A X = B` for multiple dense right-hand sides simultaneously using the factorized
    /// Cholesky factor `L`.
    ///
    /// # Algorithm
    ///
    /// Permutes the rows of `B` by `P`, runs blocked supernodal forward/backward triangular
    /// solves (`L Y = P B`, `Lᵀ Z = Y`) leveraging dense BLAS-3 GEMM/TRSM panels, and unpermutes
    /// `X = Pᵀ Z`.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `b`: Column-major dense right-hand-side matrix ([`DenseMatrix`]) of shape `n × nrhs`.
    /// - `x`: Column-major dense output matrix ([`DenseMatrix`]) of shape `n × nrhs`.
    ///
    /// # Returns
    ///
    /// `Ok(())` after computing `X = A⁻¹ B` on device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not yet succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b` or `x` dimensions are incompatible with
    ///   `self.dim()` or each other.
    pub fn solve_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        self.inner.solve_mat(client, b, x)
    }

    /// Return the square matrix dimension `n` of the analyzed system.
    #[inline]
    pub fn dim(&self) -> usize {
        self.inner.dim()
    }

    /// Return `true` if a valid numeric Cholesky factorization is currently available for solves.
    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.inner.is_factorized()
    }

    /// Enable or disable portable CubeCL command-graph capture/replay for repeated
    /// [`factorize`](Self::factorize) and [`solve`](Self::solve) calls on this solver.
    ///
    /// Delegates directly to the underlying [`SparseCholesky::set_graph_capture`].
    #[inline]
    pub fn set_graph_capture(&mut self, enabled: bool) {
        self.inner.set_graph_capture(enabled);
    }

    /// Return whether portable CubeCL command-graph capture/replay is enabled on this solver.
    #[inline]
    pub fn graph_capture(&self) -> bool {
        self.inner.graph_capture()
    }
}

impl<F: Float + CubeElement + num_traits::Float> DirectSolver<F> for SparseCholesky64<F> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    fn is_factorized(&self) -> bool {
        self.inner.is_factorized()
    }

    fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        self.inner.solve(client, b, x)
    }

    fn solve_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        self.inner.solve_mat(client, b, x)
    }
}

/// 64-bit-index GPU supernodal Sparse `L D Lᵀ` solver (`P A Pᵀ = L D Lᵀ`) for symmetric
/// indefinite [`CsrMatrix64`] systems.
///
/// # Common Use Cases
///
/// Used for large-scale saddle-point KKT systems in nonlinear optimization, mixed finite-element
/// Stokes/Navier-Stokes and poromechanics discretizations, structural shift-invert buckling
/// analysis, and `cuSPARSE` `CUSPARSE_INDEX_64I` workflows where matrices are symmetric indefinite
/// and stored as [`CsrMatrix64`]. Reports exact matrix [`Inertia`] (counts of positive, negative,
/// and zero eigenvalues) for shift-and-invert eigensolvers and optimization regularization.
///
/// Implements [`DirectSolver`] and reuses the analyzed sparsity pattern across numeric
/// refactorizations with **zero host transfers** by sharing `a.values` directly on the GPU.
///
/// # Algorithm
///
/// Projects the 64-bit CSR pattern once into a cached device bridge, computes fill-reducing
/// ordering `P` and supernodal elimination tree, and performs supernodal Bunch-Kaufman /
/// Aasen-style symmetric indefinite `1 × 1` and `2 × 2` pivoted `L D Lᵀ` factorization on the GPU.
///
/// # References
///
/// - I. S. Duff and J. K. Reid, "The Multifrontal Solution of Indefinite Sparse Symmetric Linear
///   Equations," *ACM Trans. Math. Softw.* 9(3):302–325, 1983.
/// - J. W. H. Liu, "The Multifrontal Method for Sparse Matrix Solution: Theory and Practice,"
///   *SIAM Review* 34(1):82–109, 1992.
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006.
pub struct SparseLdlt64<F: Float + CubeElement> {
    inner: SparseLdlt<F>,
    bridge: Csr64PatternBridge,
}

impl<F: Float + CubeElement + num_traits::Float> SparseLdlt64<F> {
    /// Perform fill-reducing ordering and symbolic supernodal analysis on a 64-bit symmetric
    /// (possibly indefinite) [`CsrMatrix64`] using the default [`LdltConfig`].
    ///
    /// # Algorithm
    ///
    /// Delegates to [`Self::analyze_csr64_with_config`] with `LdltConfig::default()`.
    ///
    /// # References
    ///
    /// - I. S. Duff and J. K. Reid, *ACM Trans. Math. Softw.* 9(3):302–325, 1983.
    /// - J. W. H. Liu, *SIAM Review* 34(1):82–109, 1992.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Square symmetric [`CsrMatrix64`] (`n × n`, 0-based `i64` CSR).
    /// - `ordering`: Fill-reducing symmetric permutation strategy ([`Ordering`]).
    ///
    /// # Returns
    ///
    /// An analyzed [`SparseLdlt64`] solver ready for [`Self::factorize`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s dimensions or `nnz` exceed `i32::MAX` or fail
    ///   CSR validation.
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::DeviceError`] if downloading `a`'s sparsity pattern fails.
    pub fn analyze_csr64(client: &Client, a: &CsrMatrix64<F>, ordering: Ordering) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr64")?;
        Self::analyze_csr64_with_config(client, a, ordering, LdltConfig::default())
    }

    /// Perform symbolic supernodal analysis on a 64-bit symmetric [`CsrMatrix64`] with an explicit
    /// [`LdltConfig`] (pivot threshold, static regularization, and supernode tuning).
    ///
    /// # Algorithm
    ///
    /// Builds the cached 32-bit device pattern bridge once, computes the symmetric fill-reducing
    /// ordering `P`, elimination tree, and supernode partition, and preallocates GPU factor storage
    /// for `L` and block-diagonal `D`.
    ///
    /// # References
    ///
    /// - I. S. Duff and J. K. Reid, *ACM Trans. Math. Softw.* 9(3):302–325, 1983.
    /// - J. W. H. Liu, *SIAM Review* 34(1):82–109, 1992.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Square symmetric [`CsrMatrix64`] (`n × n`, 0-based `i64` CSR).
    /// - `ordering`: Fill-reducing symmetric permutation strategy.
    /// - `config`: Pivoting, regularization, and supernode parameters ([`LdltConfig`]).
    ///
    /// # Returns
    ///
    /// An analyzed [`SparseLdlt64`] instance bound to `a`'s sparsity pattern (`pattern_id`).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s dimensions or `nnz` exceed `i32::MAX` or fail
    ///   CSR validation.
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::InvalidConfig`] if `config` contains invalid parameters.
    /// - [`LibreSparseError::DeviceError`] if GPU pattern transfer fails.
    pub fn analyze_csr64_with_config(
        client: &Client,
        a: &CsrMatrix64<F>,
        ordering: Ordering,
        config: LdltConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr64_with_config")?;
        let (bridge, rp32, ci32) =
            Csr64PatternBridge::from_csr64(client, a, "SparseLdlt64::analyze_csr64")?;
        let inner =
            SparseLdlt::analyze_with_config(client, a.nrows(), &rp32, &ci32, ordering, config)?;
        Ok(Self { inner, bridge })
    }

    /// Numerically factorize a [`CsrMatrix64`] sharing the analyzed sparsity pattern
    /// (`P A Pᵀ = L D Lᵀ`) entirely on the GPU with zero host value transfers, returning the
    /// matrix [`Inertia`].
    ///
    /// # Algorithm
    ///
    /// Verifies `a`'s dimensions, `nnz`, and `pattern_id`, borrows `a.values` zero-copy on device,
    /// computes the pivoted supernodal `L D Lᵀ` factorization on the GPU, and tallies the
    /// positive, negative, and zero eigenvalues of `D` (which by Sylvester's law of inertia match
    /// those of `A`).
    ///
    /// # References
    ///
    /// - I. S. Duff and J. K. Reid, *ACM Trans. Math. Softw.* 9(3):302–325, 1983.
    /// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Symmetric [`CsrMatrix64`] with the same `pattern_id` as the analyzed matrix.
    ///
    /// # Returns
    ///
    /// The computed [`Inertia`] `(n_pos, n_neg, n_zero)` of `A`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a` does not match the analyzed sparsity pattern.
    /// - [`LibreSparseError::SingularMatrix`] if an unrecoverable zero pivot is encountered and
    ///   static regularization is disabled.
    /// - [`LibreSparseError::DeviceError`] if a GPU execution or readback failure occurs.
    pub fn factorize(&mut self, client: &Client, a: &CsrMatrix64<F>) -> Result<Inertia> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        let view = self
            .bridge
            .borrow_values_as_csr32(a, "SparseLdlt64::factorize")?;
        self.inner.factorize(client, &view)
    }

    /// Solve the symmetric linear system `A x = b` using the factorized `L` and block-diagonal `D`.
    ///
    /// # Algorithm
    ///
    /// Permutes `b` by `P`, solves `L y = P b`, scales by `D⁻¹` (`1 × 1` and `2 × 2` blocks),
    /// solves `Lᵀ z = D⁻¹ y`, and unpermutes `x = Pᵀ z`.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `b`: Right-hand-side dense device vector of length `self.dim()`.
    /// - `x`: Output solution dense device vector of length `self.dim()`.
    ///
    /// # Returns
    ///
    /// `Ok(())` after computing `x = A⁻¹ b` on device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not yet succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len()` or `x.len()` does not equal
    ///   `self.dim()`.
    pub fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        self.inner.solve(client, b, x)
    }

    /// Solve `A X = B` for multiple dense right-hand sides simultaneously using the factorized
    /// `L D Lᵀ` factors.
    ///
    /// # Algorithm
    ///
    /// Applies row permutation `P`, blocked forward substitution `L Y = P B`, block-diagonal
    /// solve `D W = Y`, blocked backward substitution `Lᵀ Z = W`, and inverse permutation
    /// `X = Pᵀ Z`.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `b`: Column-major dense right-hand-side matrix ([`DenseMatrix`]) of shape `n × nrhs`.
    /// - `x`: Column-major dense output matrix ([`DenseMatrix`]) of shape `n × nrhs`.
    ///
    /// # Returns
    ///
    /// `Ok(())` after computing `X = A⁻¹ B` on device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not yet succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b` or `x` dimensions are incompatible with
    ///   `self.dim()` or each other.
    pub fn solve_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        self.inner.solve_mat(client, b, x)
    }

    /// Return the [`Inertia`] (positive, negative, and zero eigenvalue counts) recorded during the
    /// most recent [`Self::factorize`] call.
    #[inline]
    pub fn inertia(&self) -> Inertia {
        self.inner.inertia()
    }

    /// Return the square matrix dimension `n` of the analyzed system.
    #[inline]
    pub fn dim(&self) -> usize {
        self.inner.dim()
    }

    /// Return `true` if a valid numeric `L D Lᵀ` factorization is currently available for solves.
    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.inner.is_factorized()
    }
}

impl<F: Float + CubeElement + num_traits::Float> DirectSolver<F> for SparseLdlt64<F> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    fn is_factorized(&self) -> bool {
        self.inner.is_factorized()
    }

    fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        self.inner.solve(client, b, x)
    }

    fn solve_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        self.inner.solve_mat(client, b, x)
    }
}

/// 64-bit-index GPU supernodal Sparse LU solver (`P A Q = L U`) for general non-symmetric
/// [`CsrMatrix64`] systems.
///
/// # Common Use Cases
///
/// Built for large-scale power-grid and SPICE circuit simulations, advection-diffusion /
/// Navier-Stokes CFD Jacobians, semiconductor drift-diffusion models, and `cuSPARSE`
/// `CUSPARSE_INDEX_64I` pipelines whose matrices are non-symmetric and stored in 64-bit CSR
/// format ([`CsrMatrix64`]). Supports both primal (`A x = b`) and adjoint/transpose (`Aᵀ x = b`)
/// solves via [`Self::solve_op`], implements [`DirectSolver`], and shares `a.values` directly on
/// the GPU across repeated nonlinear Newton refactorizations with **zero host transfers**.
///
/// # Algorithm
///
/// Projects the 64-bit CSR sparsity pattern once into a cached device pattern bridge, computes
/// column fill-reducing ordering `Q` (and optional equilibration / static pivoting per
/// [`SparseLuConfig`]), builds the symbolic supernodal structure, and performs GPU supernodal LU
/// factorization with partial or threshold pivoting.
///
/// # References
///
/// - T. A. Davis and E. Palamadai Natarajan, "Algorithm 907: KLU, A Direct Sparse Solver for
///   Circuit Simulation Problems," *ACM Trans. Math. Softw.* 37(3), Article 36, 2010.
/// - X. S. Li and J. W. Demmel, "SuperLU_DIST: A Scalable Distributed-Memory Sparse Direct
///   Solver for Unsymmetric Linear Systems," *ACM Trans. Math. Softw.* 29(2):110–140, 2003.
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006.
pub struct SparseLu64<F: Float + CubeElement> {
    inner: SparseLu<F>,
    bridge: Csr64PatternBridge,
}

impl<F: Float + CubeElement + num_traits::Float> SparseLu64<F> {
    /// Perform symbolic fill-reducing ordering and supernodal LU analysis on a 64-bit square
    /// non-symmetric [`CsrMatrix64`].
    ///
    /// # Algorithm
    ///
    /// Extracts the 64-bit CSR sparsity pattern once to construct a cached device pattern bridge,
    /// computes the fill-reducing column permutation `Q` and symbolic supernodal elimination
    /// structure governed by `config`, and allocates GPU factor buffers.
    ///
    /// # References
    ///
    /// - T. A. Davis and E. Palamadai Natarajan, *ACM Trans. Math. Softw.* 37(3), Art. 36, 2010.
    /// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Square non-symmetric [`CsrMatrix64`] (`n × n`, 0-based `i64` CSR).
    /// - `config`: Ordering, pivoting threshold, and supernode configuration ([`SparseLuConfig`]).
    ///
    /// # Returns
    ///
    /// An analyzed [`SparseLu64`] solver bound to `a`'s sparsity pattern (`pattern_id`).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s dimensions or `nnz` exceed `i32::MAX` or fail
    ///   CSR validation.
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::InvalidConfig`] if `config` contains invalid parameters.
    /// - [`LibreSparseError::DeviceError`] if GPU pattern readback fails.
    pub fn analyze_csr64(
        client: &Client,
        a: &CsrMatrix64<F>,
        config: SparseLuConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr64")?;
        let (bridge, rp32, ci32) =
            Csr64PatternBridge::from_csr64(client, a, "SparseLu64::analyze_csr64")?;
        let inner = SparseLu::analyze_with_config(client, a.nrows(), &rp32, &ci32, &config)?;
        Ok(Self { inner, bridge })
    }

    /// Numerically factorize a [`CsrMatrix64`] sharing the analyzed sparsity pattern (`P A Q = L U`)
    /// entirely on the GPU with zero host value transfers.
    ///
    /// # Algorithm
    ///
    /// Verifies that `a` matches the analyzed shape, `nnz`, and `pattern_id`, borrows `a.values`
    /// zero-copy through the cached pattern bridge, and executes the GPU supernodal LU numeric
    /// factorization.
    ///
    /// # References
    ///
    /// - T. A. Davis and E. Palamadai Natarajan, *ACM Trans. Math. Softw.* 37(3), Art. 36, 2010.
    /// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Non-symmetric [`CsrMatrix64`] with the same `pattern_id` as the analyzed matrix.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the `L` and `U` factors are populated on device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a` does not match the analyzed sparsity pattern.
    /// - [`LibreSparseError::SingularMatrix`] if an exact zero pivot is encountered.
    /// - [`LibreSparseError::DeviceError`] if a GPU execution or synchronization failure occurs.
    pub fn factorize(&mut self, client: &Client, a: &CsrMatrix64<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        let view = self
            .bridge
            .borrow_values_as_csr32(a, "SparseLu64::factorize")?;
        self.inner.factorize(client, &view)
    }

    /// Solve the non-symmetric linear system `A x = b` using the factorized `L` and `U` factors.
    ///
    /// # Algorithm
    ///
    /// Applies row permutation `P`, forward substitution `L y = P b`, backward substitution
    /// `U z = y`, and column permutation `x = Q z` on the GPU.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `b`: Right-hand-side dense device vector of length `self.dim()`.
    /// - `x`: Output solution dense device vector of length `self.dim()`.
    ///
    /// # Returns
    ///
    /// `Ok(())` after computing `x = A⁻¹ b` on device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not yet succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len()` or `x.len()` differs from
    ///   `self.dim()`.
    pub fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        self.inner.solve(client, b, x)
    }

    /// Solve either the primal system `A x = b` ([`Transpose::NoTrans`]) or the transposed
    /// adjoint system `Aᵀ x = b` ([`Transpose::Trans`]).
    ///
    /// # Algorithm
    ///
    /// For [`Transpose::NoTrans`], solves `L U (Qᵀ x) = P b`. For [`Transpose::Trans`], solves
    /// `Uᵀ Lᵀ (P x) = Qᵀ b` without re-factorizing `A`.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `trans`: Operation selector — [`Transpose::NoTrans`] solves `A x = b`;
    ///   [`Transpose::Trans`] solves `Aᵀ x = b`.
    /// - `b`: Right-hand-side dense device vector of length `self.dim()`.
    /// - `x`: Output solution dense device vector of length `self.dim()`.
    ///
    /// # Returns
    ///
    /// `Ok(())` after computing `x = op(A)⁻¹ b` on device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not yet succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len()` or `x.len()` differs from
    ///   `self.dim()`.
    pub fn solve_op(
        &mut self,
        client: &Client,
        trans: Transpose,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_op")?;
        self.inner.solve_op(client, trans, b, x)
    }

    /// Solve `A X = B` for multiple dense right-hand sides simultaneously using the factorized
    /// `L` and `U` factors.
    ///
    /// # Algorithm
    ///
    /// Permutes rows of `B` by `P`, performs blocked supernodal forward/backward triangular solves
    /// (`L Y = P B`, `U Z = Y`), and applies `X = Q Z` on the GPU.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `b`: Column-major dense right-hand-side matrix ([`DenseMatrix`]) of shape `n × nrhs`.
    /// - `x`: Column-major dense output matrix ([`DenseMatrix`]) of shape `n × nrhs`.
    ///
    /// # Returns
    ///
    /// `Ok(())` after computing `X = A⁻¹ B` on device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not yet succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b` or `x` dimensions are incompatible with
    ///   `self.dim()` or each other.
    pub fn solve_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        self.inner.solve_mat(client, b, x)
    }

    /// Return the square matrix dimension `n` of the analyzed system.
    #[inline]
    pub fn dim(&self) -> usize {
        self.inner.dim()
    }

    /// Return `true` if a valid numeric LU factorization is currently available for solves.
    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.inner.is_factorized()
    }
}

impl<F: Float + CubeElement + num_traits::Float> DirectSolver<F> for SparseLu64<F> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    fn is_factorized(&self) -> bool {
        self.inner.is_factorized()
    }

    fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        self.inner.solve(client, b, x)
    }

    fn solve_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        self.inner.solve_mat(client, b, x)
    }
}

/// 64-bit-index GPU multifrontal Sparse QR solver (`A Q_perm = Q R`) for square or
/// overdetermined (`m ≥ n`) [`CsrMatrix64`] systems.
///
/// # Common Use Cases
///
/// Used for large-scale sparse linear least-squares problems (`min_x ‖A x - b‖₂`) such as
/// 3D bundle adjustment and SLAM, geodetic surveying, seismic tomography, ill-conditioned
/// finite-element systems where forming normal equations `Aᵀ A` squares the condition number,
/// and `cuSPARSE` `CUSPARSE_INDEX_64I` pipelines maintaining matrices in [`CsrMatrix64`].
/// Caches the symbolic frontal-tree structure once and shares `a.values` directly on the GPU
/// across Gauss-Newton / Levenberg-Marquardt refactorizations with **zero host transfers**.
///
/// # Algorithm
///
/// Projects the 64-bit CSR pattern once into a cached device pattern bridge, computes a
/// fill-reducing column ordering `Q_perm` on `Aᵀ A` (e.g., COLAMD / AMD), builds the column
/// elimination tree and frontal matrix hierarchy, and performs GPU multifrontal Householder QR
/// factorization assembling `R` and compact Householder reflectors `Q`.
///
/// # References
///
/// - T. A. Davis, "Algorithm 915, SuiteSparseQR: Multifrontal Multithreaded Rank-Revealing
///   Sparse QR Factorization," *ACM Trans. Math. Softw.* 38(1), Article 8, 2011.
/// - J. W. H. Liu, "The Multifrontal Method for Sparse Matrix Solution: Theory and Practice,"
///   *SIAM Review* 34(1):82–109, 1992.
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006.
pub struct SparseQr64<F: Float + CubeElement> {
    inner: SparseQr<F>,
    bridge: Csr64PatternBridge,
}

impl<F: Float + CubeElement + num_traits::Float> SparseQr64<F> {
    /// Perform fill-reducing column ordering and multifrontal symbolic QR analysis on a 64-bit
    /// square or overdetermined (`m ≥ n`) [`CsrMatrix64`].
    ///
    /// # Algorithm
    ///
    /// Extracts the 64-bit CSR sparsity pattern once to construct a cached device pattern bridge,
    /// computes the fill-reducing column permutation on `Aᵀ A`, builds the column elimination
    /// tree and multifrontal workspace plan, and allocates GPU factor buffers.
    ///
    /// # References
    ///
    /// - T. A. Davis, *ACM Trans. Math. Softw.* 38(1), Art. 8, 2011.
    /// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, 2006.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Square or overdetermined (`nrows ≥ ncols`) 0-based 64-bit [`CsrMatrix64`].
    /// - `ordering`: Fill-reducing column ordering strategy ([`Ordering`]).
    ///
    /// # Returns
    ///
    /// An analyzed [`SparseQr64`] solver bound to `a`'s sparsity pattern (`pattern_id`).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s dimensions or `nnz` exceed `i32::MAX` or fail
    ///   CSR validation.
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() < a.ncols()` (underdetermined).
    /// - [`LibreSparseError::DeviceError`] if reading `a`'s sparsity pattern from the GPU fails.
    pub fn analyze_csr64(client: &Client, a: &CsrMatrix64<F>, ordering: Ordering) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr64")?;
        let (bridge, rp32, ci32) =
            Csr64PatternBridge::from_csr64(client, a, "SparseQr64::analyze_csr64")?;
        let inner = SparseQr::analyze(client, a.nrows(), a.ncols(), &rp32, &ci32, ordering)?;
        Ok(Self { inner, bridge })
    }

    /// Numerically factorize a [`CsrMatrix64`] sharing the analyzed sparsity pattern
    /// (`A Q_perm = Q R`) entirely on the GPU with zero host value transfers.
    ///
    /// # Algorithm
    ///
    /// Verifies that `a` matches the analyzed dimensions, `nnz`, and `pattern_id`, borrows
    /// `a.values` zero-copy through the cached pattern bridge, and executes the GPU multifrontal
    /// Householder QR factorization.
    ///
    /// # References
    ///
    /// - T. A. Davis, *ACM Trans. Math. Softw.* 38(1), Art. 8, 2011.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `a`: Square or overdetermined [`CsrMatrix64`] with the same `pattern_id` as the analyzed
    ///   matrix.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the Householder reflectors `Q` and upper-triangular factor `R` are populated
    /// on device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `a` does not match the analyzed sparsity pattern.
    /// - [`LibreSparseError::SingularMatrix`] if `A` is numerically rank-deficient (zero diagonal
    ///   in `R`).
    /// - [`LibreSparseError::DeviceError`] if a GPU execution or synchronization failure occurs.
    pub fn factorize(&mut self, client: &Client, a: &CsrMatrix64<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        let view = self
            .bridge
            .borrow_values_as_csr32(a, "SparseQr64::factorize")?;
        self.inner.factorize(client, &view)
    }

    /// Solve the linear least-squares problem `min_x ‖A x - b‖₂` (or exact `A x = b` when
    /// `m == n`) using the factorized Householder QR factors.
    ///
    /// # Algorithm
    ///
    /// Applies the stored Householder reflectors to compute `c = Qᵀ b`, solves the upper-triangular
    /// system `R y = c[0..n]`, and applies the column permutation `x = Q_perm y` on the GPU.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `b`: Right-hand-side dense device vector of length `self.nrows()`.
    /// - `x`: Output least-squares solution dense device vector of length `self.ncols()`.
    ///
    /// # Returns
    ///
    /// `Ok(())` after computing the least-squares solution `x` on device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not yet succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != self.nrows()` or
    ///   `x.len() != self.ncols()`.
    /// - [`LibreSparseError::SingularMatrix`] if `R` has a zero diagonal entry.
    pub fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        self.inner.solve_ls(client, b, x)
    }

    /// Solve the multi-right-hand-side linear least-squares problem `min_X ‖A X - B‖_F` using the
    /// factorized Householder QR factors.
    ///
    /// # Algorithm
    ///
    /// Applies blocked Householder transformations `C = Qᵀ B`, solves `R Y = C[0..n, :]`, and
    /// unpermutes columns `X = Q_perm Y` on the GPU.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL GPU compute client.
    /// - `b`: Column-major dense right-hand-side matrix ([`DenseMatrix`]) of shape `m × nrhs`.
    /// - `x`: Column-major dense output matrix ([`DenseMatrix`]) of shape `n × nrhs`.
    ///
    /// # Returns
    ///
    /// `Ok(())` after computing the least-squares solution matrix `X` on device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not yet succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b` or `x` dimensions are incompatible with
    ///   `(self.nrows(), self.ncols())` or have mismatched `ncols`.
    /// - [`LibreSparseError::SingularMatrix`] if `R` has a zero diagonal entry.
    pub fn solve_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        self.inner.solve_ls_mat(client, b, x)
    }

    /// Return the number of rows `m` of the analyzed matrix `A`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    /// Return the number of columns `n` of the analyzed matrix `A`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.inner.ncols()
    }
}
