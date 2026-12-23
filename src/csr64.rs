//! Full 64-bit index (`i64`) sparse algebra & direct solver pipeline for [`CsrMatrix64`].
//!
//! Extends [`CsrMatrix64`] beyond basic `csr_spmv_i64` with:
//! - [`LinearOperator<R, F>`] implementation (plugs directly into `pcg_solve`, `gmres_solve`,
//!   `bicgstab_solve`, `minres_solve`, `lobpcg_solve`, `lanczos_eig`, `arnoldi_eig`, `expmv`, …)
//! - High-throughput warp-per-row & transpose 64-bit SpMV: [`csr_spmv_op_i64`]
//! - Register-tiled GPU 64-bit CSR × Dense SpMM: [`csr_spmm_i64`]
//! - Full 64-bit CSR transpose ([`csr_transpose_i64`]), addition ([`csr_geam_i64`]), and
//!   sparse-sparse matrix multiplication ([`csr_spgemm_i64`])
//! - Wavefront level-scheduled GPU 64-bit sparse triangular solve:
//!   [`CsrTriangularAnalysis64`] + [`csr_sptrsv_i64`]
//! - Zero-copy-value-sharing 64-bit sparse direct solvers:
//!   [`SparseCholesky64`], [`SparseLdlt64`], [`SparseLu64`], [`SparseQr64`]
//!
//! All GPU kernels read raw little-endian `i64` buffers via split `(lo, hi)` `u32` pairs so they
//! compile cleanly on WebGPU/WGSL (`wide_index == false`) while supporting full 64-bit addressing
//! on CUDA and Vulkan SPIR-V (`wide_index == true`).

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
    row_ptr_u32: &Array<u32>,
    col_ind_u32: &Array<u32>,
    values: &Array<F>,
    x: &Array<F>,
    y: &mut Array<F>,
    alpha: F,
    beta: F,
    nrows_u32: u32,
    #[comptime] beta_is_zero: bool,
    #[comptime] wide_index: bool,
    #[comptime] plane_dim: u32,
) {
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

        let mut acc = F::new(0.0);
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

/// 64-bit CSR SpMV supporting both `NoTrans` and `Trans`:
/// $y \leftarrow \alpha \operatorname{op}(A) x + \beta y$.
///
/// Automatically dispatches to the warp-per-row `plane_sum` kernel when hardware subgroup ops are
/// available and rows average $\ge 6$ nonzeros, and falls back to the portable 1-thread-per-row
/// split-`u32` kernel otherwise.
pub fn csr_spmv_op_i64<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans: Transpose,
    alpha: F,
    a: &CsrMatrix64<R, F>,
    x: &DeviceVec<R, F>,
    beta: F,
    y: &mut DeviceVec<R, F>,
) -> Result<()> {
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
                let blocks = (a.nrows() as u32)
                    .div_ceil(warps_per_cta)
                    .clamp(1, 65535);
                let beta_is_zero = beta == F::new(0.0);
                let wide_index =
                    a.nnz() > u32::MAX as usize || a.ncols() > u32::MAX as usize;
                unsafe {
                    csr_spmv_i64_warp_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(blocks, 1, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        a.row_ptr_u32_arg(),
                        a.col_ind_u32_arg(),
                        a.values_arg(),
                        x.as_array_arg(),
                        y.as_array_arg(),
                        alpha,
                        beta,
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
    row_ptr_u32: &Array<u32>,
    col_ind_u32: &Array<u32>,
    values: &Array<F>,
    x: &Array<F>,
    y: &mut Array<F>,
    alpha: F,
    beta: F,
    nrows_u32: u32,
    ncols_a_u32: u32,
    nrhs_u32: u32,
    #[comptime] beta_is_zero: bool,
    #[comptime] wide_index: bool,
) {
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
            let mut a0 = F::new(0.0);
            let mut a1 = F::new(0.0);
            let mut a2 = F::new(0.0);
            let mut a3 = F::new(0.0);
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
            let mut acc = F::new(0.0);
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

/// 64-bit GPU CSR × Dense matrix multiplication:
/// $Y \leftarrow \alpha \operatorname{op}(A) X + \beta Y$.
pub fn csr_spmm_i64<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans: Transpose,
    alpha: F,
    a: &CsrMatrix64<R, F>,
    x: &DenseMatrix<R, F>,
    beta: F,
    y: &mut DenseMatrix<R, F>,
) -> Result<()> {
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
                csr_spmm_i64_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    a.row_ptr_u32_arg(),
                    a.col_ind_u32_arg(),
                    a.values_arg(),
                    x.as_array_arg(),
                    y.as_array_arg(),
                    alpha,
                    beta,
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

/// Compute the deterministic sorted 64-bit CSR transpose $A^T$ producing a [`CsrMatrix64`].
pub fn csr_transpose_i64<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix64<R, F>,
) -> Result<CsrMatrix64<R, F>> {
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

/// Compute 64-bit sparse matrix addition $C = \alpha A + \beta B$ producing a sorted
/// [`CsrMatrix64`].
pub fn csr_geam_i64<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    alpha: F,
    a: &CsrMatrix64<R, F>,
    beta: F,
    b: &CsrMatrix64<R, F>,
) -> Result<CsrMatrix64<R, F>> {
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

/// Compute 64-bit sparse-sparse matrix multiplication $C = A \cdot B$ using Gustavson's algorithm
/// with `i64` offsets and sorted output column indices, returning a [`CsrMatrix64`].
pub fn csr_spgemm_i64<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix64<R, F>,
    b: &CsrMatrix64<R, F>,
) -> Result<CsrMatrix64<R, F>> {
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
    row_ptr_u32: &Array<u32>,
    col_ind_u32: &Array<u32>,
    values: &Array<F>,
    level_rows: &Array<u32>,
    b: &Array<F>,
    x: &mut Array<F>,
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
        let mut diag_val = F::new(1.0);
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
    row_ptr_u32: &Array<u32>,
    col_ind_u32: &Array<u32>,
    values: &Array<F>,
    level_rows: &Array<u32>,
    level_offsets: &Array<u32>,
    b: &Array<F>,
    x: &mut Array<F>,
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
            let mut diag_val = F::new(1.0);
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

/// Precomputed DAG wavefront schedule for 64-bit GPU CSR sparse triangular solve (`csr_sptrsv_i64`).
pub struct CsrTriangularAnalysis64<R: Runtime> {
    pub(crate) n: usize,
    pub(crate) uplo: Uplo,
    pub(crate) num_levels: usize,
    pub(crate) expected_pattern_id: Option<u64>,
    pub(crate) level_rows: Handle,
    pub(crate) level_offsets_dev: Handle,
    pub(crate) groups: Vec<WavefrontGroup>,
    _marker: PhantomData<R>,
}

impl<R: Runtime> CsrTriangularAnalysis64<R> {
    /// Analyze a device-resident square [`CsrMatrix64`] for lower or upper triangular solves.
    pub fn analyze_csr64<F: Float + CubeElement>(
        client: &ComputeClient<R>,
        a: &CsrMatrix64<R, F>,
        uplo: Uplo,
    ) -> Result<Self> {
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

    /// Analyze a host 64-bit CSR sparsity pattern `(n, row_ptr, col_ind)` for lower or upper
    /// triangular solves.
    pub fn analyze_i64(
        client: &ComputeClient<R>,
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

    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn uplo(&self) -> Uplo {
        self.uplo
    }

    #[inline]
    pub fn num_levels(&self) -> usize {
        self.num_levels
    }
}

/// Execute a level-scheduled GPU 64-bit sparse triangular solve $L x = b$ or $U x = b$ on a
/// [`CsrMatrix64`].
pub fn csr_sptrsv_i64<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    analysis: &CsrTriangularAnalysis64<R>,
    diag: Diag,
    a: &CsrMatrix64<R, F>,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
) -> Result<()> {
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
            unsafe { ArrayArg::from_raw_parts(analysis.level_rows.clone(), n.max(1)) };
        match grp {
            WavefrontGroup::Fused {
                lvl_start,
                lvl_end,
                threads,
            } => {
                let level_offsets_arg = unsafe {
                    ArrayArg::from_raw_parts(
                        analysis.level_offsets_dev.clone(),
                        analysis.num_levels + 1,
                    )
                };
                unsafe {
                    csr_sptrsv_i64_fused_kernel::launch_unchecked::<F, R>(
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
                    csr_sptrsv_i64_wide_kernel::launch_unchecked::<F, R>(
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
    fn from_csr64<R: Runtime, F: Float + CubeElement>(
        client: &ComputeClient<R>,
        a: &CsrMatrix64<R, F>,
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
    fn borrow_values_as_csr32<R: Runtime, F: Float + CubeElement>(
        &self,
        a: &CsrMatrix64<R, F>,
        context: &'static str,
    ) -> Result<CsrMatrix<R, F>> {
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

/// 64-bit-index GPU supernodal Sparse Cholesky solver ($P A P^T = L L^T$) for [`CsrMatrix64`].
///
/// Reuses the analyzed pattern across numerical refactorizations with **zero host transfers**
/// by sharing `a.values` directly on the GPU.
pub struct SparseCholesky64<R: Runtime, F: Float + CubeElement> {
    inner: SparseCholesky<R, F>,
    bridge: Csr64PatternBridge,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> SparseCholesky64<R, F> {
    /// Perform symbolic ordering and supernodal analysis on a 64-bit symmetric SPD [`CsrMatrix64`].
    pub fn analyze_csr64(
        client: &ComputeClient<R>,
        a: &CsrMatrix64<R, F>,
        ordering: Ordering,
    ) -> Result<Self> {
        Self::analyze_csr64_with_config(client, a, ordering, SupernodeConfig::default())
    }

    /// Perform symbolic analysis with explicit [`SupernodeConfig`].
    pub fn analyze_csr64_with_config(
        client: &ComputeClient<R>,
        a: &CsrMatrix64<R, F>,
        ordering: Ordering,
        config: SupernodeConfig,
    ) -> Result<Self> {
        let (bridge, rp32, ci32) =
            Csr64PatternBridge::from_csr64(client, a, "SparseCholesky64::analyze_csr64")?;
        let inner = SparseCholesky::analyze_with_config(
            client,
            a.nrows(),
            &rp32,
            &ci32,
            ordering,
            config,
        )?;
        Ok(Self { inner, bridge })
    }

    /// Numerically factorize a [`CsrMatrix64`] sharing the analyzed sparsity pattern (100% on GPU).
    pub fn factorize(&mut self, client: &ComputeClient<R>, a: &CsrMatrix64<R, F>) -> Result<()> {
        let view = self
            .bridge
            .borrow_values_as_csr32(a, "SparseCholesky64::factorize")?;
        self.inner.factorize(client, &view)
    }

    /// Solve $A x = b$ using the factorized Cholesky factor.
    pub fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        self.inner.solve(client, b, x)
    }

    /// Solve $A X = B$ for multiple right-hand sides.
    pub fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        self.inner.solve_mat(client, b, x)
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.inner.is_factorized()
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DirectSolver<R, F>
    for SparseCholesky64<R, F>
{
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    fn is_factorized(&self) -> bool {
        self.inner.is_factorized()
    }

    fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        self.inner.solve(client, b, x)
    }

    fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        self.inner.solve_mat(client, b, x)
    }
}

/// 64-bit-index GPU supernodal Sparse $L D L^T$ solver for symmetric indefinite [`CsrMatrix64`].
pub struct SparseLdlt64<R: Runtime, F: Float + CubeElement> {
    inner: SparseLdlt<R, F>,
    bridge: Csr64PatternBridge,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> SparseLdlt64<R, F> {
    /// Analyze a 64-bit symmetric (possibly indefinite) [`CsrMatrix64`].
    pub fn analyze_csr64(
        client: &ComputeClient<R>,
        a: &CsrMatrix64<R, F>,
        ordering: Ordering,
    ) -> Result<Self> {
        Self::analyze_csr64_with_config(client, a, ordering, LdltConfig::default())
    }

    /// Analyze with explicit [`LdltConfig`].
    pub fn analyze_csr64_with_config(
        client: &ComputeClient<R>,
        a: &CsrMatrix64<R, F>,
        ordering: Ordering,
        config: LdltConfig,
    ) -> Result<Self> {
        let (bridge, rp32, ci32) =
            Csr64PatternBridge::from_csr64(client, a, "SparseLdlt64::analyze_csr64")?;
        let inner =
            SparseLdlt::analyze_with_config(client, a.nrows(), &rp32, &ci32, ordering, config)?;
        Ok(Self { inner, bridge })
    }

    /// Numerically factorize a [`CsrMatrix64`] sharing the analyzed pattern (100% on GPU).
    pub fn factorize(&mut self, client: &ComputeClient<R>, a: &CsrMatrix64<R, F>) -> Result<Inertia> {
        let view = self
            .bridge
            .borrow_values_as_csr32(a, "SparseLdlt64::factorize")?;
        self.inner.factorize(client, &view)
    }

    /// Solve $A x = b$.
    pub fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        self.inner.solve(client, b, x)
    }

    /// Solve $A X = B$ for multiple right-hand sides.
    pub fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        self.inner.solve_mat(client, b, x)
    }

    #[inline]
    pub fn inertia(&self) -> Inertia {
        self.inner.inertia()
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.inner.is_factorized()
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DirectSolver<R, F>
    for SparseLdlt64<R, F>
{
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    fn is_factorized(&self) -> bool {
        self.inner.is_factorized()
    }

    fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        self.inner.solve(client, b, x)
    }

    fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        self.inner.solve_mat(client, b, x)
    }
}

/// 64-bit-index GPU supernodal Sparse LU solver for general non-symmetric [`CsrMatrix64`].
pub struct SparseLu64<R: Runtime, F: Float + CubeElement> {
    inner: SparseLu<R, F>,
    bridge: Csr64PatternBridge,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> SparseLu64<R, F> {
    /// Analyze a 64-bit square non-symmetric [`CsrMatrix64`].
    pub fn analyze_csr64(
        client: &ComputeClient<R>,
        a: &CsrMatrix64<R, F>,
        config: SparseLuConfig,
    ) -> Result<Self> {
        let (bridge, rp32, ci32) =
            Csr64PatternBridge::from_csr64(client, a, "SparseLu64::analyze_csr64")?;
        let inner = SparseLu::analyze_with_config(client, a.nrows(), &rp32, &ci32, &config)?;
        Ok(Self { inner, bridge })
    }

    /// Numerically factorize a [`CsrMatrix64`] sharing the analyzed pattern (100% on GPU).
    pub fn factorize(&mut self, client: &ComputeClient<R>, a: &CsrMatrix64<R, F>) -> Result<()> {
        let view = self
            .bridge
            .borrow_values_as_csr32(a, "SparseLu64::factorize")?;
        self.inner.factorize(client, &view)
    }

    /// Solve $A x = b$.
    pub fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        self.inner.solve(client, b, x)
    }

    /// Solve $A x = b$ or $A^T x = b$.
    pub fn solve_op(
        &mut self,
        client: &ComputeClient<R>,
        trans: Transpose,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        self.inner.solve_op(client, trans, b, x)
    }

    /// Solve $A X = B$ for multiple right-hand sides.
    pub fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        self.inner.solve_mat(client, b, x)
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.inner.is_factorized()
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DirectSolver<R, F>
    for SparseLu64<R, F>
{
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    fn is_factorized(&self) -> bool {
        self.inner.is_factorized()
    }

    fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        self.inner.solve(client, b, x)
    }

    fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        self.inner.solve_mat(client, b, x)
    }
}

/// 64-bit-index GPU multifrontal Sparse QR solver for square or overdetermined [`CsrMatrix64`].
pub struct SparseQr64<R: Runtime, F: Float + CubeElement> {
    inner: SparseQr<R, F>,
    bridge: Csr64PatternBridge,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> SparseQr64<R, F> {
    /// Analyze a 64-bit square or overdetermined ($m \ge n$) [`CsrMatrix64`].
    pub fn analyze_csr64(
        client: &ComputeClient<R>,
        a: &CsrMatrix64<R, F>,
        ordering: Ordering,
    ) -> Result<Self> {
        let (bridge, rp32, ci32) =
            Csr64PatternBridge::from_csr64(client, a, "SparseQr64::analyze_csr64")?;
        let inner = SparseQr::analyze(client, a.nrows(), a.ncols(), &rp32, &ci32, ordering)?;
        Ok(Self { inner, bridge })
    }

    /// Numerically factorize a [`CsrMatrix64`] sharing the analyzed pattern (100% on GPU).
    pub fn factorize(&mut self, client: &ComputeClient<R>, a: &CsrMatrix64<R, F>) -> Result<()> {
        let view = self
            .bridge
            .borrow_values_as_csr32(a, "SparseQr64::factorize")?;
        self.inner.factorize(client, &view)
    }

    /// Solve $\min_x \|A x - b\|_2$.
    pub fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        self.inner.solve_ls(client, b, x)
    }

    /// Solve $\min_X \|A X - B\|_F$ for multiple right-hand sides.
    pub fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        self.inner.solve_ls_mat(client, b, x)
    }

    #[inline]
    pub fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.inner.ncols()
    }
}
