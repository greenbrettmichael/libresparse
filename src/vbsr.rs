//! Variable-Block Sparse Row (`VBSR`) container, GPU block-sparse SpMV (`NoTrans` / `Trans`),
//! and GPU Schur Complement Elimination ([`BlockSchurEliminator`]) for heterogeneous block
//! systems such as Bundle Adjustment (`SPARSE_SCHUR`, `DENSE_SCHUR`, `ITERATIVE_SCHUR`) and
//! coupled multiphysics FEM.
//!
//! ## Block Storage Layout
//! Each nonzero block `(bi, bj)` in [`VbsrMatrix`] has dimensions
//! `row_block_sizes[bi] × col_block_sizes[bj]` stored in **row-major** order inside a single
//! contiguous device buffer `values`. All kernels use packed `u32` metadata buffers (`≤ 6`
//! storage buffers per kernel), zero float atomics, and deterministic fixed-order accumulation
//! across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.
//!
//! ## Schur Complement Elimination
//! Given a `2 × 2` block symmetric positive-definite linear system:
//!
//! ```text
//! [ B   E ] [ Δx_B ] = [ g_B ]
//! [ Eᵀ  C ] [ Δx_C ]   [ g_C ]
//! ```
//!
//! where `C = blkdiag(C_0, C_1, ..., C_{n_c - 1})` has variable-size SPD diagonal blocks and
//! `E` is a [`VbsrMatrix`], [`BlockSchurEliminator`] computes on the GPU:
//! 1. Parallel per-block Cholesky factorization `C_k = L_k L_kᵀ` and row-wise triangular solve
//!    `Y_{ik} = E_{ik} L_k⁻ᵀ` (so `E_{ik} C_k⁻¹ E_{jk}ᵀ = Y_{ik} Y_{jk}ᵀ`).
//! 2. Reduced right-hand side `g_S = g_B - E C⁻¹ g_C = g_B - Y (L⁻¹ g_C)`.
//! 3. Explicit reduced Schur complement `S = B - E C⁻¹ Eᵀ` assembled into either a
//!    [`DenseMatrix`] (`DENSE_SCHUR`) or a pre-allocated [`CsrMatrix`] (`SPARSE_SCHUR`),
//!    **or** matrix-free application via [`SchurLinearOperator`] (`ITERATIVE_SCHUR`,
//!    implementing [`LinearOperator`]).
//! 4. Parallel GPU back-substitution `Δx_C = C⁻¹ (g_C - Eᵀ Δx_B)` after solving
//!    `S Δx_B = g_S`.
//!
//! # References
//! - B. Triggs, P. F. McLauchlan, R. I. Hartley, and A. W. Fitzgibbon (2000), *Bundle
//!   Adjustment — A Modern Synthesis*, Vision Algorithms: Theory and Practice, LNCS 1883,
//!   Springer, pp. 298–372.
//! - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM.

use core::marker::PhantomData;
use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::traits::LinearOperator;
use crate::types::{CsrMatrix, DeviceVec, MAX_GRID_BLOCKS, launch_config_1d};

// ============================================================================
// GPU Kernels — VBSR SpMV (NoTrans & Trans)
// ============================================================================

/// Deterministic VBSR SpMV (`NoTrans`): `y = alpha * A * x + beta * y`.
///
/// Uses 5 storage buffers (`row_meta`, `block_meta`, `values`, `x`, `y`):
/// - `row_meta[3 * r + 0]` = `block_ptr_start`, `[+1]` = `block_ptr_end`, `[+2]` = `local_r`
/// - `block_meta[3 * b + 0]` = `col_start`, `[+1]` = `col_len`, `[+2]` = `val_offset`
#[cube(launch_unchecked)]
fn vbsr_spmv_notrans_kernel<F: Float + CubeElement>(
    row_meta: &[u32],
    block_meta: &[u32],
    values: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nrows_u32: u32,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let nrows = nrows_u32 as usize;
    let mut r = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while r < nrows {
        let rm = r * 3usize;
        let ptr_start = row_meta[rm] as usize;
        let ptr_end = row_meta[rm + 1usize] as usize;
        let local_r = row_meta[rm + 2usize] as usize;

        let mut acc = F::new(0.0_f32);
        let mut b = ptr_start;
        while b < ptr_end {
            let bm = b * 3usize;
            let col_start = block_meta[bm] as usize;
            let col_len = block_meta[bm + 1usize] as usize;
            let val_off = block_meta[bm + 2usize] as usize + local_r * col_len;

            let mut lc = 0usize;
            while lc < col_len {
                acc += values[val_off + lc] * x[col_start + lc];
                lc += 1usize;
            }
            b += 1usize;
        }

        if beta == F::new(0.0_f32) {
            y[r] = alpha * acc;
        } else {
            y[r] = alpha * acc + beta * y[r];
        }
        r += stride;
    }
}

/// Deterministic VBSR SpMV (`Trans`): `y = alpha * A^T * x + beta * y`.
///
/// Reads the original `values` buffer directly via precomputed transpose metadata (5 buffers):
/// - `col_meta[3 * c + 0]` = `t_ptr_start`, `[+1]` = `t_ptr_end`, `[+2]` = `local_c`
/// - `t_block_meta[4 * tb + 0]` = `row_start`, `[+1]` = `row_len`, `[+2]` = `col_len`,
///   `[+3]` = `val_offset`
#[cube(launch_unchecked)]
fn vbsr_spmv_trans_kernel<F: Float + CubeElement>(
    col_meta: &[u32],
    t_block_meta: &[u32],
    values: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    ncols_u32: u32,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let ncols = ncols_u32 as usize;
    let mut c = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while c < ncols {
        let cm = c * 3usize;
        let ptr_start = col_meta[cm] as usize;
        let ptr_end = col_meta[cm + 1usize] as usize;
        let local_c = col_meta[cm + 2usize] as usize;

        let mut acc = F::new(0.0_f32);
        let mut tb = ptr_start;
        while tb < ptr_end {
            let tm = tb * 4usize;
            let row_start = t_block_meta[tm] as usize;
            let row_len = t_block_meta[tm + 1usize] as usize;
            let col_len = t_block_meta[tm + 2usize] as usize;
            let val_off = t_block_meta[tm + 3usize] as usize + local_c;

            let mut lr = 0usize;
            while lr < row_len {
                acc += values[val_off + lr * col_len] * x[row_start + lr];
                lr += 1usize;
            }
            tb += 1usize;
        }

        if beta == F::new(0.0_f32) {
            y[c] = alpha * acc;
        } else {
            y[c] = alpha * acc + beta * y[c];
        }
        c += stride;
    }
}

/// Group-parallel deterministic VBSR SpMV (`NoTrans`): `y = alpha * A * x + beta * y`.
///
/// Uses `group_size` (32 or 64) threads per scalar row inside a 256-thread workgroup (`256 / group_size`
/// consecutive scalar rows per workgroup), saturating GPU SMs on wide block matrices while sharing
/// `block_meta`, `x`, and `values` cache lines across the scalar rows of each block row in L1.
/// Uses 5 storage buffers, 2 KB SMEM, and zero float atomics.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn vbsr_spmv_notrans_warp_kernel<F: Float + CubeElement>(
    row_meta: &[u32],
    block_meta: &[u32],
    values: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    nrows_u32: u32,
    #[comptime] group_size: usize,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let nrows = nrows_u32 as usize;
    let tid = UNIT_POS_X as usize;
    let rows_per_cube = comptime!(256usize / group_size);
    let local_row = tid / group_size;
    let lane = tid % group_size;

    let mut s_acc = Shared::<[F]>::new_slice(256usize);
    let mut block_row_base = (CUBE_POS_X as usize) * rows_per_cube;
    let grid_stride = (CUBE_COUNT_X as usize) * rows_per_cube;

    while block_row_base < nrows {
        let r = block_row_base + local_row;
        let mut acc = F::new(0.0_f32);
        if r < nrows {
            let rm = r * 3usize;
            let ptr_start = row_meta[rm] as usize;
            let ptr_end = row_meta[rm + 1usize] as usize;
            let local_r = row_meta[rm + 2usize] as usize;

            let mut b = ptr_start + lane;
            while b < ptr_end {
                let bm = b * 3usize;
                let col_start = block_meta[bm] as usize;
                let col_len = block_meta[bm + 1usize] as usize;
                let val_off = block_meta[bm + 2usize] as usize + local_r * col_len;

                if col_len == 3usize {
                    acc += values[val_off] * x[col_start]
                        + values[val_off + 1usize] * x[col_start + 1usize]
                        + values[val_off + 2usize] * x[col_start + 2usize];
                } else {
                    let mut lc = 0usize;
                    while lc < col_len {
                        acc += values[val_off + lc] * x[col_start + lc];
                        lc += 1usize;
                    }
                }
                b += group_size;
            }
        }

        s_acc[tid] = acc;
        sync_cube();

        #[unroll]
        for step in 0..6usize {
            let half = comptime!(group_size >> (step + 1));
            if comptime!(half > 0) {
                if lane < half {
                    s_acc[tid] = s_acc[tid] + s_acc[tid + half];
                }
                sync_cube();
            }
        }

        if lane == 0usize && r < nrows {
            let total = s_acc[tid];
            if beta == F::new(0.0_f32) {
                y[r] = alpha * total;
            } else {
                y[r] = alpha * total + beta * y[r];
            }
        }
        sync_cube();

        block_row_base += grid_stride;
    }
}

/// Group-parallel deterministic VBSR SpMV (`Trans`): `y = alpha * A^T * x + beta * y`.
///
/// Mirrors [`vbsr_spmv_notrans_warp_kernel`] for tall block matrices where each column block touches
/// many row blocks. Uses 5 storage buffers, 2 KB SMEM, and zero float atomics.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn vbsr_spmv_trans_warp_kernel<F: Float + CubeElement>(
    col_meta: &[u32],
    t_block_meta: &[u32],
    values: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    ncols_u32: u32,
    #[comptime] group_size: usize,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let ncols = ncols_u32 as usize;
    let tid = UNIT_POS_X as usize;
    let cols_per_cube = comptime!(256usize / group_size);
    let local_col = tid / group_size;
    let lane = tid % group_size;

    let mut s_acc = Shared::<[F]>::new_slice(256usize);
    let mut block_col_base = (CUBE_POS_X as usize) * cols_per_cube;
    let grid_stride = (CUBE_COUNT_X as usize) * cols_per_cube;

    while block_col_base < ncols {
        let c = block_col_base + local_col;
        let mut acc = F::new(0.0_f32);
        if c < ncols {
            let cm = c * 3usize;
            let ptr_start = col_meta[cm] as usize;
            let ptr_end = col_meta[cm + 1usize] as usize;
            let local_c = col_meta[cm + 2usize] as usize;

            let mut tb = ptr_start + lane;
            while tb < ptr_end {
                let tm = tb * 4usize;
                let row_start = t_block_meta[tm] as usize;
                let row_len = t_block_meta[tm + 1usize] as usize;
                let col_len = t_block_meta[tm + 2usize] as usize;
                let val_off = t_block_meta[tm + 3usize] as usize + local_c;

                let mut lr = 0usize;
                while lr < row_len {
                    acc += values[val_off + lr * col_len] * x[row_start + lr];
                    lr += 1usize;
                }
                tb += group_size;
            }
        }

        s_acc[tid] = acc;
        sync_cube();

        #[unroll]
        for step in 0..6usize {
            let half = comptime!(group_size >> (step + 1));
            if comptime!(half > 0) {
                if lane < half {
                    s_acc[tid] = s_acc[tid] + s_acc[tid + half];
                }
                sync_cube();
            }
        }

        if lane == 0usize && c < ncols {
            let total = s_acc[tid];
            if beta == F::new(0.0_f32) {
                y[c] = alpha * total;
            } else {
                y[c] = alpha * total + beta * y[c];
            }
        }
        sync_cube();

        block_col_base += grid_stride;
    }
}

// ============================================================================
// GPU Kernels — Schur Complement Elimination
// ============================================================================

/// Zero a 1-element `u32` device flag without allocating a host-uploaded buffer.
#[cube(launch_unchecked)]
fn zero_u32_scalar_kernel(flag: &mut [u32]) {
    if ABSOLUTE_POS == 0 {
        flag[0usize] = 0u32;
    }
}

/// Parallel variable-size diagonal block Cholesky: `C_k = L_k L_k^T` (lower triangular, row-major).
///
/// 1 thread per diagonal block `k`. Includes a fully register-unrolled `dim == 3` fast path for
/// 3D Bundle Adjustment landmarks. Writes `status[k] = 0` on success, `1` if non-SPD (and sets
/// `any_fail[0] = 1` so the host only reads a 4-byte flag on the happy path).
/// Uses 5 storage buffers (`c_meta`, `c_in`, `l_c`, `status`, `any_fail`).
#[cube(launch_unchecked)]
fn schur_potrf_c_kernel<F: Float + CubeElement>(
    c_meta: &[u32],
    c_in: &[F],
    l_c: &mut [F],
    status: &mut [u32],
    any_fail: &mut [u32],
    num_blocks_u32: u32,
) {
    let num_blocks = num_blocks_u32 as usize;
    let mut k = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    while k < num_blocks {
        let cm = k * 3usize;
        let val_off = c_meta[cm] as usize;
        let dim = c_meta[cm + 2usize] as usize;

        let mut fail = 0u32;
        if dim == 3usize {
            let a00 = c_in[val_off];
            let a10 = c_in[val_off + 3usize];
            let a11 = c_in[val_off + 4usize];
            let a20 = c_in[val_off + 6usize];
            let a21 = c_in[val_off + 7usize];
            let a22 = c_in[val_off + 8usize];

            let mut l00 = one;
            if a00 <= zero {
                fail = 1u32;
            } else {
                l00 = F::sqrt(a00);
            }
            let inv00 = one / l00;
            let l10 = a10 * inv00;
            let l20 = a20 * inv00;

            let s11 = a11 - l10 * l10;
            let mut l11 = one;
            if s11 <= zero {
                fail = 1u32;
            } else {
                l11 = F::sqrt(s11);
            }
            let l21 = (a21 - l20 * l10) / l11;

            let s22 = a22 - l20 * l20 - l21 * l21;
            let mut l22 = one;
            if s22 <= zero {
                fail = 1u32;
            } else {
                l22 = F::sqrt(s22);
            }

            l_c[val_off] = l00;
            l_c[val_off + 1usize] = zero;
            l_c[val_off + 2usize] = zero;
            l_c[val_off + 3usize] = l10;
            l_c[val_off + 4usize] = l11;
            l_c[val_off + 5usize] = zero;
            l_c[val_off + 6usize] = l20;
            l_c[val_off + 7usize] = l21;
            l_c[val_off + 8usize] = l22;
        } else {
            let mut i = 0usize;
            while i < dim {
                let mut j = 0usize;
                while j < dim {
                    if j > i {
                        l_c[val_off + i * dim + j] = zero;
                    } else {
                        let mut s = c_in[val_off + i * dim + j];
                        let mut p = 0usize;
                        while p < j {
                            s -= l_c[val_off + i * dim + p] * l_c[val_off + j * dim + p];
                            p += 1usize;
                        }
                        if i == j {
                            if s <= zero {
                                fail = 1u32;
                                l_c[val_off + i * dim + i] = one;
                            } else {
                                l_c[val_off + i * dim + i] = F::sqrt(s);
                            }
                        } else {
                            l_c[val_off + i * dim + j] = s / l_c[val_off + j * dim + j];
                        }
                    }
                    j += 1usize;
                }
                i += 1usize;
            }
        }
        status[k] = fail;
        if fail != 0u32 {
            any_fail[0usize] = 1u32;
        }
        k += stride;
    }
}

/// Parallel row-wise forward solve `Y_{ik} L_k^T = E_{ik}` (`L_k * Y_{ik}[r, :]^T = E_{ik}[r, :]^T`).
///
/// 1 thread per scalar row of every nonzero block in `E` so adjacent lanes read/write consecutive
/// `c_dim`-element rows with 100% cache-line utilization, with a fully register-unrolled
/// `c_dim == 3` fast path for 3D Bundle Adjustment landmarks. Uses 4 storage buffers (`y_row_meta`,
/// `e_vals`, `l_c`, `y_vals`):
/// - `y_row_meta[3 * r + 0]` = `e_row_offset`
/// - `y_row_meta[3 * r + 1]` = `l_c_offset`
/// - `y_row_meta[3 * r + 2]` = `c_dim`
#[cube(launch_unchecked)]
fn schur_trsm_y_kernel<F: Float + CubeElement>(
    y_row_meta: &[u32],
    e_vals: &[F],
    l_c: &[F],
    y_vals: &mut [F],
    num_rows_u32: u32,
) {
    let num_rows = num_rows_u32 as usize;
    let mut r = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while r < num_rows {
        let rm = r * 3usize;
        let row_off = y_row_meta[rm] as usize;
        let lc_off = y_row_meta[rm + 1usize] as usize;
        let c_dim = y_row_meta[rm + 2usize] as usize;

        if c_dim == 3usize {
            let y0 = e_vals[row_off] / l_c[lc_off];
            let y1 = (e_vals[row_off + 1usize] - l_c[lc_off + 3usize] * y0) / l_c[lc_off + 4usize];
            let y2 =
                (e_vals[row_off + 2usize] - l_c[lc_off + 6usize] * y0 - l_c[lc_off + 7usize] * y1)
                    / l_c[lc_off + 8usize];
            y_vals[row_off] = y0;
            y_vals[row_off + 1usize] = y1;
            y_vals[row_off + 2usize] = y2;
        } else {
            let mut i = 0usize;
            while i < c_dim {
                let mut s = e_vals[row_off + i];
                let mut p = 0usize;
                while p < i {
                    s -= l_c[lc_off + i * c_dim + p] * y_vals[row_off + p];
                    p += 1usize;
                }
                y_vals[row_off + i] = s / l_c[lc_off + i * c_dim + i];
                i += 1usize;
            }
        }
        r += stride;
    }
}

/// Parallel block forward solve `L_k z_k = g_{C,k}` (1 thread per landmark block `k`).
/// Uses 4 storage buffers (`c_meta`, `l_c`, `g_c`, `z_c`).
#[cube(launch_unchecked)]
fn schur_solve_z_kernel<F: Float + CubeElement>(
    c_meta: &[u32],
    l_c: &[F],
    g_c: &[F],
    z_c: &mut [F],
    num_blocks_u32: u32,
) {
    let num_blocks = num_blocks_u32 as usize;
    let mut k = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while k < num_blocks {
        let cm = k * 3usize;
        let val_off = c_meta[cm] as usize;
        let vec_off = c_meta[cm + 1usize] as usize;
        let dim = c_meta[cm + 2usize] as usize;

        if dim == 3usize {
            let z0 = g_c[vec_off] / l_c[val_off];
            let z1 = (g_c[vec_off + 1usize] - l_c[val_off + 3usize] * z0) / l_c[val_off + 4usize];
            let z2 =
                (g_c[vec_off + 2usize] - l_c[val_off + 6usize] * z0 - l_c[val_off + 7usize] * z1)
                    / l_c[val_off + 8usize];
            z_c[vec_off] = z0;
            z_c[vec_off + 1usize] = z1;
            z_c[vec_off + 2usize] = z2;
        } else {
            let mut i = 0usize;
            while i < dim {
                let mut s = g_c[vec_off + i];
                let mut p = 0usize;
                while p < i {
                    s -= l_c[val_off + i * dim + p] * z_c[vec_off + p];
                    p += 1usize;
                }
                z_c[vec_off + i] = s / l_c[val_off + i * dim + i];
                i += 1usize;
            }
        }
        k += stride;
    }
}

/// Parallel block backward solve `L_k^T dx_{C,k} = z_k - u_k` where `u = Y^T dx_B`
/// (1 thread per landmark block `k`). Uses 5 storage buffers.
#[cube(launch_unchecked)]
fn schur_backsub_kernel<F: Float + CubeElement>(
    c_meta: &[u32],
    l_c: &[F],
    z_c: &[F],
    u_c: &[F],
    dx_c: &mut [F],
    num_blocks_u32: u32,
) {
    let num_blocks = num_blocks_u32 as usize;
    let mut k = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while k < num_blocks {
        let cm = k * 3usize;
        let val_off = c_meta[cm] as usize;
        let vec_off = c_meta[cm + 1usize] as usize;
        let dim = c_meta[cm + 2usize] as usize;

        if dim == 3usize {
            let x2 = (z_c[vec_off + 2usize] - u_c[vec_off + 2usize]) / l_c[val_off + 8usize];
            let x1 = (z_c[vec_off + 1usize] - u_c[vec_off + 1usize] - l_c[val_off + 7usize] * x2)
                / l_c[val_off + 4usize];
            let x0 = (z_c[vec_off]
                - u_c[vec_off]
                - l_c[val_off + 3usize] * x1
                - l_c[val_off + 6usize] * x2)
                / l_c[val_off];
            dx_c[vec_off] = x0;
            dx_c[vec_off + 1usize] = x1;
            dx_c[vec_off + 2usize] = x2;
        } else {
            let mut step = 0usize;
            while step < dim {
                let i = dim - 1usize - step;
                let mut s = z_c[vec_off + i] - u_c[vec_off + i];
                let mut p = i + 1usize;
                while p < dim {
                    // L_k^T[i, p] = L_k[p, i]
                    s -= l_c[val_off + p * dim + i] * dx_c[vec_off + p];
                    p += 1usize;
                }
                dx_c[vec_off + i] = s / l_c[val_off + i * dim + i];
                step += 1usize;
            }
        }
        k += stride;
    }
}

/// Threads per CTA in the Split-K `3x3` register-tiled block Schur assembly kernels (`4` warps).
/// Partitions the `128` threads dynamically into `k_slices = 128 / (ceil(rb/3) * ceil(cb/3))`
/// parallel contribution slices (`32` for `6x6`, `21` for `6x9`, `14` for `9x9`, `8` for `12x12`),
/// achieving `98.4%-100%` thread utilization and `3x` SMEM register reuse (`6` loads -> `9` FMAs).
const SCHUR_TILE_THREADS: u32 = 128;
/// Maximum scalar block row/col dimension eligible for the Split-K `3x3` register-tiled path.
const SCHUR_TILE_MAX_DIM: usize = 12;
/// Maximum uniform landmark block dimension (`c_dim`) eligible for the Split-K tiled path.
const SCHUR_TILE_MAX_CDIM: usize = 4;
/// Elements in each half of the unified SMEM staging/reduction buffer (`2 * 768 = 1536` elements =
/// `6.14 KB` f32 / `12.29 KB` f64, safely `< 16 KB` on WebGPU/WGSL and guaranteed to hold all
/// `k_slices * rb * cb <= 1152` partial accumulators in a single reduction pass).
const SCHUR_TILE_SMEM: usize = 768;

/// Cooperative 1-CTA-per-Schur-block Split-K `3x3` register-tiled symmetric assembly of `-Y Y^T`
/// into a column-major dense matrix `S` for all lower-triangular blocks `(bi >= bj)` with
/// `rb, cb <= 12` and uniform `c_dim <= 4`.
///
/// Uses 4 storage buffers (`tiled_blk_meta`, `tiled_contrib_meta`, `y_vals`, `s_dense`) and
/// `<= 12.3 KB` SMEM:
/// - `tiled_blk_meta[7 * b + 0..7]` = `[tc_start, tc_end, row_start, col_start, rb, cb, c_dim]`
/// - `tiled_contrib_meta[2 * t + 0..2]` = `[y_ik_off, y_jk_off]`
#[cube(launch_unchecked)]
#[allow(clippy::manual_div_ceil)]
fn schur_assemble_dense_tiled_kernel<F: Float + CubeElement>(
    tiled_blk_meta: &[u32],
    tiled_contrib_meta: &[u32],
    y_vals: &[F],
    s_dense: &mut [F],
    ld_u32: u32,
    num_blocks_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ld = ld_u32 as usize;
    let num_blocks = num_blocks_u32 as usize;
    let grid_stride = CUBE_COUNT_X as usize;

    // Unified SMEM buffer: [0..768) = s_yi, [768..1536) = s_yj during K-loop; reused as
    // [ks * (rb*cb) + r*cb + c] during final deterministic K-slice reduction.
    let mut s_buf = Shared::<[F]>::new_slice(2usize * SCHUR_TILE_SMEM);

    let mut b = CUBE_POS_X as usize;
    while b < num_blocks {
        let bm = b * 7usize;
        let c_start = tiled_blk_meta[bm] as usize;
        let c_end = tiled_blk_meta[bm + 1usize] as usize;
        let row_start = tiled_blk_meta[bm + 2usize] as usize;
        let col_start = tiled_blk_meta[bm + 3usize] as usize;
        let rb = tiled_blk_meta[bm + 4usize] as usize;
        let cb = tiled_blk_meta[bm + 5usize] as usize;
        let c_dim = tiled_blk_meta[bm + 6usize] as usize;
        let is_diag = row_start == col_start;

        let tr = (rb + 2usize) / 3usize;
        let tc = (cb + 2usize) / 3usize;
        let n_sub = tr * tc;
        let k_slices = 128usize / n_sub;
        let ks = tid / n_sub;
        let sub = tid - ks * n_sub;
        let active_ks = ks < k_slices;

        let sr = sub / tc;
        let sc = sub - sr * tc;
        let r0 = sr * 3usize;
        let c0 = sc * 3usize;
        let r1_ok = r0 + 1usize < rb;
        let r2_ok = r0 + 2usize < rb;
        let c1_ok = c0 + 1usize < cb;
        let c2_ok = c0 + 2usize < cb;
        let r1 = if r1_ok { r0 + 1usize } else { r0 };
        let r2 = if r2_ok { r0 + 2usize } else { r0 };
        let c1 = if c1_ok { c0 + 1usize } else { c0 };
        let c2 = if c2_ok { c0 + 2usize } else { c0 };

        let mut a00 = F::new(0.0_f32);
        let mut a01 = F::new(0.0_f32);
        let mut a02 = F::new(0.0_f32);
        let mut a10 = F::new(0.0_f32);
        let mut a11 = F::new(0.0_f32);
        let mut a12 = F::new(0.0_f32);
        let mut a20 = F::new(0.0_f32);
        let mut a21 = F::new(0.0_f32);
        let mut a22 = F::new(0.0_f32);

        let stride_i = rb * c_dim;
        let stride_j = cb * c_dim;
        let mut max_stride = stride_i;
        if stride_j > max_stride {
            max_stride = stride_j;
        }
        let max_tile_t = SCHUR_TILE_SMEM / max_stride;
        let tile_t = if max_tile_t >= k_slices {
            (max_tile_t / k_slices) * k_slices
        } else {
            max_tile_t
        };

        let init_ti = tid / stride_i;
        let init_ei = tid - init_ti * stride_i;
        let step_ti = 128usize / stride_i;
        let step_ei = 128usize - step_ti * stride_i;

        let init_tj = tid / stride_j;
        let init_ej = tid - init_tj * stride_j;
        let step_tj = 128usize / stride_j;
        let step_ej = 128usize - step_tj * stride_j;

        let mut t_base = c_start;
        while t_base < c_end {
            let rem = c_end - t_base;
            let mut count = rem;
            if count > tile_t {
                count = tile_t;
            }

            let total_i = count * stride_i;
            let mut idx_i = tid;
            let mut t_loc_i = init_ti;
            let mut elem_i = init_ei;
            while idx_i < total_i {
                let off_i = tiled_contrib_meta[(t_base + t_loc_i) * 2usize] as usize;
                s_buf[idx_i] = y_vals[off_i + elem_i];
                idx_i += 128usize;
                t_loc_i += step_ti;
                elem_i += step_ei;
                if elem_i >= stride_i {
                    elem_i -= stride_i;
                    t_loc_i += 1usize;
                }
            }
            if !is_diag {
                let total_j = count * stride_j;
                let mut idx_j = tid;
                let mut t_loc_j = init_tj;
                let mut elem_j = init_ej;
                while idx_j < total_j {
                    let off_j = tiled_contrib_meta[(t_base + t_loc_j) * 2usize + 1usize] as usize;
                    s_buf[SCHUR_TILE_SMEM + idx_j] = y_vals[off_j + elem_j];
                    idx_j += 128usize;
                    t_loc_j += step_tj;
                    elem_j += step_ej;
                    if elem_j >= stride_j {
                        elem_j -= stride_j;
                        t_loc_j += 1usize;
                    }
                }
            }
            sync_cube();

            if active_ks {
                let mut j_smem_off = 0usize;
                let mut j_stride = stride_i;
                if !is_diag {
                    j_smem_off = SCHUR_TILE_SMEM;
                    j_stride = stride_j;
                }
                let mut t_loc = ks;
                if c_dim == 3usize {
                    let ri0_off = r0 * 3usize;
                    let ri1_off = r1 * 3usize;
                    let ri2_off = r2 * 3usize;
                    let cj0_off = c0 * 3usize;
                    let cj1_off = c1 * 3usize;
                    let cj2_off = c2 * 3usize;
                    while t_loc < count {
                        let bi = t_loc * stride_i;
                        let bj = j_smem_off + t_loc * j_stride;
                        #[unroll]
                        for p in 0..3usize {
                            let yi0 = s_buf[bi + ri0_off + p];
                            let yi1 = s_buf[bi + ri1_off + p];
                            let yi2 = s_buf[bi + ri2_off + p];
                            let yj0 = s_buf[bj + cj0_off + p];
                            let yj1 = s_buf[bj + cj1_off + p];
                            let yj2 = s_buf[bj + cj2_off + p];
                            a00 += yi0 * yj0;
                            a01 += yi0 * yj1;
                            a02 += yi0 * yj2;
                            a10 += yi1 * yj0;
                            a11 += yi1 * yj1;
                            a12 += yi1 * yj2;
                            a20 += yi2 * yj0;
                            a21 += yi2 * yj1;
                            a22 += yi2 * yj2;
                        }
                        t_loc += k_slices;
                    }
                } else {
                    let ri0_off = r0 * c_dim;
                    let ri1_off = r1 * c_dim;
                    let ri2_off = r2 * c_dim;
                    let cj0_off = c0 * c_dim;
                    let cj1_off = c1 * c_dim;
                    let cj2_off = c2 * c_dim;
                    while t_loc < count {
                        let bi = t_loc * stride_i;
                        let bj = j_smem_off + t_loc * j_stride;
                        let mut p = 0usize;
                        while p < c_dim {
                            let yi0 = s_buf[bi + ri0_off + p];
                            let yi1 = s_buf[bi + ri1_off + p];
                            let yi2 = s_buf[bi + ri2_off + p];
                            let yj0 = s_buf[bj + cj0_off + p];
                            let yj1 = s_buf[bj + cj1_off + p];
                            let yj2 = s_buf[bj + cj2_off + p];
                            a00 += yi0 * yj0;
                            a01 += yi0 * yj1;
                            a02 += yi0 * yj2;
                            a10 += yi1 * yj0;
                            a11 += yi1 * yj1;
                            a12 += yi1 * yj2;
                            a20 += yi2 * yj0;
                            a21 += yi2 * yj1;
                            a22 += yi2 * yj2;
                            p += 1usize;
                        }
                        t_loc += k_slices;
                    }
                }
            }

            sync_cube();
            t_base += count;
        }

        // Deterministic single-pass K-slice reduction inside s_buf.
        let num_e = rb * cb;
        if active_ks {
            let slice_base = ks * num_e;
            s_buf[slice_base + r0 * cb + c0] = a00;
            if c1_ok {
                s_buf[slice_base + r0 * cb + c1] = a01;
            }
            if c2_ok {
                s_buf[slice_base + r0 * cb + c2] = a02;
            }
            if r1_ok {
                s_buf[slice_base + r1 * cb + c0] = a10;
                if c1_ok {
                    s_buf[slice_base + r1 * cb + c1] = a11;
                }
                if c2_ok {
                    s_buf[slice_base + r1 * cb + c2] = a12;
                }
            }
            if r2_ok {
                s_buf[slice_base + r2 * cb + c0] = a20;
                if c1_ok {
                    s_buf[slice_base + r2 * cb + c1] = a21;
                }
                if c2_ok {
                    s_buf[slice_base + r2 * cb + c2] = a22;
                }
            }
        }
        sync_cube();

        let mut e = tid;
        while e < num_e {
            let mut total = F::new(0.0_f32);
            let mut ks_i = 0usize;
            while ks_i < k_slices {
                total += s_buf[ks_i * num_e + e];
                ks_i += 1usize;
            }
            let lr = e / cb;
            let lc = e - lr * cb;
            let r = row_start + lr;
            let c = col_start + lc;
            s_dense[r + c * ld] -= total;
            if !is_diag {
                s_dense[c + r * ld] -= total;
            }
            e += 128usize;
        }
        sync_cube();

        b += grid_stride;
    }
}

/// Deterministic atomic-free symmetric fallback assembly of `-Y Y^T` into a column-major dense
/// matrix `S` for blocks exceeding `SCHUR_TILE_MAX_DIM` / `SCHUR_TILE_MAX_CDIM` or mixed `c_dim`.
///
/// 1 thread per lower-triangular entry `(bi >= bj)`. Uses 5 storage buffers:
/// - `entry_meta[3 * e + 0..3]` = `[blk_idx, lr, lc]`
/// - `blk_meta[4 * p + 0..4]` = `[contrib_start, contrib_end, row_start, col_start]`
/// - `contrib_meta[3 * t + 0..3]` = `[y_ik_off, y_jk_off, c_dim]`
#[cube(launch_unchecked)]
fn schur_assemble_dense_kernel<F: Float + CubeElement>(
    entry_meta: &[u32],
    blk_meta: &[u32],
    contrib_meta: &[u32],
    y_vals: &[F],
    s_dense: &mut [F],
    ld_u32: u32,
    num_entries_u32: u32,
) {
    let ld = ld_u32 as usize;
    let num_entries = num_entries_u32 as usize;
    let mut e = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while e < num_entries {
        let em = e * 3usize;
        let blk = entry_meta[em] as usize;
        let lr = entry_meta[em + 1usize] as usize;
        let lc = entry_meta[em + 2usize] as usize;

        let bm = blk * 4usize;
        let c_start = blk_meta[bm] as usize;
        let c_end = blk_meta[bm + 1usize] as usize;
        let row_start = blk_meta[bm + 2usize] as usize;
        let col_start = blk_meta[bm + 3usize] as usize;
        let row = row_start + lr;
        let col = col_start + lc;

        let mut acc = F::new(0.0_f32);
        let mut t = c_start;
        while t < c_end {
            let tm = t * 3usize;
            let y_i_off = contrib_meta[tm] as usize;
            let y_j_off = contrib_meta[tm + 1usize] as usize;
            let c_dim = contrib_meta[tm + 2usize] as usize;
            let ri = y_i_off + lr * c_dim;
            let rj = y_j_off + lc * c_dim;

            if c_dim == 3usize {
                acc += y_vals[ri] * y_vals[rj]
                    + y_vals[ri + 1usize] * y_vals[rj + 1usize]
                    + y_vals[ri + 2usize] * y_vals[rj + 2usize];
            } else {
                let mut p = 0usize;
                while p < c_dim {
                    acc += y_vals[ri + p] * y_vals[rj + p];
                    p += 1usize;
                }
            }
            t += 1usize;
        }
        s_dense[row + col * ld] -= acc;
        if row_start != col_start {
            s_dense[col + row * ld] -= acc;
        }
        e += stride;
    }
}

/// Deterministic atomic-free assembly of `S = B - E C^{-1} E^T` into a pre-structured CSR value
/// array. First copies `B`'s CSR values via `b_to_s_map` (`u32::MAX` => `0.0`), then subtracts
/// every nonzero Schur block entry directly at its precomputed `csr_val_idx`.
///
/// Uses 3 storage buffers (`b_to_s_map`, `b_vals`, `s_vals`).
#[cube(launch_unchecked)]
fn schur_init_csr_from_b_kernel<F: Float + CubeElement>(
    s_from_b_map: &[u32],
    b_vals: &[F],
    s_vals: &mut [F],
    nnz_s_u32: u32,
) {
    let nnz_s = nnz_s_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let sentinel = 0xFFFF_FFFFu32;
    let zero = F::new(0.0_f32);
    while i < nnz_s {
        let src = s_from_b_map[i];
        if src == sentinel {
            s_vals[i] = zero;
        } else {
            s_vals[i] = b_vals[src as usize];
        }
        i += stride;
    }
}

/// Cooperative 1-CTA-per-Schur-block Split-K `3x3` register-tiled symmetric CSR assembly for all
/// lower-triangular blocks `(bi >= bj)` with `rb, cb <= 12` and uniform `c_dim <= 4`.
///
/// Uses 5 storage buffers (`tiled_blk_meta`, `csr_row_bases`, `tiled_contrib_meta`, `y_vals`,
/// `s_vals`) and `<= 12.3 KB` SMEM:
/// - `tiled_blk_meta[7 * b + 0..7]` = `[tc_start, tc_end, rb, cb, c_dim, lo_base_off, up_base_off]`
///   (`up_base_off == 0xFFFF_FFFF` iff `bi == bj`)
/// - `tiled_contrib_meta[2 * t + 0..2]` = `[y_ik_off, y_jk_off]`
/// - Since columns `c0..c0+cb` are strictly contiguous in each sorted CSR row `r0 + lr`,
///   `csr_row_bases[lo_base_off + lr] + lc` gives the exact CSR index of `(r0 + lr, c0 + lc)`,
///   and `csr_row_bases[up_base_off + lc] + lr` gives the exact mirror index `(c0 + lc, r0 + lr)`.
#[cube(launch_unchecked)]
#[allow(clippy::manual_div_ceil)]
fn schur_assemble_csr_tiled_kernel<F: Float + CubeElement>(
    tiled_blk_meta: &[u32],
    csr_row_bases: &[u32],
    tiled_contrib_meta: &[u32],
    y_vals: &[F],
    s_vals: &mut [F],
    num_blocks_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let num_blocks = num_blocks_u32 as usize;
    let grid_stride = CUBE_COUNT_X as usize;
    let sentinel = 0xFFFF_FFFFu32;

    // Unified SMEM buffer: [0..768) = s_yi, [768..1536) = s_yj during K-loop; reused as
    // [ks * (rb*cb) + r*cb + c] during final deterministic K-slice reduction.
    let mut s_buf = Shared::<[F]>::new_slice(2usize * SCHUR_TILE_SMEM);

    let mut b = CUBE_POS_X as usize;
    while b < num_blocks {
        let bm = b * 7usize;
        let c_start = tiled_blk_meta[bm] as usize;
        let c_end = tiled_blk_meta[bm + 1usize] as usize;
        let rb = tiled_blk_meta[bm + 2usize] as usize;
        let cb = tiled_blk_meta[bm + 3usize] as usize;
        let c_dim = tiled_blk_meta[bm + 4usize] as usize;
        let lo_base_off = tiled_blk_meta[bm + 5usize] as usize;
        let up_base_raw = tiled_blk_meta[bm + 6usize];
        let is_diag = up_base_raw == sentinel;
        let up_base_off = up_base_raw as usize;

        let tr = (rb + 2usize) / 3usize;
        let tc = (cb + 2usize) / 3usize;
        let n_sub = tr * tc;
        let k_slices = 128usize / n_sub;
        let ks = tid / n_sub;
        let sub = tid - ks * n_sub;
        let active_ks = ks < k_slices;

        let sr = sub / tc;
        let sc = sub - sr * tc;
        let r0 = sr * 3usize;
        let c0 = sc * 3usize;
        let r1_ok = r0 + 1usize < rb;
        let r2_ok = r0 + 2usize < rb;
        let c1_ok = c0 + 1usize < cb;
        let c2_ok = c0 + 2usize < cb;
        let r1 = if r1_ok { r0 + 1usize } else { r0 };
        let r2 = if r2_ok { r0 + 2usize } else { r0 };
        let c1 = if c1_ok { c0 + 1usize } else { c0 };
        let c2 = if c2_ok { c0 + 2usize } else { c0 };

        let mut a00 = F::new(0.0_f32);
        let mut a01 = F::new(0.0_f32);
        let mut a02 = F::new(0.0_f32);
        let mut a10 = F::new(0.0_f32);
        let mut a11 = F::new(0.0_f32);
        let mut a12 = F::new(0.0_f32);
        let mut a20 = F::new(0.0_f32);
        let mut a21 = F::new(0.0_f32);
        let mut a22 = F::new(0.0_f32);

        let stride_i = rb * c_dim;
        let stride_j = cb * c_dim;
        let mut max_stride = stride_i;
        if stride_j > max_stride {
            max_stride = stride_j;
        }
        let max_tile_t = SCHUR_TILE_SMEM / max_stride;
        let tile_t = if max_tile_t >= k_slices {
            (max_tile_t / k_slices) * k_slices
        } else {
            max_tile_t
        };

        // Precompute division-free incremental stepping for the 128-thread cooperative SMEM loads.
        let init_ti = tid / stride_i;
        let init_ei = tid - init_ti * stride_i;
        let step_ti = 128usize / stride_i;
        let step_ei = 128usize - step_ti * stride_i;

        let init_tj = tid / stride_j;
        let init_ej = tid - init_tj * stride_j;
        let step_tj = 128usize / stride_j;
        let step_ej = 128usize - step_tj * stride_j;

        let mut t_base = c_start;
        while t_base < c_end {
            let rem = c_end - t_base;
            let mut count = rem;
            if count > tile_t {
                count = tile_t;
            }

            let total_i = count * stride_i;
            let mut idx_i = tid;
            let mut t_loc_i = init_ti;
            let mut elem_i = init_ei;
            while idx_i < total_i {
                let off_i = tiled_contrib_meta[(t_base + t_loc_i) * 2usize] as usize;
                s_buf[idx_i] = y_vals[off_i + elem_i];
                idx_i += 128usize;
                t_loc_i += step_ti;
                elem_i += step_ei;
                if elem_i >= stride_i {
                    elem_i -= stride_i;
                    t_loc_i += 1usize;
                }
            }
            if !is_diag {
                let total_j = count * stride_j;
                let mut idx_j = tid;
                let mut t_loc_j = init_tj;
                let mut elem_j = init_ej;
                while idx_j < total_j {
                    let off_j = tiled_contrib_meta[(t_base + t_loc_j) * 2usize + 1usize] as usize;
                    s_buf[SCHUR_TILE_SMEM + idx_j] = y_vals[off_j + elem_j];
                    idx_j += 128usize;
                    t_loc_j += step_tj;
                    elem_j += step_ej;
                    if elem_j >= stride_j {
                        elem_j -= stride_j;
                        t_loc_j += 1usize;
                    }
                }
            }
            sync_cube();

            if active_ks {
                let mut j_smem_off = 0usize;
                let mut j_stride = stride_i;
                if !is_diag {
                    j_smem_off = SCHUR_TILE_SMEM;
                    j_stride = stride_j;
                }
                let mut t_loc = ks;
                if c_dim == 3usize {
                    let ri0_off = r0 * 3usize;
                    let ri1_off = r1 * 3usize;
                    let ri2_off = r2 * 3usize;
                    let cj0_off = c0 * 3usize;
                    let cj1_off = c1 * 3usize;
                    let cj2_off = c2 * 3usize;
                    while t_loc < count {
                        let bi = t_loc * stride_i;
                        let bj = j_smem_off + t_loc * j_stride;
                        #[unroll]
                        for p in 0..3usize {
                            let yi0 = s_buf[bi + ri0_off + p];
                            let yi1 = s_buf[bi + ri1_off + p];
                            let yi2 = s_buf[bi + ri2_off + p];
                            let yj0 = s_buf[bj + cj0_off + p];
                            let yj1 = s_buf[bj + cj1_off + p];
                            let yj2 = s_buf[bj + cj2_off + p];
                            a00 += yi0 * yj0;
                            a01 += yi0 * yj1;
                            a02 += yi0 * yj2;
                            a10 += yi1 * yj0;
                            a11 += yi1 * yj1;
                            a12 += yi1 * yj2;
                            a20 += yi2 * yj0;
                            a21 += yi2 * yj1;
                            a22 += yi2 * yj2;
                        }
                        t_loc += k_slices;
                    }
                } else {
                    let ri0_off = r0 * c_dim;
                    let ri1_off = r1 * c_dim;
                    let ri2_off = r2 * c_dim;
                    let cj0_off = c0 * c_dim;
                    let cj1_off = c1 * c_dim;
                    let cj2_off = c2 * c_dim;
                    while t_loc < count {
                        let bi = t_loc * stride_i;
                        let bj = j_smem_off + t_loc * j_stride;
                        let mut p = 0usize;
                        while p < c_dim {
                            let yi0 = s_buf[bi + ri0_off + p];
                            let yi1 = s_buf[bi + ri1_off + p];
                            let yi2 = s_buf[bi + ri2_off + p];
                            let yj0 = s_buf[bj + cj0_off + p];
                            let yj1 = s_buf[bj + cj1_off + p];
                            let yj2 = s_buf[bj + cj2_off + p];
                            a00 += yi0 * yj0;
                            a01 += yi0 * yj1;
                            a02 += yi0 * yj2;
                            a10 += yi1 * yj0;
                            a11 += yi1 * yj1;
                            a12 += yi1 * yj2;
                            a20 += yi2 * yj0;
                            a21 += yi2 * yj1;
                            a22 += yi2 * yj2;
                            p += 1usize;
                        }
                        t_loc += k_slices;
                    }
                }
            }

            sync_cube();
            t_base += count;
        }

        // Deterministic single-pass K-slice reduction inside s_buf.
        let num_e = rb * cb;
        if active_ks {
            let slice_base = ks * num_e;
            s_buf[slice_base + r0 * cb + c0] = a00;
            if c1_ok {
                s_buf[slice_base + r0 * cb + c1] = a01;
            }
            if c2_ok {
                s_buf[slice_base + r0 * cb + c2] = a02;
            }
            if r1_ok {
                s_buf[slice_base + r1 * cb + c0] = a10;
                if c1_ok {
                    s_buf[slice_base + r1 * cb + c1] = a11;
                }
                if c2_ok {
                    s_buf[slice_base + r1 * cb + c2] = a12;
                }
            }
            if r2_ok {
                s_buf[slice_base + r2 * cb + c0] = a20;
                if c1_ok {
                    s_buf[slice_base + r2 * cb + c1] = a21;
                }
                if c2_ok {
                    s_buf[slice_base + r2 * cb + c2] = a22;
                }
            }
        }
        sync_cube();

        let mut e = tid;
        while e < num_e {
            let mut total = F::new(0.0_f32);
            let mut ks_i = 0usize;
            while ks_i < k_slices {
                total += s_buf[ks_i * num_e + e];
                ks_i += 1usize;
            }
            let lr = e / cb;
            let lc = e - lr * cb;
            let dst_lo = csr_row_bases[lo_base_off + lr] as usize + lc;
            s_vals[dst_lo] -= total;
            if !is_diag {
                let dst_up = csr_row_bases[up_base_off + lc] as usize + lr;
                s_vals[dst_up] -= total;
            }
            e += 128usize;
        }
        sync_cube();

        b += grid_stride;
    }
}

/// Symmetric fallback CSR assembly for blocks exceeding `SCHUR_TILE_MAX_DIM` /
/// `SCHUR_TILE_MAX_CDIM` or mixed `c_dim` (5 storage buffers):
/// - `entry_meta[5 * e + 0..5]` = `[blk_idx, lr, lc, dst_lo, dst_up]` (`dst_up == u32::MAX` if diag)
/// - `blk_meta[2 * p + 0..2]` = `[contrib_start, contrib_end]`
/// - `contrib_meta[3 * t + 0..3]` = `[y_ik_off, y_jk_off, c_dim]`
#[cube(launch_unchecked)]
fn schur_assemble_csr_kernel<F: Float + CubeElement>(
    entry_meta: &[u32],
    blk_meta: &[u32],
    contrib_meta: &[u32],
    y_vals: &[F],
    s_vals: &mut [F],
    num_entries_u32: u32,
) {
    let num_entries = num_entries_u32 as usize;
    let sentinel = 0xFFFF_FFFFu32;
    let mut e = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while e < num_entries {
        let em = e * 5usize;
        let blk = entry_meta[em] as usize;
        let lr = entry_meta[em + 1usize] as usize;
        let lc = entry_meta[em + 2usize] as usize;
        let dst_lo = entry_meta[em + 3usize] as usize;
        let dst_up = entry_meta[em + 4usize];

        let bm = blk * 2usize;
        let c_start = blk_meta[bm] as usize;
        let c_end = blk_meta[bm + 1usize] as usize;

        let mut acc = F::new(0.0_f32);
        let mut t = c_start;
        while t < c_end {
            let tm = t * 3usize;
            let y_i_off = contrib_meta[tm] as usize;
            let y_j_off = contrib_meta[tm + 1usize] as usize;
            let c_dim = contrib_meta[tm + 2usize] as usize;
            let ri = y_i_off + lr * c_dim;
            let rj = y_j_off + lc * c_dim;

            if c_dim == 3usize {
                acc += y_vals[ri] * y_vals[rj]
                    + y_vals[ri + 1usize] * y_vals[rj + 1usize]
                    + y_vals[ri + 2usize] * y_vals[rj + 2usize];
            } else {
                let mut p = 0usize;
                while p < c_dim {
                    acc += y_vals[ri + p] * y_vals[rj + p];
                    p += 1usize;
                }
            }
            t += 1usize;
        }
        s_vals[dst_lo] -= acc;
        if dst_up != sentinel {
            s_vals[dst_up as usize] -= acc;
        }
        e += stride;
    }
}

/// Zero-fill a dense matrix respecting `ld >= nrows`.
#[cube(launch_unchecked)]
fn zero_dense_kernel<F: Float + CubeElement>(
    dst: &mut [F],
    nrows_u32: u32,
    ncols_u32: u32,
    ld_u32: u32,
) {
    let nrows = nrows_u32 as usize;
    let ncols = ncols_u32 as usize;
    let ld = ld_u32 as usize;
    let total = nrows * ncols;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let zero = F::new(0.0_f32);
    while idx < total {
        let r = idx % nrows;
        let c = idx / nrows;
        dst[r + c * ld] = zero;
        idx += stride;
    }
}

#[inline]
fn upload_u32(client: &Client, data: &[u32]) -> Handle {
    if data.is_empty() {
        client.create_from_slice(u32::as_bytes(&[0u32]))
    } else {
        client.create_from_slice(u32::as_bytes(data))
    }
}

// ============================================================================
// VbsrMatrix<R, F>
// ============================================================================

/// GPU-resident Variable-Block Sparse Row (`VBSR`) matrix supporting arbitrary heterogeneous
/// row and column block sizes.
///
/// Commonly used to represent heterogeneous coupling matrices in nonlinear least-squares and
/// multiphysics problems where parameter blocks have different dimensions — for example,
/// camera-to-landmark visibility Jacobians `E` in Bundle Adjustment (6- or 9-DOF camera poses
/// coupled to 3-DOF 3D landmarks, or mixed calibrated/uncalibrated camera models), factor-graph
/// SLAM, and multi-field finite-element discretizations with varying DOFs per node.
///
/// Each nonzero block `(bi, bj)` has shape `row_block_sizes[bi] × col_block_sizes[bj]` stored
/// in row-major order inside a single contiguous device buffer `values`. Both `NoTrans` and
/// `Trans` SpMV execute deterministically without float atomics on the GPU against the exact
/// same `values` buffer via precomputed packed metadata, so [`VbsrMatrix::update_values`] and
/// [`VbsrMatrix::update_values_device`] refresh both directions with zero extra transpose
/// passes.
///
/// Implements [`LinearOperator`] for square matrices (`nrows == ncols`).
///
/// # References
/// - B. Triggs, P. F. McLauchlan, R. I. Hartley, and A. W. Fitzgibbon (2000), *Bundle
///   Adjustment — A Modern Synthesis*, Vision Algorithms: Theory and Practice, LNCS 1883,
///   Springer, pp. 298–372.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM.
#[derive(Debug)]
pub struct VbsrMatrix<F: Float + CubeElement> {
    row_block_sizes: Vec<usize>,
    col_block_sizes: Vec<usize>,
    row_block_offsets: Vec<usize>,
    col_block_offsets: Vec<usize>,
    block_row_ptr: Vec<i32>,
    block_col_ind: Vec<i32>,
    block_val_offsets: Vec<usize>,
    nrows: usize,
    ncols: usize,
    nnzb: usize,
    nnz_values: usize,
    // Packed GPU metadata for fast atomic-free NoTrans and Trans SpMV:
    row_meta: Handle,
    block_meta: Handle,
    col_meta: Handle,
    t_block_meta: Handle,
    values: Handle,
    _marker: PhantomData<F>,
}

impl<F: Float + CubeElement> VbsrMatrix<F> {
    /// Validates host VBSR block geometry and values, builds packed forward and transpose
    /// metadata tables, and uploads the matrix to the GPU.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `row_block_sizes`: Slice of length `num_block_rows` giving the scalar row height of
    ///   each block row (every entry must be `>= 1`).
    /// - `col_block_sizes`: Slice of length `num_block_cols` giving the scalar column width of
    ///   each block column (every entry must be `>= 1`).
    /// - `block_row_ptr`: Monotonic 0-based block-row pointer slice of length
    ///   `num_block_rows + 1` with `block_row_ptr[0] == 0` and
    ///   `block_row_ptr[num_block_rows] == block_col_ind.len()`.
    /// - `block_col_ind`: Block column index slice of length `nnzb`, with every entry in
    ///   `0..num_block_cols` (unique per block row).
    /// - `values`: Contiguous row-major scalar entries for all `nnzb` blocks in CSR block order,
    ///   with total length `Σ_{b=(bi,bj)} row_block_sizes[bi] * col_block_sizes[bj]`.
    ///
    /// # Returns
    /// A GPU-resident [`VbsrMatrix`] ready for [`vbsr_spmv`], [`vbsr_spmv_op`], and
    /// [`BlockSchurEliminator::analyze`].
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if any entry in `row_block_sizes` or
    ///   `col_block_sizes` is `0`.
    /// - [`LibreSparseError::InvalidCsr`] if `block_row_ptr` has the wrong length, does not
    ///   start at `0`, is non-monotonic, or disagrees with `block_col_ind.len()`; if any block
    ///   column index is out of bounds; if dimension/offset arithmetic overflows `usize`; or if
    ///   `values.len()` does not match the sum of all block areas.
    pub fn from_host(
        client: &Client,
        row_block_sizes: &[usize],
        col_block_sizes: &[usize],
        block_row_ptr: &[i32],
        block_col_ind: &[i32],
        values: &[F],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_host")?;
        let mb = row_block_sizes.len();
        let nb = col_block_sizes.len();
        if block_row_ptr.len() != mb + 1 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "VBSR block_row_ptr length {} != num_block_rows + 1 ({})",
                block_row_ptr.len(),
                mb + 1
            )));
        }
        if block_row_ptr[0] != 0 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "VBSR requires block_row_ptr[0] == 0, got {}",
                block_row_ptr[0]
            )));
        }
        let nnzb = block_col_ind.len();
        if block_row_ptr[mb] as usize != nnzb {
            return Err(LibreSparseError::InvalidCsr(format!(
                "VBSR block_row_ptr[{mb}] ({}) != nnzb ({nnzb})",
                block_row_ptr[mb]
            )));
        }

        let mut row_block_offsets = Vec::with_capacity(mb + 1);
        row_block_offsets.push(0usize);
        for (bi, &sz) in row_block_sizes.iter().enumerate() {
            if sz == 0 {
                return Err(LibreSparseError::InvalidConfig(format!(
                    "VBSR row_block_sizes[{bi}] must be >= 1"
                )));
            }
            let next = row_block_offsets[bi]
                .checked_add(sz)
                .ok_or_else(|| LibreSparseError::InvalidCsr("VBSR nrows overflow".into()))?;
            row_block_offsets.push(next);
        }
        let nrows = row_block_offsets[mb];

        let mut col_block_offsets = Vec::with_capacity(nb + 1);
        col_block_offsets.push(0usize);
        for (bj, &sz) in col_block_sizes.iter().enumerate() {
            if sz == 0 {
                return Err(LibreSparseError::InvalidConfig(format!(
                    "VBSR col_block_sizes[{bj}] must be >= 1"
                )));
            }
            let next = col_block_offsets[bj]
                .checked_add(sz)
                .ok_or_else(|| LibreSparseError::InvalidCsr("VBSR ncols overflow".into()))?;
            col_block_offsets.push(next);
        }
        let ncols = col_block_offsets[nb];

        for bi in 0..mb {
            if block_row_ptr[bi + 1] < block_row_ptr[bi] {
                return Err(LibreSparseError::InvalidCsr(format!(
                    "VBSR block_row_ptr not monotonic at block row {bi}"
                )));
            }
        }

        // Compute per-block value offsets and packed forward metadata.
        let mut block_val_offsets = Vec::with_capacity(nnzb + 1);
        block_val_offsets.push(0usize);
        let mut block_meta = Vec::with_capacity(nnzb * 3);
        let mut col_counts = vec![0usize; nb];
        let nb_i32 = nb as i32;

        for bi in 0..mb {
            let rb = row_block_sizes[bi];
            let start = block_row_ptr[bi] as usize;
            let end = block_row_ptr[bi + 1] as usize;
            for &cj_i32 in &block_col_ind[start..end] {
                if cj_i32 < 0 || cj_i32 >= nb_i32 {
                    return Err(LibreSparseError::InvalidCsr(format!(
                        "VBSR block column index {cj_i32} out of bounds 0..{nb}"
                    )));
                }
                let bj = cj_i32 as usize;
                let cb = col_block_sizes[bj];
                let val_off = *block_val_offsets.last().unwrap();
                let next_off = val_off
                    .checked_add(rb * cb)
                    .ok_or_else(|| LibreSparseError::InvalidCsr("VBSR values overflow".into()))?;
                block_val_offsets.push(next_off);
                block_meta.push(col_block_offsets[bj] as u32);
                block_meta.push(cb as u32);
                block_meta.push(val_off as u32);
                col_counts[bj] += 1;
            }
        }

        let nnz_values = *block_val_offsets.last().unwrap();
        if values.len() != nnz_values {
            return Err(LibreSparseError::InvalidCsr(format!(
                "VBSR values length {} != expected {nnz_values}",
                values.len()
            )));
        }

        // Row metadata: [ptr_start, ptr_end, local_r] per scalar row.
        let mut row_meta = Vec::with_capacity(nrows * 3);
        for bi in 0..mb {
            let start = block_row_ptr[bi] as u32;
            let end = block_row_ptr[bi + 1] as u32;
            for lr in 0..row_block_sizes[bi] {
                row_meta.push(start);
                row_meta.push(end);
                row_meta.push(lr as u32);
            }
        }

        // Transpose metadata: group blocks by block column `bj` in ascending `bi` order.
        let mut t_col_ptr = Vec::with_capacity(nb + 1);
        t_col_ptr.push(0usize);
        for bj in 0..nb {
            t_col_ptr.push(t_col_ptr[bj] + col_counts[bj]);
        }
        let mut t_write = t_col_ptr[..nb].to_vec();
        let mut t_block_meta = vec![0u32; nnzb * 4];
        for bi in 0..mb {
            let r_start = row_block_offsets[bi] as u32;
            let r_len = row_block_sizes[bi] as u32;
            let start = block_row_ptr[bi] as usize;
            let end = block_row_ptr[bi + 1] as usize;
            for b in start..end {
                let bj = block_col_ind[b] as usize;
                let dst = t_write[bj];
                t_write[bj] += 1;
                t_block_meta[dst * 4] = r_start;
                t_block_meta[dst * 4 + 1] = r_len;
                t_block_meta[dst * 4 + 2] = col_block_sizes[bj] as u32;
                t_block_meta[dst * 4 + 3] = block_val_offsets[b] as u32;
            }
        }
        let mut col_meta = Vec::with_capacity(ncols * 3);
        for bj in 0..nb {
            let start = t_col_ptr[bj] as u32;
            let end = t_col_ptr[bj + 1] as u32;
            for lc in 0..col_block_sizes[bj] {
                col_meta.push(start);
                col_meta.push(end);
                col_meta.push(lc as u32);
            }
        }

        let val_handle = if nnz_values == 0 {
            client.empty(size_of::<F>())
        } else {
            client.create_from_slice(F::as_bytes(values))
        };

        Ok(Self {
            row_block_sizes: row_block_sizes.to_vec(),
            col_block_sizes: col_block_sizes.to_vec(),
            row_block_offsets,
            col_block_offsets,
            block_row_ptr: block_row_ptr.to_vec(),
            block_col_ind: block_col_ind.to_vec(),
            block_val_offsets,
            nrows,
            ncols,
            nnzb,
            nnz_values,
            row_meta: upload_u32(client, &row_meta),
            block_meta: upload_u32(client, &block_meta),
            col_meta: upload_u32(client, &col_meta),
            t_block_meta: upload_u32(client, &t_block_meta),
            values: val_handle,
            _marker: PhantomData,
        })
    }

    /// Returns the total scalar row count `Σ_i row_block_sizes[i]`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the total scalar column count `Σ_j col_block_sizes[j]`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns the number of block rows `row_block_sizes.len()`.
    #[inline]
    pub fn num_block_rows(&self) -> usize {
        self.row_block_sizes.len()
    }

    /// Returns the number of block columns `col_block_sizes.len()`.
    #[inline]
    pub fn num_block_cols(&self) -> usize {
        self.col_block_sizes.len()
    }

    /// Returns the number of stored nonzero variable-size blocks (`nnzb`).
    #[inline]
    pub fn nnzb(&self) -> usize {
        self.nnzb
    }

    /// Returns the total number of stored scalar values across all blocks
    /// (`Σ_{b=(bi,bj)} row_block_sizes[bi] * col_block_sizes[bj]`).
    #[inline]
    pub fn nnz_values(&self) -> usize {
        self.nnz_values
    }

    /// Returns the per-block-row scalar heights (length `num_block_rows`).
    #[inline]
    pub fn row_block_sizes(&self) -> &[usize] {
        &self.row_block_sizes
    }

    /// Returns the per-block-column scalar widths (length `num_block_cols`).
    #[inline]
    pub fn col_block_sizes(&self) -> &[usize] {
        &self.col_block_sizes
    }

    /// Returns the inclusive prefix sums of `row_block_sizes` (length `num_block_rows + 1`),
    /// giving the starting scalar row index of each block row.
    #[inline]
    pub fn row_block_offsets(&self) -> &[usize] {
        &self.row_block_offsets
    }

    /// Returns the inclusive prefix sums of `col_block_sizes` (length `num_block_cols + 1`),
    /// giving the starting scalar column index of each block column.
    #[inline]
    pub fn col_block_offsets(&self) -> &[usize] {
        &self.col_block_offsets
    }

    /// Returns the 0-based CSR block-row pointer array (length `num_block_rows + 1`).
    #[inline]
    pub fn block_row_ptr(&self) -> &[i32] {
        &self.block_row_ptr
    }

    /// Returns the 0-based block column index array (length `nnzb`).
    #[inline]
    pub fn block_col_ind(&self) -> &[i32] {
        &self.block_col_ind
    }

    /// Returns the inclusive prefix sums of block value counts (length `nnzb + 1`), giving the
    /// starting offset of each block inside the contiguous `values` buffer.
    #[inline]
    pub fn block_val_offsets(&self) -> &[usize] {
        &self.block_val_offsets
    }

    #[inline]
    pub(crate) fn values_handle(&self) -> &Handle {
        &self.values
    }

    /// Replaces the numeric block values from a host slice without rebuilding forward or
    /// transpose metadata.
    ///
    /// Both `NoTrans` and `Trans` SpMV read the updated `values` buffer directly on subsequent
    /// calls.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `values`: Replacement contiguous row-major block values of length `self.nnz_values()`.
    ///
    /// # Returns
    /// `Ok(())` after uploading the replacement values to the GPU.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `values.len() != self.nnz_values()`.
    pub fn update_values(&mut self, client: &Client, values: &[F]) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_values")?;
        if values.len() != self.nnz_values {
            return Err(LibreSparseError::DimensionMismatch {
                context: "VbsrMatrix::update_values",
                expected: self.nnz_values,
                actual: values.len(),
            });
        }
        if self.nnz_values > 0 {
            self.values = client.create_from_slice(F::as_bytes(values));
        }
        Ok(())
    }

    /// Replaces the numeric block values from an existing GPU [`DeviceVec`] without host
    /// transfers or metadata rebuilds.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `values`: Device vector of length `self.nnz_values()` containing the new contiguous
    ///   row-major block entries.
    ///
    /// # Returns
    /// `Ok(())` after copying `values` on the device.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `values.len() != self.nnz_values()`.
    pub fn update_values_device(&mut self, client: &Client, values: &DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_values_device")?;
        if values.len() != self.nnz_values {
            return Err(LibreSparseError::DimensionMismatch {
                context: "VbsrMatrix::update_values_device",
                expected: self.nnz_values,
                actual: values.len(),
            });
        }
        if self.nnz_values > 0 {
            let mut tmp = DeviceVec::<F>::uninit(client, self.nnz_values);
            tmp.copy_from(client, values)?;
            self.values = tmp.into_handle();
        }
        Ok(())
    }

    /// Downloads the contiguous row-major block values buffer back to host memory.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    ///
    /// # Returns
    /// A host `Vec<F>` of length `self.nnz_values()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if reading the device buffer fails.
    pub fn values_to_host(&self, client: &Client) -> Result<Vec<F>> {
        crate::context::require_float_support::<F>(client, "values_to_host")?;
        if self.nnz_values == 0 {
            return Ok(Vec::new());
        }
        let bytes = client
            .read_one(self.values.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        Ok(F::from_bytes(&bytes)[..self.nnz_values].to_vec())
    }

    /// Converts this [`VbsrMatrix`] into a scalar [`CsrMatrix`], preserving all stored entries
    /// of every block in ascending column order within each scalar row.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    ///
    /// # Returns
    /// A newly constructed device [`CsrMatrix`] of shape `self.nrows() × self.ncols()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if downloading `values` fails.
    /// - [`LibreSparseError::InvalidCsr`] if constructing the resulting CSR matrix fails
    ///   validation.
    pub fn to_csr(&self, client: &Client) -> Result<CsrMatrix<F>> {
        crate::context::require_float_support::<F>(client, "to_csr")?;
        let vals = self.values_to_host(client)?;
        let mut row_ptr = Vec::with_capacity(self.nrows + 1);
        let mut col_ind = Vec::with_capacity(self.nnz_values);
        let mut csr_vals = Vec::with_capacity(self.nnz_values);
        row_ptr.push(0i32);

        for bi in 0..self.num_block_rows() {
            let rb = self.row_block_sizes[bi];
            let b_start = self.block_row_ptr[bi] as usize;
            let b_end = self.block_row_ptr[bi + 1] as usize;
            // Sort block columns in this block row so scalar columns are sorted.
            let mut blocks: Vec<(usize, usize)> = (b_start..b_end)
                .map(|b| (self.block_col_ind[b] as usize, b))
                .collect();
            blocks.sort_unstable_by_key(|&(bj, _)| bj);

            for lr in 0..rb {
                for &(bj, b) in &blocks {
                    let cb = self.col_block_sizes[bj];
                    let c_off = self.col_block_offsets[bj];
                    let v_off = self.block_val_offsets[b] + lr * cb;
                    for lc in 0..cb {
                        col_ind.push((c_off + lc) as i32);
                        csr_vals.push(vals[v_off + lc]);
                    }
                }
                row_ptr.push(col_ind.len() as i32);
            }
        }
        CsrMatrix::from_host(
            client, self.nrows, self.ncols, &row_ptr, &col_ind, &csr_vals,
        )
    }

    /// Internal helper: launch SpMV using an arbitrary values buffer matching this VBSR pattern.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spmv_with_values(
        &self,
        client: &Client,
        trans: Transpose,
        alpha: F,
        vals_handle: &Handle,
        x: &DeviceVec<F>,
        beta: F,
        y: &mut DeviceVec<F>,
    ) -> Result<()> {
        let (expected_x, expected_y) = match trans {
            Transpose::NoTrans => (self.ncols, self.nrows),
            Transpose::Trans => (self.nrows, self.ncols),
        };
        if x.len() != expected_x {
            return Err(LibreSparseError::DimensionMismatch {
                context: "vbsr_spmv x length",
                expected: expected_x,
                actual: x.len(),
            });
        }
        if y.len() != expected_y {
            return Err(LibreSparseError::DimensionMismatch {
                context: "vbsr_spmv y length",
                expected: expected_y,
                actual: y.len(),
            });
        }
        if expected_y == 0 {
            return Ok(());
        }
        let val_arg =
            unsafe { BufferArg::from_raw_parts(vals_handle.clone(), self.nnz_values.max(1)) };
        match trans {
            Transpose::NoTrans => {
                let row_meta_arg =
                    unsafe { BufferArg::from_raw_parts(self.row_meta.clone(), self.nrows * 3) };
                let blk_meta_arg = unsafe {
                    BufferArg::from_raw_parts(self.block_meta.clone(), (self.nnzb * 3).max(1))
                };
                let avg_bpr = self.nnzb / self.row_block_sizes.len().max(1);
                if (self.nrows < 16384 && avg_bpr >= 8) || avg_bpr >= 64 {
                    let group_size: usize = if avg_bpr >= 64 && self.nrows <= 4096 {
                        64
                    } else {
                        32
                    };
                    let rows_per_cube = 256 / group_size;
                    let blocks = self
                        .nrows
                        .div_ceil(rows_per_cube)
                        .min(MAX_GRID_BLOCKS as usize) as u32;
                    unsafe {
                        vbsr_spmv_notrans_warp_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(blocks.max(1), 1, 1),
                            CubeDim::new_1d(256),
                            row_meta_arg,
                            blk_meta_arg,
                            val_arg,
                            x.as_array_arg(),
                            y.as_array_arg(),
                            InputScalar::new(alpha, F::elem_type_native()),
                            InputScalar::new(beta, F::elem_type_native()),
                            self.nrows as u32,
                            group_size,
                        );
                    }
                } else {
                    let (cc, cd) = launch_config_1d(expected_y);
                    unsafe {
                        vbsr_spmv_notrans_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            cd,
                            row_meta_arg,
                            blk_meta_arg,
                            val_arg,
                            x.as_array_arg(),
                            y.as_array_arg(),
                            InputScalar::new(alpha, F::elem_type_native()),
                            InputScalar::new(beta, F::elem_type_native()),
                            self.nrows as u32,
                        );
                    }
                }
            }
            Transpose::Trans => {
                let col_meta_arg =
                    unsafe { BufferArg::from_raw_parts(self.col_meta.clone(), self.ncols * 3) };
                let t_blk_arg = unsafe {
                    BufferArg::from_raw_parts(self.t_block_meta.clone(), (self.nnzb * 4).max(1))
                };
                let avg_bpc = self.nnzb / self.col_block_sizes.len().max(1);
                if (self.ncols < 16384 && avg_bpc >= 8) || avg_bpc >= 64 {
                    let group_size: usize = if avg_bpc >= 64 && self.ncols <= 4096 {
                        64
                    } else {
                        32
                    };
                    let cols_per_cube = 256 / group_size;
                    let blocks = self
                        .ncols
                        .div_ceil(cols_per_cube)
                        .min(MAX_GRID_BLOCKS as usize) as u32;
                    unsafe {
                        vbsr_spmv_trans_warp_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(blocks.max(1), 1, 1),
                            CubeDim::new_1d(256),
                            col_meta_arg,
                            t_blk_arg,
                            val_arg,
                            x.as_array_arg(),
                            y.as_array_arg(),
                            InputScalar::new(alpha, F::elem_type_native()),
                            InputScalar::new(beta, F::elem_type_native()),
                            self.ncols as u32,
                            group_size,
                        );
                    }
                } else {
                    let (cc, cd) = launch_config_1d(expected_y);
                    unsafe {
                        vbsr_spmv_trans_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            cd,
                            col_meta_arg,
                            t_blk_arg,
                            val_arg,
                            x.as_array_arg(),
                            y.as_array_arg(),
                            InputScalar::new(alpha, F::elem_type_native()),
                            InputScalar::new(beta, F::elem_type_native()),
                            self.ncols as u32,
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

/// Computes the deterministic GPU VBSR sparse matrix-vector product `y ← α A x + β y`.
///
/// Dynamically selects between a group-parallel (32- or 64-lane) shared-memory reduction
/// kernel for wide/dense block rows and a 1-thread-per-row kernel for tall/sparse matrices,
/// with zero float atomics and BLAS `β == 0` overwrite semantics.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `alpha`: Scalar multiplier `α`.
/// - `a`: `m × n` [`VbsrMatrix`].
/// - `x`: Input device vector of length `n`.
/// - `beta`: Scalar multiplier `β` applied to prior entries of `y` (skipped when `0`).
/// - `y`: Input/output device vector of length `m` (updated in place).
///
/// # Returns
/// `Ok(())` after enqueuing the GPU VBSR SpMV kernel.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != a.ncols()` or
///   `y.len() != a.nrows()`.
///
/// # References
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM.
pub fn vbsr_spmv<F: Float + CubeElement>(
    client: &Client,
    alpha: F,
    a: &VbsrMatrix<F>,
    x: &DeviceVec<F>,
    beta: F,
    y: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "vbsr_spmv")?;
    a.spmv_with_values(client, Transpose::NoTrans, alpha, &a.values, x, beta, y)
}

/// Computes the deterministic GPU VBSR sparse matrix-vector product with an optional
/// transpose: `y ← α op(A) x + β y`.
///
/// Both [`Transpose::NoTrans`] and [`Transpose::Trans`] read the exact same `values` buffer
/// using the precomputed forward and transpose metadata stored inside [`VbsrMatrix`], so no
/// matrix transposition or temporary allocation is required for `Aᵀ x`.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `trans`: Transpose selector ([`Transpose::NoTrans`] for `A`, [`Transpose::Trans`] for `Aᵀ`).
/// - `alpha`: Scalar multiplier `α`.
/// - `a`: `m × n` [`VbsrMatrix`].
/// - `x`: Input device vector of length `n` (`NoTrans`) or `m` (`Trans`).
/// - `beta`: Scalar multiplier `β` applied to prior entries of `y` (skipped when `0`).
/// - `y`: Input/output device vector of length `m` (`NoTrans`) or `n` (`Trans`).
///
/// # Returns
/// `Ok(())` after enqueuing the GPU VBSR SpMV kernel.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x` or `y` does not match `op(A)`.
///
/// # References
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM.
pub fn vbsr_spmv_op<F: Float + CubeElement>(
    client: &Client,
    trans: Transpose,
    alpha: F,
    a: &VbsrMatrix<F>,
    x: &DeviceVec<F>,
    beta: F,
    y: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "vbsr_spmv_op")?;
    a.spmv_with_values(client, trans, alpha, &a.values, x, beta, y)
}

impl<F: Float + CubeElement + num_traits::Float> LinearOperator<F> for VbsrMatrix<F> {
    #[inline]
    fn nrows(&self) -> usize {
        debug_assert_eq!(self.nrows, self.ncols);
        self.nrows
    }

    fn apply(&self, client: &Client, x: &DeviceVec<F>, y: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        if self.nrows != self.ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "VbsrMatrix::apply requires a square matrix",
                expected: self.nrows,
                actual: self.ncols,
            });
        }
        vbsr_spmv(client, F::new(1.0), self, x, F::new(0.0), y)
    }
}

// ============================================================================
// BlockSchurEliminator<R, F> & SchurLinearOperator
// ============================================================================

/// Precomputed GPU symbolic plan and conflict-free scatter schedule for assembling the
/// explicit sparse reduced Schur complement `S = B - E C⁻¹ Eᵀ` directly into a fixed-pattern
/// [`CsrMatrix`] (`SPARSE_SCHUR`).
///
/// Commonly constructed once via [`BlockSchurEliminator::build_csr_plan`] before a nonlinear
/// Bundle Adjustment or Levenberg-Marquardt solve, paired with a single
/// [`Self::allocate_schur_csr`] call, and then reused across every subsequent iteration via
/// [`BlockSchurEliminator::eliminate_csr`] with **zero GPU allocations** and **zero float
/// atomics**. The resulting sparse `S` can be factored with [`crate::SparseCholesky`].
///
/// # References
/// - B. Triggs, P. F. McLauchlan, R. I. Hartley, and A. W. Fitzgibbon (2000), *Bundle
///   Adjustment — A Modern Synthesis*, Vision Algorithms: Theory and Practice, LNCS 1883,
///   Springer, pp. 298–372.
pub struct SchurCsrPlan {
    n_b: usize,
    row_ptr: Vec<i32>,
    col_ind: Vec<i32>,
    nnz_s: usize,
    s_from_b_map: Handle,
    // Cooperative SMEM-tiled CSR schedule (rb, cb <= 16, uniform c_dim <= 4):
    tiled_blk_meta: Handle,
    csr_row_bases: Handle,
    num_tiled_blocks: usize,
    num_csr_row_bases: usize,
    // General symmetric fallback CSR schedule (oversized or mixed-c_dim blocks):
    entry_meta: Handle,
    blk_meta: Handle,
    num_fallback_blocks: usize,
    num_fallback_entries: usize,
    _marker: PhantomData<()>,
}

impl SchurCsrPlan {
    /// Allocates a zero-initialized [`CsrMatrix`] with the exact precomputed sparsity pattern
    /// of the reduced Schur complement `S = B - E C⁻¹ Eᵀ`.
    ///
    /// Pass the returned matrix repeatedly into [`BlockSchurEliminator::eliminate_csr`] to
    /// overwrite its numeric values in place on each nonlinear iteration.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    ///
    /// # Returns
    /// A newly allocated `dim() × dim()` [`CsrMatrix`] with `nnz()` structural nonzeros.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if uploading the CSR pattern fails validation.
    pub fn allocate_schur_csr<F: Float + CubeElement>(
        &self,
        client: &Client,
    ) -> Result<CsrMatrix<F>> {
        crate::context::require_float_support::<F>(client, "allocate_schur_csr")?;
        let zeros = vec![F::new(0.0); self.nnz_s];
        CsrMatrix::from_host(
            client,
            self.n_b,
            self.n_b,
            &self.row_ptr,
            &self.col_ind,
            &zeros,
        )
    }

    /// Returns the scalar dimension `n_b` of the square reduced Schur complement `S`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n_b
    }

    /// Returns the number of structural nonzeros in the precomputed CSR sparsity pattern of `S`.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz_s
    }
}

/// GPU Schur Complement Eliminator for `2 × 2` variable-block symmetric positive-definite
/// systems:
///
/// ```text
/// [ B   E ] [ Δx_B ] = [ g_B ]
/// [ Eᵀ  C ] [ Δx_C ]   [ g_C ]
/// ```
///
/// Commonly used as the linear-system engine for large-scale Bundle Adjustment (eliminating
/// hundreds of thousands of independent 3D landmark blocks `C_k` to form the reduced camera
/// system `S Δx_B = g_S`), SLAM, and static condensation in finite-element analysis. Supports
/// all three standard Schur solver strategies:
/// - **`DENSE_SCHUR`**: assemble `S = B - E C⁻¹ Eᵀ` into a [`DenseMatrix`] via
///   [`Self::eliminate_dense`] and solve with dense Cholesky ([`crate::potrf`] /
///   [`crate::potrs_vec`]).
/// - **`SPARSE_SCHUR`**: precompute a [`SchurCsrPlan`] via [`Self::build_csr_plan`], assemble
///   `S` into a [`CsrMatrix`] via [`Self::eliminate_csr`], and solve with
///   [`crate::SparseCholesky`].
/// - **`ITERATIVE_SCHUR`**: apply `S` matrix-free via [`Self::apply_schur`] or
///   [`Self::as_linear_operator`] ([`SchurLinearOperator`]) inside [`crate::pcg_solve`],
///   [`crate::FcgSolver`], or [`crate::FgmresSolver`].
///
/// Built once from the block sparsity pattern of `E` ([`VbsrMatrix`]) and reused across
/// arbitrarily many nonlinear Levenberg-Marquardt iterations with **zero GPU allocations**,
/// **zero float atomics**, and **deterministic bit-reproducible** accumulation across CUDA,
/// Vulkan SPIR-V, and WebGPU/WGSL.
///
/// # References
/// - B. Triggs, P. F. McLauchlan, R. I. Hartley, and A. W. Fitzgibbon (2000), *Bundle
///   Adjustment — A Modern Synthesis*, Vision Algorithms: Theory and Practice, LNCS 1883,
///   Springer, pp. 298–372.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM.
pub struct BlockSchurEliminator<F: Float + CubeElement> {
    n_b: usize,
    n_c: usize,
    num_b_blocks: usize,
    num_c_blocks: usize,
    b_block_sizes: Vec<usize>,
    b_block_offsets: Vec<usize>,
    c_total_vals: usize,
    e_nnz_values: usize,
    y_num_rows: usize,

    // Precomputed GPU metadata for C Cholesky, Y = E L_C^{-T}, and back-substitution:
    c_meta: Handle,     // [val_off, vec_off, dim] * num_c_blocks
    y_row_meta: Handle, // [e_row_off, lc_off, c_dim] * y_num_rows

    // Persistent GPU scratch buffers (reused across all factorize/eliminate/solve calls):
    l_c: Handle,        // [c_total_vals]
    c_status: Handle,   // [num_c_blocks] u32
    any_fail: Handle,   // [1] u32 (zeroed on device via zero_u32_scalar_kernel)
    dummy_zero: Handle, // [1] F (zero-alloc placeholder when b_csr is None)
    y_values: Handle,   // [e_nnz_values]
    z_c: DeviceVec<F>,  // [n_c] = L_C^{-1} g_C
    u_c: DeviceVec<F>,  // [n_c] scratch for Y^T * v

    // Precomputed lower-triangular symbolic Schur pattern (bi >= bj) for S = B - Y Y^T:
    // Each entry: (bi, bj, c_start, c_end, tile_cdim).
    // When tile_cdim > 0, c_start..c_end indexes `tiled_contrib_meta` (2 u32s/entry);
    // otherwise it indexes `contrib_meta` (3 u32s/entry).
    schur_blocks: Vec<(usize, usize, usize, usize, usize)>,
    tiled_contrib_meta: Handle, // [y_ik_off, y_jk_off] * num_tiled_contribs
    num_tiled_contribs: usize,
    contrib_meta: Handle, // [y_ik_off, y_jk_off, c_dim] * num_fallback_contribs
    num_fallback_contribs: usize,
    // Cooperative SMEM-tiled dense schedule:
    dense_tiled_blk_meta: Handle, // [tc_start, tc_end, row_start, col_start, rb, cb, c_dim] * N
    num_dense_tiled_blocks: usize,
    // General symmetric fallback dense schedule:
    dense_entry_meta: Handle, // [blk_idx, lr, lc] * num_dense_fallback_entries
    dense_blk_meta: Handle,   // [c_start, c_end, row_start, col_start] * num_dense_fallback_blocks
    num_dense_fallback_blocks: usize,
    num_dense_fallback_entries: usize,

    _marker: PhantomData<F>,
}

impl<F: Float + CubeElement + num_traits::Float> BlockSchurEliminator<F> {
    /// Analyzes the block sparsity structure of the coupling matrix `E` ([`VbsrMatrix`]) and
    /// preallocates all persistent GPU workspaces and conflict-free Schur assembly schedules.
    ///
    /// Computes the lower-triangular (`bi >= bj`) symbolic Schur block pattern `E C⁻¹ Eᵀ`
    /// (halving assembly FLOPs and mirroring symmetric upper blocks on write) and partitions
    /// blocks between a cooperative SMEM-tiled split-K kernel (for small uniform `C_k` blocks
    /// such as 3D landmarks) and a general variable-block fallback kernel.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `e`: Coupling matrix `E` of shape `n_b × n_c` in [`VbsrMatrix`] format.
    ///
    /// # Returns
    /// A reusable [`BlockSchurEliminator`] ready for [`Self::factorize_c`],
    /// [`Self::eliminate_rhs`], [`Self::eliminate_dense`], [`Self::build_csr_plan`],
    /// [`Self::apply_schur`], and [`Self::back_substitute`].
    ///
    /// # Errors
    /// - [`LibreSparseError::EmptyInput`] if `e.nrows() == 0` or `e.ncols() == 0`.
    ///
    /// # References
    /// - B. Triggs et al. (2000), *Bundle Adjustment — A Modern Synthesis*, LNCS 1883,
    ///   pp. 298–372.
    pub fn analyze(client: &Client, e: &VbsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze")?;
        let n_b = e.nrows();
        let n_c = e.ncols();
        let num_b_blocks = e.num_block_rows();
        let num_c_blocks = e.num_block_cols();
        if n_b == 0 || n_c == 0 {
            return Err(LibreSparseError::EmptyInput(
                "BlockSchurEliminator::analyze",
            ));
        }

        // Build C block metadata: [val_off, vec_off, dim].
        let mut c_val_offsets = Vec::with_capacity(num_c_blocks + 1);
        c_val_offsets.push(0usize);
        let mut c_meta_host = Vec::with_capacity(num_c_blocks * 3);
        for k in 0..num_c_blocks {
            let dim = e.col_block_sizes[k];
            let voff = c_val_offsets[k];
            c_meta_host.push(voff as u32);
            c_meta_host.push(e.col_block_offsets[k] as u32);
            c_meta_host.push(dim as u32);
            c_val_offsets.push(voff + dim * dim);
        }
        let c_total_vals = c_val_offsets[num_c_blocks];

        // Build Y row-wise TRSM metadata + landmark visibility lists `c_to_b[k] = Vec<(bi, val_off)>`.
        let mut c_to_b: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_c_blocks];
        let mut y_row_meta_host = Vec::new();
        for bi in 0..num_b_blocks {
            let rb = e.row_block_sizes[bi];
            let start = e.block_row_ptr[bi] as usize;
            let end = e.block_row_ptr[bi + 1] as usize;
            for b in start..end {
                let k = e.block_col_ind[b] as usize;
                let cb = e.col_block_sizes[k];
                let e_off = e.block_val_offsets[b];
                let lc_off = c_val_offsets[k];
                c_to_b[k].push((bi, e_off));
                for lr in 0..rb {
                    y_row_meta_host.push((e_off + lr * cb) as u32);
                    y_row_meta_host.push(lc_off as u32);
                    y_row_meta_host.push(cb as u32);
                }
            }
        }
        let y_num_rows = y_row_meta_host.len() / 3;

        // Build lower-triangular (bi >= bj) symbolic Schur block pattern via a single flat sorted
        // buffer (cutting analyze, memory, and GPU FLOPs in half; off-diagonal blocks mirror
        // writes to (bj, bi) during assembly). Preserves landmark order `k` via stable sort.
        let total_pairs: usize = c_to_b
            .iter()
            .map(|obs| obs.len() * (obs.len() + 1) / 2)
            .sum();
        let mut flat_contribs: Vec<(u32, u32, u32, u32, u32)> = Vec::with_capacity(total_pairs);
        for (k, obs) in c_to_b.iter().enumerate() {
            let c_dim = e.col_block_sizes[k] as u32;
            for (idx_i, &(bi, y_i_off)) in obs.iter().enumerate() {
                let bi_u = bi as u32;
                let yi_u = y_i_off as u32;
                for &(bj, y_j_off) in &obs[..=idx_i] {
                    flat_contribs.push((bi_u, bj as u32, yi_u, y_j_off as u32, c_dim));
                }
            }
        }
        flat_contribs.sort_by_key(|&(bi, bj, _, _, _)| (bi, bj));

        let mut schur_blocks = Vec::new();
        let mut tiled_contrib_meta_host = Vec::with_capacity(flat_contribs.len() * 2);
        let mut contrib_meta_host = Vec::new();
        let mut dense_tiled_blk_meta_host = Vec::new();
        let mut dense_blk_meta_host = Vec::new();
        let mut dense_entry_meta_host = Vec::new();

        let mut idx = 0usize;
        while idx < flat_contribs.len() {
            let bi = flat_contribs[idx].0 as usize;
            let bj = flat_contribs[idx].1 as usize;
            let run_start = idx;
            let first_cdim = flat_contribs[idx].4 as usize;
            let mut uniform_cdim = if first_cdim <= SCHUR_TILE_MAX_CDIM {
                first_cdim
            } else {
                0usize
            };
            while idx < flat_contribs.len()
                && flat_contribs[idx].0 as usize == bi
                && flat_contribs[idx].1 as usize == bj
            {
                let cd = flat_contribs[idx].4 as usize;
                if cd != uniform_cdim {
                    uniform_cdim = 0usize;
                }
                idx += 1;
            }
            let run_end = idx;

            let rb = e.row_block_sizes[bi];
            let cb = e.row_block_sizes[bj];
            let can_tile = rb <= SCHUR_TILE_MAX_DIM
                && cb <= SCHUR_TILE_MAX_DIM
                && uniform_cdim > 0
                && rb * uniform_cdim <= SCHUR_TILE_SMEM
                && cb * uniform_cdim <= SCHUR_TILE_SMEM;

            let row_start = e.row_block_offsets[bi] as u32;
            let col_start = e.row_block_offsets[bj] as u32;
            if can_tile {
                let c_start = tiled_contrib_meta_host.len() / 2;
                for &(_, _, yi_off, yj_off, _) in &flat_contribs[run_start..run_end] {
                    tiled_contrib_meta_host.push(yi_off);
                    tiled_contrib_meta_host.push(yj_off);
                }
                let c_end = tiled_contrib_meta_host.len() / 2;
                schur_blocks.push((bi, bj, c_start, c_end, uniform_cdim));

                dense_tiled_blk_meta_host.push(c_start as u32);
                dense_tiled_blk_meta_host.push(c_end as u32);
                dense_tiled_blk_meta_host.push(row_start);
                dense_tiled_blk_meta_host.push(col_start);
                dense_tiled_blk_meta_host.push(rb as u32);
                dense_tiled_blk_meta_host.push(cb as u32);
                dense_tiled_blk_meta_host.push(uniform_cdim as u32);
            } else {
                let c_start = contrib_meta_host.len() / 3;
                for &(_, _, yi_off, yj_off, c_dim) in &flat_contribs[run_start..run_end] {
                    contrib_meta_host.push(yi_off);
                    contrib_meta_host.push(yj_off);
                    contrib_meta_host.push(c_dim);
                }
                let c_end = contrib_meta_host.len() / 3;
                schur_blocks.push((bi, bj, c_start, c_end, 0usize));

                let fb_blk_idx = dense_blk_meta_host.len() / 4;
                dense_blk_meta_host.push(c_start as u32);
                dense_blk_meta_host.push(c_end as u32);
                dense_blk_meta_host.push(row_start);
                dense_blk_meta_host.push(col_start);
                for lr in 0..rb {
                    for lc in 0..cb {
                        dense_entry_meta_host.push(fb_blk_idx as u32);
                        dense_entry_meta_host.push(lr as u32);
                        dense_entry_meta_host.push(lc as u32);
                    }
                }
            }
        }
        let num_tiled_contribs = tiled_contrib_meta_host.len() / 2;
        let num_fallback_contribs = contrib_meta_host.len() / 3;
        let num_dense_tiled_blocks = dense_tiled_blk_meta_host.len() / 7;
        let num_dense_fallback_blocks = dense_blk_meta_host.len() / 4;
        let num_dense_fallback_entries = dense_entry_meta_host.len() / 3;

        let l_c = client.empty(c_total_vals.max(1) * size_of::<F>());
        let c_status = client.create_from_slice(u32::as_bytes(&vec![0u32; num_c_blocks.max(1)]));
        let any_fail = client.create_from_slice(u32::as_bytes(&[0u32]));
        let dummy_zero = client.create_from_slice(F::as_bytes(&[F::new(0.0)]));
        let y_values = client.empty(e.nnz_values.max(1) * size_of::<F>());

        Ok(Self {
            n_b,
            n_c,
            num_b_blocks,
            num_c_blocks,
            b_block_sizes: e.row_block_sizes.clone(),
            b_block_offsets: e.row_block_offsets.clone(),
            c_total_vals,
            e_nnz_values: e.nnz_values,
            y_num_rows,
            c_meta: upload_u32(client, &c_meta_host),
            y_row_meta: upload_u32(client, &y_row_meta_host),
            l_c,
            c_status,
            any_fail,
            dummy_zero,
            y_values,
            z_c: DeviceVec::zeros(client, n_c),
            u_c: DeviceVec::zeros(client, n_c),
            schur_blocks,
            tiled_contrib_meta: upload_u32(client, &tiled_contrib_meta_host),
            num_tiled_contribs,
            contrib_meta: upload_u32(client, &contrib_meta_host),
            num_fallback_contribs,
            dense_tiled_blk_meta: upload_u32(client, &dense_tiled_blk_meta_host),
            num_dense_tiled_blocks,
            dense_entry_meta: upload_u32(client, &dense_entry_meta_host),
            dense_blk_meta: upload_u32(client, &dense_blk_meta_host),
            num_dense_fallback_blocks,
            num_dense_fallback_entries,
            _marker: PhantomData,
        })
    }

    /// Returns the total scalar dimension `n_b` of the retained (`B`-partition)
    /// variables (e.g., camera / pose parameters).
    ///
    /// # Returns
    ///
    /// Sum of the row block sizes of `E`, equal to the order of the reduced
    /// Schur complement `S`.
    #[inline]
    pub fn n_b(&self) -> usize {
        self.n_b
    }

    /// Returns the total scalar dimension `n_c` of the eliminated (`C`-partition)
    /// variables (e.g., 3D landmark coordinates).
    ///
    /// # Returns
    ///
    /// Sum of the column block sizes of `E`, equal to the order of the
    /// block-diagonal matrix `C`.
    #[inline]
    pub fn n_c(&self) -> usize {
        self.n_c
    }

    /// Returns the number of variable-size blocks in the retained `B` partition.
    ///
    /// # Returns
    ///
    /// Number of block rows of `E`.
    #[inline]
    pub fn num_b_blocks(&self) -> usize {
        self.num_b_blocks
    }

    /// Returns the number of variable-size diagonal blocks in the eliminated
    /// `C` partition.
    ///
    /// # Returns
    ///
    /// Number of block columns of `E` (i.e., the number of diagonal blocks
    /// `C_k`).
    #[inline]
    pub fn num_c_blocks(&self) -> usize {
        self.num_c_blocks
    }

    /// Returns the expected scalar length of the flattened `c_diag_blocks`
    /// buffer passed to [`Self::factorize_c`].
    ///
    /// # Returns
    ///
    /// `∑_k c_block_sizes[k]²`, the sum of squared sizes of all diagonal blocks
    /// `C_k` stored contiguously in row-major order.
    #[inline]
    pub fn c_total_values(&self) -> usize {
        self.c_total_vals
    }

    /// Factors every diagonal block `C_k = L_k L_kᵀ` in parallel on the GPU
    /// and computes the transformed coupling blocks `Y_{ik} = E_{ik} L_k⁻ᵀ`.
    ///
    /// All diagonal blocks `C_k` (each of variable size `c_k × c_k`) are
    /// factored concurrently via batched lower-triangular Cholesky
    /// decomposition, followed immediately by a pipelined row-wise triangular
    /// solve producing `Y = E L_C⁻ᵀ`. Caching `L_C` and `Y` internally turns
    /// subsequent Schur complement products `E C⁻¹ Eᵀ` into symmetric
    /// `Y Yᵀ` products, halving work and guaranteeing symmetry.
    ///
    /// Runs with zero device allocations per call, reading back only a 4-byte
    /// status flag in the common SPD success case (and reading the full
    /// per-block status array only if a non-positive pivot is detected).
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client.
    /// - `c_diag_blocks`: Flattened device vector of length
    ///   [`Self::c_total_values`] holding the contiguous row-major diagonal
    ///   blocks `C_0, C_1, …`.
    /// - `e`: Coupling matrix `E` with the same VBSR sparsity pattern analyzed
    ///   in [`Self::analyze`].
    ///
    /// # Returns
    ///
    /// `Ok(())` once `L_C` and `Y` have been computed on device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `c_diag_blocks.len()` does
    ///   not equal [`Self::c_total_values`], or if `e` does not match the
    ///   analyzed scalar dimensions or stored value count.
    /// - [`LibreSparseError::NotPositiveDefinite`] if any diagonal block `C_k`
    ///   encounters a non-positive pivot during Cholesky factorization
    ///   (`pivot` reports the 1-based block index `k + 1`), enabling
    ///   Levenberg–Marquardt damping adjustment and retry.
    /// - [`LibreSparseError::DeviceError`] if reading the device factorization
    ///   status buffer fails.
    ///
    /// # References
    ///
    /// - B. Triggs, P. F. McLauchlan, R. I. Hartley, and A. W. Fitzgibbon,
    ///   *"Bundle Adjustment — A Modern Synthesis"*, in *Vision Algorithms:
    ///   Theory and Practice* (ICCV 1999 Workshop), LNCS 1883, pp. 298–372,
    ///   Springer, 2000.
    pub fn factorize_c(
        &mut self,
        client: &Client,
        c_diag_blocks: &DeviceVec<F>,
        e: &VbsrMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize_c")?;
        if c_diag_blocks.len() != self.c_total_vals {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BlockSchurEliminator::factorize_c c_diag_blocks length",
                expected: self.c_total_vals,
                actual: c_diag_blocks.len(),
            });
        }
        if e.nnz_values() != self.e_nnz_values || e.nrows() != self.n_b || e.ncols() != self.n_c {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BlockSchurEliminator::factorize_c E dimensions",
                expected: self.e_nnz_values,
                actual: e.nnz_values(),
            });
        }

        // 1. Reset persistent 4-byte any_fail flag on device (zero GPU allocation) and run
        //    parallel variable-size Cholesky on all C_k blocks.
        let any_fail_arg = unsafe { BufferArg::from_raw_parts(self.any_fail.clone(), 1) };
        unsafe {
            zero_u32_scalar_kernel::launch_unchecked(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                any_fail_arg,
            );
        }
        let (cc_c, cd_c) = launch_config_1d(self.num_c_blocks);
        let c_meta_arg =
            unsafe { BufferArg::from_raw_parts(self.c_meta.clone(), self.num_c_blocks * 3) };
        let l_c_arg =
            unsafe { BufferArg::from_raw_parts(self.l_c.clone(), self.c_total_vals.max(1)) };
        let status_arg =
            unsafe { BufferArg::from_raw_parts(self.c_status.clone(), self.num_c_blocks.max(1)) };
        let any_fail_arg = unsafe { BufferArg::from_raw_parts(self.any_fail.clone(), 1) };
        unsafe {
            schur_potrf_c_kernel::launch_unchecked::<F>(
                client,
                cc_c,
                cd_c,
                c_meta_arg,
                c_diag_blocks.as_array_arg(),
                l_c_arg,
                status_arg,
                any_fail_arg,
                self.num_c_blocks as u32,
            );
        }

        // 2. Pipeline parallel row-wise triangular solve Y_{ik} = E_{ik} L_k^{-T} immediately
        //    behind Cholesky (safe even on non-SPD blocks because failed diagonals are set to 1.0).
        if self.y_num_rows > 0 {
            let (cc_y, cd_y) = launch_config_1d(self.y_num_rows);
            let y_meta_arg =
                unsafe { BufferArg::from_raw_parts(self.y_row_meta.clone(), self.y_num_rows * 3) };
            let e_arg = unsafe {
                BufferArg::from_raw_parts(e.values_handle().clone(), self.e_nnz_values.max(1))
            };
            let l_c_arg =
                unsafe { BufferArg::from_raw_parts(self.l_c.clone(), self.c_total_vals.max(1)) };
            let y_arg = unsafe {
                BufferArg::from_raw_parts(self.y_values.clone(), self.e_nnz_values.max(1))
            };
            unsafe {
                schur_trsm_y_kernel::launch_unchecked::<F>(
                    client,
                    cc_y,
                    cd_y,
                    y_meta_arg,
                    e_arg,
                    l_c_arg,
                    y_arg,
                    self.y_num_rows as u32,
                );
            }
        }

        // 3. Check 4-byte SPD status flag; only read back full c_status on error.
        let any_bytes = client
            .read_one(self.any_fail.clone())
            .map_err(|err| LibreSparseError::DeviceError(format!("{err:?}")))?;
        if u32::from_bytes(&any_bytes)[0] != 0 {
            let status_bytes = client
                .read_one(self.c_status.clone())
                .map_err(|err| LibreSparseError::DeviceError(format!("{err:?}")))?;
            let status_slice = u32::from_bytes(&status_bytes);
            for (k, &flag) in status_slice[..self.num_c_blocks].iter().enumerate() {
                if flag != 0 {
                    return Err(LibreSparseError::NotPositiveDefinite { pivot: k + 1 });
                }
            }
        }
        Ok(())
    }

    /// Computes the reduced Schur right-hand side `g_s = g_b - E C⁻¹ g_c` on
    /// the GPU and caches `z_c = L_C⁻¹ g_c` for [`Self::back_substitute`].
    ///
    /// First solves `L_k z_k = g_{c,k}` in parallel across all `C` blocks using
    /// the Cholesky factors computed by [`Self::factorize_c`], then evaluates
    /// `g_s ← g_b - Y z_c` using the cached transformed coupling values `Y`.
    /// Must be called after [`Self::factorize_c`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client.
    /// - `e`: Coupling matrix `E` whose VBSR sparsity pattern matches the
    ///   analyzed structure.
    /// - `g_b`: Right-hand side vector for the retained `B` partition, of
    ///   length `n_b`.
    /// - `g_c`: Right-hand side vector for the eliminated `C` partition, of
    ///   length `n_c`.
    /// - `g_s`: Output vector of length `n_b` receiving the reduced right-hand
    ///   side `g_b - E C⁻¹ g_c`.
    ///
    /// # Returns
    ///
    /// `Ok(())` once `g_s` and the internal `z_c` buffer have been updated.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `g_b` or `g_s` does not
    ///   have length `n_b`, if `g_c` does not have length `n_c`, or if `e` has
    ///   incompatible dimensions.
    ///
    /// # References
    ///
    /// - B. Triggs, P. F. McLauchlan, R. I. Hartley, and A. W. Fitzgibbon,
    ///   *"Bundle Adjustment — A Modern Synthesis"*, LNCS 1883, pp. 298–372,
    ///   Springer, 2000.
    pub fn eliminate_rhs(
        &mut self,
        client: &Client,
        e: &VbsrMatrix<F>,
        g_b: &DeviceVec<F>,
        g_c: &DeviceVec<F>,
        g_s: &mut DeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "eliminate_rhs")?;
        if g_b.len() != self.n_b || g_s.len() != self.n_b {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BlockSchurEliminator::eliminate_rhs g_b / g_s length",
                expected: self.n_b,
                actual: if g_b.len() != self.n_b {
                    g_b.len()
                } else {
                    g_s.len()
                },
            });
        }
        if g_c.len() != self.n_c {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BlockSchurEliminator::eliminate_rhs g_c length",
                expected: self.n_c,
                actual: g_c.len(),
            });
        }

        // 1. z_c = L_c^{-1} g_c.
        let (cc_c, cd_c) = launch_config_1d(self.num_c_blocks);
        let c_meta_arg =
            unsafe { BufferArg::from_raw_parts(self.c_meta.clone(), self.num_c_blocks * 3) };
        let l_c_arg =
            unsafe { BufferArg::from_raw_parts(self.l_c.clone(), self.c_total_vals.max(1)) };
        unsafe {
            schur_solve_z_kernel::launch_unchecked::<F>(
                client,
                cc_c,
                cd_c,
                c_meta_arg,
                l_c_arg,
                g_c.as_array_arg(),
                self.z_c.as_array_arg(),
                self.num_c_blocks as u32,
            );
        }

        // 2. g_s = g_b - Y * z_c.
        g_s.copy_from(client, g_b)?;
        e.spmv_with_values(
            client,
            Transpose::NoTrans,
            F::new(-1.0),
            &self.y_values,
            &self.z_c,
            F::new(1.0),
            g_s,
        )
    }

    /// Assembles the explicit **dense** reduced Schur complement
    /// `S = B - E C⁻¹ Eᵀ` into a column-major `n_b × n_b` [`DenseMatrix`]
    /// (`DENSE_SCHUR`).
    ///
    /// Suitable for problems with moderate `n_b` where `S` is subsequently
    /// factored with dense Cholesky ([`crate::potrf`] and [`crate::potrs_vec`]).
    /// Each unique lower-triangular Schur block `(i, j)` (`i ≥ j`) is
    /// accumulated conflict-free via `∑_k Y_{ik} Y_{jk}ᵀ` (using cooperative
    /// Split-K shared-memory tiling for uniform-dimension blocks and a
    /// symmetric per-entry fallback kernel otherwise) and mirrored to `(j, i)`
    /// without floating-point atomics. Must be called after [`Self::factorize_c`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client.
    /// - `b_dense`: Optional dense `n_b × n_b` matrix `B`. Pass `None` to
    ///   zero `s_dense` first and assemble `-E C⁻¹ Eᵀ`.
    /// - `s_dense`: Output column-major `n_b × n_b` [`DenseMatrix`] receiving
    ///   the symmetric Schur complement `S`.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the full symmetric dense Schur complement has been written
    /// to `s_dense`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `s_dense` does not have
    ///   shape `n_b × n_b`, or if `b_dense` is `Some` with dimensions that do
    ///   not match `s_dense`.
    ///
    /// # References
    ///
    /// - B. Triggs, P. F. McLauchlan, R. I. Hartley, and A. W. Fitzgibbon,
    ///   *"Bundle Adjustment — A Modern Synthesis"*, LNCS 1883, pp. 298–372,
    ///   Springer, 2000.
    pub fn eliminate_dense(
        &self,
        client: &Client,
        b_dense: Option<&DenseMatrix<F>>,
        s_dense: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "eliminate_dense")?;
        if s_dense.nrows() != self.n_b || s_dense.ncols() != self.n_b {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BlockSchurEliminator::eliminate_dense s_dense shape",
                expected: self.n_b,
                actual: if s_dense.nrows() != self.n_b {
                    s_dense.nrows()
                } else {
                    s_dense.ncols()
                },
            });
        }
        if let Some(b) = b_dense {
            s_dense.copy_from(client, b)?;
        } else {
            let total = self.n_b * self.n_b;
            let (cc, cd) = launch_config_1d(total);
            unsafe {
                zero_dense_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    s_dense.as_array_arg(),
                    self.n_b as u32,
                    self.n_b as u32,
                    s_dense.ld() as u32,
                );
            }
        }
        if self.num_dense_tiled_blocks > 0 {
            let blocks = (self.num_dense_tiled_blocks as u32).min(65_535);
            let tiled_arg = unsafe {
                BufferArg::from_raw_parts(
                    self.dense_tiled_blk_meta.clone(),
                    self.num_dense_tiled_blocks * 7,
                )
            };
            let contrib_arg = unsafe {
                BufferArg::from_raw_parts(
                    self.tiled_contrib_meta.clone(),
                    self.num_tiled_contrib_u32(),
                )
            };
            let y_arg = unsafe {
                BufferArg::from_raw_parts(self.y_values.clone(), self.e_nnz_values.max(1))
            };
            unsafe {
                schur_assemble_dense_tiled_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(blocks, 1, 1),
                    CubeDim::new_1d(SCHUR_TILE_THREADS),
                    tiled_arg,
                    contrib_arg,
                    y_arg,
                    s_dense.as_array_arg(),
                    s_dense.ld() as u32,
                    self.num_dense_tiled_blocks as u32,
                );
            }
        }
        if self.num_dense_fallback_entries > 0 {
            let (cc, cd) = launch_config_1d(self.num_dense_fallback_entries);
            let entry_arg = unsafe {
                BufferArg::from_raw_parts(
                    self.dense_entry_meta.clone(),
                    self.num_dense_fallback_entries * 3,
                )
            };
            let blk_arg = unsafe {
                BufferArg::from_raw_parts(
                    self.dense_blk_meta.clone(),
                    self.num_dense_fallback_blocks * 4,
                )
            };
            let contrib_arg = unsafe {
                BufferArg::from_raw_parts(
                    self.contrib_meta.clone(),
                    self.num_fallback_contrib_u32(),
                )
            };
            let y_arg = unsafe {
                BufferArg::from_raw_parts(self.y_values.clone(), self.e_nnz_values.max(1))
            };
            unsafe {
                schur_assemble_dense_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    entry_arg,
                    blk_arg,
                    contrib_arg,
                    y_arg,
                    s_dense.as_array_arg(),
                    s_dense.ld() as u32,
                    self.num_dense_fallback_entries as u32,
                );
            }
        }
        Ok(())
    }

    #[inline]
    fn num_tiled_contrib_u32(&self) -> usize {
        (self.num_tiled_contribs * 2).max(1)
    }

    #[inline]
    fn num_fallback_contrib_u32(&self) -> usize {
        (self.num_fallback_contribs * 3).max(1)
    }

    /// Precomputes the exact CSR sparsity pattern and conflict-free GPU
    /// scatter maps for `S = B - E C⁻¹ Eᵀ` (`SPARSE_SCHUR`).
    ///
    /// Takes the union of `B`'s CSR sparsity pattern (if supplied) and all
    /// scalar entries covered by the symbolic Schur blocks of `E C⁻¹ Eᵀ` (both
    /// lower-triangular blocks and their symmetric upper-triangular mirrors),
    /// deduplicates and sorts every row, and builds device index tables for
    /// zero-allocation, atomic-free assembly via [`Self::eliminate_csr`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client.
    /// - `b_pattern`: Optional host CSR sparsity pattern `(b_row_ptr, b_col_ind)`
    ///   of the `n_b × n_b` block `B`. Pass `None` if `B` is zero or added
    ///   separately.
    ///
    /// # Returns
    ///
    /// A reusable [`SchurCsrPlan`] encoding the exact sorted CSR pattern and
    /// GPU assembly schedule for `S`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `b_pattern` is `Some` and
    ///   `b_row_ptr.len() != self.n_b() + 1`.
    ///
    /// # References
    ///
    /// - B. Triggs, P. F. McLauchlan, R. I. Hartley, and A. W. Fitzgibbon,
    ///   *"Bundle Adjustment — A Modern Synthesis"*, LNCS 1883, pp. 298–372,
    ///   Springer, 2000.
    pub fn build_csr_plan(
        &self,
        client: &Client,
        b_pattern: Option<(&[i32], &[i32])>,
    ) -> Result<SchurCsrPlan> {
        crate::context::require_float_support::<F>(client, "build_csr_plan")?;
        let mut row_cols: Vec<Vec<(usize, Option<u32>)>> = vec![Vec::new(); self.n_b];

        // Seed with B's CSR pattern if provided.
        if let Some((b_rp, b_ci)) = b_pattern {
            if b_rp.len() != self.n_b + 1 {
                return Err(LibreSparseError::DimensionMismatch {
                    context: "BlockSchurEliminator::build_csr_plan b_row_ptr",
                    expected: self.n_b + 1,
                    actual: b_rp.len(),
                });
            }
            for (r, row_vec) in row_cols.iter_mut().enumerate() {
                let s = b_rp[r] as usize;
                let e = b_rp[r + 1] as usize;
                for (idx, &c) in b_ci[s..e].iter().enumerate() {
                    row_vec.push((c as usize, Some((s + idx) as u32)));
                }
            }
        }

        // Union with all scalar entries covered by lower-triangular Schur blocks (bi >= bj) and
        // their symmetric upper mirrors (bj, bi) when bi > bj.
        for &(bi, bj, _, _, _) in &self.schur_blocks {
            let r0 = self.b_block_offsets[bi];
            let rb = self.b_block_sizes[bi];
            let c0 = self.b_block_offsets[bj];
            let cb = self.b_block_sizes[bj];
            for lr in 0..rb {
                let row_vec = &mut row_cols[r0 + lr];
                for lc in 0..cb {
                    row_vec.push((c0 + lc, None));
                }
            }
            if bi > bj {
                for lc in 0..cb {
                    let row_vec = &mut row_cols[c0 + lc];
                    for lr in 0..rb {
                        row_vec.push((r0 + lr, None));
                    }
                }
            }
        }

        // Deduplicate & sort each row; record `s_from_b_map`.
        let mut row_ptr = Vec::with_capacity(self.n_b + 1);
        let mut col_ind = Vec::new();
        let mut s_from_b_map = Vec::new();
        row_ptr.push(0i32);

        for row_vec in &mut row_cols {
            row_vec.sort_unstable_by_key(|&(c, _)| c);
            let mut i = 0usize;
            while i < row_vec.len() {
                let c = row_vec[i].0;
                let mut b_src = 0xFFFF_FFFFu32;
                while i < row_vec.len() && row_vec[i].0 == c {
                    if let Some(src) = row_vec[i].1 {
                        b_src = src;
                    }
                    i += 1;
                }
                col_ind.push(c as i32);
                s_from_b_map.push(b_src);
            }
            row_ptr.push(col_ind.len() as i32);
        }
        let nnz_s = col_ind.len();

        // Build cooperative SMEM-tiled CSR schedule (per-block-row base CSR indices) + symmetric
        // fallback schedule for any oversized or mixed-c_dim blocks.
        let mut csr_tiled_blk_meta = Vec::with_capacity(self.num_dense_tiled_blocks * 7);
        let mut csr_row_bases = Vec::new();
        let mut csr_blk_meta = Vec::with_capacity(self.num_dense_fallback_blocks * 2);
        let mut csr_entry_meta = Vec::with_capacity(self.num_dense_fallback_entries * 5);

        for &(bi, bj, c_start, c_end, tile_cdim) in &self.schur_blocks {
            let r0 = self.b_block_offsets[bi];
            let rb = self.b_block_sizes[bi];
            let c0 = self.b_block_offsets[bj];
            let cb = self.b_block_sizes[bj];

            if tile_cdim > 0 {
                let lo_base_off = csr_row_bases.len() as u32;
                let c0_i32 = c0 as i32;
                for lr in 0..rb {
                    let r = r0 + lr;
                    let rs = row_ptr[r] as usize;
                    let re = row_ptr[r + 1] as usize;
                    let pos = col_ind[rs..re]
                        .binary_search(&c0_i32)
                        .expect("Schur block base missing from union CSR row");
                    csr_row_bases.push((rs + pos) as u32);
                }
                let up_base_off = if bi > bj {
                    let off = csr_row_bases.len() as u32;
                    let r0_i32 = r0 as i32;
                    for lc in 0..cb {
                        let r = c0 + lc;
                        let rs = row_ptr[r] as usize;
                        let re = row_ptr[r + 1] as usize;
                        let pos = col_ind[rs..re]
                            .binary_search(&r0_i32)
                            .expect("Schur upper mirror base missing from union CSR row");
                        csr_row_bases.push((rs + pos) as u32);
                    }
                    off
                } else {
                    0xFFFF_FFFFu32
                };
                csr_tiled_blk_meta.push(c_start as u32);
                csr_tiled_blk_meta.push(c_end as u32);
                csr_tiled_blk_meta.push(rb as u32);
                csr_tiled_blk_meta.push(cb as u32);
                csr_tiled_blk_meta.push(tile_cdim as u32);
                csr_tiled_blk_meta.push(lo_base_off);
                csr_tiled_blk_meta.push(up_base_off);
            } else {
                let fb_blk_idx = (csr_blk_meta.len() / 2) as u32;
                csr_blk_meta.push(c_start as u32);
                csr_blk_meta.push(c_end as u32);

                let c0_i32 = c0 as i32;
                let up_bases: Vec<u32> = if bi > bj {
                    let r0_i32 = r0 as i32;
                    (0..cb)
                        .map(|lc| {
                            let r = c0 + lc;
                            let rs = row_ptr[r] as usize;
                            let re = row_ptr[r + 1] as usize;
                            let pos = col_ind[rs..re]
                                .binary_search(&r0_i32)
                                .expect("Schur upper mirror base missing from union CSR row");
                            (rs + pos) as u32
                        })
                        .collect()
                } else {
                    Vec::new()
                };

                for lr in 0..rb {
                    let r = r0 + lr;
                    let rs = row_ptr[r] as usize;
                    let re = row_ptr[r + 1] as usize;
                    let pos = col_ind[rs..re]
                        .binary_search(&c0_i32)
                        .expect("Schur entry missing from union CSR row");
                    let lo_base = (rs + pos) as u32;
                    for lc in 0..cb {
                        let dst_up = if let Some(&ub) = up_bases.get(lc) {
                            ub + lr as u32
                        } else {
                            0xFFFF_FFFFu32
                        };
                        csr_entry_meta.push(fb_blk_idx);
                        csr_entry_meta.push(lr as u32);
                        csr_entry_meta.push(lc as u32);
                        csr_entry_meta.push(lo_base + lc as u32);
                        csr_entry_meta.push(dst_up);
                    }
                }
            }
        }
        let num_tiled_blocks = csr_tiled_blk_meta.len() / 7;
        let num_csr_row_bases = csr_row_bases.len();
        let num_fallback_blocks = csr_blk_meta.len() / 2;
        let num_fallback_entries = csr_entry_meta.len() / 5;

        Ok(SchurCsrPlan {
            n_b: self.n_b,
            row_ptr,
            col_ind,
            nnz_s,
            s_from_b_map: upload_u32(client, &s_from_b_map),
            tiled_blk_meta: upload_u32(client, &csr_tiled_blk_meta),
            csr_row_bases: upload_u32(client, &csr_row_bases),
            num_tiled_blocks,
            num_csr_row_bases,
            entry_meta: upload_u32(client, &csr_entry_meta),
            blk_meta: upload_u32(client, &csr_blk_meta),
            num_fallback_blocks,
            num_fallback_entries,
            _marker: PhantomData,
        })
    }

    /// Assembles the explicit **sparse** reduced Schur complement
    /// `S = B - E C⁻¹ Eᵀ` into a pre-allocated [`CsrMatrix`] (`SPARSE_SCHUR`).
    ///
    /// Initializes `s_csr` from `b_csr` (or zeros if `b_csr` is `None`) using
    /// the plan's direct mapping table, then subtracts `Y Yᵀ` via cooperative
    /// Split-K register-tiled kernels and a symmetric fallback kernel. Runs
    /// with zero GPU allocations and zero floating-point atomics, making it
    /// ideal for repeated nonlinear optimization iterations paired with a
    /// sparse direct solver such as [`crate::SparseCholesky`]. Must be called
    /// after [`Self::factorize_c`].
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client.
    /// - `plan`: Precomputed [`SchurCsrPlan`] returned by
    ///   [`Self::build_csr_plan`].
    /// - `b_csr`: Optional device [`CsrMatrix`] for `B` whose sparsity pattern
    ///   matches the `b_pattern` passed to [`Self::build_csr_plan`]. Pass
    ///   `None` to assemble `-E C⁻¹ Eᵀ`.
    /// - `s_csr`: Pre-allocated [`CsrMatrix`] created by
    ///   [`SchurCsrPlan::allocate_schur_csr`] whose values are overwritten with
    ///   `S`.
    ///
    /// # Returns
    ///
    /// `Ok(())` once `s_csr` holds the updated symmetric Schur complement.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `s_csr` does not match the
    ///   dimensions (`plan.dim() × plan.dim()`) or nonzero count (`plan.nnz()`)
    ///   of `plan`.
    ///
    /// # References
    ///
    /// - B. Triggs, P. F. McLauchlan, R. I. Hartley, and A. W. Fitzgibbon,
    ///   *"Bundle Adjustment — A Modern Synthesis"*, LNCS 1883, pp. 298–372,
    ///   Springer, 2000.
    pub fn eliminate_csr(
        &self,
        client: &Client,
        plan: &SchurCsrPlan,
        b_csr: Option<&CsrMatrix<F>>,
        s_csr: &mut CsrMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "eliminate_csr")?;
        if s_csr.nrows() != plan.n_b || s_csr.ncols() != plan.n_b || s_csr.nnz() != plan.nnz_s {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BlockSchurEliminator::eliminate_csr s_csr mismatch",
                expected: plan.nnz_s,
                actual: s_csr.nnz(),
            });
        }

        // 1. Initialize s_csr values from B (or zero if B is None).
        if plan.nnz_s > 0 {
            let (cc, cd) = launch_config_1d(plan.nnz_s);
            let map_arg =
                unsafe { BufferArg::from_raw_parts(plan.s_from_b_map.clone(), plan.nnz_s) };
            let b_arg = if let Some(b) = b_csr {
                b.values_arg()
            } else {
                unsafe { BufferArg::from_raw_parts(self.dummy_zero.clone(), 1) }
            };
            unsafe {
                schur_init_csr_from_b_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    map_arg,
                    b_arg,
                    s_csr.values_arg(),
                    plan.nnz_s as u32,
                );
            }
        }

        // 2a. Cooperative Split-K 3x3 register-tiled symmetric assembly for eligible Schur blocks.
        if plan.num_tiled_blocks > 0 {
            let blocks = (plan.num_tiled_blocks as u32).min(65_535);
            let tiled_arg = unsafe {
                BufferArg::from_raw_parts(plan.tiled_blk_meta.clone(), plan.num_tiled_blocks * 7)
            };
            let bases_arg = unsafe {
                BufferArg::from_raw_parts(plan.csr_row_bases.clone(), plan.num_csr_row_bases.max(1))
            };
            let contrib_arg = unsafe {
                BufferArg::from_raw_parts(
                    self.tiled_contrib_meta.clone(),
                    self.num_tiled_contrib_u32(),
                )
            };
            let y_arg = unsafe {
                BufferArg::from_raw_parts(self.y_values.clone(), self.e_nnz_values.max(1))
            };
            unsafe {
                schur_assemble_csr_tiled_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(blocks, 1, 1),
                    CubeDim::new_1d(SCHUR_TILE_THREADS),
                    tiled_arg,
                    bases_arg,
                    contrib_arg,
                    y_arg,
                    s_csr.values_arg(),
                    plan.num_tiled_blocks as u32,
                );
            }
        }

        // 2b. Symmetric fallback assembly for any oversized or mixed-c_dim Schur blocks.
        if plan.num_fallback_entries > 0 {
            let (cc, cd) = launch_config_1d(plan.num_fallback_entries);
            let entry_arg = unsafe {
                BufferArg::from_raw_parts(plan.entry_meta.clone(), plan.num_fallback_entries * 5)
            };
            let blk_arg = unsafe {
                BufferArg::from_raw_parts(plan.blk_meta.clone(), plan.num_fallback_blocks * 2)
            };
            let contrib_arg = unsafe {
                BufferArg::from_raw_parts(
                    self.contrib_meta.clone(),
                    self.num_fallback_contrib_u32(),
                )
            };
            let y_arg = unsafe {
                BufferArg::from_raw_parts(self.y_values.clone(), self.e_nnz_values.max(1))
            };
            unsafe {
                schur_assemble_csr_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    entry_arg,
                    blk_arg,
                    contrib_arg,
                    y_arg,
                    s_csr.values_arg(),
                    plan.num_fallback_entries as u32,
                );
            }
        }
        Ok(())
    }

    /// Applies the implicit matrix-free Schur complement operator
    /// `y = (B - E C⁻¹ Eᵀ) x = B x - Y (Yᵀ x)` (`ITERATIVE_SCHUR`).
    ///
    /// Evaluates `y ← B x` via `b_op`, followed by `u_scratch ← Yᵀ x` and
    /// `y ← y - Y u_scratch` using the cached transformed coupling values `Y`
    /// from [`Self::factorize_c`]. Executes with zero GPU allocations and zero
    /// floating-point atomics, avoiding explicit assembly of `S` for very large
    /// problems.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client.
    /// - `b_op`: Linear operator applying the `n_b × n_b` block `B`.
    /// - `e`: Coupling matrix `E` whose VBSR sparsity pattern matches the
    ///   analyzed structure.
    /// - `x`: Input vector of length `n_b`.
    /// - `y`: Output vector of length `n_b` receiving `S x`.
    /// - `u_scratch`: Caller-provided workspace vector of length `n_c` used to
    ///   store the intermediate vector `Yᵀ x`.
    ///
    /// # Returns
    ///
    /// `Ok(())` once `y` holds `S x`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `x` or `y` does not have
    ///   length `n_b`, if `u_scratch` does not have length `n_c`, or if `b_op`
    ///   or `e` reports a dimension mismatch.
    /// - Any other [`LibreSparseError`] propagated by `b_op.apply`.
    ///
    /// # References
    ///
    /// - S. Agarwal, N. Snavely, S. M. Seitz, and R. Szeliski, *"Bundle
    ///   Adjustment in the Large"*, European Conference on Computer Vision
    ///   (ECCV), LNCS 6312, pp. 29–42, Springer, 2010.
    /// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM,
    ///   2003.
    pub fn apply_schur<B: LinearOperator<F>>(
        &self,
        client: &Client,
        b_op: &B,
        e: &VbsrMatrix<F>,
        x: &DeviceVec<F>,
        y: &mut DeviceVec<F>,
        u_scratch: &mut DeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply_schur")?;
        if x.len() != self.n_b || y.len() != self.n_b {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BlockSchurEliminator::apply_schur x/y length",
                expected: self.n_b,
                actual: if x.len() != self.n_b {
                    x.len()
                } else {
                    y.len()
                },
            });
        }
        if u_scratch.len() != self.n_c {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BlockSchurEliminator::apply_schur u_scratch length",
                expected: self.n_c,
                actual: u_scratch.len(),
            });
        }
        // 1. y = B * x
        b_op.apply(client, x, y)?;
        // 2. u_scratch = Y^T * x
        e.spmv_with_values(
            client,
            Transpose::Trans,
            F::new(1.0),
            &self.y_values,
            x,
            F::new(0.0),
            u_scratch,
        )?;
        // 3. y -= Y * u_scratch
        e.spmv_with_values(
            client,
            Transpose::NoTrans,
            F::new(-1.0),
            &self.y_values,
            u_scratch,
            F::new(1.0),
            y,
        )
    }

    /// Wraps `(self, b_op, e)` into a matrix-free [`SchurLinearOperator`]
    /// implementing [`LinearOperator`] for iterative Krylov solvers
    /// (`ITERATIVE_SCHUR`).
    ///
    /// Allocates a single internal `n_c`-element device scratch vector once so
    /// that each Krylov matrix-vector product via [`crate::pcg_solve`],
    /// [`crate::PcgSolver`], [`crate::FgmresSolver`], [`crate::FcgSolver`], or
    /// [`crate::GmresSolver`] executes with zero per-iteration allocations.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client used to allocate the scratch
    ///   vector.
    /// - `b_op`: Borrowed linear operator representing the `B` block.
    /// - `e`: Borrowed coupling matrix `E` matching the analyzed VBSR pattern.
    ///
    /// # Returns
    ///
    /// A [`SchurLinearOperator`] borrowing `self`, `b_op`, and `e`.
    pub fn as_linear_operator<'a, B: LinearOperator<F>>(
        &'a self,
        client: &Client,
        b_op: &'a B,
        e: &'a VbsrMatrix<F>,
    ) -> SchurLinearOperator<'a, F, B> {
        SchurLinearOperator {
            eliminator: self,
            b_op,
            e,
            u_scratch: std::cell::RefCell::new(DeviceVec::zeros(client, self.n_c)),
        }
    }

    /// Performs parallel GPU back-substitution to recover the eliminated
    /// variables `Δx_C = C⁻¹ (g_C - Eᵀ Δx_B)`.
    ///
    /// Using the cached Cholesky factors `L_C` from [`Self::factorize_c`] and
    /// intermediate vector `z_C = L_C⁻¹ g_C` from [`Self::eliminate_rhs`],
    /// evaluates `u_C ← Yᵀ Δx_B` and then solves the block-diagonal upper
    /// triangular system `L_Cᵀ Δx_C = z_C - u_C` in parallel across all `C`
    /// blocks. Runs with zero device allocations.
    ///
    /// # Parameters
    ///
    /// - `client`: Active CubeCL compute client.
    /// - `e`: Coupling matrix `E` matching the analyzed VBSR pattern.
    /// - `dx_b`: Solution vector `Δx_B` of the reduced Schur system
    ///   `S Δx_B = g_s`, of length `n_b`.
    /// - `dx_c`: Output vector of length `n_c` receiving the recovered
    ///   `C`-partition solution `Δx_C`.
    ///
    /// # Returns
    ///
    /// `Ok(())` once `dx_c` has been computed on device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `dx_b.len() != self.n_b()`,
    ///   if `dx_c.len() != self.n_c()`, or if `e` has incompatible dimensions.
    ///
    /// # References
    ///
    /// - B. Triggs, P. F. McLauchlan, R. I. Hartley, and A. W. Fitzgibbon,
    ///   *"Bundle Adjustment — A Modern Synthesis"*, LNCS 1883, pp. 298–372,
    ///   Springer, 2000.
    pub fn back_substitute(
        &mut self,
        client: &Client,
        e: &VbsrMatrix<F>,
        dx_b: &DeviceVec<F>,
        dx_c: &mut DeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "back_substitute")?;
        if dx_b.len() != self.n_b {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BlockSchurEliminator::back_substitute dx_b length",
                expected: self.n_b,
                actual: dx_b.len(),
            });
        }
        if dx_c.len() != self.n_c {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BlockSchurEliminator::back_substitute dx_c length",
                expected: self.n_c,
                actual: dx_c.len(),
            });
        }

        // 1. u_c = Y^T * dx_b
        e.spmv_with_values(
            client,
            Transpose::Trans,
            F::new(1.0),
            &self.y_values,
            dx_b,
            F::new(0.0),
            &mut self.u_c,
        )?;

        // 2. L_c^T * dx_c = z_c - u_c
        let (cc_c, cd_c) = launch_config_1d(self.num_c_blocks);
        let c_meta_arg =
            unsafe { BufferArg::from_raw_parts(self.c_meta.clone(), self.num_c_blocks * 3) };
        let l_c_arg =
            unsafe { BufferArg::from_raw_parts(self.l_c.clone(), self.c_total_vals.max(1)) };
        unsafe {
            schur_backsub_kernel::launch_unchecked::<F>(
                client,
                cc_c,
                cd_c,
                c_meta_arg,
                l_c_arg,
                self.z_c.as_array_arg(),
                self.u_c.as_array_arg(),
                dx_c.as_array_arg(),
                self.num_c_blocks as u32,
            );
        }
        Ok(())
    }
}

/// Matrix-free [`LinearOperator`] adapter representing the implicit Schur
/// complement `S = B - E C⁻¹ Eᵀ` for `ITERATIVE_SCHUR` Krylov solves.
///
/// Constructed via [`BlockSchurEliminator::as_linear_operator`], this adapter
/// borrows the factored [`BlockSchurEliminator`], the `B`-block operator, and
/// the VBSR coupling matrix `E`, and owns a persistent `n_c`-element device
/// scratch buffer so that every [`LinearOperator::apply`] call delegates to
/// [`BlockSchurEliminator::apply_schur`] with zero device allocations.
///
/// Commonly passed directly to [`crate::pcg_solve`], [`crate::PcgSolver`],
/// [`crate::FcgSolver`], or [`crate::FgmresSolver`] (often paired with a
/// block-Jacobi preconditioner on `B`) for large-scale bundle adjustment and
/// nonlinear least-squares problems where explicitly forming `S` would exceed
/// memory or time budgets.
pub struct SchurLinearOperator<'a, F: Float + CubeElement, B: LinearOperator<F>> {
    eliminator: &'a BlockSchurEliminator<F>,
    b_op: &'a B,
    e: &'a VbsrMatrix<F>,
    u_scratch: std::cell::RefCell<DeviceVec<F>>,
}

impl<F: Float + CubeElement + num_traits::Float, B: LinearOperator<F>> LinearOperator<F>
    for SchurLinearOperator<'_, F, B>
{
    #[inline]
    fn nrows(&self) -> usize {
        self.eliminator.n_b
    }

    fn apply(&self, client: &Client, x: &DeviceVec<F>, y: &mut DeviceVec<F>) -> Result<()> {
        let mut u = self.u_scratch.borrow_mut();
        self.eliminator
            .apply_schur(client, self.b_op, self.e, x, y, &mut u)
    }
}
