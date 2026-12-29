//! BLAS Level-2 column-major dense matrix-vector operations ([`gemv`], [`trsv`]).
//!
//! All matrices use Fortran/LAPACK column-major storage with arbitrary leading dimension `ld`.
//! Both routines dispatch to 128-bit vectorized (`4 × f32` or `2 × f64`) and warp/plane
//! shuffle-accelerated GPU kernels on CUDA and Vulkan SPIR-V, falling back cleanly to portable
//! shared-memory kernels on WebGPU/WGSL.
//!
//! This module also implements [`LinearOperator`] and [`RectangularOperator`] for
//! [`DenseMatrix`], delegating single-vector products to [`gemv`] and multi-vector products to
//! `crate::blas3::gemm`.
//!
//! # References
//! - Dongarra, J. J., Du Croz, J., Hammarling, S., & Hanson, R. J. (1988). *An Extended Set of
//!   FORTRAN Basic Linear Algebra Subprograms*. ACM Trans. Math. Softw. 14(1), 1–17.
//! - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins
//!   University Press.

use cubecl::prelude::*;

use crate::blas1::{REDUCE_BLOCK_SIZE, block_reduce_sum, plane_reduce_params};
use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::{Diag, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::traits::{LinearOperator, RectangularOperator};
use crate::types::{DeviceVec, MAX_GRID_BLOCKS};

/// Rows processed per workgroup in 2D K-sliced `gemv` (NoTrans).
const GEMV_NT_ROWS: usize = 32;
/// Parallel K-slices per workgroup in `gemv` (NoTrans): `32 * 8 = 256` threads.
const GEMV_NT_KSLICES: usize = 8;
/// Padded row stride (`32 + 1`) to avoid shared-memory bank conflicts.
const GEMV_NT_STRIDE: usize = GEMV_NT_ROWS + 1;
/// Higher-occupancy tile for small/medium `gemv` (NoTrans): `16` rows x `16` K-slices = 256 threads.
const GEMV_NT_SM_ROWS: usize = 16;
const GEMV_NT_SM_KSLICES: usize = 16;
const GEMV_NT_SM_STRIDE: usize = GEMV_NT_SM_ROWS + 1;
/// Columns per workgroup in warp-per-column `gemv_trans_warp_kernel` (`8` warps = 256 threads).
const GEMV_T_WARPS: usize = 8;

/// Block size for WGSL/fallback blocked triangular solve `trsv`.
const TRSV_BLOCK_SIZE: usize = 32;
const TRSV_SMEM_STRIDE: usize = TRSV_BLOCK_SIZE + 1;
/// Block sizes for warp-accelerated fused panel solves in `trsv_fused_panel_kernel`.
/// `f32` uses `1024` (4 KB SMEM, 1 launch/triangle for `n <= 1024`); `f64` uses `256` (2 KB SMEM,
/// keeping 1-SM FP64 panel work compact while cutting launches 4x over 64-row panels).
const TRSV_FUSED_BLOCK_F64: usize = 256;
const TRSV_FUSED_BLOCK_F32: usize = 1024;
const TRSV_PANEL: usize = 32;
/// Tile size (`64` rows/cols per CTA) for single-launch CUDA/HIP Tile-DAG `trsv`.
const TRSV_DAG_TILE: usize = 64;
const TRSV_DAG_RED_STRIDE: usize = TRSV_DAG_TILE + 1;
const TRSV_DAG_PANEL: usize = 32;
const TRSV_DAG_PANEL_STRIDE: usize = TRSV_DAG_PANEL + 1;
const TRSV_DAG_SMEM_CAP: usize = TRSV_DAG_PANEL * TRSV_DAG_PANEL_STRIDE; // 1056 >= 16 * 65 = 1040
/// 128-byte (32 × u32) cache-line stride between dynamic ticket and per-tile ready flags.
const TRSV_DAG_FLAG_STRIDE: usize = 32;

#[cube(launch_unchecked)]
fn gemv_notrans_kernel<F: Float + CubeElement>(
    a: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    a_offset: u32,
    x_offset: u32,
    y_offset: u32,
    nrows: u32,
    ncols: u32,
    lda: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let m = nrows as usize;
    let n = ncols as usize;
    let ldu = lda as usize;
    let a_off = a_offset as usize;
    let x_off = x_offset as usize;
    let y_off = y_offset as usize;

    let mut partials = Shared::<[F]>::new_slice(GEMV_NT_KSLICES * GEMV_NT_STRIDE);

    let mut block_row = (CUBE_POS_X as usize) * GEMV_NT_ROWS;
    let grid_stride = (CUBE_COUNT_X as usize) * GEMV_NT_ROWS;

    while block_row < m {
        let row = block_row + tx;
        let mut acc0 = F::new(0.0_f32);
        let mut acc1 = F::new(0.0_f32);

        if row < m {
            let mut col = ty;
            let mut a_idx = a_off + row + ty * ldu;
            let col_step = GEMV_NT_KSLICES * ldu;
            let col_step2 = 2 * col_step;
            while col + GEMV_NT_KSLICES < n {
                acc0 += a[a_idx] * x[x_off + col];
                acc1 += a[a_idx + col_step] * x[x_off + col + GEMV_NT_KSLICES];
                a_idx += col_step2;
                col += 2 * GEMV_NT_KSLICES;
            }
            while col < n {
                acc0 += a[a_idx] * x[x_off + col];
                a_idx += col_step;
                col += GEMV_NT_KSLICES;
            }
        }

        partials[ty * GEMV_NT_STRIDE + tx] = acc0 + acc1;
        sync_cube();

        if ty == 0 && row < m {
            let sum = partials[tx]
                + partials[GEMV_NT_STRIDE + tx]
                + partials[2 * GEMV_NT_STRIDE + tx]
                + partials[3 * GEMV_NT_STRIDE + tx]
                + partials[4 * GEMV_NT_STRIDE + tx]
                + partials[5 * GEMV_NT_STRIDE + tx]
                + partials[6 * GEMV_NT_STRIDE + tx]
                + partials[7 * GEMV_NT_STRIDE + tx];
            let yi = y_off + row;
            if comptime!(beta_is_zero) {
                y[yi] = alpha * sum;
            } else {
                y[yi] = alpha * sum + beta * y[yi];
            }
        }
        sync_cube();

        block_row += grid_stride;
    }
}

/// 128-bit vectorized K-sliced `gemv` (NoTrans): each thread loads `Vector<F, N>` rows (4x `f32`
/// or 2x `f64`) with 2x column unrolling, saturating DRAM bandwidth at large `n`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_notrans_vec_kernel<F: Float + CubeElement, N: Size>(
    a: &[Vector<F, N>],
    x: &[F],
    y: &mut [Vector<F, N>],
    alpha: InputScalar,
    beta: InputScalar,
    a_offset_v: u32,
    x_offset: u32,
    y_offset_v: u32,
    m_vecs: u32,
    ncols: u32,
    lda_v: u32,
    #[comptime] rows_vecs: usize,
    #[comptime] kslices: usize,
    #[comptime] smem_stride: usize,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let mv = m_vecs as usize;
    let n = ncols as usize;
    let ldv = lda_v as usize;
    let a_off = a_offset_v as usize;
    let x_off = x_offset as usize;
    let y_off = y_offset_v as usize;

    let mut partials = Shared::<[F]>::new_slice(comptime!(kslices * smem_stride));

    let mut block_rv = (CUBE_POS_X as usize) * rows_vecs;
    let grid_stride = (CUBE_COUNT_X as usize) * rows_vecs;

    while block_rv < mv {
        let rv = block_rv + tx;
        let mut acc0 = Vector::<F, N>::new(F::new(0.0_f32));
        let mut acc1 = Vector::<F, N>::new(F::new(0.0_f32));

        if rv < mv {
            let mut col = ty;
            let mut a_idx = a_off + rv + ty * ldv;
            let col_step = kslices * ldv;
            let col_step2 = 2 * col_step;
            let ks2 = 2 * kslices;
            while col + kslices < n {
                acc0 += a[a_idx] * Vector::<F, N>::new(x[x_off + col]);
                acc1 += a[a_idx + col_step] * Vector::<F, N>::new(x[x_off + col + kslices]);
                a_idx += col_step2;
                col += ks2;
            }
            while col < n {
                acc0 += a[a_idx] * Vector::<F, N>::new(x[x_off + col]);
                a_idx += col_step;
                col += kslices;
            }
        }

        let acc = acc0 + acc1;
        let base_p = ty * smem_stride + tx * N::value();
        #[unroll]
        for k in 0..N::value() {
            partials[base_p + k] = acc.extract(k);
        }
        sync_cube();

        if ty == 0 && rv < mv {
            let mut sum_v = Vector::<F, N>::new(F::new(0.0_f32));
            let row_base = tx * N::value();
            #[unroll]
            for k in 0..N::value() {
                let mut s_val = partials[row_base + k];
                #[unroll]
                for s in 1..kslices {
                    s_val += partials[s * smem_stride + row_base + k];
                }
                sum_v.insert(k, s_val);
            }
            let yi = y_off + rv;
            let a_v = Vector::<F, N>::new(alpha);
            if comptime!(beta_is_zero) {
                y[yi] = a_v * sum_v;
            } else {
                y[yi] = a_v * sum_v + Vector::<F, N>::new(beta) * y[yi];
            }
        }
        sync_cube();

        block_rv += grid_stride;
    }
}

/// 128-bit vectorized multi-column warp `gemv` (Trans): each warp processes 4 adjacent columns
/// simultaneously, loading `x[rv]` once per 4 columns (4x lower L1 LSU pressure, 4x DRAM MLP).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_trans_warp4_vec_kernel<F: Float + CubeElement, N: Size>(
    a: &[Vector<F, N>],
    x: &[Vector<F, N>],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    a_offset_v: u32,
    x_offset_v: u32,
    y_offset: u32,
    m_vecs: u32,
    ncols: u32,
    lda_v: u32,
    #[comptime] warps_per_cta: usize,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let mv = m_vecs as usize;
    let n = ncols as usize;
    let ldv = lda_v as usize;
    let a_off = a_offset_v as usize;
    let x_off = x_offset_v as usize;
    let y_off = y_offset as usize;

    let col0 = ((CUBE_POS_X as usize) * warps_per_cta + warp) * 4;
    if col0 + 3 < n {
        let c0 = a_off + col0 * ldv;
        let c1 = c0 + ldv;
        let c2 = c1 + ldv;
        let c3 = c2 + ldv;
        let mut acc0 = Vector::<F, N>::new(F::new(0.0_f32));
        let mut acc1 = Vector::<F, N>::new(F::new(0.0_f32));
        let mut acc2 = Vector::<F, N>::new(F::new(0.0_f32));
        let mut acc3 = Vector::<F, N>::new(F::new(0.0_f32));
        let mut rv = lane;
        while rv < mv {
            let xv = x[x_off + rv];
            acc0 += a[c0 + rv] * xv;
            acc1 += a[c1 + rv] * xv;
            acc2 += a[c2 + rv] * xv;
            acc3 += a[c3 + rv] * xv;
            rv += 32;
        }
        let mut s0 = F::new(0.0_f32);
        let mut s1 = F::new(0.0_f32);
        let mut s2 = F::new(0.0_f32);
        let mut s3 = F::new(0.0_f32);
        #[unroll]
        for k in 0..N::value() {
            s0 += acc0.extract(k);
            s1 += acc1.extract(k);
            s2 += acc2.extract(k);
            s3 += acc3.extract(k);
        }
        let r0 = plane_sum(s0);
        let r1 = plane_sum(s1);
        let r2 = plane_sum(s2);
        let r3 = plane_sum(s3);
        if lane == 0 {
            let yi = y_off + col0;
            if comptime!(beta_is_zero) {
                y[yi] = alpha * r0;
                y[yi + 1] = alpha * r1;
                y[yi + 2] = alpha * r2;
                y[yi + 3] = alpha * r3;
            } else {
                y[yi] = alpha * r0 + beta * y[yi];
                y[yi + 1] = alpha * r1 + beta * y[yi + 1];
                y[yi + 2] = alpha * r2 + beta * y[yi + 2];
                y[yi + 3] = alpha * r3 + beta * y[yi + 3];
            }
        }
    } else if col0 < n {
        let mut c = col0;
        while c < n {
            let col_base = a_off + c * ldv;
            let mut acc = Vector::<F, N>::new(F::new(0.0_f32));
            let mut rv = lane;
            while rv < mv {
                acc += a[col_base + rv] * x[x_off + rv];
                rv += 32;
            }
            let mut s = F::new(0.0_f32);
            #[unroll]
            for k in 0..N::value() {
                s += acc.extract(k);
            }
            let r = plane_sum(s);
            if lane == 0 {
                let yi = y_off + c;
                if comptime!(beta_is_zero) {
                    y[yi] = alpha * r;
                } else {
                    y[yi] = alpha * r + beta * y[yi];
                }
            }
            c += 1;
        }
    }
}

/// 128-bit vectorized warp-per-column `gemv` (Trans): 8 columns per CTA, zero SMEM, zero
/// `sync_cube()`, 2x unrolled coalesced `Vector<F, N>` dot products with `plane_sum`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_trans_warp_vec_kernel<F: Float + CubeElement, N: Size>(
    a: &[Vector<F, N>],
    x: &[Vector<F, N>],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    a_offset_v: u32,
    x_offset_v: u32,
    y_offset: u32,
    m_vecs: u32,
    ncols: u32,
    lda_v: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let mv = m_vecs as usize;
    let n = ncols as usize;
    let ldv = lda_v as usize;
    let a_off = a_offset_v as usize;
    let x_off = x_offset_v as usize;
    let y_off = y_offset as usize;

    let col = (CUBE_POS_X as usize) * GEMV_T_WARPS + warp;
    if col < n {
        let col_base = a_off + col * ldv;
        let mut acc0 = Vector::<F, N>::new(F::new(0.0_f32));
        let mut acc1 = Vector::<F, N>::new(F::new(0.0_f32));
        let mut rv = lane;
        while rv + 32 < mv {
            acc0 += a[col_base + rv] * x[x_off + rv];
            acc1 += a[col_base + rv + 32] * x[x_off + rv + 32];
            rv += 64;
        }
        while rv < mv {
            acc0 += a[col_base + rv] * x[x_off + rv];
            rv += 32;
        }
        let acc_v = acc0 + acc1;
        let mut acc = F::new(0.0_f32);
        #[unroll]
        for k in 0..N::value() {
            acc += acc_v.extract(k);
        }
        let sum = plane_sum(acc);
        if lane == 0 {
            let yi = y_off + col;
            if comptime!(beta_is_zero) {
                y[yi] = alpha * sum;
            } else {
                y[yi] = alpha * sum + beta * y[yi];
            }
        }
    }
}

/// 128-bit vectorized block-per-column `gemv` (Trans) for tall-skinny matrices and non-plane backends.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_trans_vec_kernel<F: Float + CubeElement, N: Size>(
    a: &[Vector<F, N>],
    x: &[Vector<F, N>],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    a_offset_v: u32,
    x_offset_v: u32,
    y_offset: u32,
    m_vecs: u32,
    ncols: u32,
    lda_v: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let tid = UNIT_POS_X as usize;
    let mv = m_vecs as usize;
    let n = ncols as usize;
    let ldv = lda_v as usize;
    let a_off = a_offset_v as usize;
    let x_off = x_offset_v as usize;
    let y_off = y_offset as usize;

    let mut col = CUBE_POS_X as usize;
    let col_stride = CUBE_COUNT_X as usize;
    let bs2 = 2 * block_size;

    while col < n {
        let col_base = a_off + col * ldv;
        let mut acc0 = Vector::<F, N>::new(F::new(0.0_f32));
        let mut acc1 = Vector::<F, N>::new(F::new(0.0_f32));
        let mut rv = tid;
        while rv + block_size < mv {
            acc0 += a[col_base + rv] * x[x_off + rv];
            acc1 += a[col_base + rv + block_size] * x[x_off + rv + block_size];
            rv += bs2;
        }
        while rv < mv {
            acc0 += a[col_base + rv] * x[x_off + rv];
            rv += block_size;
        }
        let acc_v = acc0 + acc1;
        let mut acc = F::new(0.0_f32);
        #[unroll]
        for k in 0..N::value() {
            acc += acc_v.extract(k);
        }

        let sum = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
        if tid == 0 {
            let yi = y_off + col;
            if comptime!(beta_is_zero) {
                y[yi] = alpha * sum;
            } else {
                y[yi] = alpha * sum + beta * y[yi];
            }
        }

        col += col_stride;
    }
}

/// Higher-occupancy `16 x 16` K-sliced `gemv` (NoTrans) for small/medium row counts (`nrows <= 2048`),
/// doubling workgroup count and K-parallelism on 76-SM GPUs with a single reduction barrier.
#[cube(launch_unchecked)]
fn gemv_notrans_small_kernel<F: Float + CubeElement>(
    a: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    a_offset: u32,
    x_offset: u32,
    y_offset: u32,
    nrows: u32,
    ncols: u32,
    lda: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let m = nrows as usize;
    let n = ncols as usize;
    let ldu = lda as usize;
    let a_off = a_offset as usize;
    let x_off = x_offset as usize;
    let y_off = y_offset as usize;

    let mut partials = Shared::<[F]>::new_slice(GEMV_NT_SM_KSLICES * GEMV_NT_SM_STRIDE);

    let row = (CUBE_POS_X as usize) * GEMV_NT_SM_ROWS + tx;
    let mut acc0 = F::new(0.0_f32);
    let mut acc1 = F::new(0.0_f32);

    if row < m {
        let mut col = ty;
        let mut a_idx = a_off + row + ty * ldu;
        let col_step = GEMV_NT_SM_KSLICES * ldu;
        while col + GEMV_NT_SM_KSLICES < n {
            acc0 += a[a_idx] * x[x_off + col];
            acc1 += a[a_idx + col_step] * x[x_off + col + GEMV_NT_SM_KSLICES];
            a_idx += 2 * col_step;
            col += 2 * GEMV_NT_SM_KSLICES;
        }
        while col < n {
            acc0 += a[a_idx] * x[x_off + col];
            a_idx += col_step;
            col += GEMV_NT_SM_KSLICES;
        }
    }

    partials[ty * GEMV_NT_SM_STRIDE + tx] = acc0 + acc1;
    sync_cube();

    if ty == 0 && row < m {
        let mut sum = partials[tx];
        #[unroll]
        for s in 1..GEMV_NT_SM_KSLICES {
            sum += partials[s * GEMV_NT_SM_STRIDE + tx];
        }
        let yi = y_off + row;
        if comptime!(beta_is_zero) {
            y[yi] = alpha * sum;
        } else {
            y[yi] = alpha * sum + beta * y[yi];
        }
    }
}

/// Scalar 4-column-per-warp `gemv` (Trans) for 32-lane plane backends when matrix stride/offset
/// is not 128-bit aligned (e.g., odd `lda` in supernodal Cholesky): reuses `x[row]` 4x in
/// registers across 4 columns with 4 independent FMA accumulators and zero shared memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemv_trans_warp4_kernel<F: Float + CubeElement>(
    a: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    a_offset: u32,
    x_offset: u32,
    y_offset: u32,
    nrows: u32,
    ncols: u32,
    lda: u32,
    #[comptime] warps_per_cta: usize,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let m = nrows as usize;
    let n = ncols as usize;
    let ldu = lda as usize;
    let a_off = a_offset as usize;
    let x_off = x_offset as usize;
    let y_off = y_offset as usize;

    let col0 = ((CUBE_POS_X as usize) * warps_per_cta + warp) * 4;
    if col0 + 4 <= n {
        let b0 = a_off + col0 * ldu;
        let b1 = b0 + ldu;
        let b2 = b1 + ldu;
        let b3 = b2 + ldu;
        let mut acc0 = F::new(0.0_f32);
        let mut acc1 = F::new(0.0_f32);
        let mut acc2 = F::new(0.0_f32);
        let mut acc3 = F::new(0.0_f32);
        let mut row = lane;
        while row < m {
            let xr = x[x_off + row];
            acc0 += a[b0 + row] * xr;
            acc1 += a[b1 + row] * xr;
            acc2 += a[b2 + row] * xr;
            acc3 += a[b3 + row] * xr;
            row += 32;
        }
        let r0 = plane_sum(acc0);
        let r1 = plane_sum(acc1);
        let r2 = plane_sum(acc2);
        let r3 = plane_sum(acc3);
        if lane == 0 {
            let yi = y_off + col0;
            if comptime!(beta_is_zero) {
                y[yi] = alpha * r0;
                y[yi + 1] = alpha * r1;
                y[yi + 2] = alpha * r2;
                y[yi + 3] = alpha * r3;
            } else {
                y[yi] = alpha * r0 + beta * y[yi];
                y[yi + 1] = alpha * r1 + beta * y[yi + 1];
                y[yi + 2] = alpha * r2 + beta * y[yi + 2];
                y[yi + 3] = alpha * r3 + beta * y[yi + 3];
            }
        }
    } else if col0 < n {
        let mut c = col0;
        while c < n {
            let col_base = a_off + c * ldu;
            let mut acc0 = F::new(0.0_f32);
            let mut acc1 = F::new(0.0_f32);
            let mut row = lane;
            while row + 32 < m {
                acc0 += a[col_base + row] * x[x_off + row];
                acc1 += a[col_base + row + 32] * x[x_off + row + 32];
                row += 64;
            }
            while row < m {
                acc0 += a[col_base + row] * x[x_off + row];
                row += 32;
            }
            let r = plane_sum(acc0 + acc1);
            if lane == 0 {
                let yi = y_off + c;
                if comptime!(beta_is_zero) {
                    y[yi] = alpha * r;
                } else {
                    y[yi] = alpha * r + beta * y[yi];
                }
            }
            c += 1;
        }
    }
}

/// Warp-per-column `gemv` (Trans) for 32-lane plane backends: 8 columns per 256-thread workgroup,
/// zero shared memory, zero `sync_cube()` barriers, and 2x unrolled coalesced column dot products.
#[cube(launch_unchecked)]
fn gemv_trans_warp_kernel<F: Float + CubeElement>(
    a: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    a_offset: u32,
    x_offset: u32,
    y_offset: u32,
    nrows: u32,
    ncols: u32,
    lda: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let m = nrows as usize;
    let n = ncols as usize;
    let ldu = lda as usize;
    let a_off = a_offset as usize;
    let x_off = x_offset as usize;
    let y_off = y_offset as usize;

    let col = (CUBE_POS_X as usize) * GEMV_T_WARPS + warp;
    if col < n {
        let col_base = a_off + col * ldu;
        let mut acc0 = F::new(0.0_f32);
        let mut acc1 = F::new(0.0_f32);
        let mut row = lane;
        while row + 32 < m {
            acc0 += a[col_base + row] * x[x_off + row];
            acc1 += a[col_base + row + 32] * x[x_off + row + 32];
            row += 64;
        }
        while row < m {
            acc0 += a[col_base + row] * x[x_off + row];
            row += 32;
        }
        let sum = plane_sum(acc0 + acc1);
        if lane == 0 {
            let yi = y_off + col;
            if comptime!(beta_is_zero) {
                y[yi] = alpha * sum;
            } else {
                y[yi] = alpha * sum + beta * y[yi];
            }
        }
    }
}

#[cube(launch_unchecked)]
fn gemv_trans_kernel<F: Float + CubeElement>(
    a: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    a_offset: u32,
    x_offset: u32,
    y_offset: u32,
    nrows: u32,
    ncols: u32,
    lda: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let tid = UNIT_POS_X as usize;
    let m = nrows as usize;
    let n = ncols as usize;
    let ldu = lda as usize;
    let a_off = a_offset as usize;
    let x_off = x_offset as usize;
    let y_off = y_offset as usize;

    let mut col = CUBE_POS_X as usize;
    let col_stride = CUBE_COUNT_X as usize;

    while col < n {
        let col_base = a_off + col * ldu;
        let mut acc = F::new(0.0_f32);
        let mut row = tid;
        while row < m {
            acc += a[col_base + row] * x[x_off + row];
            row += block_size;
        }

        let sum = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
        if tid == 0 {
            let yi = y_off + col;
            if comptime!(beta_is_zero) {
                y[yi] = alpha * sum;
            } else {
                y[yi] = alpha * sum + beta * y[yi];
            }
        }

        col += col_stride;
    }
}

/// Warp-accelerated fused triangular block solve for `n <= max_block` on 32-lane plane
/// backends (CUDA and Vulkan SPIR-V). Each 32x32 diagonal mini-panel is loaded cooperatively into
/// padded shared memory `sa` with parallel pre-inverted diagonals hoisted into registers, then
/// solved by warp 0 in 32 register-resident `plane_shuffle` steps, while all 8 warps (256 threads)
/// cooperatively perform the intra-panel K-sliced updates.
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_div_ceil
)]
fn trsv_fused_panel_kernel<F: Float>(
    a: &[F],
    x: &mut [F],
    a_offset: u32,
    x_offset: u32,
    n_u32: u32,
    lda: u32,
    #[comptime] max_block: usize,
    #[comptime] block_size: usize,
    #[comptime] num_warps: usize,
    #[comptime] is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
) {
    let tid = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let warp_id = (UNIT_POS_X / PLANE_DIM) as usize;
    let n = n_u32 as usize;
    let ldu = lda as usize;
    let a_off = a_offset as usize;
    let x_off = x_offset as usize;

    let mut sx = Shared::<[F]>::new_slice(max_block);
    let mut sa = Shared::<[F]>::new_slice(TRSV_PANEL * TRSV_SMEM_STRIDE);

    let mut idx = tid;
    while idx < n {
        sx[idx] = x[x_off + idx];
        idx += block_size;
    }
    sync_cube();

    if comptime!(is_lower) {
        // op(A) is lower triangular -> forward sweep over 32-wide panels (L NoTrans or U Trans).
        let mut c0 = 0usize;
        while c0 < n {
            let rem = n - c0;
            let mut jb = rem;
            if jb > TRSV_PANEL {
                jb = TRSV_PANEL;
            }

            // For U^T * x = b, apply prior solved x[0..c0] to sx[c0..c0+jb] before diagonal solve
            // (2- or 4-column multi-accumulator warp updates reusing sx[r] in registers).
            if comptime!(is_trans) {
                if c0 > 0 {
                    let jb_rem_start = if comptime!(num_warps >= 16) {
                        let jb2 = jb - (jb & 1usize);
                        let mut k = warp_id * 2;
                        while k < jb2 {
                            let col0 = c0 + k;
                            let b0 = a_off + col0 * ldu;
                            let b1 = b0 + ldu;
                            let mut acc0 = F::new(0.0_f32);
                            let mut acc1 = F::new(0.0_f32);
                            let mut r = lane;
                            while r < c0 {
                                let xr = sx[r];
                                acc0 += a[b0 + r] * xr;
                                acc1 += a[b1 + r] * xr;
                                r += 32;
                            }
                            let d0 = plane_sum(acc0);
                            let d1 = plane_sum(acc1);
                            if lane == 0 {
                                sx[col0] -= d0;
                                sx[col0 + 1] -= d1;
                            }
                            k += num_warps * 2;
                        }
                        jb2
                    } else {
                        let jb4 = jb - (jb & 3usize);
                        let mut k = warp_id * 4;
                        while k < jb4 {
                            let col0 = c0 + k;
                            let b0 = a_off + col0 * ldu;
                            let b1 = b0 + ldu;
                            let b2 = b1 + ldu;
                            let b3 = b2 + ldu;
                            let mut acc0 = F::new(0.0_f32);
                            let mut acc1 = F::new(0.0_f32);
                            let mut acc2 = F::new(0.0_f32);
                            let mut acc3 = F::new(0.0_f32);
                            let mut r = lane;
                            while r < c0 {
                                let xr = sx[r];
                                acc0 += a[b0 + r] * xr;
                                acc1 += a[b1 + r] * xr;
                                acc2 += a[b2 + r] * xr;
                                acc3 += a[b3 + r] * xr;
                                r += 32;
                            }
                            let d0 = plane_sum(acc0);
                            let d1 = plane_sum(acc1);
                            let d2 = plane_sum(acc2);
                            let d3 = plane_sum(acc3);
                            if lane == 0 {
                                sx[col0] -= d0;
                                sx[col0 + 1] -= d1;
                                sx[col0 + 2] -= d2;
                                sx[col0 + 3] -= d3;
                            }
                            k += num_warps * 4;
                        }
                        jb4
                    };
                    let mut kr = jb_rem_start + warp_id;
                    while kr < jb {
                        let col = c0 + kr;
                        let col_base = a_off + col * ldu;
                        let mut acc0 = F::new(0.0_f32);
                        let mut acc1 = F::new(0.0_f32);
                        let mut r = lane;
                        while r + 32 < c0 {
                            acc0 += a[col_base + r] * sx[r];
                            acc1 += a[col_base + r + 32] * sx[r + 32];
                            r += 64;
                        }
                        while r < c0 {
                            acc0 += a[col_base + r] * sx[r];
                            r += 32;
                        }
                        let dot = plane_sum(acc0 + acc1);
                        if lane == 0 {
                            sx[col] -= dot;
                        }
                        kr += num_warps;
                    }
                }
            }

            // Cooperatively load only the active triangle of op(A_panel)[r, c] into sa[c * stride + r].
            // Disjoint from sx, so one sync_cube() synchronizes both prior sx updates and sa.
            if comptime!(!is_trans) {
                if lane < jb {
                    let mut c = warp_id;
                    while c <= lane {
                        sa[c * TRSV_SMEM_STRIDE + lane] = a[a_off + (c0 + lane) + (c0 + c) * ldu];
                        c += num_warps;
                    }
                }
            } else if lane < jb {
                let mut r = warp_id;
                while r < jb {
                    if lane <= r {
                        sa[lane * TRSV_SMEM_STRIDE + r] = a[a_off + (c0 + lane) + (c0 + r) * ldu];
                    }
                    r += num_warps;
                }
            }
            sync_cube();

            // Warp 0 computes all 32 diagonal reciprocals in 1 parallel division and solves panel.
            if warp_id == 0 {
                let mut xi = if lane < jb {
                    sx[c0 + lane]
                } else {
                    F::new(0.0_f32)
                };
                let inv_d = if comptime!(!is_unit) {
                    if lane < jb {
                        let d = sa[lane * TRSV_SMEM_STRIDE + lane];
                        if d != F::new(0.0_f32) {
                            F::new(1.0_f32) / d
                        } else {
                            F::new(0.0_f32)
                        }
                    } else {
                        F::new(1.0_f32)
                    }
                } else {
                    F::new(1.0_f32)
                };
                let mut k = 0usize;
                while k < jb {
                    if comptime!(!is_unit) {
                        if lane == k {
                            xi *= inv_d;
                        }
                    }
                    let xk = plane_shuffle(xi, k as u32);
                    if lane > k && lane < jb {
                        xi -= sa[k * TRSV_SMEM_STRIDE + lane] * xk;
                    }
                    k += 1;
                }
                if lane < jb {
                    sx[c0 + lane] = xi;
                }
            }
            sync_cube();

            // For L * x = b, update remaining rows sx[c0+jb..n] with 4 independent accumulators.
            // Next panel's sa load is disjoint from sx, synced by next panel's post-sa sync_cube().
            if comptime!(!is_trans) {
                let mut r = c0 + jb + tid;
                while r < n {
                    let base = a_off + r + c0 * ldu;
                    if jb == TRSV_PANEL {
                        let mut a0 = F::new(0.0_f32);
                        let mut a1 = F::new(0.0_f32);
                        let mut a2 = F::new(0.0_f32);
                        let mut a3 = F::new(0.0_f32);
                        #[unroll]
                        for j in 0..8usize {
                            let k = j * 4;
                            a0 += a[base + k * ldu] * sx[c0 + k];
                            a1 += a[base + (k + 1) * ldu] * sx[c0 + k + 1];
                            a2 += a[base + (k + 2) * ldu] * sx[c0 + k + 2];
                            a3 += a[base + (k + 3) * ldu] * sx[c0 + k + 3];
                        }
                        sx[r] -= (a0 + a1) + (a2 + a3);
                    } else {
                        let mut acc = sx[r];
                        let mut k = 0usize;
                        while k < jb {
                            acc -= a[base + k * ldu] * sx[c0 + k];
                            k += 1;
                        }
                        sx[r] = acc;
                    }
                    r += block_size;
                }
            }

            c0 += jb;
        }
    } else {
        // op(A) is upper triangular -> backward sweep over 32-wide panels (U NoTrans or L Trans).
        let num_panels = (n + TRSV_PANEL - 1) / TRSV_PANEL;
        let mut p_step = 0usize;
        while p_step < num_panels {
            let p = num_panels - 1 - p_step;
            let c0 = p * TRSV_PANEL;
            let rem = n - c0;
            let mut jb = rem;
            if jb > TRSV_PANEL {
                jb = TRSV_PANEL;
            }

            // For L^T * x = b, apply already-solved x[c0+jb..n] to sx[c0..c0+jb].
            // Whenever c0 + jb < n, jb == TRSV_PANEL == 32; accumulate 2 or 4 cols/warp in 1 pass.
            if comptime!(is_trans) {
                let tail_start = c0 + jb;
                if tail_start < n {
                    if comptime!(num_warps >= 16) {
                        let mut k = warp_id * 2;
                        while k < TRSV_PANEL {
                            let col0 = c0 + k;
                            let b0 = a_off + col0 * ldu;
                            let b1 = b0 + ldu;
                            let mut acc0 = F::new(0.0_f32);
                            let mut acc1 = F::new(0.0_f32);
                            let mut r = tail_start + lane;
                            while r < n {
                                let xr = sx[r];
                                acc0 += a[b0 + r] * xr;
                                acc1 += a[b1 + r] * xr;
                                r += 32;
                            }
                            let d0 = plane_sum(acc0);
                            let d1 = plane_sum(acc1);
                            if lane == 0 {
                                sx[col0] -= d0;
                                sx[col0 + 1] -= d1;
                            }
                            k += num_warps * 2;
                        }
                    } else {
                        let mut k = warp_id * 4;
                        while k < TRSV_PANEL {
                            let col0 = c0 + k;
                            let b0 = a_off + col0 * ldu;
                            let b1 = b0 + ldu;
                            let b2 = b1 + ldu;
                            let b3 = b2 + ldu;
                            let mut acc0 = F::new(0.0_f32);
                            let mut acc1 = F::new(0.0_f32);
                            let mut acc2 = F::new(0.0_f32);
                            let mut acc3 = F::new(0.0_f32);
                            let mut r = tail_start + lane;
                            while r < n {
                                let xr = sx[r];
                                acc0 += a[b0 + r] * xr;
                                acc1 += a[b1 + r] * xr;
                                acc2 += a[b2 + r] * xr;
                                acc3 += a[b3 + r] * xr;
                                r += 32;
                            }
                            let d0 = plane_sum(acc0);
                            let d1 = plane_sum(acc1);
                            let d2 = plane_sum(acc2);
                            let d3 = plane_sum(acc3);
                            if lane == 0 {
                                sx[col0] -= d0;
                                sx[col0 + 1] -= d1;
                                sx[col0 + 2] -= d2;
                                sx[col0 + 3] -= d3;
                            }
                            k += num_warps * 4;
                        }
                    }
                }
            }

            // Cooperatively load only the active triangle of op(A_panel)[r, c] into sa[c * stride + r].
            // Disjoint from sx, so one sync_cube() synchronizes both prior sx updates and sa.
            if comptime!(!is_trans) {
                if lane < jb {
                    let mut c = warp_id;
                    while c < jb {
                        if lane <= c {
                            sa[c * TRSV_SMEM_STRIDE + lane] =
                                a[a_off + (c0 + lane) + (c0 + c) * ldu];
                        }
                        c += num_warps;
                    }
                }
            } else if lane < jb {
                let mut r = warp_id;
                while r <= lane {
                    sa[lane * TRSV_SMEM_STRIDE + r] = a[a_off + (c0 + lane) + (c0 + r) * ldu];
                    r += num_warps;
                }
            }
            sync_cube();

            // Warp 0 computes all 32 diagonal reciprocals in 1 parallel division and solves panel.
            if warp_id == 0 {
                let mut xi = if lane < jb {
                    sx[c0 + lane]
                } else {
                    F::new(0.0_f32)
                };
                let inv_d = if comptime!(!is_unit) {
                    if lane < jb {
                        let d = sa[lane * TRSV_SMEM_STRIDE + lane];
                        if d != F::new(0.0_f32) {
                            F::new(1.0_f32) / d
                        } else {
                            F::new(0.0_f32)
                        }
                    } else {
                        F::new(1.0_f32)
                    }
                } else {
                    F::new(1.0_f32)
                };
                let mut step = 0usize;
                while step < jb {
                    let k = jb - 1 - step;
                    if comptime!(!is_unit) {
                        if lane == k {
                            xi *= inv_d;
                        }
                    }
                    let xk = plane_shuffle(xi, k as u32);
                    if lane < k {
                        xi -= sa[k * TRSV_SMEM_STRIDE + lane] * xk;
                    }
                    step += 1;
                }
                if lane < jb {
                    sx[c0 + lane] = xi;
                }
            }
            sync_cube();

            // For U * x = b, update remaining rows sx[0..c0] with 4 independent accumulators.
            // Next panel's sa load is disjoint from sx, synced by next panel's post-sa sync_cube().
            if comptime!(!is_trans) {
                let mut r = tid;
                while r < c0 {
                    let base = a_off + r + c0 * ldu;
                    if jb == TRSV_PANEL {
                        let mut a0 = F::new(0.0_f32);
                        let mut a1 = F::new(0.0_f32);
                        let mut a2 = F::new(0.0_f32);
                        let mut a3 = F::new(0.0_f32);
                        #[unroll]
                        for j in 0..8usize {
                            let k = j * 4;
                            a0 += a[base + k * ldu] * sx[c0 + k];
                            a1 += a[base + (k + 1) * ldu] * sx[c0 + k + 1];
                            a2 += a[base + (k + 2) * ldu] * sx[c0 + k + 2];
                            a3 += a[base + (k + 3) * ldu] * sx[c0 + k + 3];
                        }
                        sx[r] -= (a0 + a1) + (a2 + a3);
                    } else {
                        let mut acc = sx[r];
                        let mut k = 0usize;
                        while k < jb {
                            acc -= a[base + k * ldu] * sx[c0 + k];
                            k += 1;
                        }
                        sx[r] = acc;
                    }
                    r += block_size;
                }
            }

            p_step += 1;
        }
    }

    let mut out_i = tid;
    while out_i < n {
        x[x_off + out_i] = sx[out_i];
        out_i += block_size;
    }
}

/// 128-bit vectorized (`Vector<F, N>`, `4x f32` or `2x f64`) warp-accelerated fused triangular
/// block solve for aligned panels (`a_offset`, `lda`, `n` multiples of `N`).
///
/// Compared to scalar `trsv_fused_panel_kernel`:
/// - `NoTrans` intra-panel updates load `Vector<F, N>` rows per column (`N`x fewer LDG and SMEM
///   `sx` reads).
/// - `Trans` intra-panel updates process 4 columns simultaneously per warp with `Vector<F, N>`
///   loads, reusing `sx[r..r+N]` in registers across 4 columns (`4x` lower SMEM pressure and
///   `4x` higher memory-level parallelism).
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_div_ceil
)]
fn trsv_fused_panel_vec_kernel<F: Float + CubeElement, N: Size>(
    a: &[Vector<F, N>],
    x: &mut [F],
    a_offset_v: u32,
    x_offset: u32,
    n_u32: u32,
    lda_v: u32,
    #[comptime] max_block: usize,
    #[comptime] block_size: usize,
    #[comptime] num_warps: usize,
    #[comptime] is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
) {
    let tid = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let warp_id = (UNIT_POS_X / PLANE_DIM) as usize;
    let n = n_u32 as usize;
    let n_v = n / N::value();
    let ldv = lda_v as usize;
    let a_off_v = a_offset_v as usize;
    let x_off = x_offset as usize;
    let zero_v = Vector::<F, N>::new(F::new(0.0_f32));

    let mut sx = Shared::<[F]>::new_slice(max_block);
    let mut sa = Shared::<[F]>::new_slice(TRSV_PANEL * TRSV_SMEM_STRIDE);

    let mut idx = tid;
    while idx < n {
        sx[idx] = x[x_off + idx];
        idx += block_size;
    }
    sync_cube();

    if comptime!(is_lower) {
        let mut c0 = 0usize;
        while c0 < n {
            let rem = n - c0;
            let mut jb = rem;
            if jb > TRSV_PANEL {
                jb = TRSV_PANEL;
            }
            let c0_v = c0 / N::value();
            let jb_v = jb / N::value();

            // U^T * x = b: 2- or 4-column vectorized warp updates against sx[0..c0] using all warps.
            if comptime!(is_trans) {
                if c0_v > 0 {
                    let jb_rem_start = if comptime!(num_warps >= 16) {
                        let jb2 = jb - (jb & 1usize);
                        let mut k = warp_id * 2;
                        while k < jb2 {
                            let col0 = c0 + k;
                            let b0 = a_off_v + col0 * ldv;
                            let b1 = b0 + ldv;
                            let mut acc0 = zero_v;
                            let mut acc1 = zero_v;
                            let mut rv = lane;
                            while rv < c0_v {
                                let r0 = rv * N::value();
                                let mut xv = Vector::<F, N>::empty();
                                #[unroll]
                                for i in 0..N::value() {
                                    xv.insert(i, sx[r0 + i]);
                                }
                                acc0 += a[b0 + rv] * xv;
                                acc1 += a[b1 + rv] * xv;
                                rv += 32;
                            }
                            let mut s0 = F::new(0.0_f32);
                            let mut s1 = F::new(0.0_f32);
                            #[unroll]
                            for i in 0..N::value() {
                                s0 += acc0.extract(i);
                                s1 += acc1.extract(i);
                            }
                            let d0 = plane_sum(s0);
                            let d1 = plane_sum(s1);
                            if lane == 0 {
                                sx[col0] -= d0;
                                sx[col0 + 1] -= d1;
                            }
                            k += num_warps * 2;
                        }
                        jb2
                    } else {
                        let jb4 = jb - (jb & 3usize);
                        let mut k = warp_id * 4;
                        while k < jb4 {
                            let col0 = c0 + k;
                            let b0 = a_off_v + col0 * ldv;
                            let b1 = b0 + ldv;
                            let b2 = b1 + ldv;
                            let b3 = b2 + ldv;
                            let mut acc0 = zero_v;
                            let mut acc1 = zero_v;
                            let mut acc2 = zero_v;
                            let mut acc3 = zero_v;
                            let mut rv = lane;
                            while rv < c0_v {
                                let r0 = rv * N::value();
                                let mut xv = Vector::<F, N>::empty();
                                #[unroll]
                                for i in 0..N::value() {
                                    xv.insert(i, sx[r0 + i]);
                                }
                                acc0 += a[b0 + rv] * xv;
                                acc1 += a[b1 + rv] * xv;
                                acc2 += a[b2 + rv] * xv;
                                acc3 += a[b3 + rv] * xv;
                                rv += 32;
                            }
                            let mut s0 = F::new(0.0_f32);
                            let mut s1 = F::new(0.0_f32);
                            let mut s2 = F::new(0.0_f32);
                            let mut s3 = F::new(0.0_f32);
                            #[unroll]
                            for i in 0..N::value() {
                                s0 += acc0.extract(i);
                                s1 += acc1.extract(i);
                                s2 += acc2.extract(i);
                                s3 += acc3.extract(i);
                            }
                            let d0 = plane_sum(s0);
                            let d1 = plane_sum(s1);
                            let d2 = plane_sum(s2);
                            let d3 = plane_sum(s3);
                            if lane == 0 {
                                sx[col0] -= d0;
                                sx[col0 + 1] -= d1;
                                sx[col0 + 2] -= d2;
                                sx[col0 + 3] -= d3;
                            }
                            k += num_warps * 4;
                        }
                        jb4
                    };
                    let mut kr = jb_rem_start + warp_id;
                    while kr < jb {
                        let col = c0 + kr;
                        let col_base = a_off_v + col * ldv;
                        let mut acc = zero_v;
                        let mut rv = lane;
                        while rv < c0_v {
                            let r0 = rv * N::value();
                            let mut xv = Vector::<F, N>::empty();
                            #[unroll]
                            for i in 0..N::value() {
                                xv.insert(i, sx[r0 + i]);
                            }
                            acc += a[col_base + rv] * xv;
                            rv += 32;
                        }
                        let mut s = F::new(0.0_f32);
                        #[unroll]
                        for i in 0..N::value() {
                            s += acc.extract(i);
                        }
                        let dot = plane_sum(s);
                        if lane == 0 {
                            sx[col] -= dot;
                        }
                        kr += num_warps;
                    }
                    sync_cube();
                }
            }

            // Cooperatively load jb x jb diagonal block via Vector<F, N>.
            if lane < jb_v {
                let r_off = lane * N::value();
                if comptime!(!is_trans) {
                    let mut c = warp_id;
                    while c < jb {
                        let v = a[a_off_v + (c0_v + lane) + (c0 + c) * ldv];
                        let dst = c * TRSV_SMEM_STRIDE + r_off;
                        #[unroll]
                        for i in 0..N::value() {
                            sa[dst + i] = v.extract(i);
                        }
                        c += num_warps;
                    }
                } else {
                    let mut r = warp_id;
                    while r < jb {
                        let v = a[a_off_v + (c0_v + lane) + (c0 + r) * ldv];
                        #[unroll]
                        for i in 0..N::value() {
                            sa[(r_off + i) * TRSV_SMEM_STRIDE + r] = v.extract(i);
                        }
                        r += num_warps;
                    }
                }
            }
            sync_cube();

            // Warp 0 register-resident diagonal solve.
            if warp_id == 0 {
                let mut xi = if lane < jb {
                    sx[c0 + lane]
                } else {
                    F::new(0.0_f32)
                };
                let inv_d = if comptime!(!is_unit) {
                    if lane < jb {
                        let d = sa[lane * TRSV_SMEM_STRIDE + lane];
                        if d != F::new(0.0_f32) {
                            F::new(1.0_f32) / d
                        } else {
                            F::new(0.0_f32)
                        }
                    } else {
                        F::new(1.0_f32)
                    }
                } else {
                    F::new(1.0_f32)
                };
                let mut k = 0usize;
                while k < jb {
                    if comptime!(!is_unit) {
                        if lane == k {
                            xi *= inv_d;
                        }
                    }
                    let xk = plane_shuffle(xi, k as u32);
                    if lane > k && lane < jb {
                        xi -= sa[k * TRSV_SMEM_STRIDE + lane] * xk;
                    }
                    k += 1;
                }
                if lane < jb {
                    sx[c0 + lane] = xi;
                }
            }
            sync_cube();

            // L * x = b: 128-bit vectorized trailing row update (N rows/thread).
            if comptime!(!is_trans) {
                let mut rv = c0_v + jb_v + tid;
                while rv < n_v {
                    let r0 = rv * N::value();
                    let mut acc = Vector::<F, N>::empty();
                    #[unroll]
                    for i in 0..N::value() {
                        acc.insert(i, sx[r0 + i]);
                    }
                    let base_v = a_off_v + rv + c0 * ldv;
                    if jb == TRSV_PANEL {
                        #[unroll]
                        for k in 0..TRSV_PANEL {
                            acc -= a[base_v + k * ldv] * Vector::<F, N>::new(sx[c0 + k]);
                        }
                    } else {
                        let mut k = 0usize;
                        while k < jb {
                            acc -= a[base_v + k * ldv] * Vector::<F, N>::new(sx[c0 + k]);
                            k += 1;
                        }
                    }
                    #[unroll]
                    for i in 0..N::value() {
                        sx[r0 + i] = acc.extract(i);
                    }
                    rv += block_size;
                }
                sync_cube();
            }

            c0 += jb;
        }
    } else {
        let num_panels = (n + TRSV_PANEL - 1) / TRSV_PANEL;
        let mut p_step = 0usize;
        while p_step < num_panels {
            let p = num_panels - 1 - p_step;
            let c0 = p * TRSV_PANEL;
            let rem = n - c0;
            let mut jb = rem;
            if jb > TRSV_PANEL {
                jb = TRSV_PANEL;
            }
            let c0_v = c0 / N::value();
            let jb_v = jb / N::value();

            // L^T * x = b: 2- or 4-column vectorized warp updates against sx[c0+jb..n] using all warps.
            if comptime!(is_trans) {
                if c0_v + jb_v < n_v {
                    let rv_start = c0_v + jb_v;
                    let jb_rem_start = if comptime!(num_warps >= 16) {
                        let jb2 = jb - (jb & 1usize);
                        let mut k = warp_id * 2;
                        while k < jb2 {
                            let col0 = c0 + k;
                            let b0 = a_off_v + col0 * ldv;
                            let b1 = b0 + ldv;
                            let mut acc0 = zero_v;
                            let mut acc1 = zero_v;
                            let mut rv = rv_start + lane;
                            while rv < n_v {
                                let r0 = rv * N::value();
                                let mut xv = Vector::<F, N>::empty();
                                #[unroll]
                                for i in 0..N::value() {
                                    xv.insert(i, sx[r0 + i]);
                                }
                                acc0 += a[b0 + rv] * xv;
                                acc1 += a[b1 + rv] * xv;
                                rv += 32;
                            }
                            let mut s0 = F::new(0.0_f32);
                            let mut s1 = F::new(0.0_f32);
                            #[unroll]
                            for i in 0..N::value() {
                                s0 += acc0.extract(i);
                                s1 += acc1.extract(i);
                            }
                            let d0 = plane_sum(s0);
                            let d1 = plane_sum(s1);
                            if lane == 0 {
                                sx[col0] -= d0;
                                sx[col0 + 1] -= d1;
                            }
                            k += num_warps * 2;
                        }
                        jb2
                    } else {
                        let jb4 = jb - (jb & 3usize);
                        let mut k = warp_id * 4;
                        while k < jb4 {
                            let col0 = c0 + k;
                            let b0 = a_off_v + col0 * ldv;
                            let b1 = b0 + ldv;
                            let b2 = b1 + ldv;
                            let b3 = b2 + ldv;
                            let mut acc0 = zero_v;
                            let mut acc1 = zero_v;
                            let mut acc2 = zero_v;
                            let mut acc3 = zero_v;
                            let mut rv = rv_start + lane;
                            while rv < n_v {
                                let r0 = rv * N::value();
                                let mut xv = Vector::<F, N>::empty();
                                #[unroll]
                                for i in 0..N::value() {
                                    xv.insert(i, sx[r0 + i]);
                                }
                                acc0 += a[b0 + rv] * xv;
                                acc1 += a[b1 + rv] * xv;
                                acc2 += a[b2 + rv] * xv;
                                acc3 += a[b3 + rv] * xv;
                                rv += 32;
                            }
                            let mut s0 = F::new(0.0_f32);
                            let mut s1 = F::new(0.0_f32);
                            let mut s2 = F::new(0.0_f32);
                            let mut s3 = F::new(0.0_f32);
                            #[unroll]
                            for i in 0..N::value() {
                                s0 += acc0.extract(i);
                                s1 += acc1.extract(i);
                                s2 += acc2.extract(i);
                                s3 += acc3.extract(i);
                            }
                            let d0 = plane_sum(s0);
                            let d1 = plane_sum(s1);
                            let d2 = plane_sum(s2);
                            let d3 = plane_sum(s3);
                            if lane == 0 {
                                sx[col0] -= d0;
                                sx[col0 + 1] -= d1;
                                sx[col0 + 2] -= d2;
                                sx[col0 + 3] -= d3;
                            }
                            k += num_warps * 4;
                        }
                        jb4
                    };
                    let mut kr = jb_rem_start + warp_id;
                    while kr < jb {
                        let col = c0 + kr;
                        let col_base = a_off_v + col * ldv;
                        let mut acc = zero_v;
                        let mut rv = rv_start + lane;
                        while rv < n_v {
                            let r0 = rv * N::value();
                            let mut xv = Vector::<F, N>::empty();
                            #[unroll]
                            for i in 0..N::value() {
                                xv.insert(i, sx[r0 + i]);
                            }
                            acc += a[col_base + rv] * xv;
                            rv += 32;
                        }
                        let mut s = F::new(0.0_f32);
                        #[unroll]
                        for i in 0..N::value() {
                            s += acc.extract(i);
                        }
                        let dot = plane_sum(s);
                        if lane == 0 {
                            sx[col] -= dot;
                        }
                        kr += num_warps;
                    }
                    sync_cube();
                }
            }

            // Cooperatively load jb x jb diagonal block via Vector<F, N>.
            if lane < jb_v {
                let r_off = lane * N::value();
                if comptime!(!is_trans) {
                    let mut c = warp_id;
                    while c < jb {
                        let v = a[a_off_v + (c0_v + lane) + (c0 + c) * ldv];
                        let dst = c * TRSV_SMEM_STRIDE + r_off;
                        #[unroll]
                        for i in 0..N::value() {
                            sa[dst + i] = v.extract(i);
                        }
                        c += num_warps;
                    }
                } else {
                    let mut r = warp_id;
                    while r < jb {
                        let v = a[a_off_v + (c0_v + lane) + (c0 + r) * ldv];
                        #[unroll]
                        for i in 0..N::value() {
                            sa[(r_off + i) * TRSV_SMEM_STRIDE + r] = v.extract(i);
                        }
                        r += num_warps;
                    }
                }
            }
            sync_cube();

            // Warp 0 register-resident backward diagonal solve.
            if warp_id == 0 {
                let mut xi = if lane < jb {
                    sx[c0 + lane]
                } else {
                    F::new(0.0_f32)
                };
                let inv_d = if comptime!(!is_unit) {
                    if lane < jb {
                        let d = sa[lane * TRSV_SMEM_STRIDE + lane];
                        if d != F::new(0.0_f32) {
                            F::new(1.0_f32) / d
                        } else {
                            F::new(0.0_f32)
                        }
                    } else {
                        F::new(1.0_f32)
                    }
                } else {
                    F::new(1.0_f32)
                };
                let mut step = 0usize;
                while step < jb {
                    let k = jb - 1 - step;
                    if comptime!(!is_unit) {
                        if lane == k {
                            xi *= inv_d;
                        }
                    }
                    let xk = plane_shuffle(xi, k as u32);
                    if lane < k {
                        xi -= sa[k * TRSV_SMEM_STRIDE + lane] * xk;
                    }
                    step += 1;
                }
                if lane < jb {
                    sx[c0 + lane] = xi;
                }
            }
            sync_cube();

            // U * x = b: 128-bit vectorized trailing row update (N rows/thread).
            if comptime!(!is_trans) {
                let mut rv = tid;
                while rv < c0_v {
                    let r0 = rv * N::value();
                    let mut acc = Vector::<F, N>::empty();
                    #[unroll]
                    for i in 0..N::value() {
                        acc.insert(i, sx[r0 + i]);
                    }
                    let base_v = a_off_v + rv + c0 * ldv;
                    if jb == TRSV_PANEL {
                        #[unroll]
                        for k in 0..TRSV_PANEL {
                            acc -= a[base_v + k * ldv] * Vector::<F, N>::new(sx[c0 + k]);
                        }
                    } else {
                        let mut k = 0usize;
                        while k < jb {
                            acc -= a[base_v + k * ldv] * Vector::<F, N>::new(sx[c0 + k]);
                            k += 1;
                        }
                    }
                    #[unroll]
                    for i in 0..N::value() {
                        sx[r0 + i] = acc.extract(i);
                    }
                    rv += block_size;
                }
                sync_cube();
            }

            p_step += 1;
        }
    }

    let mut out_i = tid;
    while out_i < n {
        x[x_off + out_i] = sx[out_i];
        out_i += block_size;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn trsv_block_kernel<F: Float>(
    a: &[F],
    x: &mut [F],
    a_offset: u32,
    x_offset: u32,
    jb: u32,
    lda: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
) {
    let tid = UNIT_POS_X as usize;
    let n = jb as usize;
    let ldu = lda as usize;
    let a_off = a_offset as usize;
    let x_off = x_offset as usize;

    let mut sa = Shared::<[F]>::new_slice(TRSV_BLOCK_SIZE * TRSV_SMEM_STRIDE);
    let mut sx = Shared::<[F]>::new_slice(TRSV_BLOCK_SIZE);

    if tid < n {
        sx[tid] = x[x_off + tid];
        let mut c = 0usize;
        while c < n {
            let val = if comptime!(is_trans) {
                a[a_off + c + tid * ldu]
            } else {
                a[a_off + tid + c * ldu]
            };
            sa[c * TRSV_SMEM_STRIDE + tid] = val;
            c += 1;
        }
    }
    sync_cube();

    if comptime!(is_lower) {
        let mut c = 0usize;
        while c < n {
            if comptime!(!is_unit) {
                if tid == 0 {
                    sx[c] = sx[c] / sa[c * TRSV_SMEM_STRIDE + c];
                }
                sync_cube();
            }
            let xc = sx[c];
            if tid > c && tid < n {
                sx[tid] -= sa[c * TRSV_SMEM_STRIDE + tid] * xc;
            }
            sync_cube();
            c += 1;
        }
    } else {
        let mut step = 0usize;
        while step < n {
            let c = n - 1 - step;
            if comptime!(!is_unit) {
                if tid == 0 {
                    sx[c] = sx[c] / sa[c * TRSV_SMEM_STRIDE + c];
                }
                sync_cube();
            }
            let xc = sx[c];
            if tid < c {
                sx[tid] -= sa[c * TRSV_SMEM_STRIDE + tid] * xc;
            }
            sync_cube();
            step += 1;
        }
    }

    if tid < n {
        x[x_off + tid] = sx[tid];
    }
}

#[cube(launch_unchecked)]
fn zero_u32_kernel(buf: &mut [u32], len: u32) {
    let mut tid = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = len as usize;
    while tid < n {
        buf[tid] = 0u32;
        tid += stride;
    }
}

/// Single-launch CUDA/HIP dynamic-ticket Tile-DAG triangular solve (`B = 64` rows/CTA, `256`
/// threads = `16 × 16` = 8 warps/CTA, `12.9 KB` f32 / `25.7 KB` f64 SMEM).
///
/// Minimizes serial critical-path latency per 64-row tile:
/// - Claims `tile_step` dynamically via `state[0].fetch_add(1)` (deadlock-free for any SM count).
/// - Preloads both `32 × 32` diagonal panels (`s_diag0`, `s_diag1`), the `32 × 32` off-diagonal
///   sub-block (`off0`, `off1` in registers), `b[tile]` (`sx`), and reciprocal diagonals
///   (`inv_d0`, `inv_d1`) **before** the `k_step` dependency loop (completely off critical path!).
/// - Uses 128-byte cache-line-padded per-tile ready flags (`state[(k + 1) * 32]`) polled by
///   `tid == 0` only, with a single `sync_cube()` per `k_step` and direct non-atomic `x` reads
///   (guaranteed cache-line isolated via `x_offset % 32 == 0`).
/// - Evaluates the `32 × 32` intra-tile off-diagonal update with all 256 threads from registers
///   and fuses its reduction directly into warp 0's `diag1` solve (zero DRAM reads, zero
///   divisions on the critical path).
///
/// Strictly gated to CUDA/HIP so WebGPU/WGSL and Vulkan never spin across workgroups.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn trsv_dag_vec_kernel<F: Float + CubeElement, N: Size>(
    a: &[Vector<F, N>],
    x: &mut [F],
    state: &mut [Atomic<u32>],
    a_offset_v: u32,
    x_offset: u32,
    num_tiles_u32: u32,
    lda_v: u32,
    #[comptime] rows_v: usize,
    #[comptime] panel_v: usize,
    #[comptime] two_halves: bool,
    #[comptime] op_is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
) {
    let rx = UNIT_POS_X as usize; // 0..16
    let ky = UNIT_POS_Y as usize; // 0..16
    let tid = ky * 16 + rx; // 0..256
    let warp_id = tid / 32usize; // 0..8
    let lane = tid & 31usize; // 0..32
    let num_tiles = num_tiles_u32 as usize;
    let a_off_v = a_offset_v as usize;
    let x_off = x_offset as usize;
    let ldv = lda_v as usize;
    let zero_v = Vector::<F, N>::new(F::new(0.0_f32));

    let mut s_red = Shared::<[F]>::new_slice(TRSV_DAG_SMEM_CAP);
    let mut s_diag0 = Shared::<[F]>::new_slice(TRSV_DAG_PANEL * TRSV_DAG_PANEL_STRIDE);
    let mut s_diag1 = Shared::<[F]>::new_slice(TRSV_DAG_PANEL * TRSV_DAG_PANEL_STRIDE);
    let mut sx = Shared::<[F]>::new_slice(TRSV_DAG_TILE);
    let mut s_tile = Shared::<[u32]>::new_slice(1usize);

    if tid == 0 {
        s_tile[0] = state[0].fetch_add(1u32);
    }
    sync_cube();
    let tile_step = s_tile[0] as usize;
    if tile_step >= num_tiles {
        terminate!();
    }

    let tile_idx = if comptime!(op_is_lower) {
        tile_step
    } else {
        num_tiles - 1 - tile_step
    };
    let tile_start = tile_idx * TRSV_DAG_TILE;
    let tile_start_v = tile_idx * rows_v;

    let c0 = if comptime!(op_is_lower) {
        0usize
    } else {
        TRSV_DAG_PANEL
    };
    let c1 = if comptime!(op_is_lower) {
        TRSV_DAG_PANEL
    } else {
        0usize
    };
    let c0_v = if comptime!(op_is_lower) {
        0usize
    } else {
        panel_v
    };
    let c1_v = if comptime!(op_is_lower) {
        panel_v
    } else {
        0usize
    };

    // Preload b[tile], both 32 x 32 diagonal panels, and the 32 x 32 intra-tile off-diagonal
    // block BEFORE the k_step dependency loop so all diagonal DRAM latency and FP64 divisions
    // are completely hidden off the critical path.
    if tid < TRSV_DAG_TILE {
        sx[tid] = x[x_off + tile_start + tid];
    }
    let mut off0 = zero_v;
    let mut off1 = zero_v;
    if rx < panel_v {
        let r_off = rx * N::value();
        if comptime!(!is_trans) {
            let v0a = a[a_off_v + (tile_start_v + c0_v + rx) + (tile_start + c0 + ky) * ldv];
            let v0b = a[a_off_v + (tile_start_v + c0_v + rx) + (tile_start + c0 + ky + 16) * ldv];
            let d0a = ky * TRSV_DAG_PANEL_STRIDE + r_off;
            let d0b = (ky + 16) * TRSV_DAG_PANEL_STRIDE + r_off;
            #[unroll]
            for i in 0..N::value() {
                s_diag0[d0a + i] = v0a.extract(i);
                s_diag0[d0b + i] = v0b.extract(i);
            }

            let v1a = a[a_off_v + (tile_start_v + c1_v + rx) + (tile_start + c1 + ky) * ldv];
            let v1b = a[a_off_v + (tile_start_v + c1_v + rx) + (tile_start + c1 + ky + 16) * ldv];
            #[unroll]
            for i in 0..N::value() {
                s_diag1[d0a + i] = v1a.extract(i);
                s_diag1[d0b + i] = v1b.extract(i);
            }

            off0 = a[a_off_v + (tile_start_v + c1_v + rx) + (tile_start + c0 + ky) * ldv];
            off1 = a[a_off_v + (tile_start_v + c1_v + rx) + (tile_start + c0 + ky + 16) * ldv];
        } else {
            let v0a = a[a_off_v + (tile_start_v + c0_v + rx) + (tile_start + c0 + ky) * ldv];
            let v0b = a[a_off_v + (tile_start_v + c0_v + rx) + (tile_start + c0 + ky + 16) * ldv];
            #[unroll]
            for i in 0..N::value() {
                let row_s = (r_off + i) * TRSV_DAG_PANEL_STRIDE;
                s_diag0[row_s + ky] = v0a.extract(i);
                s_diag0[row_s + ky + 16] = v0b.extract(i);
            }

            let v1a = a[a_off_v + (tile_start_v + c1_v + rx) + (tile_start + c1 + ky) * ldv];
            let v1b = a[a_off_v + (tile_start_v + c1_v + rx) + (tile_start + c1 + ky + 16) * ldv];
            #[unroll]
            for i in 0..N::value() {
                let row_s = (r_off + i) * TRSV_DAG_PANEL_STRIDE;
                s_diag1[row_s + ky] = v1a.extract(i);
                s_diag1[row_s + ky + 16] = v1b.extract(i);
            }

            off0 = a[a_off_v + (tile_start_v + c0_v + rx) + (tile_start + c1 + ky) * ldv];
            off1 = a[a_off_v + (tile_start_v + c0_v + rx) + (tile_start + c1 + ky + 16) * ldv];
        }
    }
    sync_cube();

    let mut inv_d0 = F::new(1.0_f32);
    let mut inv_d1 = F::new(1.0_f32);
    if comptime!(!is_unit) {
        if warp_id == 0 {
            let d0 = s_diag0[lane * TRSV_DAG_PANEL_STRIDE + lane];
            inv_d0 = if d0 != F::new(0.0_f32) {
                F::new(1.0_f32) / d0
            } else {
                F::new(0.0_f32)
            };
            let d1 = s_diag1[lane * TRSV_DAG_PANEL_STRIDE + lane];
            inv_d1 = if d1 != F::new(0.0_f32) {
                F::new(1.0_f32) / d1
            } else {
                F::new(0.0_f32)
            };
            s_red[lane] = inv_d0;
            s_red[TRSV_DAG_PANEL + lane] = inv_d1;
        }
        sync_cube();
        // Pre-scale every row of s_diag0 and s_diag1 by inv_d[row] across all 256 threads so
        // the critical-path 32 x 32 warp solves reduce to unit-diagonal substitution (cutting
        // Ada's 16-cycle FP64 warp instructions in half on the critical path!).
        let r_a = rx;
        let r_b = rx + 16;
        let inv0_a = s_red[r_a];
        let inv0_b = s_red[r_b];
        let inv1_a = s_red[TRSV_DAG_PANEL + r_a];
        let inv1_b = s_red[TRSV_DAG_PANEL + r_b];
        let col_a = ky * TRSV_DAG_PANEL_STRIDE;
        let col_b = (ky + 16) * TRSV_DAG_PANEL_STRIDE;
        s_diag0[col_a + r_a] *= inv0_a;
        s_diag0[col_a + r_b] *= inv0_b;
        s_diag0[col_b + r_a] *= inv0_a;
        s_diag0[col_b + r_b] *= inv0_b;
        s_diag1[col_a + r_a] *= inv1_a;
        s_diag1[col_a + r_b] *= inv1_b;
        s_diag1[col_b + r_a] *= inv1_a;
        s_diag1[col_b + r_b] *= inv1_b;
        sync_cube();
    }

    if tile_step > 0 {
        if comptime!(!is_trans) {
            let mut acc0 = zero_v;
            let mut acc1 = zero_v;

            let mut k_step = 0usize;
            while k_step < tile_step {
                let k_idx = if comptime!(op_is_lower) {
                    k_step
                } else {
                    num_tiles - 1 - k_step
                };
                let k_start = k_idx * TRSV_DAG_TILE;

                if tid == 0 {
                    while state[(k_step + 1) * TRSV_DAG_FLAG_STRIDE].load() == 0u32 {}
                }
                sync_cube();

                let col_base = a_off_v + (tile_start_v + rx) + (k_start + ky) * ldv;
                #[unroll]
                for s in 0..4usize {
                    let c_off = s * 16;
                    let xk = Vector::<F, N>::new(x[x_off + k_start + ky + c_off]);
                    acc0 += a[col_base + c_off * ldv] * xk;
                    if comptime!(two_halves) {
                        acc1 += a[col_base + 16 + c_off * ldv] * xk;
                    }
                }
                k_step += 1;
            }

            let dst0 = ky * TRSV_DAG_RED_STRIDE + rx * N::value();
            #[unroll]
            for i in 0..N::value() {
                s_red[dst0 + i] = acc0.extract(i);
            }
            if comptime!(two_halves) {
                let dst1 = ky * TRSV_DAG_RED_STRIDE + 32 + rx * N::value();
                #[unroll]
                for i in 0..N::value() {
                    s_red[dst1 + i] = acc1.extract(i);
                }
            }
            sync_cube();

            if tid < TRSV_DAG_TILE {
                let mut sum = F::new(0.0_f32);
                #[unroll]
                for s in 0..16usize {
                    sum += s_red[s * TRSV_DAG_RED_STRIDE + tid];
                }
                sx[tid] -= sum;
            }
            sync_cube();
        } else {
            let mut t0 = zero_v;
            let mut t1 = zero_v;
            let mut t2 = zero_v;
            let mut t3 = zero_v;
            let mut t4 = zero_v;
            let mut t5 = zero_v;
            let mut t6 = zero_v;
            let mut t7 = zero_v;

            let mut k_step = 0usize;
            while k_step < tile_step {
                let k_idx = if comptime!(op_is_lower) {
                    k_step
                } else {
                    num_tiles - 1 - k_step
                };
                let k_start = k_idx * TRSV_DAG_TILE;
                let k_start_v = k_idx * rows_v;

                if tid == 0 {
                    while state[(k_step + 1) * TRSV_DAG_FLAG_STRIDE].load() == 0u32 {}
                }
                sync_cube();

                if lane < rows_v {
                    let mut xv = Vector::<F, N>::empty();
                    #[unroll]
                    for i in 0..N::value() {
                        xv.insert(i, x[x_off + k_start + lane * N::value() + i]);
                    }
                    let col_base = a_off_v + (k_start_v + lane) + (tile_start + warp_id) * ldv;
                    t0 += a[col_base] * xv;
                    t1 += a[col_base + 8 * ldv] * xv;
                    t2 += a[col_base + 16 * ldv] * xv;
                    t3 += a[col_base + 24 * ldv] * xv;
                    t4 += a[col_base + 32 * ldv] * xv;
                    t5 += a[col_base + 40 * ldv] * xv;
                    t6 += a[col_base + 48 * ldv] * xv;
                    t7 += a[col_base + 56 * ldv] * xv;
                }
                k_step += 1;
            }

            let mut s0 = F::new(0.0_f32);
            let mut s1 = F::new(0.0_f32);
            let mut s2 = F::new(0.0_f32);
            let mut s3 = F::new(0.0_f32);
            let mut s4 = F::new(0.0_f32);
            let mut s5 = F::new(0.0_f32);
            let mut s6 = F::new(0.0_f32);
            let mut s7 = F::new(0.0_f32);
            #[unroll]
            for i in 0..N::value() {
                s0 += t0.extract(i);
                s1 += t1.extract(i);
                s2 += t2.extract(i);
                s3 += t3.extract(i);
                s4 += t4.extract(i);
                s5 += t5.extract(i);
                s6 += t6.extract(i);
                s7 += t7.extract(i);
            }
            let d0 = plane_sum(s0);
            let d1 = plane_sum(s1);
            let d2 = plane_sum(s2);
            let d3 = plane_sum(s3);
            let d4 = plane_sum(s4);
            let d5 = plane_sum(s5);
            let d6 = plane_sum(s6);
            let d7 = plane_sum(s7);
            if lane == 0 {
                sx[warp_id] -= d0;
                sx[warp_id + 8] -= d1;
                sx[warp_id + 16] -= d2;
                sx[warp_id + 24] -= d3;
                sx[warp_id + 32] -= d4;
                sx[warp_id + 40] -= d5;
                sx[warp_id + 48] -= d6;
                sx[warp_id + 56] -= d7;
            }
            sync_cube();
        }
    }

    // Critical path step 1: Warp 0 solves pre-scaled 32 x 32 diag0 (unit form, 31 unrolled steps).
    if warp_id == 0 {
        let mut xi = sx[c0 + lane];
        if comptime!(!is_unit) {
            xi *= inv_d0;
        }
        if comptime!(op_is_lower) {
            #[unroll]
            for k in 0..31usize {
                let xk = plane_shuffle(xi, k as u32);
                if lane > k {
                    xi -= s_diag0[k * TRSV_DAG_PANEL_STRIDE + lane] * xk;
                }
            }
        } else {
            #[unroll]
            for step in 0..31usize {
                let k = 31usize - step;
                let xk = plane_shuffle(xi, k as u32);
                if lane < k {
                    xi -= s_diag0[k * TRSV_DAG_PANEL_STRIDE + lane] * xk;
                }
            }
        }
        sx[c0 + lane] = xi;
        x[x_off + tile_start + c0 + lane] = xi;
    }
    sync_cube();

    // Critical path step 2: All 256 threads apply preloaded register off0/off1 (zero DRAM reads).
    if rx < panel_v {
        if comptime!(!is_trans) {
            let prod = off0 * Vector::<F, N>::new(sx[c0 + ky])
                + off1 * Vector::<F, N>::new(sx[c0 + ky + 16]);
            let dst = ky * TRSV_DAG_PANEL_STRIDE + rx * N::value();
            #[unroll]
            for i in 0..N::value() {
                s_red[dst + i] = prod.extract(i);
            }
        } else {
            let mut xv = Vector::<F, N>::empty();
            #[unroll]
            for i in 0..N::value() {
                xv.insert(i, sx[c0 + rx * N::value() + i]);
            }
            let p0v = off0 * xv;
            let p1v = off1 * xv;
            let mut p0 = F::new(0.0_f32);
            let mut p1 = F::new(0.0_f32);
            #[unroll]
            for i in 0..N::value() {
                p0 += p0v.extract(i);
                p1 += p1v.extract(i);
            }
            let dst = rx * TRSV_DAG_PANEL_STRIDE;
            s_red[dst + ky] = p0;
            s_red[dst + ky + 16] = p1;
        }
    }
    sync_cube();

    // Critical path step 3: Warp 0 fuses s_red reduction + pre-scaled 32 x 32 diag1 solve.
    if warp_id == 0 {
        let mut xi = sx[c1 + lane];
        if comptime!(!is_trans) {
            #[unroll]
            for k in 0..16usize {
                xi -= s_red[k * TRSV_DAG_PANEL_STRIDE + lane];
            }
        } else {
            #[unroll]
            for r in 0..panel_v {
                xi -= s_red[r * TRSV_DAG_PANEL_STRIDE + lane];
            }
        }
        if comptime!(!is_unit) {
            xi *= inv_d1;
        }
        if comptime!(op_is_lower) {
            #[unroll]
            for k in 0..31usize {
                let xk = plane_shuffle(xi, k as u32);
                if lane > k {
                    xi -= s_diag1[k * TRSV_DAG_PANEL_STRIDE + lane] * xk;
                }
            }
        } else {
            #[unroll]
            for step in 0..31usize {
                let k = 31usize - step;
                let xk = plane_shuffle(xi, k as u32);
                if lane < k {
                    xi -= s_diag1[k * TRSV_DAG_PANEL_STRIDE + lane] * xk;
                }
            }
        }
        x[x_off + tile_start + c1 + lane] = xi;
    }

    sync_storage();
    if tid == 0 {
        state[(tile_step + 1) * TRSV_DAG_FLAG_STRIDE].store(1u32);
    }
}

/// Internal submatrix `gemv`: `y[y_off..] <- alpha * op(A[a_off..]) * x[x_off..] + beta * y[y_off..]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans: Transpose,
    nrows: usize,
    ncols: usize,
    alpha: F,
    a: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    x: RawBuf<'_>,
    x_offset: usize,
    beta: F,
    y: RawBuf<'_>,
    y_offset: usize,
) {
    let y_len = match trans {
        Transpose::NoTrans => nrows,
        Transpose::Trans => ncols,
    };
    if y_len == 0 {
        return;
    }

    let beta_is_zero = beta == F::new(0.0);
    let vec_size: usize = if core::mem::size_of::<F>() == 4 { 4 } else { 2 };

    match trans {
        Transpose::NoTrans => {
            let can_vec_nt = nrows >= 1024
                && ncols >= 64
                && a_offset.is_multiple_of(vec_size)
                && lda.is_multiple_of(vec_size)
                && nrows.is_multiple_of(vec_size)
                && y_offset.is_multiple_of(vec_size)
                && a.len.is_multiple_of(vec_size)
                && y.len.is_multiple_of(vec_size);
            if can_vec_nt {
                let m_vecs = nrows / vec_size;
                let (rows_vecs, kslices) = if m_vecs <= 512 {
                    (8usize, 32usize)
                } else {
                    (16usize, 16usize)
                };
                let smem_stride = rows_vecs * vec_size + 1;
                let blocks = (m_vecs as u64)
                    .div_ceil(rows_vecs as u64)
                    .clamp(1, MAX_GRID_BLOCKS as u64) as u32;
                unsafe {
                    gemv_notrans_vec_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks, 1, 1),
                        CubeDim::new_2d(rows_vecs as u32, kslices as u32),
                        vec_size,
                        a.as_vec_arg(vec_size),
                        x.as_arg(),
                        y.as_vec_arg(vec_size),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        (a_offset / vec_size) as u32,
                        x_offset as u32,
                        (y_offset / vec_size) as u32,
                        m_vecs as u32,
                        ncols as u32,
                        (lda / vec_size) as u32,
                        rows_vecs,
                        kslices,
                        smem_stride,
                        beta_is_zero,
                    );
                }
            } else if nrows <= 2048 && ncols >= 32 {
                let blocks = nrows.div_ceil(GEMV_NT_SM_ROWS) as u32;
                unsafe {
                    gemv_notrans_small_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks, 1, 1),
                        CubeDim::new_2d(GEMV_NT_SM_ROWS as u32, GEMV_NT_SM_KSLICES as u32),
                        a.as_arg(),
                        x.as_arg(),
                        y.as_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        a_offset as u32,
                        x_offset as u32,
                        y_offset as u32,
                        nrows as u32,
                        ncols as u32,
                        lda as u32,
                        beta_is_zero,
                    );
                }
            } else {
                let blocks = (nrows as u64)
                    .div_ceil(GEMV_NT_ROWS as u64)
                    .clamp(1, MAX_GRID_BLOCKS as u64) as u32;
                unsafe {
                    gemv_notrans_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks, 1, 1),
                        CubeDim::new_2d(GEMV_NT_ROWS as u32, GEMV_NT_KSLICES as u32),
                        a.as_arg(),
                        x.as_arg(),
                        y.as_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        a_offset as u32,
                        x_offset as u32,
                        y_offset as u32,
                        nrows as u32,
                        ncols as u32,
                        lda as u32,
                        beta_is_zero,
                    );
                }
            }
        }
        Transpose::Trans => {
            let (use_plane, num_warps) = plane_reduce_params(client);
            let can_vec_t = nrows >= 128
                && a_offset.is_multiple_of(vec_size)
                && lda.is_multiple_of(vec_size)
                && x_offset.is_multiple_of(vec_size)
                && nrows.is_multiple_of(vec_size)
                && a.len.is_multiple_of(vec_size)
                && x.len.is_multiple_of(vec_size);
            if can_vec_t
                && use_plane
                && num_warps == 8
                && ncols >= 1024
                && ncols <= (MAX_GRID_BLOCKS as usize) * 16
            {
                let warps_per_cta = 4usize;
                let blocks = ncols.div_ceil(warps_per_cta * 4) as u32;
                unsafe {
                    gemv_trans_warp4_vec_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks, 1, 1),
                        CubeDim::new_2d(32, warps_per_cta as u32),
                        vec_size,
                        a.as_vec_arg(vec_size),
                        x.as_vec_arg(vec_size),
                        y.as_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        (a_offset / vec_size) as u32,
                        (x_offset / vec_size) as u32,
                        y_offset as u32,
                        (nrows / vec_size) as u32,
                        ncols as u32,
                        (lda / vec_size) as u32,
                        warps_per_cta,
                        beta_is_zero,
                    );
                }
            } else if can_vec_t
                && use_plane
                && num_warps == 8
                && ncols >= 256
                && ncols <= (MAX_GRID_BLOCKS as usize) * GEMV_T_WARPS
            {
                let blocks = ncols.div_ceil(GEMV_T_WARPS) as u32;
                unsafe {
                    gemv_trans_warp_vec_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks, 1, 1),
                        CubeDim::new_2d(32, GEMV_T_WARPS as u32),
                        vec_size,
                        a.as_vec_arg(vec_size),
                        x.as_vec_arg(vec_size),
                        y.as_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        (a_offset / vec_size) as u32,
                        (x_offset / vec_size) as u32,
                        y_offset as u32,
                        (nrows / vec_size) as u32,
                        ncols as u32,
                        (lda / vec_size) as u32,
                        beta_is_zero,
                    );
                }
            } else if can_vec_t {
                let blocks = (ncols as u64).clamp(1, MAX_GRID_BLOCKS as u64) as u32;
                unsafe {
                    gemv_trans_vec_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        vec_size,
                        a.as_vec_arg(vec_size),
                        x.as_vec_arg(vec_size),
                        y.as_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        (a_offset / vec_size) as u32,
                        (x_offset / vec_size) as u32,
                        y_offset as u32,
                        (nrows / vec_size) as u32,
                        ncols as u32,
                        (lda / vec_size) as u32,
                        REDUCE_BLOCK_SIZE as usize,
                        use_plane,
                        num_warps,
                        beta_is_zero,
                    );
                }
            } else if use_plane
                && num_warps == 8
                && nrows <= 2048
                && ncols >= 256
                && ncols <= (MAX_GRID_BLOCKS as usize) * 16
            {
                let warps_per_cta = 4usize;
                let blocks = ncols.div_ceil(warps_per_cta * 4) as u32;
                unsafe {
                    gemv_trans_warp4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks, 1, 1),
                        CubeDim::new_2d(32, warps_per_cta as u32),
                        a.as_arg(),
                        x.as_arg(),
                        y.as_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        a_offset as u32,
                        x_offset as u32,
                        y_offset as u32,
                        nrows as u32,
                        ncols as u32,
                        lda as u32,
                        warps_per_cta,
                        beta_is_zero,
                    );
                }
            } else if use_plane
                && num_warps == 8
                && nrows <= 2048
                && ncols <= (MAX_GRID_BLOCKS as usize) * GEMV_T_WARPS
            {
                let blocks = ncols.div_ceil(GEMV_T_WARPS) as u32;
                unsafe {
                    gemv_trans_warp_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks, 1, 1),
                        CubeDim::new_2d(32, GEMV_T_WARPS as u32),
                        a.as_arg(),
                        x.as_arg(),
                        y.as_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        a_offset as u32,
                        x_offset as u32,
                        y_offset as u32,
                        nrows as u32,
                        ncols as u32,
                        lda as u32,
                        beta_is_zero,
                    );
                }
            } else {
                let blocks = (ncols as u64).clamp(1, MAX_GRID_BLOCKS as u64) as u32;
                unsafe {
                    gemv_trans_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        a.as_arg(),
                        x.as_arg(),
                        y.as_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        a_offset as u32,
                        x_offset as u32,
                        y_offset as u32,
                        nrows as u32,
                        ncols as u32,
                        lda as u32,
                        REDUCE_BLOCK_SIZE as usize,
                        use_plane,
                        num_warps,
                        beta_is_zero,
                    );
                }
            }
        }
    }
}

/// Column-major dense matrix-vector product: `y ← α op(A) x + β y` (BLAS `GEMV`).
///
/// Computes a general matrix-vector multiplication where `op(A) = A` when
/// `trans == Transpose::NoTrans` (an `m × n` matrix) or `op(A) = Aᵀ` when
/// `trans == Transpose::Trans` (an `n × m` operator).
///
/// # Algorithm
/// - **`Transpose::NoTrans`**: Dispatches to 2D K-sliced shared-memory reduction kernels
///   (`32 × 8` or `16 × 16` workgroups, with 128-bit vectorized loads when `nrows` and `ld`
///   are aligned) so column-major reads are fully coalesced across threads in X.
/// - **`Transpose::Trans`**: Dispatches to warp-per-column (4-column multi-accumulator or
///   single-column) `plane_sum` kernels on 32-lane plane backends, or block-per-column
///   shared-memory reductions on tall-skinny shapes and WebGPU/WGSL.
///
/// Follows BLAS `β == 0` overwrite semantics: when `beta == 0`, `y` is not read before being
/// overwritten, so uninitialized or `NaN` entries in `y` are safely discarded.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the kernel is enqueued.
/// - `trans`: Whether to multiply by `A` ([`Transpose::NoTrans`]) or `Aᵀ`
///   ([`Transpose::Trans`]).
/// - `alpha`: Scalar multiplier `α`.
/// - `a`: Column-major `m × n` [`DenseMatrix`].
/// - `x`: Input [`DeviceVec`] of length `n` (for `NoTrans`) or `m` (for `Trans`).
/// - `beta`: Scalar multiplier `β` applied to the existing entries of `y` (`0` overwrites `y`
///   without reading it).
/// - `y`: Input/output [`DeviceVec`] of length `m` (for `NoTrans`) or `n` (for `Trans`),
///   updated in place.
///
/// # Returns
/// `Ok(())` once the kernel is enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len()` or `y.len()` does not match the
///   dimensions of `op(A)`.
///
/// # References
/// - Dongarra, J. J., Du Croz, J., Hammarling, S., & Hanson, R. J. (1988). *An Extended Set of
///   FORTRAN Basic Linear Algebra Subprograms*. ACM Trans. Math. Softw. 14(1), 1–17.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins
///   University Press.
pub fn gemv<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans: Transpose,
    alpha: F,
    a: &DenseMatrix<F>,
    x: &DeviceVec<F>,
    beta: F,
    y: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "gemv")?;
    let (expected_x, expected_y) = match trans {
        Transpose::NoTrans => (a.ncols(), a.nrows()),
        Transpose::Trans => (a.nrows(), a.ncols()),
    };
    if x.len() != expected_x {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gemv (x length)",
            expected: expected_x,
            actual: x.len(),
        });
    }
    if y.len() != expected_y {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gemv (y length)",
            expected: expected_y,
            actual: y.len(),
        });
    }

    gemv_submatrix(
        client,
        trans,
        a.nrows(),
        a.ncols(),
        alpha,
        a.raw_buf(),
        0,
        a.ld(),
        RawBuf::new(x.handle(), x.len()),
        0,
        beta,
        RawBuf::new(y.handle(), y.len()),
        0,
    );
    Ok(())
}

/// Internal blocked `trsv` operating on an `n x n` submatrix of `A` and length-`n` slice of `x`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn trsv_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    trans: Transpose,
    diag: Diag,
    n: usize,
    a: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    x: RawBuf<'_>,
    x_offset: usize,
) {
    if n == 0 {
        return;
    }

    let op_is_lower = matches!(
        (uplo, trans),
        (Uplo::Lower, Transpose::NoTrans) | (Uplo::Upper, Transpose::Trans)
    );
    let is_trans = trans == Transpose::Trans;
    let is_unit = diag == Diag::Unit;
    let (use_plane, num_warps) = plane_reduce_params(client);
    let use_fused = use_plane && num_warps == 8;
    let is_f32 = core::mem::size_of::<F>() == 4;
    let vec_size: usize = if is_f32 { 4 } else { 2 };

    // CUDA/HIP single-launch dynamic-ticket Tile-DAG fast path (`B = 64` rows/CTA).
    let n64 = (n / TRSV_DAG_TILE) * TRSV_DAG_TILE;
    let num_tiles = n64 / TRSV_DAG_TILE;
    if crate::context::is_cuda_or_hip(client)
        && use_fused
        && n >= 512
        && num_tiles > 0
        && num_tiles <= MAX_GRID_BLOCKS as usize
        && a_offset.is_multiple_of(vec_size)
        && lda.is_multiple_of(vec_size)
        && a.len.is_multiple_of(vec_size)
        && x_offset.is_multiple_of(32)
    {
        let rem = n - n64;
        if !op_is_lower && rem > 0 {
            trsv_submatrix::<F>(
                client,
                uplo,
                trans,
                diag,
                rem,
                a,
                a_offset + n64 + n64 * lda,
                lda,
                x,
                x_offset + n64,
            );
            match trans {
                Transpose::NoTrans => gemv_submatrix(
                    client,
                    Transpose::NoTrans,
                    n64,
                    rem,
                    F::new(-1.0),
                    a,
                    a_offset + n64 * lda,
                    lda,
                    x,
                    x_offset + n64,
                    F::new(1.0),
                    x,
                    x_offset,
                ),
                Transpose::Trans => gemv_submatrix(
                    client,
                    Transpose::Trans,
                    rem,
                    n64,
                    F::new(-1.0),
                    a,
                    a_offset + n64,
                    lda,
                    x,
                    x_offset + n64,
                    F::new(1.0),
                    x,
                    x_offset,
                ),
            }
        }

        let state_len = (num_tiles + 1) * TRSV_DAG_FLAG_STRIDE;
        let state = client.empty(state_len * core::mem::size_of::<u32>());
        let zero_blocks = state_len.div_ceil(256).min(MAX_GRID_BLOCKS as usize) as u32;
        unsafe {
            zero_u32_kernel::launch_unchecked(
                client,
                CubeCount::Static(zero_blocks, 1, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(state.clone(), state_len),
                state_len as u32,
            );
            let rows_v = TRSV_DAG_TILE / vec_size; // 16 (f32) or 32 (f64)
            let panel_v = TRSV_DAG_PANEL / vec_size; // 8 (f32) or 16 (f64)
            trsv_dag_vec_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(num_tiles as u32, 1, 1),
                CubeDim::new_2d(16, 16),
                vec_size,
                a.as_vec_arg(vec_size),
                x.as_arg(),
                BufferArg::from_raw_parts(state, state_len),
                (a_offset / vec_size) as u32,
                x_offset as u32,
                num_tiles as u32,
                (lda / vec_size) as u32,
                rows_v,
                panel_v,
                !is_f32,
                op_is_lower,
                is_trans,
                is_unit,
            );
        }

        if op_is_lower && rem > 0 {
            match trans {
                Transpose::NoTrans => gemv_submatrix(
                    client,
                    Transpose::NoTrans,
                    rem,
                    n64,
                    F::new(-1.0),
                    a,
                    a_offset + n64,
                    lda,
                    x,
                    x_offset,
                    F::new(1.0),
                    x,
                    x_offset + n64,
                ),
                Transpose::Trans => gemv_submatrix(
                    client,
                    Transpose::Trans,
                    n64,
                    rem,
                    F::new(-1.0),
                    a,
                    a_offset + n64 * lda,
                    lda,
                    x,
                    x_offset,
                    F::new(1.0),
                    x,
                    x_offset + n64,
                ),
            }
            trsv_submatrix::<F>(
                client,
                uplo,
                trans,
                diag,
                rem,
                a,
                a_offset + n64 + n64 * lda,
                lda,
                x,
                x_offset + n64,
            );
        }
        return;
    }

    let base_vec_ok = use_fused && lda.is_multiple_of(vec_size) && a.len.is_multiple_of(vec_size);
    let blk = if use_fused {
        if is_f32 {
            if n <= TRSV_FUSED_BLOCK_F32 {
                TRSV_FUSED_BLOCK_F32
            } else {
                512
            }
        } else if n <= TRSV_FUSED_BLOCK_F64 {
            TRSV_FUSED_BLOCK_F64
        } else {
            128
        }
    } else {
        TRSV_BLOCK_SIZE
    };

    if op_is_lower {
        let mut k = 0usize;
        while k < n {
            let jb = blk.min(n - k);
            let (t_threads, t_warps) = if jb > 256 {
                (512u32, 16usize)
            } else {
                (REDUCE_BLOCK_SIZE, 8usize)
            };
            let panel_a_off = a_offset + k + k * lda;
            let use_vec_panel = base_vec_ok
                && panel_a_off.is_multiple_of(vec_size)
                && jb.is_multiple_of(vec_size)
                && jb >= TRSV_PANEL;
            unsafe {
                if use_vec_panel {
                    trsv_fused_panel_vec_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(t_threads),
                        vec_size,
                        a.as_vec_arg(vec_size),
                        x.as_arg(),
                        (panel_a_off / vec_size) as u32,
                        (x_offset + k) as u32,
                        jb as u32,
                        (lda / vec_size) as u32,
                        blk,
                        t_threads as usize,
                        t_warps,
                        true,
                        is_trans,
                        is_unit,
                    );
                } else if use_fused {
                    trsv_fused_panel_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(t_threads),
                        a.as_arg(),
                        x.as_arg(),
                        panel_a_off as u32,
                        (x_offset + k) as u32,
                        jb as u32,
                        lda as u32,
                        blk,
                        t_threads as usize,
                        t_warps,
                        true,
                        is_trans,
                        is_unit,
                    );
                } else {
                    trsv_block_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(TRSV_BLOCK_SIZE as u32),
                        a.as_arg(),
                        x.as_arg(),
                        panel_a_off as u32,
                        (x_offset + k) as u32,
                        jb as u32,
                        lda as u32,
                        true,
                        is_trans,
                        is_unit,
                    );
                }
            }
            let rem = n - (k + jb);
            if rem > 0 {
                match trans {
                    Transpose::NoTrans => {
                        gemv_submatrix(
                            client,
                            Transpose::NoTrans,
                            rem,
                            jb,
                            F::new(-1.0),
                            a,
                            a_offset + (k + jb) + k * lda,
                            lda,
                            x,
                            x_offset + k,
                            F::new(1.0),
                            x,
                            x_offset + k + jb,
                        );
                    }
                    Transpose::Trans => {
                        gemv_submatrix(
                            client,
                            Transpose::Trans,
                            jb,
                            rem,
                            F::new(-1.0),
                            a,
                            a_offset + k + (k + jb) * lda,
                            lda,
                            x,
                            x_offset + k,
                            F::new(1.0),
                            x,
                            x_offset + k + jb,
                        );
                    }
                }
            }
            k += jb;
        }
    } else {
        let num_blocks = n.div_ceil(blk);
        for b in (0..num_blocks).rev() {
            let k = b * blk;
            let jb = blk.min(n - k);
            let (t_threads, t_warps) = if jb > 256 {
                (512u32, 16usize)
            } else {
                (REDUCE_BLOCK_SIZE, 8usize)
            };
            let panel_a_off = a_offset + k + k * lda;
            let use_vec_panel = base_vec_ok
                && panel_a_off.is_multiple_of(vec_size)
                && jb.is_multiple_of(vec_size)
                && jb >= TRSV_PANEL;
            unsafe {
                if use_vec_panel {
                    trsv_fused_panel_vec_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(t_threads),
                        vec_size,
                        a.as_vec_arg(vec_size),
                        x.as_arg(),
                        (panel_a_off / vec_size) as u32,
                        (x_offset + k) as u32,
                        jb as u32,
                        (lda / vec_size) as u32,
                        blk,
                        t_threads as usize,
                        t_warps,
                        false,
                        is_trans,
                        is_unit,
                    );
                } else if use_fused {
                    trsv_fused_panel_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(t_threads),
                        a.as_arg(),
                        x.as_arg(),
                        panel_a_off as u32,
                        (x_offset + k) as u32,
                        jb as u32,
                        lda as u32,
                        blk,
                        t_threads as usize,
                        t_warps,
                        false,
                        is_trans,
                        is_unit,
                    );
                } else {
                    trsv_block_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(TRSV_BLOCK_SIZE as u32),
                        a.as_arg(),
                        x.as_arg(),
                        panel_a_off as u32,
                        (x_offset + k) as u32,
                        jb as u32,
                        lda as u32,
                        false,
                        is_trans,
                        is_unit,
                    );
                }
            }
            if k > 0 {
                match trans {
                    Transpose::NoTrans => {
                        gemv_submatrix(
                            client,
                            Transpose::NoTrans,
                            k,
                            jb,
                            F::new(-1.0),
                            a,
                            a_offset + k * lda,
                            lda,
                            x,
                            x_offset + k,
                            F::new(1.0),
                            x,
                            x_offset,
                        );
                    }
                    Transpose::Trans => {
                        gemv_submatrix(
                            client,
                            Transpose::Trans,
                            jb,
                            k,
                            F::new(-1.0),
                            a,
                            a_offset + k,
                            lda,
                            x,
                            x_offset + k,
                            F::new(1.0),
                            x,
                            x_offset,
                        );
                    }
                }
            }
        }
    }
}

/// Blocked in-place triangular linear system solve: `op(A) x = b`, overwriting `x` with the
/// solution (BLAS `TRSV`).
///
/// Solves `L x = b`, `Lᵀ x = b`, `U x = b`, or `Uᵀ x = b` where `A` is an `n × n` column-major
/// triangular matrix. Only the triangle specified by `uplo` is read; the opposite triangle is
/// never accessed. When `diag == Diag::Unit`, the diagonal entries of `A` are assumed to be
/// `1` and are not read.
///
/// # Algorithm
/// Uses a blocked forward sweep (for lower `op(A)`) or backward sweep (for upper `op(A)`):
/// each diagonal macro-panel (up to 1024 rows in `f32` or 256 rows in `f64` on 32-lane
/// plane backends; 32 rows on WGSL) is solved in shared memory using warp-shuffle
/// `plane_shuffle` substitution across 32-wide mini-panels with pre-inverted diagonals, and
/// trailing right-hand side blocks are updated via [`gemv`]-style submatrix updates.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the solve kernels are enqueued.
/// - `uplo`: Which triangle of `A` holds the triangular factor ([`Uplo::Lower`] or
///   [`Uplo::Upper`]).
/// - `trans`: Whether to solve with `A` ([`Transpose::NoTrans`]) or `Aᵀ`
///   ([`Transpose::Trans`]).
/// - `diag`: Whether `A` has a unit diagonal ([`Diag::Unit`], diagonal assumed `1`) or
///   explicit diagonal entries ([`Diag::NonUnit`]).
/// - `a`: Square `n × n` column-major [`DenseMatrix`] containing the triangular factor.
/// - `x`: Length-`n` [`DeviceVec`] containing the right-hand side `b` on entry and overwritten
///   in place with the solution `x` on exit.
///
/// # Returns
/// `Ok(())` once the kernels are enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`)
///   or if `x.len() != a.nrows()`.
///
/// # References
/// - Dongarra, J. J., Du Croz, J., Hammarling, S., & Hanson, R. J. (1988). *An Extended Set of
///   FORTRAN Basic Linear Algebra Subprograms*. ACM Trans. Math. Softw. 14(1), 1–17.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §3.1.
pub fn trsv<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    trans: Transpose,
    diag: Diag,
    a: &DenseMatrix<F>,
    x: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "trsv")?;
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "trsv (matrix A must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    if x.len() != a.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "trsv (x length)",
            expected: a.nrows(),
            actual: x.len(),
        });
    }
    trsv_submatrix::<F>(
        client,
        uplo,
        trans,
        diag,
        a.nrows(),
        a.raw_buf(),
        0,
        a.ld(),
        RawBuf::new(x.handle(), x.len()),
        0,
    );
    Ok(())
}

impl<F: Float + CubeElement + num_traits::Float> LinearOperator<F> for DenseMatrix<F> {
    #[inline]
    fn nrows(&self) -> usize {
        DenseMatrix::nrows(self)
    }

    fn apply(&self, client: &Client, x: &DeviceVec<F>, y: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        if self.nrows() != self.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseMatrix::apply (matrix must be square)",
                expected: self.nrows(),
                actual: self.ncols(),
            });
        }
        gemv(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            self,
            x,
            F::new(0.0),
            y,
        )
    }

    fn apply_mat(&self, client: &Client, x: &DenseMatrix<F>, y: &mut DenseMatrix<F>) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
        crate::context::require_float_support::<F>(client, "apply_mat")?;
        if self.nrows() != self.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseMatrix::apply_mat (matrix must be square)",
                expected: self.nrows(),
                actual: self.ncols(),
            });
        }
        crate::blas3::gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(1.0),
            self,
            x,
            F::new(0.0),
            y,
        )
    }
}

impl<F: Float + CubeElement + num_traits::Float> RectangularOperator<F> for DenseMatrix<F> {
    #[inline]
    fn nrows(&self) -> usize {
        DenseMatrix::nrows(self)
    }

    #[inline]
    fn ncols(&self) -> usize {
        DenseMatrix::ncols(self)
    }

    fn apply(&self, client: &Client, x: &DeviceVec<F>, y: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        gemv(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            self,
            x,
            F::new(0.0),
            y,
        )
    }

    fn apply_transpose(
        &self,
        client: &Client,
        x: &DeviceVec<F>,
        y: &mut DeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply_transpose")?;
        gemv(
            client,
            Transpose::Trans,
            F::new(1.0),
            self,
            x,
            F::new(0.0),
            y,
        )
    }

    fn apply_mat(&self, client: &Client, x: &DenseMatrix<F>, y: &mut DenseMatrix<F>) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
        crate::context::require_float_support::<F>(client, "apply_mat")?;
        crate::blas3::gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(1.0),
            self,
            x,
            F::new(0.0),
            y,
        )
    }

    fn apply_transpose_mat(
        &self,
        client: &Client,
        x: &DenseMatrix<F>,
        y: &mut DenseMatrix<F>,
    ) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
        crate::context::require_float_support::<F>(client, "apply_transpose_mat")?;
        crate::blas3::gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            F::new(1.0),
            self,
            x,
            F::new(0.0),
            y,
        )
    }
}
