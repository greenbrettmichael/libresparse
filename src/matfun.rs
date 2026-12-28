//! GPU-accelerated matrix functions and sparse Krylov exponential actions.
//!
//! This module provides dense GPU matrix functions (`expm`, `zexpm`, `expm_frechet`,
//! `sqrtm`, `zsqrtm`, `logm`, `zlogm`, `powm`, `zpowm`, `polar`) alongside matrix-free
//! sparse Krylov exponential actions (`expmv`, `expmv_symmetric`, `zexpmv`).
//!
//! # Provided Routines
//!
//! - **Matrix exponential**: [`expm`] (real) and [`zexpm`] (complex) via Higham's
//!   (2005/2009) scaling-and-squaring algorithm with diagonal Padé approximants
//!   (`[3/3]..=[13/13]` for `f64`, `[3/3]..=[7/7]` for `f32`).
//! - **Exponential Fréchet derivative**: [`expm_frechet`] via Al-Mohy & Higham's (2009)
//!   coupled scaling-and-squaring Padé differentiation, reusing a single LU factorization.
//! - **Principal matrix square root**: [`sqrtm`] (real) and [`zsqrtm`] (complex) via
//!   determinantal-scaled Denman–Beavers iteration, returning both `A^(1/2)` and `A^(−1/2)`.
//! - **Principal matrix logarithm**: [`logm`] (real) and [`zlogm`] (complex) via
//!   Higham–Al-Mohy inverse scaling-and-squaring and Gauss–Legendre partial-fraction
//!   diagonal Padé quadrature.
//! - **Arbitrary real matrix power**: [`powm`] (real) and [`zpowm`] (complex) via exact
//!   binary exponentiation for integers, direct square roots for `±1/2`, and
//!   `A^k exp(α log(A))` splitting (`|α| ≤ 0.5`) for general real exponents.
//! - **Polar decomposition**: [`polar`] (`A = U H`, `m ≥ n`) via Nakatsukasa, Bai & Gygi's
//!   (2010) QR-based Dynamically Weighted Halley (`QDWH`) iteration.
//! - **Sparse / matrix-free exponential action**: [`expmv`], [`expmv_symmetric`], and
//!   [`zexpmv`] computing `w = exp(t A) v` without forming `exp(t A)`, via GPU Arnoldi or
//!   reorthogonalized Lanczos projection with Sidje's (1998) Expokit adaptive sub-stepping.
//!
//! # Execution Model
//!
//! Dense matrix functions execute directly on GPU via `libresparse` BLAS-3 (`gemm`, `syrk`,
//! `zgemm`) and LAPACK (`getrf`/`getrs`, `zgetrf`/`zgetrs`, `potrf`/`potrs`, `geqrf`/`ormqr`)
//! primitives. Every custom CubeCL kernel is portable across CUDA, Vulkan SPIR-V, and
//! WebGPU/WGSL.
//!
//! # References
//!
//! - N. J. Higham (2008), *Functions of Matrices: Theory and Computation*, SIAM.
//! - N. J. Higham (2009), *The Scaling and Squaring Method for the Matrix Exponential
//!   Revisited*, SIAM Review 51(4), 747–764.
//! - A. H. Al-Mohy and N. J. Higham (2009), *Computing the Fréchet Derivative of the Matrix
//!   Exponential, with an Application to Condition Number Estimation*, SIAM J. Matrix Anal.
//!   Appl. 30(4), 1639–1657.
//! - Y. Nakatsukasa, Z. Bai, and F. Gygi (2010), *Optimizing Halley's Iteration for
//!   Computing the Matrix Polar Decomposition*, SIAM J. Sci. Comput. 32(5), 2700–2720.
//! - R. B. Sidje (1998), *Expokit: A Software Package for Computing Matrix Exponentials*,
//!   ACM Trans. Math. Softw. 24(1), 130–156.

use core::mem::size_of;

use cubecl::prelude::*;

use crate::blas1::{
    axpy, block_reduce_sum, cube_exp_bounded, cube_ln_pos, dot, nrm2, plane_reduce_params, scal,
};
use crate::blas2::gemv;
use crate::blas3::{gemm, syrk};
use crate::cholesky::{potrf_uplo, potrs_uplo};
use crate::complex::{
    Complex, ComplexDenseMatrix, ComplexDeviceVec, ComplexLinearOperator, ComplexOp, zaxpy, zdotc,
    zgemm, zgemv, znrm2, zscal,
};
use crate::complex_dense::{zgetrf, zgetrs};
use crate::dense::{DenseMatrix, dense_add_diagonal};
use crate::descriptors::{Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::lu::{getrf, getrf_device_status, getrs};
use crate::qr::{geqrf, ormqr};
use crate::traits::LinearOperator;
use crate::types::{DeviceVec, WORKGROUP_SIZE, launch_config_1d};

// ============================================================================
// Portable GPU Helper Kernels (Real & Complex)
// ============================================================================

#[cube(launch_unchecked)]
fn dense_set_eye_kernel<F: Float + CubeElement>(a: &mut [F], n_u32: u32) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let total = n * n;
    while idx < total {
        let row = idx % n;
        let col = idx / n;
        a[idx] = if row == col {
            F::new(1.0_f32)
        } else {
            F::new(0.0_f32)
        };
        idx += stride;
    }
}

#[cube(launch_unchecked)]
fn dense_scale_copy_kernel<F: Float + CubeElement>(
    src: &[F],
    dst: &mut [F],
    alpha: InputScalar,
    total_u32: u32,
) {
    let alpha = alpha.get::<F>();
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = total_u32 as usize;
    while idx < total {
        dst[idx] = alpha * src[idx];
        idx += stride;
    }
}

#[cube(launch_unchecked)]
fn dense_axpby_kernel<F: Float + CubeElement>(
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    total_u32: u32,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = total_u32 as usize;
    while idx < total {
        y[idx] = alpha * x[idx] + beta * y[idx];
        idx += stride;
    }
}

/// Fused linear combination for Padé polynomials:
/// `out = c0 * I + c1 * m1 + c2 * m2 + c3 * m3` (square `n x n`, column-major).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dense_pade_comb4_kernel<F: Float + CubeElement>(
    m1: &[F],
    m2: &[F],
    m3: &[F],
    out: &mut [F],
    c0: InputScalar,
    c1: InputScalar,
    c2: InputScalar,
    c3: InputScalar,
    n_u32: u32,
) {
    let c0 = c0.get::<F>();
    let c1 = c1.get::<F>();
    let c2 = c2.get::<F>();
    let c3 = c3.get::<F>();
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let total = n * n;
    while idx < total {
        let row = idx % n;
        let col = idx / n;
        let mut val = c1 * m1[idx] + c2 * m2[idx] + c3 * m3[idx];
        if row == col {
            val += c0;
        }
        out[idx] = val;
        idx += stride;
    }
}

/// Fused pair formation for Padé solve: `lhs = V - U`, `rhs = V + U`.
#[cube(launch_unchecked)]
fn dense_pade_vu_pair_kernel<F: Float + CubeElement>(
    v: &[F],
    u: &[F],
    lhs: &mut [F],
    rhs: &mut [F],
    total_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = total_u32 as usize;
    while idx < total {
        let vv = v[idx];
        let uu = u[idx];
        lhs[idx] = vv - uu;
        rhs[idx] = vv + uu;
        idx += stride;
    }
}

/// In-place fused pair formation for Padé solve: `v <- v - u`, `u <- v + u`
/// (distinct non-aliased buffers `v` and `u`).
#[cube(launch_unchecked)]
fn dense_pade_vu_pair_inplace_kernel<F: Float + CubeElement>(
    v: &mut [F],
    u: &mut [F],
    total_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = total_u32 as usize;
    while idx < total {
        let vv = v[idx];
        let uu = u[idx];
        v[idx] = vv - uu;
        u[idx] = vv + uu;
        idx += stride;
    }
}

/// Column 1-norms (`col_sums[j] = sum_i |A[i, j]|`) for computing `||A||_1` on GPU.
/// Uses 1 CTA per column with coalesced contiguous row loads and block reduction.
#[cube(launch_unchecked)]
fn dense_col_abs_sum_kernel<F: Float + CubeElement>(
    a: &[F],
    col_sums: &mut [F],
    nrows_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let col = CUBE_POS_X as usize;
    let nrows = nrows_u32 as usize;
    let base = col * nrows;
    let mut r = UNIT_POS_X as usize;
    let mut acc = F::new(0.0_f32);
    while r < nrows {
        acc += F::abs(a[base + r]);
        r += block_size;
    }
    let sum: F = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        col_sums[col] = sum;
    }
}

/// Row 1-norms (`row_sums[i] = sum_j |A[i, j]|`) for computing `||A||_inf` on GPU.
#[cube(launch_unchecked)]
fn dense_row_abs_sum_kernel<F: Float + CubeElement>(
    a: &[F],
    row_sums: &mut [F],
    nrows_u32: u32,
    ncols_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    let ncols = ncols_u32 as usize;
    while row < nrows {
        let mut sum = F::new(0.0_f32);
        let mut c = 0usize;
        while c < ncols {
            sum += F::abs(a[c * nrows + row]);
            c += 1;
        }
        row_sums[row] = sum;
        row += stride;
    }
}

/// Extract diagonal entries `diag[i] = A[i, i]` of a square column-major matrix.
#[cube(launch_unchecked)]
fn dense_extract_diag_kernel<F: Float + CubeElement>(a: &[F], diag: &mut [F], n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        diag[i] = a[i * n + i];
        i += stride;
    }
}

/// Dense column-major transpose `dst[col, row] = src[row, col]`.
#[cube(launch_unchecked)]
fn dense_transpose_kernel<F: Float + CubeElement>(
    src: &[F],
    dst: &mut [F],
    nrows_u32: u32,
    ncols_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    let ncols = ncols_u32 as usize;
    let total = nrows * ncols;
    while idx < total {
        let r = idx % nrows;
        let c = idx / nrows;
        dst[r * ncols + c] = src[idx];
        idx += stride;
    }
}

/// Symmetrize `dst = 0.5 * (src + src^T)` for square `n x n`.
#[cube(launch_unchecked)]
fn dense_symmetrize_kernel<F: Float + CubeElement>(src: &[F], dst: &mut [F], n_u32: u32) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let total = n * n;
    let half = F::new(0.5_f32);
    while idx < total {
        let r = idx % n;
        let c = idx / n;
        dst[idx] = half * (src[idx] + src[r * n + c]);
        idx += stride;
    }
}

/// Build stacked `(m + n) x n` QDWH matrix `B = [sqrt_c * X; I_n]`.
#[cube(launch_unchecked)]
fn qdwh_stack_kernel<F: Float + CubeElement>(
    x: &[F],
    b: &mut [F],
    sqrt_c: InputScalar,
    m_u32: u32,
    n_u32: u32,
) {
    let sqrt_c = sqrt_c.get::<F>();
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let mn = m + n;
    let total = mn * n;
    while idx < total {
        let r = idx % mn;
        let c = idx / mn;
        if r < m {
            b[idx] = sqrt_c * x[c * m + r];
        } else {
            let rr = r - m;
            b[idx] = if rr == c {
                F::new(1.0_f32)
            } else {
                F::new(0.0_f32)
            };
        }
        idx += stride;
    }
}

/// Set `(m + n) x n` matrix `Q = [I_n; 0]` prior to `ormqr` for QDWH thin-Q extraction.
#[cube(launch_unchecked)]
fn qdwh_init_q_kernel<F: Float + CubeElement>(q: &mut [F], mn_u32: u32, n_u32: u32) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let mn = mn_u32 as usize;
    let n = n_u32 as usize;
    let total = mn * n;
    while idx < total {
        let r = idx % mn;
        let c = idx / mn;
        q[idx] = if r == c {
            F::new(1.0_f32)
        } else {
            F::new(0.0_f32)
        };
        idx += stride;
    }
}

/// Split stacked `(m + n) x n` orthogonal factor `Q` into `Q1 (m x n)` and `Q2 (n x n)`.
#[cube(launch_unchecked)]
fn qdwh_split_q_kernel<F: Float + CubeElement>(
    q: &[F],
    q1: &mut [F],
    q2: &mut [F],
    m_u32: u32,
    n_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let mn = m + n;
    let total = mn * n;
    while idx < total {
        let r = idx % mn;
        let c = idx / mn;
        if r < m {
            q1[c * m + r] = q[idx];
        } else {
            q2[c * n + (r - m)] = q[idx];
        }
        idx += stride;
    }
}

/// Write vector `v` of length `n` into column `col` of an `n x k` column-major dense matrix.
#[cube(launch_unchecked)]
fn dense_write_col_kernel<F: Float + CubeElement>(
    v: &[F],
    mat: &mut [F],
    n_u32: u32,
    col_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let base = (col_u32 as usize) * n;
    while i < n {
        mat[base + i] = v[i];
        i += stride;
    }
}

/// Read column `col` of an `n x k` column-major dense matrix into vector `v`.
#[cube(launch_unchecked)]
fn dense_read_col_kernel<F: Float + CubeElement>(mat: &[F], v: &mut [F], n_u32: u32, col_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let base = (col_u32 as usize) * n;
    while i < n {
        v[i] = mat[base + i];
        i += stride;
    }
}

/// Partial sum-of-squares reduction for dense Frobenius norm / difference norm.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dense_diff_nrm2_sq_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    partial: &mut [F],
    total_u32: u32,
    #[comptime] is_diff: bool,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = total_u32 as usize;

    let mut acc = F::new(0.0_f32);
    while idx < total {
        let mut d = a[idx];
        if comptime!(is_diff) {
            d -= b[idx];
        }
        acc += d * d;
        idx += stride;
    }

    let sum: F = block_reduce_sum::<F>(acc, WORKGROUP_SIZE as usize, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        partial[CUBE_POS_X as usize] = sum;
    }
}

/// Complex column 1-norms (`col_sums[j] = sum_i |A[i, j]|`) for `zexpm`.
/// Uses 1 CTA per column with coalesced contiguous row loads and block reduction.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn z_dense_col_abs_sum_kernel<F: Float + CubeElement>(
    a_re: &[F],
    a_im: &[F],
    col_sums: &mut [F],
    nrows_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let col = CUBE_POS_X as usize;
    let nrows = nrows_u32 as usize;
    let base = col * nrows;
    let mut r = UNIT_POS_X as usize;
    let mut acc = F::new(0.0_f32);
    while r < nrows {
        let re = a_re[base + r];
        let im = a_im[base + r];
        acc += F::sqrt(re * re + im * im);
        r += block_size;
    }
    let sum: F = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        col_sums[col] = sum;
    }
}

/// GPU-side determinantal scaling for Denman-Beavers `sqrtm`:
/// computes `(c1, c2) = (0.5 * gamma, 0.5 / gamma)` with `gamma = |det(Y) det(Z)|^(-1/(2n))`
/// from the diagonals of LU factors `y_lu` and `z_lu`, and writes `scale_out = [c1, c2, singular]`.
/// Runs as a single CTA of `WORKGROUP_SIZE` threads (zero host sync).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn sqrtm_det_scale_pair_kernel<F: Float + CubeElement>(
    y_lu: &[F],
    z_lu: &[F],
    scale_out: &mut [F],
    inv_neg_2n: InputScalar,
    min_g: InputScalar,
    max_g: InputScalar,
    n_u32: u32,
    #[comptime] use_det_scale: bool,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let inv_neg_2n = inv_neg_2n.get::<F>();
    let min_g = min_g.get::<F>();
    let max_g = max_g.get::<F>();
    let n = n_u32 as usize;
    let stride = WORKGROUP_SIZE as usize;

    let mut i = UNIT_POS_X as usize;
    let mut log_acc = F::new(0.0_f32);
    let mut bad_acc = F::new(0.0_f32);
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    while i < n {
        let diag_idx = i * n + i;
        let dy = F::abs(y_lu[diag_idx]);
        let dz = F::abs(z_lu[diag_idx]);
        if dy > zero && dz > zero {
            if comptime!(use_det_scale) {
                log_acc += cube_ln_pos::<F>(dy) + cube_ln_pos::<F>(dz);
            }
        } else {
            bad_acc += one;
        }
        i += stride;
    }

    let sum_log: F = block_reduce_sum::<F>(log_acc, stride, use_plane, num_warps);
    let sum_bad: F = block_reduce_sum::<F>(bad_acc, stride, use_plane, num_warps);

    if UNIT_POS_X == 0 {
        let half = F::new(0.5_f32);
        let singular = if sum_bad > zero { one } else { zero };
        let mut c1 = half;
        let mut c2 = half;
        if comptime!(use_det_scale) && singular == zero {
            let g = cube_exp_bounded::<F>(sum_log * inv_neg_2n);
            if g > min_g && g < max_g {
                c1 = half * g;
                c2 = half / g;
            }
        }
        scale_out[0] = c1;
        scale_out[1] = c2;
        scale_out[2] = singular;
    }
}

/// Fused Denman-Beavers update + convergence norms:
/// `y <- scale_buf[0] * y + scale_buf[1] * x` while accumulating `||y_new - y_old||_F^2`
/// (`partials[0..num_blocks]`), `||y_new||_F^2` (`partials[num_blocks..2*num_blocks]`),
/// and propagating `partials[2*num_blocks] = scale_buf[2]` (singularity flag).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dense_axpby_scale_buf_diff_nrm2_kernel<F: Float + CubeElement>(
    x: &[F],
    y: &mut [F],
    scale_buf: &[F],
    partials: &mut [F],
    total_u32: u32,
    num_blocks_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let c1 = scale_buf[0];
    let c2 = scale_buf[1];
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = total_u32 as usize;

    let mut diff_acc = F::new(0.0_f32);
    let mut norm_acc = F::new(0.0_f32);
    while idx < total {
        let y_old = y[idx];
        let y_new = c1 * y_old + c2 * x[idx];
        y[idx] = y_new;
        let d = y_new - y_old;
        diff_acc += d * d;
        norm_acc += y_new * y_new;
        idx += stride;
    }

    let diff_sum: F =
        block_reduce_sum::<F>(diff_acc, WORKGROUP_SIZE as usize, use_plane, num_warps);
    let norm_sum: F =
        block_reduce_sum::<F>(norm_acc, WORKGROUP_SIZE as usize, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        let nb = num_blocks_u32 as usize;
        let bid = CUBE_POS_X as usize;
        partials[bid] = diff_sum;
        partials[nb + bid] = norm_sum;
        if bid == 0 {
            partials[2 * nb] = scale_buf[2];
        }
    }
}

/// Elementwise update reading `(c1, c2)` from device buffer `scale_buf`:
/// `y <- scale_buf[0] * y + scale_buf[1] * x`.
#[cube(launch_unchecked)]
fn dense_axpby_scale_buf_kernel<F: Float + CubeElement>(
    x: &[F],
    y: &mut [F],
    scale_buf: &[F],
    total_u32: u32,
) {
    let c1 = scale_buf[0];
    let c2 = scale_buf[1];
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = total_u32 as usize;
    while idx < total {
        y[idx] = c1 * y[idx] + c2 * x[idx];
        idx += stride;
    }
}

/// Single-pass reduction computing both `||a - b||_F^2` (`partials[0..num_blocks]`)
/// and `||b||_F^2` (`partials[num_blocks..2*num_blocks]`) in one host sync.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dense_diff_and_ref_nrm2_sq_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    partials: &mut [F],
    total_u32: u32,
    num_blocks_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = total_u32 as usize;

    let mut diff_acc = F::new(0.0_f32);
    let mut ref_acc = F::new(0.0_f32);
    while idx < total {
        let bv = b[idx];
        let d = a[idx] - bv;
        diff_acc += d * d;
        ref_acc += bv * bv;
        idx += stride;
    }

    let diff_sum: F =
        block_reduce_sum::<F>(diff_acc, WORKGROUP_SIZE as usize, use_plane, num_warps);
    let ref_sum: F = block_reduce_sum::<F>(ref_acc, WORKGROUP_SIZE as usize, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        let nb = num_blocks_u32 as usize;
        let bid = CUBE_POS_X as usize;
        partials[bid] = diff_sum;
        partials[nb + bid] = ref_sum;
    }
}

/// Complex Padé linear combination with real coefficients:
/// `out = c0 * I + c1 * m1 + c2 * m2 + c3 * m3`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn z_dense_pade_comb4_real_kernel<F: Float + CubeElement>(
    m1: &[F],
    m2: &[F],
    m3: &[F],
    out: &mut [F],
    c0: InputScalar,
    c1: InputScalar,
    c2: InputScalar,
    c3: InputScalar,
    n_u32: u32,
    #[comptime] add_diag: bool,
) {
    let c0 = c0.get::<F>();
    let c1 = c1.get::<F>();
    let c2 = c2.get::<F>();
    let c3 = c3.get::<F>();
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let total = n * n;
    while idx < total {
        let mut val = c1 * m1[idx] + c2 * m2[idx] + c3 * m3[idx];
        if comptime!(add_diag) {
            let row = idx % n;
            let col = idx / n;
            if row == col {
                val += c0;
            }
        }
        out[idx] = val;
        idx += stride;
    }
}

// ============================================================================
// Internal GPU Dense Helpers
// ============================================================================

fn dense_set_eye_into<F: Float + CubeElement>(client: &Client, m: &mut DenseMatrix<F>) {
    let n = m.nrows();
    if n == 0 {
        return;
    }
    let total = n * n;
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        dense_set_eye_kernel::launch_unchecked::<F>(client, cc, cd, m.as_array_arg(), n as u32);
    }
}

fn dense_eye<F: Float + CubeElement>(client: &Client, n: usize) -> DenseMatrix<F> {
    let mut m = DenseMatrix::<F>::uninit(client, n, n);
    dense_set_eye_into(client, &mut m);
    m
}

fn dense_scale_copy<F: Float + CubeElement>(
    client: &Client,
    src: &DenseMatrix<F>,
    alpha: F,
) -> DenseMatrix<F> {
    let dst = DenseMatrix::<F>::uninit(client, src.nrows(), src.ncols());
    let total = src.nrows() * src.ncols();
    if total == 0 {
        return dst;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        dense_scale_copy_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            src.as_array_arg(),
            dst.as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            total as u32,
        );
    }
    dst
}

fn dense_axpby<F: Float + CubeElement>(
    client: &Client,
    alpha: F,
    x: &DenseMatrix<F>,
    beta: F,
    y: &mut DenseMatrix<F>,
) {
    let total = x.nrows() * x.ncols();
    if total == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        dense_axpby_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            x.as_array_arg(),
            y.as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            InputScalar::new(beta, F::elem_type_native()),
            total as u32,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn dense_pade_comb4<F: Float + CubeElement>(
    client: &Client,
    n: usize,
    c0: F,
    c1: F,
    m1: &DenseMatrix<F>,
    c2: F,
    m2: &DenseMatrix<F>,
    c3: F,
    m3: &DenseMatrix<F>,
    out: &mut DenseMatrix<F>,
) {
    let total = n * n;
    if total == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        dense_pade_comb4_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            m1.as_array_arg(),
            m2.as_array_arg(),
            m3.as_array_arg(),
            out.as_array_arg(),
            InputScalar::new(c0, F::elem_type_native()),
            InputScalar::new(c1, F::elem_type_native()),
            InputScalar::new(c2, F::elem_type_native()),
            InputScalar::new(c3, F::elem_type_native()),
            n as u32,
        );
    }
}

fn dense_one_norm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
) -> Result<f64> {
    if a.nrows() == 0 || a.ncols() == 0 {
        return Ok(0.0);
    }
    let col_sums = DeviceVec::<F>::uninit(client, a.ncols());
    let (use_plane, num_warps) = plane_reduce_params(client);
    unsafe {
        dense_col_abs_sum_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(a.ncols() as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            a.as_array_arg(),
            col_sums.as_array_arg(),
            a.nrows() as u32,
            WORKGROUP_SIZE as usize,
            use_plane,
            num_warps,
        );
    }
    let host = col_sums.to_vec(client)?;
    Ok(host
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .fold(0.0_f64, f64::max))
}

fn dense_inf_norm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
) -> Result<f64> {
    if a.nrows() == 0 || a.ncols() == 0 {
        return Ok(0.0);
    }
    let row_sums = DeviceVec::<F>::uninit(client, a.nrows());
    let (cc, cd) = launch_config_1d(a.nrows());
    unsafe {
        dense_row_abs_sum_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            row_sums.as_array_arg(),
            a.nrows() as u32,
            a.ncols() as u32,
        );
    }
    let host = row_sums.to_vec(client)?;
    Ok(host
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .fold(0.0_f64, f64::max))
}

fn dense_fro_norm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
) -> Result<f64> {
    let total = a.nrows() * a.ncols();
    if total == 0 {
        return Ok(0.0);
    }
    let blocks = total.div_ceil(WORKGROUP_SIZE as usize).min(256);
    let partial = DeviceVec::<F>::uninit(client, blocks);
    let (use_plane, num_warps) = plane_reduce_params(client);
    unsafe {
        dense_diff_nrm2_sq_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(blocks as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            a.as_array_arg(),
            a.as_array_arg(),
            partial.as_array_arg(),
            total as u32,
            false,
            use_plane,
            num_warps,
        );
    }
    let host = partial.to_vec(client)?;
    let sum: f64 = host
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .sum();
    Ok(sum.sqrt())
}

fn dense_diff_fro_norm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DenseMatrix<F>,
) -> Result<f64> {
    let total = a.nrows() * a.ncols();
    if total == 0 {
        return Ok(0.0);
    }
    let blocks = total.div_ceil(WORKGROUP_SIZE as usize).min(256);
    let partial = DeviceVec::<F>::uninit(client, blocks);
    let (use_plane, num_warps) = plane_reduce_params(client);
    unsafe {
        dense_diff_nrm2_sq_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(blocks as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            a.as_array_arg(),
            b.as_array_arg(),
            partial.as_array_arg(),
            total as u32,
            true,
            use_plane,
            num_warps,
        );
    }
    let host = partial.to_vec(client)?;
    let sum: f64 = host
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .sum();
    Ok(sum.sqrt())
}

fn dense_diff_and_ref_fro_norms<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DenseMatrix<F>,
) -> Result<(f64, f64)> {
    let total = a.nrows() * a.ncols();
    if total == 0 {
        return Ok((0.0, 0.0));
    }
    let blocks = total.div_ceil(WORKGROUP_SIZE as usize).min(256);
    let partials = DeviceVec::<F>::uninit(client, 2 * blocks);
    let (use_plane, num_warps) = plane_reduce_params(client);
    unsafe {
        dense_diff_and_ref_nrm2_sq_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(blocks as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            a.as_array_arg(),
            b.as_array_arg(),
            partials.as_array_arg(),
            total as u32,
            blocks as u32,
            use_plane,
            num_warps,
        );
    }
    let host = partials.to_vec(client)?;
    let diff_sq: f64 = host[..blocks]
        .iter()
        .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0))
        .sum();
    let ref_sq: f64 = host[blocks..2 * blocks]
        .iter()
        .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0))
        .sum();
    Ok((diff_sq.max(0.0).sqrt(), ref_sq.max(0.0).sqrt()))
}

fn dense_transpose<F: Float + CubeElement>(client: &Client, a: &DenseMatrix<F>) -> DenseMatrix<F> {
    let out = DenseMatrix::<F>::uninit(client, a.ncols(), a.nrows());
    let total = a.nrows() * a.ncols();
    if total == 0 {
        return out;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        dense_transpose_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            out.as_array_arg(),
            a.nrows() as u32,
            a.ncols() as u32,
        );
    }
    out
}

fn z_dense_eye<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    n: usize,
) -> ComplexDenseMatrix<F> {
    let m = ComplexDenseMatrix::<F>::zeros(client, n, n);
    if n == 0 {
        return m;
    }
    let total = n * n;
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        dense_set_eye_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            m.re().as_array_arg(),
            n as u32,
        );
    }
    m
}

fn z_dense_scale_real_copy<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    src: &ComplexDenseMatrix<F>,
    alpha: F,
) -> ComplexDenseMatrix<F> {
    let dst = ComplexDenseMatrix::<F>::zeros(client, src.nrows(), src.ncols());
    let total = src.nrows() * src.ncols();
    if total == 0 {
        return dst;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        dense_scale_copy_kernel::launch_unchecked::<F>(
            client,
            cc.clone(),
            cd,
            src.re().as_array_arg(),
            dst.re().as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            total as u32,
        );
        dense_scale_copy_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            src.im().as_array_arg(),
            dst.im().as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            total as u32,
        );
    }
    dst
}

fn z_dense_one_norm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &ComplexDenseMatrix<F>,
) -> Result<f64> {
    if a.nrows() == 0 || a.ncols() == 0 {
        return Ok(0.0);
    }
    let col_sums = DeviceVec::<F>::uninit(client, a.ncols());
    let (use_plane, num_warps) = plane_reduce_params(client);
    unsafe {
        z_dense_col_abs_sum_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(a.ncols() as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            a.re().as_array_arg(),
            a.im().as_array_arg(),
            col_sums.as_array_arg(),
            a.nrows() as u32,
            WORKGROUP_SIZE as usize,
            use_plane,
            num_warps,
        );
    }
    let host = col_sums.to_vec(client)?;
    Ok(host
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .fold(0.0_f64, f64::max))
}

#[allow(clippy::too_many_arguments)]
fn z_dense_pade_comb4<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    n: usize,
    c0: F,
    c1: F,
    m1: &ComplexDenseMatrix<F>,
    c2: F,
    m2: &ComplexDenseMatrix<F>,
    c3: F,
    m3: &ComplexDenseMatrix<F>,
    out: &mut ComplexDenseMatrix<F>,
) {
    let total = n * n;
    if total == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        z_dense_pade_comb4_real_kernel::launch_unchecked::<F>(
            client,
            cc.clone(),
            cd,
            m1.re().as_array_arg(),
            m2.re().as_array_arg(),
            m3.re().as_array_arg(),
            out.re().as_array_arg(),
            InputScalar::new(c0, F::elem_type_native()),
            InputScalar::new(c1, F::elem_type_native()),
            InputScalar::new(c2, F::elem_type_native()),
            InputScalar::new(c3, F::elem_type_native()),
            n as u32,
            true,
        );
        z_dense_pade_comb4_real_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            m1.im().as_array_arg(),
            m2.im().as_array_arg(),
            m3.im().as_array_arg(),
            out.im().as_array_arg(),
            InputScalar::new(F::new(0.0), F::elem_type_native()),
            InputScalar::new(c1, F::elem_type_native()),
            InputScalar::new(c2, F::elem_type_native()),
            InputScalar::new(c3, F::elem_type_native()),
            n as u32,
            false,
        );
    }
}

fn z_dense_axpby_real<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    alpha: F,
    x: &ComplexDenseMatrix<F>,
    beta: F,
    y: &mut ComplexDenseMatrix<F>,
) {
    let total = x.nrows() * x.ncols();
    if total == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        dense_axpby_kernel::launch_unchecked::<F>(
            client,
            cc.clone(),
            cd,
            x.re().as_array_arg(),
            y.re().as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            InputScalar::new(beta, F::elem_type_native()),
            total as u32,
        );
        dense_axpby_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            x.im().as_array_arg(),
            y.im().as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            InputScalar::new(beta, F::elem_type_native()),
            total as u32,
        );
    }
}

fn z_dense_fro_norm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &ComplexDenseMatrix<F>,
) -> Result<f64> {
    let total = a.nrows() * a.ncols();
    if total == 0 {
        return Ok(0.0);
    }
    let blocks = total.div_ceil(WORKGROUP_SIZE as usize).min(256);
    let partial_re = DeviceVec::<F>::zeros(client, blocks);
    let partial_im = DeviceVec::<F>::zeros(client, blocks);
    let (use_plane, num_warps) = plane_reduce_params(client);
    unsafe {
        dense_diff_nrm2_sq_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(blocks as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            a.re().as_array_arg(),
            a.re().as_array_arg(),
            partial_re.as_array_arg(),
            total as u32,
            false,
            use_plane,
            num_warps,
        );
        dense_diff_nrm2_sq_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(blocks as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            a.im().as_array_arg(),
            a.im().as_array_arg(),
            partial_im.as_array_arg(),
            total as u32,
            false,
            use_plane,
            num_warps,
        );
    }
    let s1: f64 = partial_re
        .to_vec(client)?
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .sum();
    let s2: f64 = partial_im
        .to_vec(client)?
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .sum();
    Ok((s1 + s2).sqrt())
}

fn z_dense_diff_fro_norm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &ComplexDenseMatrix<F>,
    b: &ComplexDenseMatrix<F>,
) -> Result<f64> {
    let total = a.nrows() * a.ncols();
    if total == 0 {
        return Ok(0.0);
    }
    let blocks = total.div_ceil(WORKGROUP_SIZE as usize).min(256);
    let partial_re = DeviceVec::<F>::zeros(client, blocks);
    let partial_im = DeviceVec::<F>::zeros(client, blocks);
    let (use_plane, num_warps) = plane_reduce_params(client);
    unsafe {
        dense_diff_nrm2_sq_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(blocks as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            a.re().as_array_arg(),
            b.re().as_array_arg(),
            partial_re.as_array_arg(),
            total as u32,
            true,
            use_plane,
            num_warps,
        );
        dense_diff_nrm2_sq_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(blocks as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            a.im().as_array_arg(),
            b.im().as_array_arg(),
            partial_im.as_array_arg(),
            total as u32,
            true,
            use_plane,
            num_warps,
        );
    }
    let s1: f64 = partial_re
        .to_vec(client)?
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .sum();
    let s2: f64 = partial_im
        .to_vec(client)?
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .sum();
    Ok((s1 + s2).sqrt())
}

// ============================================================================
// Higham (2005 / 2009) Padé Coefficients & Scaling Parameters
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum PadeDegree {
    D3,
    D5,
    D7,
    D9,
    D13,
}

fn select_pade_degree_and_squarings(norm1: f64, is_f64: bool) -> (PadeDegree, u32) {
    if is_f64 {
        const THETA3: f64 = 1.495_585_217_958_292e-2;
        const THETA5: f64 = 2.539_398_330_063_23e-1;
        const THETA7: f64 = 9.504_178_996_162_932e-1;
        const THETA9: f64 = 2.097_847_961_257_068;
        const THETA13: f64 = 5.371_920_351_148_152;
        if norm1 <= THETA3 {
            (PadeDegree::D3, 0)
        } else if norm1 <= THETA5 {
            (PadeDegree::D5, 0)
        } else if norm1 <= THETA7 {
            (PadeDegree::D7, 0)
        } else if norm1 <= THETA9 {
            (PadeDegree::D9, 0)
        } else if norm1 <= THETA13 {
            (PadeDegree::D13, 0)
        } else {
            let s = (norm1 / THETA13).log2().ceil().max(0.0) as u32;
            (PadeDegree::D13, s)
        }
    } else {
        // Higham (2009) IEEE-754 single-precision thresholds; [7/7] reaches full f32 precision.
        const THETA3: f64 = 4.258_730_016_922_831e-1;
        const THETA5: f64 = 1.880_152_677_804_762;
        const THETA7: f64 = 3.925_724_783_138_66;
        if norm1 <= THETA3 {
            (PadeDegree::D3, 0)
        } else if norm1 <= THETA5 {
            (PadeDegree::D5, 0)
        } else if norm1 <= THETA7 {
            (PadeDegree::D7, 0)
        } else {
            let s = (norm1 / THETA7).log2().ceil().max(0.0) as u32;
            (PadeDegree::D7, s)
        }
    }
}

// Normalized Higham (2005/2009) Padé coefficients b_k / b_0 so c_0 = 1.0 (avoids f32 overflow).
const PADE3: [f64; 4] = [1.0, 60.0 / 120.0, 12.0 / 120.0, 1.0 / 120.0];
const PADE5: [f64; 6] = [
    1.0,
    15_120.0 / 30_240.0,
    3_360.0 / 30_240.0,
    420.0 / 30_240.0,
    30.0 / 30_240.0,
    1.0 / 30_240.0,
];
const PADE7: [f64; 8] = [
    1.0,
    8_648_640.0 / 17_297_280.0,
    1_995_840.0 / 17_297_280.0,
    277_200.0 / 17_297_280.0,
    25_200.0 / 17_297_280.0,
    1_512.0 / 17_297_280.0,
    56.0 / 17_297_280.0,
    1.0 / 17_297_280.0,
];
const PADE9: [f64; 10] = [
    1.0,
    8_821_612_800.0 / 17_643_225_600.0,
    2_075_673_600.0 / 17_643_225_600.0,
    302_702_400.0 / 17_643_225_600.0,
    30_270_240.0 / 17_643_225_600.0,
    2_162_160.0 / 17_643_225_600.0,
    110_880.0 / 17_643_225_600.0,
    3_960.0 / 17_643_225_600.0,
    90.0 / 17_643_225_600.0,
    1.0 / 17_643_225_600.0,
];
const PADE13: [f64; 14] = [
    1.0,
    32_382_376_266_240_000.0 / 64_764_752_532_480_000.0,
    7_771_770_303_897_600.0 / 64_764_752_532_480_000.0,
    1_187_353_796_428_800.0 / 64_764_752_532_480_000.0,
    129_060_195_264_000.0 / 64_764_752_532_480_000.0,
    10_559_470_521_600.0 / 64_764_752_532_480_000.0,
    670_442_572_800.0 / 64_764_752_532_480_000.0,
    33_522_128_640.0 / 64_764_752_532_480_000.0,
    1_323_241_920.0 / 64_764_752_532_480_000.0,
    40_840_800.0 / 64_764_752_532_480_000.0,
    960_960.0 / 64_764_752_532_480_000.0,
    16_380.0 / 64_764_752_532_480_000.0,
    182.0 / 64_764_752_532_480_000.0,
    1.0 / 64_764_752_532_480_000.0,
];

#[inline]
fn f_from<F: Float + CubeElement + num_traits::Float>(v: f64) -> F {
    <F as num_traits::NumCast>::from(v).unwrap_or_else(|| F::new(0.0))
}

// ============================================================================
// 1. Dense Matrix Exponential: `expm` & `zexpm`
// ============================================================================

/// Compute the dense real matrix exponential `exp(A)` on GPU.
///
/// Uses Higham's (2005/2009) scaling-and-squaring algorithm with diagonal Padé
/// approximants (`[3/3], [5/5], [7/7], [9/9], [13/13]` for `f64`; `[3/3], [5/5], [7/7]`
/// for `f32`). Based on the 1-norm `‖A‖₁`, the algorithm selects the optimal Padé degree
/// and scaling exponent `s ≥ 0`, evaluates `B = 2^(−s) A` via Paterson–Stockmeyer powers
/// (`gemm`), solves `(V − U) R = V + U` with GPU LU factorization (`getrf` + `getrs`),
/// and applies `s` repeated GPU squarings `R ← R²`.
///
/// # Parameters
///
/// - `client`: CubeCL GPU compute client.
/// - `a`: Square `n × n` real dense matrix `A` on GPU.
///
/// # Returns
///
/// A dense `n × n` matrix on GPU containing `exp(A)` (returns an empty `0 × 0` matrix
/// when `n == 0`, and the `n × n` identity matrix when `‖A‖₁ == 0`).
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::SingularMatrix`] if the Padé denominator `V − U` is numerically
///   singular during GPU LU factorization (`getrf`).
/// - GPU BLAS/LAPACK or device-transfer errors propagated from underlying primitives.
///
/// # References
///
/// - N. J. Higham (2005), *The Scaling and Squaring Method for the Matrix Exponential
///   Revisited*, SIAM J. Matrix Anal. Appl. 26(4), 1179–1193.
/// - N. J. Higham (2009), *The Scaling and Squaring Method for the Matrix Exponential
///   Revisited*, SIAM Review 51(4), 747–764.
pub fn expm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
) -> Result<DenseMatrix<F>> {
    crate::context::require_float_support::<F>(client, "expm")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "expm (matrix must be square)",
            expected: n,
            actual: a.ncols(),
        });
    }
    if n == 0 {
        return Ok(DenseMatrix::zeros(client, 0, 0));
    }

    let norm1 = dense_one_norm(client, a)?;
    if norm1 == 0.0 {
        return Ok(dense_eye(client, n));
    }

    let is_f64 = size_of::<F>() >= 8;
    let (deg, s) = select_pade_degree_and_squarings(norm1, is_f64);

    let b_scaled;
    let b: &DenseMatrix<F> = if s > 0 {
        let scale = f_from::<F>(0.5_f64.powi(s as i32));
        b_scaled = dense_scale_copy(client, a, scale);
        &b_scaled
    } else {
        a
    };

    let one = F::new(1.0);
    let zero = F::new(0.0);

    let mut b2 = DenseMatrix::<F>::uninit(client, n, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        one,
        b,
        b,
        zero,
        &mut b2,
    )?;

    let mut u = DenseMatrix::<F>::uninit(client, n, n);
    let mut v = DenseMatrix::<F>::uninit(client, n, n);
    let mut w = DenseMatrix::<F>::uninit(client, n, n);

    match deg {
        PadeDegree::D3 => {
            dense_pade_comb4(
                client,
                n,
                f_from(PADE3[1]),
                f_from(PADE3[3]),
                &b2,
                zero,
                &b2,
                zero,
                &b2,
                &mut w,
            );
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                b,
                &w,
                zero,
                &mut u,
            )?;
            dense_pade_comb4(
                client,
                n,
                f_from(PADE3[0]),
                f_from(PADE3[2]),
                &b2,
                zero,
                &b2,
                zero,
                &b2,
                &mut v,
            );
        }
        PadeDegree::D5 => {
            let mut b4 = DenseMatrix::<F>::uninit(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &b2,
                zero,
                &mut b4,
            )?;
            dense_pade_comb4(
                client,
                n,
                f_from(PADE5[1]),
                f_from(PADE5[3]),
                &b2,
                f_from(PADE5[5]),
                &b4,
                zero,
                &b2,
                &mut w,
            );
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                b,
                &w,
                zero,
                &mut u,
            )?;
            dense_pade_comb4(
                client,
                n,
                f_from(PADE5[0]),
                f_from(PADE5[2]),
                &b2,
                f_from(PADE5[4]),
                &b4,
                zero,
                &b2,
                &mut v,
            );
        }
        PadeDegree::D7 => {
            let mut b4 = DenseMatrix::<F>::uninit(client, n, n);
            let mut b6 = DenseMatrix::<F>::uninit(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &b2,
                zero,
                &mut b4,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &b4,
                zero,
                &mut b6,
            )?;
            dense_pade_comb4(
                client,
                n,
                f_from(PADE7[1]),
                f_from(PADE7[3]),
                &b2,
                f_from(PADE7[5]),
                &b4,
                f_from(PADE7[7]),
                &b6,
                &mut w,
            );
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                b,
                &w,
                zero,
                &mut u,
            )?;
            dense_pade_comb4(
                client,
                n,
                f_from(PADE7[0]),
                f_from(PADE7[2]),
                &b2,
                f_from(PADE7[4]),
                &b4,
                f_from(PADE7[6]),
                &b6,
                &mut v,
            );
        }
        PadeDegree::D9 => {
            let mut b4 = DenseMatrix::<F>::uninit(client, n, n);
            let mut b6 = DenseMatrix::<F>::uninit(client, n, n);
            let mut b8 = DenseMatrix::<F>::uninit(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &b2,
                zero,
                &mut b4,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &b4,
                zero,
                &mut b6,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b4,
                &b4,
                zero,
                &mut b8,
            )?;
            dense_pade_comb4(
                client,
                n,
                f_from(PADE9[1]),
                f_from(PADE9[3]),
                &b2,
                f_from(PADE9[5]),
                &b4,
                f_from(PADE9[7]),
                &b6,
                &mut w,
            );
            dense_axpby(client, f_from(PADE9[9]), &b8, one, &mut w);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                b,
                &w,
                zero,
                &mut u,
            )?;
            dense_pade_comb4(
                client,
                n,
                f_from(PADE9[0]),
                f_from(PADE9[2]),
                &b2,
                f_from(PADE9[4]),
                &b4,
                f_from(PADE9[6]),
                &b6,
                &mut v,
            );
            dense_axpby(client, f_from(PADE9[8]), &b8, one, &mut v);
        }
        PadeDegree::D13 => {
            let mut b4 = DenseMatrix::<F>::uninit(client, n, n);
            let mut b6 = DenseMatrix::<F>::uninit(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &b2,
                zero,
                &mut b4,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &b4,
                zero,
                &mut b6,
            )?;

            // U = B * (B6 * (c13*B6 + c11*B4 + c9*B2) + c7*B6 + c5*B4 + c3*B2 + c1*I)
            let mut hi = DenseMatrix::<F>::uninit(client, n, n);
            dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE13[9]),
                &b2,
                f_from(PADE13[11]),
                &b4,
                f_from(PADE13[13]),
                &b6,
                &mut hi,
            );
            dense_pade_comb4(
                client,
                n,
                f_from(PADE13[1]),
                f_from(PADE13[3]),
                &b2,
                f_from(PADE13[5]),
                &b4,
                f_from(PADE13[7]),
                &b6,
                &mut w,
            );
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b6,
                &hi,
                one,
                &mut w,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                b,
                &w,
                zero,
                &mut u,
            )?;

            // V = B6 * (c12*B6 + c10*B4 + c8*B2) + c6*B6 + c4*B4 + c2*B2 + c0*I
            dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE13[8]),
                &b2,
                f_from(PADE13[10]),
                &b4,
                f_from(PADE13[12]),
                &b6,
                &mut hi,
            );
            dense_pade_comb4(
                client,
                n,
                f_from(PADE13[0]),
                f_from(PADE13[2]),
                &b2,
                f_from(PADE13[4]),
                &b4,
                f_from(PADE13[6]),
                &b6,
                &mut v,
            );
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b6,
                &hi,
                one,
                &mut v,
            )?;
        }
    }

    // Solve (V - U) R = V + U in-place: v <- V - U, u <- V + U
    let total = n * n;
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        dense_pade_vu_pair_inplace_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            v.as_array_arg(),
            u.as_array_arg(),
            total as u32,
        );
    }
    let mut lhs = v;
    let mut r = u;
    let (ipiv, status) = getrf_device_status(client, &mut lhs)?;
    getrs(client, Transpose::NoTrans, &lhs, &ipiv, &mut r)?;

    // Repeated squaring: R <- R^(2^s)
    if s > 0 {
        let mut tmp = DenseMatrix::<F>::uninit(client, n, n);
        for _ in 0..s {
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &r,
                &r,
                zero,
                &mut tmp,
            )?;
            core::mem::swap(&mut r, &mut tmp);
        }
    }

    status.check(client)?;
    Ok(r)
}

/// Compute the dense complex matrix exponential `exp(A)` on GPU.
///
/// Complex counterpart of [`expm`], using Higham's (2005/2009) scaling-and-squaring
/// algorithm with diagonal Padé approximants (`[3/3]..=[13/13]` for `f64`,
/// `[3/3]..=[7/7]` for `f32`) built on GPU complex BLAS-3 (`zgemm`) and LAPACK
/// (`zgetrf` + `zgetrs`).
///
/// # Parameters
///
/// - `client`: CubeCL GPU compute client.
/// - `a`: Square `n × n` complex dense matrix `A ∈ ℂ^(n × n)` on GPU.
///
/// # Returns
///
/// A complex dense `n × n` matrix on GPU containing `exp(A)` (returns an empty `0 × 0`
/// matrix when `n == 0`, and the complex `n × n` identity matrix when `‖A‖₁ == 0`).
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::SingularMatrix`] if the Padé denominator `V − U` is numerically
///   singular during GPU complex LU factorization (`zgetrf`).
/// - GPU complex BLAS/LAPACK or device-transfer errors propagated from underlying ops.
///
/// # References
///
/// - N. J. Higham (2005), *The Scaling and Squaring Method for the Matrix Exponential
///   Revisited*, SIAM J. Matrix Anal. Appl. 26(4), 1179–1193.
/// - N. J. Higham (2009), *The Scaling and Squaring Method for the Matrix Exponential
///   Revisited*, SIAM Review 51(4), 747–764.
pub fn zexpm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &ComplexDenseMatrix<F>,
) -> Result<ComplexDenseMatrix<F>> {
    crate::context::require_float_support::<F>(client, "zexpm")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zexpm (matrix must be square)",
            expected: n,
            actual: a.ncols(),
        });
    }
    if n == 0 {
        return Ok(ComplexDenseMatrix::zeros(client, 0, 0));
    }

    let norm1 = z_dense_one_norm(client, a)?;
    if norm1 == 0.0 {
        return Ok(z_dense_eye(client, n));
    }

    let is_f64 = size_of::<F>() >= 8;
    let (deg, s) = select_pade_degree_and_squarings(norm1, is_f64);

    let b = if s > 0 {
        let scale = f_from::<F>(0.5_f64.powi(s as i32));
        z_dense_scale_real_copy(client, a, scale)
    } else {
        a.clone_device(client)?
    };

    let one_c = Complex::one();
    let zero_c = Complex::zero();
    let zero = F::new(0.0);
    let one = F::new(1.0);

    let mut b2 = ComplexDenseMatrix::<F>::zeros(client, n, n);
    zgemm(
        client,
        ComplexOp::NoTrans,
        ComplexOp::NoTrans,
        one_c,
        &b,
        &b,
        zero_c,
        &mut b2,
    )?;

    let mut u = ComplexDenseMatrix::<F>::zeros(client, n, n);
    let mut v = ComplexDenseMatrix::<F>::zeros(client, n, n);
    let mut w = ComplexDenseMatrix::<F>::zeros(client, n, n);

    match deg {
        PadeDegree::D3 => {
            z_dense_pade_comb4(
                client,
                n,
                f_from(PADE3[1]),
                f_from(PADE3[3]),
                &b2,
                zero,
                &b2,
                zero,
                &b2,
                &mut w,
            );
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                one_c,
                &b,
                &w,
                zero_c,
                &mut u,
            )?;
            z_dense_pade_comb4(
                client,
                n,
                f_from(PADE3[0]),
                f_from(PADE3[2]),
                &b2,
                zero,
                &b2,
                zero,
                &b2,
                &mut v,
            );
        }
        PadeDegree::D5 => {
            let mut b4 = ComplexDenseMatrix::<F>::zeros(client, n, n);
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                one_c,
                &b2,
                &b2,
                zero_c,
                &mut b4,
            )?;
            z_dense_pade_comb4(
                client,
                n,
                f_from(PADE5[1]),
                f_from(PADE5[3]),
                &b2,
                f_from(PADE5[5]),
                &b4,
                zero,
                &b2,
                &mut w,
            );
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                one_c,
                &b,
                &w,
                zero_c,
                &mut u,
            )?;
            z_dense_pade_comb4(
                client,
                n,
                f_from(PADE5[0]),
                f_from(PADE5[2]),
                &b2,
                f_from(PADE5[4]),
                &b4,
                zero,
                &b2,
                &mut v,
            );
        }
        PadeDegree::D7 => {
            let mut b4 = ComplexDenseMatrix::<F>::zeros(client, n, n);
            let mut b6 = ComplexDenseMatrix::<F>::zeros(client, n, n);
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                one_c,
                &b2,
                &b2,
                zero_c,
                &mut b4,
            )?;
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                one_c,
                &b2,
                &b4,
                zero_c,
                &mut b6,
            )?;
            z_dense_pade_comb4(
                client,
                n,
                f_from(PADE7[1]),
                f_from(PADE7[3]),
                &b2,
                f_from(PADE7[5]),
                &b4,
                f_from(PADE7[7]),
                &b6,
                &mut w,
            );
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                one_c,
                &b,
                &w,
                zero_c,
                &mut u,
            )?;
            z_dense_pade_comb4(
                client,
                n,
                f_from(PADE7[0]),
                f_from(PADE7[2]),
                &b2,
                f_from(PADE7[4]),
                &b4,
                f_from(PADE7[6]),
                &b6,
                &mut v,
            );
        }
        PadeDegree::D9 => {
            let mut b4 = ComplexDenseMatrix::<F>::zeros(client, n, n);
            let mut b6 = ComplexDenseMatrix::<F>::zeros(client, n, n);
            let mut b8 = ComplexDenseMatrix::<F>::zeros(client, n, n);
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                one_c,
                &b2,
                &b2,
                zero_c,
                &mut b4,
            )?;
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                one_c,
                &b2,
                &b4,
                zero_c,
                &mut b6,
            )?;
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                one_c,
                &b4,
                &b4,
                zero_c,
                &mut b8,
            )?;
            z_dense_pade_comb4(
                client,
                n,
                f_from(PADE9[1]),
                f_from(PADE9[3]),
                &b2,
                f_from(PADE9[5]),
                &b4,
                f_from(PADE9[7]),
                &b6,
                &mut w,
            );
            z_dense_axpby_real(client, f_from(PADE9[9]), &b8, one, &mut w);
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                one_c,
                &b,
                &w,
                zero_c,
                &mut u,
            )?;
            z_dense_pade_comb4(
                client,
                n,
                f_from(PADE9[0]),
                f_from(PADE9[2]),
                &b2,
                f_from(PADE9[4]),
                &b4,
                f_from(PADE9[6]),
                &b6,
                &mut v,
            );
            z_dense_axpby_real(client, f_from(PADE9[8]), &b8, one, &mut v);
        }
        PadeDegree::D13 => {
            let mut b4 = ComplexDenseMatrix::<F>::zeros(client, n, n);
            let mut b6 = ComplexDenseMatrix::<F>::zeros(client, n, n);
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                one_c,
                &b2,
                &b2,
                zero_c,
                &mut b4,
            )?;
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                one_c,
                &b2,
                &b4,
                zero_c,
                &mut b6,
            )?;

            let mut hi = ComplexDenseMatrix::<F>::zeros(client, n, n);
            z_dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE13[9]),
                &b2,
                f_from(PADE13[11]),
                &b4,
                f_from(PADE13[13]),
                &b6,
                &mut hi,
            );
            z_dense_pade_comb4(
                client,
                n,
                f_from(PADE13[1]),
                f_from(PADE13[3]),
                &b2,
                f_from(PADE13[5]),
                &b4,
                f_from(PADE13[7]),
                &b6,
                &mut w,
            );
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                one_c,
                &b6,
                &hi,
                one_c,
                &mut w,
            )?;
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                one_c,
                &b,
                &w,
                zero_c,
                &mut u,
            )?;

            z_dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE13[8]),
                &b2,
                f_from(PADE13[10]),
                &b4,
                f_from(PADE13[12]),
                &b6,
                &mut hi,
            );
            z_dense_pade_comb4(
                client,
                n,
                f_from(PADE13[0]),
                f_from(PADE13[2]),
                &b2,
                f_from(PADE13[4]),
                &b4,
                f_from(PADE13[6]),
                &b6,
                &mut v,
            );
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                one_c,
                &b6,
                &hi,
                one_c,
                &mut v,
            )?;
        }
    }

    let mut lhs = ComplexDenseMatrix::<F>::zeros(client, n, n);
    let mut r = ComplexDenseMatrix::<F>::zeros(client, n, n);
    let total = n * n;
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        dense_pade_vu_pair_kernel::launch_unchecked::<F>(
            client,
            cc.clone(),
            cd,
            v.re().as_array_arg(),
            u.re().as_array_arg(),
            lhs.re().as_array_arg(),
            r.re().as_array_arg(),
            total as u32,
        );
        dense_pade_vu_pair_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            v.im().as_array_arg(),
            u.im().as_array_arg(),
            lhs.im().as_array_arg(),
            r.im().as_array_arg(),
            total as u32,
        );
    }
    let ipiv = zgetrf(client, &mut lhs)?;
    zgetrs(client, ComplexOp::NoTrans, &lhs, &ipiv, &mut r)?;

    if s > 0 {
        let mut tmp = ComplexDenseMatrix::<F>::zeros(client, n, n);
        for _ in 0..s {
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                one_c,
                &r,
                &r,
                zero_c,
                &mut tmp,
            )?;
            core::mem::swap(&mut r, &mut tmp);
        }
    }

    Ok(r)
}

// ============================================================================
// 2. Dense Matrix Square Root: `sqrtm` & `zsqrtm` (Scaled Denman–Beavers)
// ============================================================================

/// Configuration for the scaled Denman–Beavers dense matrix square root
/// ([`sqrtm`] and [`zsqrtm`]).
///
/// # Common Use Cases
///
/// - Computing `A^(1/2)` and `A^(−1/2)` for covariance whitening, Fréchet means on the SPD
///   manifold, and Riemannian geometry.
/// - Repeated square-root argument reduction inside [`logm`] and [`zlogm`].
#[derive(Debug, Clone, Copy)]
pub struct SqrtmConfig {
    /// Maximum number of Denman–Beavers iterations (default: `50`).
    pub max_iters: usize,
    /// Relative iterate change tolerance `‖Y_{k+1} − Y_k‖_F / max(‖Y_{k+1}‖_F, 1e-30)`
    /// (default: `0.0`, which selects `1e-12` for `f64` and `1e-5` for `f32`).
    pub tol: f64,
    /// Enable determinantal scaling `γ_k = |det(Y_k) det(Z_k)|^(−1/(2n))` to accelerate
    /// convergence for ill-conditioned matrices (default: `true`).
    pub determinantal_scaling: bool,
}

impl Default for SqrtmConfig {
    fn default() -> Self {
        Self {
            max_iters: 50,
            tol: 0.0,
            determinantal_scaling: true,
        }
    }
}

/// Output of [`sqrtm`]: real principal square root `A^(1/2)` and inverse square root
/// `A^(−1/2)`.
pub struct SqrtmResult<F: Float + CubeElement> {
    /// Principal square root `S = A^(1/2)` satisfying `S² ≈ A`.
    pub sqrt: DenseMatrix<F>,
    /// Principal inverse square root `Z = A^(−1/2)` satisfying `S Z ≈ I`.
    pub inv_sqrt: DenseMatrix<F>,
    /// Number of Denman–Beavers iterations executed.
    pub iterations: usize,
    /// Relative residual `‖S² − A‖_F / max(‖A‖_F, 1)`.
    pub relative_residual: f64,
    /// `true` if the iteration satisfied the relative step tolerance within `max_iters`.
    pub converged: bool,
}

/// Output of [`zsqrtm`]: complex principal square root `A^(1/2)` and inverse square root
/// `A^(−1/2)`.
pub struct ComplexSqrtmResult<F: Float + CubeElement + num_traits::Float> {
    /// Complex principal square root `S = A^(1/2)` satisfying `S² ≈ A`.
    pub sqrt: ComplexDenseMatrix<F>,
    /// Complex principal inverse square root `Z = A^(−1/2)` satisfying `S Z ≈ I`.
    pub inv_sqrt: ComplexDenseMatrix<F>,
    /// Number of Denman–Beavers iterations executed.
    pub iterations: usize,
    /// Relative residual `‖S² − A‖_F / max(‖A‖_F, 1)`.
    pub relative_residual: f64,
    /// `true` if the iteration satisfied the relative step tolerance within `max_iters`.
    pub converged: bool,
}

fn z_log_abs_det_from_lu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    lu: &ComplexDenseMatrix<F>,
) -> Result<Option<f64>> {
    let n = lu.nrows();
    let dre = DeviceVec::<F>::zeros(client, n);
    let dim = DeviceVec::<F>::zeros(client, n);
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        dense_extract_diag_kernel::launch_unchecked::<F>(
            client,
            cc.clone(),
            cd,
            lu.re().as_array_arg(),
            dre.as_array_arg(),
            n as u32,
        );
        dense_extract_diag_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            lu.im().as_array_arg(),
            dim.as_array_arg(),
            n as u32,
        );
    }
    let hre = dre.to_vec(client)?;
    let him = dim.to_vec(client)?;
    let mut sum = 0.0_f64;
    for (r, i) in hre.into_iter().zip(him) {
        let rv = num_traits::ToPrimitive::to_f64(&r).unwrap_or(0.0);
        let iv = num_traits::ToPrimitive::to_f64(&i).unwrap_or(0.0);
        let mag = rv.hypot(iv);
        if mag <= 0.0 || !mag.is_finite() {
            return Ok(None);
        }
        sum += mag.ln();
    }
    Ok(Some(sum))
}

/// Compute the real principal matrix square root `A^(1/2)` and inverse square root
/// `A^(−1/2)` on GPU via determinantal-scaled Denman–Beavers iteration.
///
/// Starting from `Y₀ = A`, `Z₀ = I`, iterates
///
/// `Y_{k+1} = (1/2) (γ_k Y_k + γ_k⁻¹ Z_k⁻¹)`,
/// `Z_{k+1} = (1/2) (γ_k Z_k + γ_k⁻¹ Y_k⁻¹)`,
///
/// where `γ_k = |det(Y_k) det(Z_k)|^(−1/(2n))` (when `config.determinantal_scaling` is
/// enabled) is computed from the GPU LU factors (`getrf`), and inversions use `getrs`.
/// Converges quadratically to `Y → A^(1/2)` and `Z → A^(−1/2)` whenever `A ∈ ℝ^(n × n)`
/// has no eigenvalues on the closed negative real axis `(−∞, 0]`.
///
/// # Parameters
///
/// - `client`: CubeCL GPU compute client.
/// - `a`: Square `n × n` real dense matrix `A` on GPU with no eigenvalues in `(−∞, 0]`.
/// - `config`: [`SqrtmConfig`] controlling maximum iterations, relative step tolerance,
///   and determinantal scaling.
///
/// # Returns
///
/// A [`SqrtmResult`] containing `sqrt = A^(1/2)`, `inv_sqrt = A^(−1/2)`, iteration count,
/// relative residual `‖S² − A‖_F / max(‖A‖_F, 1)`, and convergence flag. Returns empty
/// `0 × 0` matrices with `converged = true` when `n == 0`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::SingularMatrix`] if an iterate `Y_k` or `Z_k` becomes singular
///   during GPU LU factorization (`getrf`), e.g., when `A` has an eigenvalue on `(−∞, 0]`.
/// - GPU BLAS/LAPACK or device-transfer errors propagated from underlying primitives.
///
/// # References
///
/// - E. D. Denman and A. N. Beavers Jr. (1976), *The Matrix Sign Function and Computations
///   in Systems*, Applied Mathematics and Computation 2(1), 63–94.
/// - N. J. Higham (2008), *Functions of Matrices: Theory and Computation*, Chapter 6, SIAM.
pub fn sqrtm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    config: &SqrtmConfig,
) -> Result<SqrtmResult<F>> {
    sqrtm_inner(client, a, config, true)
}

fn sqrtm_inner<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    config: &SqrtmConfig,
    compute_residual: bool,
) -> Result<SqrtmResult<F>> {
    crate::context::require_float_support::<F>(client, "sqrtm")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "sqrtm (matrix must be square)",
            expected: n,
            actual: a.ncols(),
        });
    }
    if n == 0 {
        return Ok(SqrtmResult {
            sqrt: DenseMatrix::zeros(client, 0, 0),
            inv_sqrt: DenseMatrix::zeros(client, 0, 0),
            iterations: 0,
            relative_residual: 0.0,
            converged: true,
        });
    }

    let is_f64 = size_of::<F>() >= 8;
    let tol = if config.tol > 0.0 {
        config.tol
    } else if is_f64 {
        1e-12
    } else {
        1e-5
    };

    let y = a.clone_device(client);
    let z = dense_eye::<F>(client, n);

    // Preallocate all per-iteration GPU scratch buffers once outside the loop.
    let mut y_lu = DenseMatrix::<F>::uninit(client, n, n);
    let mut z_lu = DenseMatrix::<F>::uninit(client, n, n);
    let mut y_inv = DenseMatrix::<F>::uninit(client, n, n);
    let mut z_inv = DenseMatrix::<F>::uninit(client, n, n);

    let total = n * n;
    let blocks = total.div_ceil(WORKGROUP_SIZE as usize).min(256);
    let scale_buf = DeviceVec::<F>::uninit(client, 3);
    let partials = DeviceVec::<F>::uninit(client, 2 * blocks + 1);
    let (use_plane, num_warps) = plane_reduce_params(client);
    let (cc_elem, cd_elem) = launch_config_1d(total);
    let inv_neg_2n = f_from::<F>(-1.0 / (2.0 * n as f64));
    let min_g = f_from::<F>(1e-12);
    let max_g = f_from::<F>(1e12);

    let mut converged = false;
    let mut iters = 0usize;

    for k in 0..config.max_iters {
        iters = k + 1;

        y_lu.copy_from(client, &y)?;
        z_lu.copy_from(client, &z)?;
        let (y_piv, y_status) = getrf_device_status(client, &mut y_lu)?;
        let (z_piv, z_status) = getrf_device_status(client, &mut z_lu)?;

        // Compute (c1, c2) = (0.5 * gamma, 0.5 / gamma) and singularity flag on GPU (zero sync).
        unsafe {
            sqrtm_det_scale_pair_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                y_lu.as_array_arg(),
                z_lu.as_array_arg(),
                scale_buf.as_array_arg(),
                InputScalar::new(inv_neg_2n, F::elem_type_native()),
                InputScalar::new(min_g, F::elem_type_native()),
                InputScalar::new(max_g, F::elem_type_native()),
                n as u32,
                config.determinantal_scaling,
                use_plane,
                num_warps,
            );
        }

        dense_set_eye_into(client, &mut y_inv);
        dense_set_eye_into(client, &mut z_inv);
        getrs(client, Transpose::NoTrans, &y_lu, &y_piv, &mut y_inv)?;
        getrs(client, Transpose::NoTrans, &z_lu, &z_piv, &mut z_inv)?;

        // Fused y <- c1*y + c2*z_inv with ||y_new - y_old||_F^2, ||y_new||_F^2, and singular flag.
        unsafe {
            dense_axpby_scale_buf_diff_nrm2_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(blocks as u32, 1, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                z_inv.as_array_arg(),
                y.as_array_arg(),
                scale_buf.as_array_arg(),
                partials.as_array_arg(),
                total as u32,
                blocks as u32,
                use_plane,
                num_warps,
            );
            // z <- c1*z + c2*y_inv
            dense_axpby_scale_buf_kernel::launch_unchecked::<F>(
                client,
                cc_elem.clone(),
                cd_elem,
                y_inv.as_array_arg(),
                z.as_array_arg(),
                scale_buf.as_array_arg(),
                total as u32,
            );
        }

        // Single host sync per iteration: read packed diff_sq, y_norm_sq, and singular flag.
        let host = partials.to_vec(client)?;
        let diff_sq: f64 = host[..blocks]
            .iter()
            .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0))
            .sum();
        let y_norm_sq: f64 = host[blocks..2 * blocks]
            .iter()
            .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0))
            .sum();
        let singular_flag = num_traits::ToPrimitive::to_f64(&host[2 * blocks]).unwrap_or(1.0);
        if singular_flag != 0.0 || !diff_sq.is_finite() || !y_norm_sq.is_finite() {
            y_status.check(client)?;
            z_status.check(client)?;
        }

        let diff = diff_sq.max(0.0).sqrt();
        let y_norm = y_norm_sq.max(0.0).sqrt().max(1e-30);
        if diff / y_norm <= tol {
            converged = true;
            break;
        }
    }

    let rel_res = if compute_residual {
        let mut s2 = DenseMatrix::<F>::uninit(client, n, n);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(1.0),
            &y,
            &y,
            F::new(0.0),
            &mut s2,
        )?;
        let (diff_norm, a_norm) = dense_diff_and_ref_fro_norms(client, &s2, a)?;
        diff_norm / a_norm.max(1.0)
    } else {
        0.0
    };

    Ok(SqrtmResult {
        sqrt: y,
        inv_sqrt: z,
        iterations: iters,
        relative_residual: rel_res,
        converged,
    })
}

/// Compute the complex principal matrix square root `A^(1/2)` and inverse square root
/// `A^(−1/2)` on GPU via determinantal-scaled Denman–Beavers iteration.
///
/// Complex counterpart of [`sqrtm`], using GPU `zgetrf`, `zgetrs`, and `zgemm`.
/// Converges quadratically to `Y → A^(1/2)` and `Z → A^(−1/2)` whenever `A ∈ ℂ^(n × n)`
/// has no eigenvalues on the closed negative real axis `(−∞, 0]`.
///
/// # Parameters
///
/// - `client`: CubeCL GPU compute client.
/// - `a`: Square `n × n` complex dense matrix `A ∈ ℂ^(n × n)` on GPU with no eigenvalues
///   in `(−∞, 0]`.
/// - `config`: [`SqrtmConfig`] controlling maximum iterations, relative step tolerance,
///   and determinantal scaling.
///
/// # Returns
///
/// A [`ComplexSqrtmResult`] containing `sqrt = A^(1/2)`, `inv_sqrt = A^(−1/2)`, iteration
/// count, relative residual `‖S² − A‖_F / max(‖A‖_F, 1)`, and convergence flag. Returns
/// empty `0 × 0` matrices with `converged = true` when `n == 0`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::SingularMatrix`] if an iterate becomes singular during GPU
///   complex LU factorization (`zgetrf`).
/// - GPU complex BLAS/LAPACK or device-transfer errors propagated from underlying ops.
///
/// # References
///
/// - E. D. Denman and A. N. Beavers Jr. (1976), *The Matrix Sign Function and Computations
///   in Systems*, Applied Mathematics and Computation 2(1), 63–94.
/// - N. J. Higham (2008), *Functions of Matrices: Theory and Computation*, Chapter 6, SIAM.
pub fn zsqrtm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &ComplexDenseMatrix<F>,
    config: &SqrtmConfig,
) -> Result<ComplexSqrtmResult<F>> {
    crate::context::require_float_support::<F>(client, "zsqrtm")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zsqrtm (matrix must be square)",
            expected: n,
            actual: a.ncols(),
        });
    }
    if n == 0 {
        return Ok(ComplexSqrtmResult {
            sqrt: ComplexDenseMatrix::zeros(client, 0, 0),
            inv_sqrt: ComplexDenseMatrix::zeros(client, 0, 0),
            iterations: 0,
            relative_residual: 0.0,
            converged: true,
        });
    }

    let is_f64 = size_of::<F>() >= 8;
    let tol = if config.tol > 0.0 {
        config.tol
    } else if is_f64 {
        1e-12
    } else {
        1e-5
    };

    let mut y = a.clone_device(client)?;
    let mut z = z_dense_eye::<F>(client, n);
    let eye = z_dense_eye::<F>(client, n);

    let mut converged = false;
    let mut iters = 0usize;

    for k in 0..config.max_iters {
        iters = k + 1;

        let mut y_lu = y.clone_device(client)?;
        let mut z_lu = z.clone_device(client)?;
        let y_piv = zgetrf(client, &mut y_lu)?;
        let z_piv = zgetrf(client, &mut z_lu)?;

        let gamma = if config.determinantal_scaling {
            match (
                z_log_abs_det_from_lu(client, &y_lu)?,
                z_log_abs_det_from_lu(client, &z_lu)?,
            ) {
                (Some(ly), Some(lz)) => {
                    let g = (-(ly + lz) / (2.0 * n as f64)).exp();
                    if g.is_finite() && g > 1e-12 && g < 1e12 {
                        g
                    } else {
                        1.0
                    }
                }
                _ => 1.0,
            }
        } else {
            1.0
        };

        let mut y_inv = eye.clone_device(client)?;
        let mut z_inv = eye.clone_device(client)?;
        zgetrs(client, ComplexOp::NoTrans, &y_lu, &y_piv, &mut y_inv)?;
        zgetrs(client, ComplexOp::NoTrans, &z_lu, &z_piv, &mut z_inv)?;

        let y_prev = y.clone_device(client)?;
        let c1 = f_from::<F>(0.5 * gamma);
        let c2 = f_from::<F>(0.5 / gamma);
        z_dense_axpby_real(client, c2, &z_inv, c1, &mut y);
        z_dense_axpby_real(client, c2, &y_inv, c1, &mut z);

        let diff = z_dense_diff_fro_norm(client, &y, &y_prev)?;
        let y_norm = z_dense_fro_norm(client, &y)?.max(1e-30);
        if diff / y_norm <= tol {
            converged = true;
            break;
        }
    }

    let mut s2 = ComplexDenseMatrix::<F>::zeros(client, n, n);
    zgemm(
        client,
        ComplexOp::NoTrans,
        ComplexOp::NoTrans,
        Complex::one(),
        &y,
        &y,
        Complex::zero(),
        &mut s2,
    )?;
    let a_norm = z_dense_fro_norm(client, a)?.max(1.0);
    let rel_res = z_dense_diff_fro_norm(client, &s2, a)? / a_norm;

    Ok(ComplexSqrtmResult {
        sqrt: y,
        inv_sqrt: z,
        iterations: iters,
        relative_residual: rel_res,
        converged,
    })
}

// ============================================================================
// 3. Dense Polar Decomposition: `polar` (QDWH)
// ============================================================================

/// Configuration for the QDWH polar decomposition ([`polar`], `A = U H`).
///
/// # Common Use Cases
///
/// - Computing the nearest orthonormal matrix `U` (orthogonal Procrustes problem,
///   stretching/rotation decomposition `F = R U` in continuum mechanics).
/// - Matrix sign function and invariant-subspace / symmetric eigensolver building blocks.
#[derive(Debug, Clone, Copy)]
pub struct PolarConfig {
    /// Maximum number of QDWH iterations (default: `12`).
    ///
    /// QDWH converges cubically and requires at most 6 iterations in `f64` for condition
    /// numbers up to `κ(A) ≤ 10¹⁶`.
    pub max_iters: usize,
    /// Step convergence tolerance on `‖X_{k+1} − X_k‖_F` (default: `0.0`, which selects
    /// `≈ 1e-12` for `f64` and `1e-5` for `f32`).
    pub tol: f64,
    /// Optional lower bound `L₀ ∈ (0, 1)` on `σ_min(A) / α` where `α ≥ ‖A‖₂` is the
    /// initial norm upper bound (`0.0` uses a safe automatic lower bound: `1e-4` for `f64`,
    /// `1e-3` for `f32`).
    pub initial_lower_bound: f64,
}

impl Default for PolarConfig {
    fn default() -> Self {
        Self {
            max_iters: 12,
            tol: 0.0,
            initial_lower_bound: 0.0,
        }
    }
}

/// Output of [`polar`]: polar decomposition `A = U H` with `Uᵀ U = I_n` and symmetric
/// positive semidefinite `H = Hᵀ ⪰ 0`.
pub struct PolarResult<F: Float + CubeElement> {
    /// Orthonormal polar factor `U ∈ ℝ^(m × n)` satisfying `Uᵀ U ≈ I_n`.
    pub u: DenseMatrix<F>,
    /// Symmetric positive semidefinite Hermitian factor `H ∈ ℝ^(n × n)` computed as
    /// `(1/2) (Uᵀ A + (Uᵀ A)ᵀ)`.
    pub h: DenseMatrix<F>,
    /// Number of QDWH iterations executed.
    pub iterations: usize,
    /// Normalized orthogonality error `‖Uᵀ U − I_n‖_F / √n`.
    pub orthogonality_error: f64,
    /// Relative reconstruction error `‖U H − A‖_F / max(‖A‖_F, 1)`.
    pub reconstruction_error: f64,
    /// `true` if QDWH converged within `tol` and `|1 − L_k| ≤ 1e-3` within `max_iters`.
    pub converged: bool,
}

/// Compute the polar decomposition `A = U H` (`m ≥ n`, `Uᵀ U = I_n`, `H = Hᵀ ⪰ 0`) on GPU
/// via **QDWH** (QR-based Dynamically Weighted Halley iteration).
///
/// Scales `X₀ = A / α` by the guaranteed upper bound `α = min(‖A‖_F, √(‖A‖₁ ‖A‖_∞)) ≥ ‖A‖₂`
/// and runs dynamically weighted Halley iterations whose parameters `(a_k, b_k, c_k)` are
/// chosen from the lower bound `L_k` on the smallest singular value of `X_k`. Automatically
/// selects the QR-stabilized branch (`geqrf` + `ormqr` on `[√c_k X_k; I_n]`) when
/// `c_k > 100` for ill-conditioned early steps, then switches to the fast Cholesky branch
/// (`syrk` + `potrf` + `potrs`) once `c_k ≤ 100`. Finally forms `H = (1/2) (Uᵀ A + (Uᵀ A)ᵀ)`.
///
/// # Parameters
///
/// - `client`: CubeCL GPU compute client.
/// - `a`: Real dense matrix `A ∈ ℝ^(m × n)` on GPU with `m ≥ n`.
/// - `config`: [`PolarConfig`] controlling maximum iterations, tolerance, and optional
///   initial singular-value lower bound.
///
/// # Returns
///
/// A [`PolarResult`] containing `u`, `h`, iteration count, orthogonality error,
/// reconstruction error, and convergence flag. If `n == 0` or `‖A‖_F == 0`, returns
/// immediately with `iterations = 0` and `converged = true` (`U = [I_n; 0]`, `H = 0`
/// for the zero matrix).
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() < a.ncols()` (`m < n`).
/// - [`LibreSparseError::NotPositiveDefinite`] if Cholesky factorization fails in the
///   `c_k ≤ 100` branch (unexpected unless input contains `NaN`/`Inf`).
/// - GPU BLAS/LAPACK or device-transfer errors propagated from underlying primitives.
///
/// # References
///
/// - Y. Nakatsukasa, Z. Bai, and F. Gygi (2010), *Optimizing Halley's Iteration for
///   Computing the Matrix Polar Decomposition*, SIAM J. Sci. Comput. 32(5), 2700–2720.
/// - N. J. Higham (2008), *Functions of Matrices: Theory and Computation*, Chapter 8, SIAM.
pub fn polar<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    config: &PolarConfig,
) -> Result<PolarResult<F>> {
    crate::context::require_float_support::<F>(client, "polar")?;
    let m = a.nrows();
    let n = a.ncols();
    if m < n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "polar (requires nrows >= ncols)",
            expected: n,
            actual: m,
        });
    }
    if n == 0 {
        return Ok(PolarResult {
            u: DenseMatrix::zeros(client, m, 0),
            h: DenseMatrix::zeros(client, 0, 0),
            iterations: 0,
            orthogonality_error: 0.0,
            reconstruction_error: 0.0,
            converged: true,
        });
    }

    let is_f64 = size_of::<F>() >= 8;
    let eps = if is_f64 {
        f64::EPSILON
    } else {
        f32::EPSILON as f64
    };
    let tol = if config.tol > 0.0 {
        config.tol
    } else if is_f64 {
        (5.0 * eps).cbrt() * 1e-7 // ~1e-12
    } else {
        1e-5
    };

    let fro = dense_fro_norm(client, a)?;
    if fro == 0.0 {
        let u = DenseMatrix::<F>::zeros(client, m, n);
        let (cc, cd) = launch_config_1d(m * n);
        unsafe {
            qdwh_init_q_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                u.as_array_arg(),
                m as u32,
                n as u32,
            );
        }
        return Ok(PolarResult {
            u,
            h: DenseMatrix::zeros(client, n, n),
            iterations: 0,
            orthogonality_error: 0.0,
            reconstruction_error: 0.0,
            converged: true,
        });
    }

    // Tight guaranteed upper bound alpha >= ||A||_2: min(||A||_F, sqrt(||A||_1 * ||A||_inf))
    let n1 = dense_one_norm(client, a)?;
    let ninf = dense_inf_norm(client, a)?;
    let alpha = fro.min((n1 * ninf).sqrt()).max(1e-300);

    let mut x = dense_scale_copy(client, a, f_from::<F>(1.0 / alpha));
    let mut lk = if config.initial_lower_bound > 0.0 && config.initial_lower_bound < 1.0 {
        config.initial_lower_bound
    } else {
        // Safe conservative lower bound (QDWH converges in <= 6 steps even from eps!)
        if is_f64 { 1e-4 } else { 1e-3 }
    };
    lk = lk.clamp(eps, 0.999_999);

    let one = F::new(1.0);
    let zero = F::new(0.0);
    let mut converged = false;
    let mut iters = 0usize;

    for k in 0..config.max_iters {
        iters = k + 1;
        let l2 = lk * lk;
        let dd = (4.0 * (1.0 - l2) / (l2 * l2)).cbrt();
        let sqd = (1.0 + dd).sqrt();
        let ak = sqd
            + 0.5
                * (8.0 - 4.0 * dd + 8.0 * (2.0 - l2) / (l2 * sqd))
                    .max(0.0)
                    .sqrt();
        let bk = (ak - 1.0) * (ak - 1.0) / 4.0;
        let ck = ak + bk - 1.0;

        let x_prev = x.clone_device(client);
        let w_old = bk / ck;

        if ck > 100.0 {
            // QR branch: B = [sqrt(ck) * X; I_n] = Q R, Q = [Q1; Q2]
            let mn = m + n;
            let mut b = DenseMatrix::<F>::zeros(client, mn, n);
            let (cc, cd) = launch_config_1d(mn * n);
            unsafe {
                qdwh_stack_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    x.as_array_arg(),
                    b.as_array_arg(),
                    InputScalar::new(f_from::<F>(ck.sqrt()), F::elem_type_native()),
                    m as u32,
                    n as u32,
                );
            }
            let tau = geqrf(client, &mut b)?;
            let mut q = DenseMatrix::<F>::zeros(client, mn, n);
            unsafe {
                qdwh_init_q_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    q.as_array_arg(),
                    mn as u32,
                    n as u32,
                );
            }
            ormqr(client, Transpose::NoTrans, &b, &tau, &mut q)?;

            let q1 = DenseMatrix::<F>::zeros(client, m, n);
            let q2 = DenseMatrix::<F>::zeros(client, n, n);
            unsafe {
                qdwh_split_q_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    q.as_array_arg(),
                    q1.as_array_arg(),
                    q2.as_array_arg(),
                    m as u32,
                    n as u32,
                );
            }
            let w_new = (ak - w_old) / ck.sqrt();
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::Trans,
                f_from::<F>(w_new),
                &q1,
                &q2,
                f_from::<F>(w_old),
                &mut x,
            )?;
        } else {
            // Cholesky branch: Z = I + ck * X^T X = W W^T, Y = X Z^{-1} = (Z^{-1} X^T)^T
            let mut z = DenseMatrix::<F>::zeros(client, n, n);
            syrk(
                client,
                Uplo::Lower,
                Transpose::Trans,
                f_from::<F>(ck),
                &x,
                zero,
                &mut z,
            )?;
            dense_add_diagonal(client, &mut z, one, None)?;
            potrf_uplo(client, Uplo::Lower, &mut z)?;

            let mut xt = dense_transpose(client, &x);
            potrs_uplo(client, Uplo::Lower, &z, &mut xt)?;
            let y = dense_transpose(client, &xt);

            let w_new = ak - w_old;
            dense_axpby(client, f_from::<F>(w_new), &y, f_from::<F>(w_old), &mut x);
        }

        lk = (lk * (ak + bk * l2) / (1.0 + ck * l2)).min(1.0 - 1e-15);

        let diff = dense_diff_fro_norm(client, &x, &x_prev)?;
        if diff <= tol && (1.0 - lk).abs() <= 1e-3 {
            converged = true;
            break;
        }
    }

    // H = 0.5 * (U^T A + (U^T A)^T)
    let mut uta = DenseMatrix::<F>::zeros(client, n, n);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        one,
        &x,
        a,
        zero,
        &mut uta,
    )?;
    let h = DenseMatrix::<F>::zeros(client, n, n);
    let (cc_n, cd_n) = launch_config_1d(n * n);
    unsafe {
        dense_symmetrize_kernel::launch_unchecked::<F>(
            client,
            cc_n,
            cd_n,
            uta.as_array_arg(),
            h.as_array_arg(),
            n as u32,
        );
    }

    // Diagnostics: ||U^T U - I||_F / sqrt(n) and ||U H - A||_F / max(||A||_F, 1)
    let mut utu = DenseMatrix::<F>::zeros(client, n, n);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        one,
        &x,
        &x,
        zero,
        &mut utu,
    )?;
    let eye = dense_eye::<F>(client, n);
    let ortho_err = dense_diff_fro_norm(client, &utu, &eye)? / (n as f64).sqrt();

    let mut uh = DenseMatrix::<F>::zeros(client, m, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        one,
        &x,
        &h,
        zero,
        &mut uh,
    )?;
    let recon_err = dense_diff_fro_norm(client, &uh, a)? / fro.max(1.0);

    Ok(PolarResult {
        u: x,
        h,
        iterations: iters,
        orthogonality_error: ortho_err,
        reconstruction_error: recon_err,
        converged,
    })
}

// ============================================================================
// 4. Tiny Host Padé [13/13] for Small (m+2)x(m+2) Krylov Projected Matrices
// ============================================================================

fn host_matmul(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0_f64; n * n];
    for j in 0..n {
        for k in 0..n {
            let bkj = b[k + j * n];
            if bkj == 0.0 {
                continue;
            }
            for i in 0..n {
                c[i + j * n] += a[i + k * n] * bkj;
            }
        }
    }
    c
}

fn host_lu_solve(n: usize, a_in: &[f64], b_in: &[f64]) -> Result<Vec<f64>> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for k in 0..n {
        let mut piv = k;
        let mut max_v = a[k + k * n].abs();
        for i in (k + 1)..n {
            let v = a[i + k * n].abs();
            if v > max_v {
                max_v = v;
                piv = i;
            }
        }
        if max_v == 0.0 || !max_v.is_finite() {
            return Err(LibreSparseError::SingularMatrix { pivot: k + 1 });
        }
        if piv != k {
            for j in 0..n {
                a.swap(k + j * n, piv + j * n);
                b.swap(k + j * n, piv + j * n);
            }
        }
        let inv_diag = 1.0 / a[k + k * n];
        for i in (k + 1)..n {
            let f = a[i + k * n] * inv_diag;
            a[i + k * n] = f;
            for j in (k + 1)..n {
                a[i + j * n] -= f * a[k + j * n];
            }
            for j in 0..n {
                b[i + j * n] -= f * b[k + j * n];
            }
        }
    }
    for k in (0..n).rev() {
        let inv_diag = 1.0 / a[k + k * n];
        for j in 0..n {
            let mut s = b[k + j * n];
            for i in (k + 1)..n {
                s -= a[k + i * n] * b[i + j * n];
            }
            b[k + j * n] = s * inv_diag;
        }
    }
    Ok(b)
}

fn host_expm_f64(n: usize, a: &[f64]) -> Result<Vec<f64>> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut norm1 = 0.0_f64;
    for j in 0..n {
        let mut s = 0.0;
        for i in 0..n {
            s += a[i + j * n].abs();
        }
        if s > norm1 {
            norm1 = s;
        }
    }
    if norm1 == 0.0 {
        let mut eye = vec![0.0; n * n];
        for i in 0..n {
            eye[i + i * n] = 1.0;
        }
        return Ok(eye);
    }

    const THETA13: f64 = 5.371_920_351_148_152;
    let s = if norm1 > THETA13 {
        (norm1 / THETA13).log2().ceil().max(0.0) as u32
    } else {
        0
    };
    let scale = 0.5_f64.powi(s as i32);
    let b: Vec<f64> = a.iter().map(|&v| v * scale).collect();
    let b2 = host_matmul(n, &b, &b);
    let b4 = host_matmul(n, &b2, &b2);
    let b6 = host_matmul(n, &b2, &b4);

    let mut hi_u = vec![0.0; n * n];
    let mut lo_u = vec![0.0; n * n];
    let mut hi_v = vec![0.0; n * n];
    let mut lo_v = vec![0.0; n * n];
    for idx in 0..(n * n) {
        hi_u[idx] = PADE13[13] * b6[idx] + PADE13[11] * b4[idx] + PADE13[9] * b2[idx];
        lo_u[idx] = PADE13[7] * b6[idx] + PADE13[5] * b4[idx] + PADE13[3] * b2[idx];
        hi_v[idx] = PADE13[12] * b6[idx] + PADE13[10] * b4[idx] + PADE13[8] * b2[idx];
        lo_v[idx] = PADE13[6] * b6[idx] + PADE13[4] * b4[idx] + PADE13[2] * b2[idx];
    }
    for i in 0..n {
        lo_u[i + i * n] += PADE13[1];
        lo_v[i + i * n] += PADE13[0];
    }
    let b6_hi_u = host_matmul(n, &b6, &hi_u);
    let b6_hi_v = host_matmul(n, &b6, &hi_v);
    let mut w = vec![0.0; n * n];
    let mut v = vec![0.0; n * n];
    for idx in 0..(n * n) {
        w[idx] = b6_hi_u[idx] + lo_u[idx];
        v[idx] = b6_hi_v[idx] + lo_v[idx];
    }
    let u = host_matmul(n, &b, &w);
    let mut lhs = vec![0.0; n * n];
    let mut rhs = vec![0.0; n * n];
    for idx in 0..(n * n) {
        lhs[idx] = v[idx] - u[idx];
        rhs[idx] = v[idx] + u[idx];
    }
    let mut r = host_lu_solve(n, &lhs, &rhs)?;
    for _ in 0..s {
        r = host_matmul(n, &r, &r);
    }
    Ok(r)
}

fn host_cmatmul(n: usize, a: &[Complex<f64>], b: &[Complex<f64>]) -> Vec<Complex<f64>> {
    let mut c = vec![Complex::<f64>::zero(); n * n];
    for j in 0..n {
        for k in 0..n {
            let bkj = b[k + j * n];
            if bkj.re == 0.0 && bkj.im == 0.0 {
                continue;
            }
            for i in 0..n {
                c[i + j * n] += a[i + k * n] * bkj;
            }
        }
    }
    c
}

fn host_clu_solve(
    n: usize,
    a_in: &[Complex<f64>],
    b_in: &[Complex<f64>],
) -> Result<Vec<Complex<f64>>> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for k in 0..n {
        let mut piv = k;
        let mut max_v = a[k + k * n].norm();
        for i in (k + 1)..n {
            let v = a[i + k * n].norm();
            if v > max_v {
                max_v = v;
                piv = i;
            }
        }
        if max_v == 0.0 || !max_v.is_finite() {
            return Err(LibreSparseError::SingularMatrix { pivot: k + 1 });
        }
        if piv != k {
            for j in 0..n {
                a.swap(k + j * n, piv + j * n);
                b.swap(k + j * n, piv + j * n);
            }
        }
        let inv_diag = a[k + k * n].inv();
        for i in (k + 1)..n {
            let f = a[i + k * n] * inv_diag;
            a[i + k * n] = f;
            for j in (k + 1)..n {
                let prod = f * a[k + j * n];
                a[i + j * n] -= prod;
            }
            for j in 0..n {
                let prod = f * b[k + j * n];
                b[i + j * n] -= prod;
            }
        }
    }
    for k in (0..n).rev() {
        let inv_diag = a[k + k * n].inv();
        for j in 0..n {
            let mut s = b[k + j * n];
            for i in (k + 1)..n {
                s -= a[k + i * n] * b[i + j * n];
            }
            b[k + j * n] = s * inv_diag;
        }
    }
    Ok(b)
}

fn host_zexpm_f64(n: usize, a: &[Complex<f64>]) -> Result<Vec<Complex<f64>>> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut norm1 = 0.0_f64;
    for j in 0..n {
        let mut s = 0.0;
        for i in 0..n {
            s += a[i + j * n].norm();
        }
        if s > norm1 {
            norm1 = s;
        }
    }
    if norm1 == 0.0 {
        let mut eye = vec![Complex::<f64>::zero(); n * n];
        for i in 0..n {
            eye[i + i * n] = Complex::one();
        }
        return Ok(eye);
    }

    const THETA13: f64 = 5.371_920_351_148_152;
    let s = if norm1 > THETA13 {
        (norm1 / THETA13).log2().ceil().max(0.0) as u32
    } else {
        0
    };
    let scale = 0.5_f64.powi(s as i32);
    let b: Vec<Complex<f64>> = a.iter().map(|&v| c_scale(v, scale)).collect();
    let b2 = host_cmatmul(n, &b, &b);
    let b4 = host_cmatmul(n, &b2, &b2);
    let b6 = host_cmatmul(n, &b2, &b4);

    let mut hi_u = vec![Complex::<f64>::zero(); n * n];
    let mut lo_u = vec![Complex::<f64>::zero(); n * n];
    let mut hi_v = vec![Complex::<f64>::zero(); n * n];
    let mut lo_v = vec![Complex::<f64>::zero(); n * n];
    for idx in 0..(n * n) {
        hi_u[idx] = c_scale(b6[idx], PADE13[13])
            + c_scale(b4[idx], PADE13[11])
            + c_scale(b2[idx], PADE13[9]);
        lo_u[idx] =
            c_scale(b6[idx], PADE13[7]) + c_scale(b4[idx], PADE13[5]) + c_scale(b2[idx], PADE13[3]);
        hi_v[idx] = c_scale(b6[idx], PADE13[12])
            + c_scale(b4[idx], PADE13[10])
            + c_scale(b2[idx], PADE13[8]);
        lo_v[idx] =
            c_scale(b6[idx], PADE13[6]) + c_scale(b4[idx], PADE13[4]) + c_scale(b2[idx], PADE13[2]);
    }
    for i in 0..n {
        lo_u[i + i * n].re += PADE13[1];
        lo_v[i + i * n].re += PADE13[0];
    }
    let b6_hi_u = host_cmatmul(n, &b6, &hi_u);
    let b6_hi_v = host_cmatmul(n, &b6, &hi_v);
    let mut w = vec![Complex::<f64>::zero(); n * n];
    let mut v = vec![Complex::<f64>::zero(); n * n];
    for idx in 0..(n * n) {
        w[idx] = b6_hi_u[idx] + lo_u[idx];
        v[idx] = b6_hi_v[idx] + lo_v[idx];
    }
    let u = host_cmatmul(n, &b, &w);
    let mut lhs = vec![Complex::<f64>::zero(); n * n];
    let mut rhs = vec![Complex::<f64>::zero(); n * n];
    for idx in 0..(n * n) {
        lhs[idx] = v[idx] - u[idx];
        rhs[idx] = v[idx] + u[idx];
    }
    let mut r = host_clu_solve(n, &lhs, &rhs)?;
    for _ in 0..s {
        r = host_cmatmul(n, &r, &r);
    }
    Ok(r)
}

#[inline]
fn c_scale(z: Complex<f64>, s: f64) -> Complex<f64> {
    Complex::new(z.re * s, z.im * s)
}

// ============================================================================
// 5. Sparse Krylov Exponential Action: `expmv`, `expmv_symmetric`, `zexpmv`
// ============================================================================

/// Configuration for sparse/matrix-free Krylov exponential actions ([`expmv`],
/// [`expmv_symmetric`], and [`zexpmv`]).
///
/// # Common Use Cases
///
/// - Exponential time integration of stiff linear ODEs / PDEs `u'(t) = A u(t)`.
/// - Continuous-time Markov chain (CTMC) transient probability propagation `exp(t Q) p₀`.
/// - Quantum Schrödinger time evolution `exp(−i Δt H) ψ` with [`zexpmv`].
#[derive(Debug, Clone, Copy)]
pub struct ExpmvConfig {
    /// Krylov subspace dimension `m` built per adaptive substep (default: `30`; clamped to
    /// `1..=n`). Larger values allow larger time steps at the cost of storing `m + 1`
    /// basis vectors on GPU and more orthogonalization work.
    pub krylov_dim: usize,
    /// Relative local/global Expokit error tolerance (default: `0.0`, which selects `1e-10`
    /// for `f64` and `1e-5` for `f32`).
    pub tol: f64,
    /// Maximum number of accepted adaptive substeps before stopping (default: `1000`).
    pub max_substeps: usize,
    /// Optional operator norm estimate `‖A‖` for sizing the initial substep
    /// `τ₀ = min(|t|, max(m / (e · ‖A‖), 1e-6))` (`0.0` starts with a full step `τ₀ = |t|`
    /// and lets adaptive rejection shrink it as needed).
    pub norm_hint: f64,
}

impl Default for ExpmvConfig {
    fn default() -> Self {
        Self {
            krylov_dim: 30,
            tol: 0.0,
            max_substeps: 1000,
            norm_hint: 0.0,
        }
    }
}

/// Output of [`expmv`] and [`expmv_symmetric`]: matrix exponential action `w = exp(t A) v`.
pub struct ExpmvResult<F: Float + CubeElement> {
    /// Resulting GPU device vector `w ≈ exp(t A) v`.
    pub w: DeviceVec<F>,
    /// Number of accepted adaptive Krylov substeps taken from `0` to `|t|`.
    pub substeps: usize,
    /// Total number of matrix–vector operator evaluations (`A x`).
    pub matvecs: usize,
    /// Cumulative a-posteriori Sidje (1998) Expokit error estimate summed over substeps.
    pub error_estimate: f64,
    /// `true` if the adaptive integration reached `t` within `max_substeps` (or `v == 0`).
    pub converged: bool,
}

/// Output of [`zexpmv`]: complex matrix exponential action `w = exp(t A) v`.
pub struct ComplexExpmvResult<F: Float + CubeElement + num_traits::Float> {
    /// Resulting complex GPU device vector `w ≈ exp(t A) v`.
    pub w: ComplexDeviceVec<F>,
    /// Number of accepted adaptive Krylov substeps taken from `0` to `|t|`.
    pub substeps: usize,
    /// Total number of complex operator evaluations (`A x`).
    pub matvecs: usize,
    /// Cumulative a-posteriori Sidje (1998) Expokit error estimate summed over substeps.
    pub error_estimate: f64,
    /// `true` if the adaptive integration reached `t` within `max_substeps` (or `v == 0`).
    pub converged: bool,
}

fn write_basis_col<F: Float + CubeElement>(
    client: &Client,
    v: &DeviceVec<F>,
    basis: &mut DenseMatrix<F>,
    col: usize,
) {
    let n = v.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        dense_write_col_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            v.as_array_arg(),
            basis.as_array_arg(),
            n as u32,
            col as u32,
        );
    }
}

fn read_basis_col<F: Float + CubeElement>(
    client: &Client,
    basis: &DenseMatrix<F>,
    col: usize,
    v: &mut DeviceVec<F>,
) {
    let n = v.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        dense_read_col_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            basis.as_array_arg(),
            v.as_array_arg(),
            n as u32,
            col as u32,
        );
    }
}

fn z_write_basis_col<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    v: &ComplexDeviceVec<F>,
    basis: &mut ComplexDenseMatrix<F>,
    col: usize,
) {
    let n = v.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        dense_write_col_kernel::launch_unchecked::<F>(
            client,
            cc.clone(),
            cd,
            v.re().as_array_arg(),
            basis.re().as_array_arg(),
            n as u32,
            col as u32,
        );
        dense_write_col_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            v.im().as_array_arg(),
            basis.im().as_array_arg(),
            n as u32,
            col as u32,
        );
    }
}

fn z_read_basis_col<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    basis: &ComplexDenseMatrix<F>,
    col: usize,
    v: &mut ComplexDeviceVec<F>,
) {
    let n = v.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        dense_read_col_kernel::launch_unchecked::<F>(
            client,
            cc.clone(),
            cd,
            basis.re().as_array_arg(),
            v.re().as_array_arg(),
            n as u32,
            col as u32,
        );
        dense_read_col_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            basis.im().as_array_arg(),
            v.im().as_array_arg(),
            n as u32,
            col as u32,
        );
    }
}

fn expmv_core<F, Op>(
    client: &Client,
    op: &Op,
    t: f64,
    v: &DeviceVec<F>,
    config: &ExpmvConfig,
    symmetric: bool,
) -> Result<ExpmvResult<F>>
where
    F: Float + CubeElement + num_traits::Float,
    Op: LinearOperator<F> + ?Sized,
{
    let n = op.nrows();
    if v.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "expmv (vector length vs operator dimension)",
            expected: n,
            actual: v.len(),
        });
    }
    let mut w = v.clone_device(client);
    if n == 0 || t == 0.0 {
        return Ok(ExpmvResult {
            w,
            substeps: 0,
            matvecs: 0,
            error_estimate: 0.0,
            converged: true,
        });
    }

    let is_f64 = size_of::<F>() >= 8;
    let eps = if is_f64 {
        f64::EPSILON
    } else {
        f32::EPSILON as f64
    };
    let tol = if config.tol > 0.0 {
        config.tol
    } else if is_f64 {
        1e-10
    } else {
        1e-5
    };
    let m = config.krylov_dim.clamp(1, n);
    let t_abs = t.abs();
    let t_sign = if t >= 0.0 { 1.0 } else { -1.0 };
    let breakdown_tol = 1e-14_f64.max(10.0 * eps);

    let mut beta = num_traits::ToPrimitive::to_f64(&nrm2(client, &w)?).unwrap_or(0.0);
    if beta == 0.0 {
        return Ok(ExpmvResult {
            w,
            substeps: 0,
            matvecs: 0,
            error_estimate: 0.0,
            converged: true,
        });
    }

    let mut basis = DenseMatrix::<F>::zeros(client, n, m + 1);
    let mut p = DeviceVec::<F>::zeros(client, n);
    let mut q_cur = DeviceVec::<F>::zeros(client, n);
    let mut q_j = DeviceVec::<F>::zeros(client, n);

    let mut t_cur = 0.0_f64;
    let mut tau = if config.norm_hint > 0.0 {
        let est = (m as f64 / (std::f64::consts::E * config.norm_hint)).max(1e-6);
        est.min(t_abs)
    } else {
        t_abs
    };
    let mut substeps = 0usize;
    let mut matvecs = 0usize;
    let mut err_total = 0.0_f64;

    const GAMMA: f64 = 0.9;
    const DELTA: f64 = 1.2;

    while t_cur < t_abs && substeps < config.max_substeps {
        let rem = t_abs - t_cur;
        if tau > rem {
            tau = rem;
        }

        // v_0 = w / beta
        q_cur.copy_from(client, &w)?;
        scal(client, f_from::<F>(1.0 / beta), &mut q_cur)?;
        write_basis_col(client, &q_cur, &mut basis, 0);

        // Build Arnoldi (or reorthogonalized Lanczos) Hessenberg matrix H of size (m+1) x m
        let mut h = vec![0.0_f64; (m + 1) * m];
        let mut k_eff = m;
        let mut happy_breakdown = false;

        for j in 0..m {
            op.apply(client, &q_cur, &mut p)?;
            matvecs += 1;

            if symmetric && j > 0 {
                // Symmetric 3-term seed, followed by full CGS2 pass for finite-precision stability.
                let h_prev = h[j + (j - 1) * (m + 1)];
                h[(j - 1) + j * (m + 1)] = h_prev;
            }

            // Two-pass CGS2 orthogonalization against columns 0..=j
            for pass in 0..2 {
                let start_i = if symmetric && pass == 0 && j > 0 {
                    j - 1
                } else {
                    0
                };
                for i in start_i..=j {
                    read_basis_col(client, &basis, i, &mut q_j);
                    let hij =
                        num_traits::ToPrimitive::to_f64(&dot(client, &q_j, &p)?.to_host(client)?)
                            .unwrap_or(0.0);
                    if pass == 0 && symmetric && j > 0 && i == j - 1 {
                        // Already seeded h[j-1, j] from symmetry; replace with exact dot to keep consistency.
                        h[i + j * (m + 1)] = hij;
                    } else {
                        h[i + j * (m + 1)] += hij;
                    }
                    if hij != 0.0 {
                        axpy(client, f_from::<F>(-hij), &q_j, &mut p)?;
                    }
                }
            }

            let h_next = num_traits::ToPrimitive::to_f64(&nrm2(client, &p)?).unwrap_or(0.0);
            h[(j + 1) + j * (m + 1)] = h_next;
            if h_next <= breakdown_tol {
                k_eff = j + 1;
                happy_breakdown = true;
                break;
            }

            q_cur.copy_from(client, &p)?;
            scal(client, f_from::<F>(1.0 / h_next), &mut q_cur)?;
            write_basis_col(client, &q_cur, &mut basis, j + 1);
        }

        // One extra matvec for Expokit two-term error estimate when no breakdown occurred:
        // avnorm = ||A * v_{m}||_2
        let avnorm = if !happy_breakdown {
            op.apply(client, &q_cur, &mut p)?;
            matvecs += 1;
            num_traits::ToPrimitive::to_f64(&nrm2(client, &p)?).unwrap_or(0.0)
        } else {
            0.0
        };

        // Adaptive substep rejection loop (reuses existing V_m, H_m — zero extra matvecs!).
        let mut accepted = false;
        for _reject in 0..32 {
            let signed_tau = t_sign * tau;
            let (coeffs, err_loc) = if happy_breakdown {
                let mut hm = vec![0.0_f64; k_eff * k_eff];
                for j in 0..k_eff {
                    for i in 0..k_eff {
                        hm[i + j * k_eff] = signed_tau * h[i + j * (m + 1)];
                    }
                }
                let exp_h = host_expm_f64(k_eff, &hm)?;
                let c: Vec<f64> = (0..k_eff).map(|i| beta * exp_h[i]).collect();
                (c, 0.0_f64)
            } else {
                // Sidje (1998) augmented (m+2) x (m+2) matrix:
                //   [ tau * H_{m,m}   0   0 ]
                //   [ tau * h_{m+1,m} 0   0 ]   (entry (m, m-1))
                //   [ 0               1   0 ]   (entry (m+1, m))
                let dim = m + 2;
                let mut h_aug = vec![0.0_f64; dim * dim];
                for j in 0..m {
                    for i in 0..=j.min(m - 1) {
                        h_aug[i + j * dim] = signed_tau * h[i + j * (m + 1)];
                    }
                    if j + 1 < m {
                        h_aug[(j + 1) + j * dim] = signed_tau * h[(j + 1) + j * (m + 1)];
                    }
                }
                let h_last = h[m + (m - 1) * (m + 1)];
                h_aug[m + (m - 1) * dim] = signed_tau * h_last;
                h_aug[(m + 1) + m * dim] = 1.0;

                let exp_aug = host_expm_f64(dim, &h_aug)?;
                let phi1 = (beta * exp_aug[m]).abs();
                let phi2 = (beta * exp_aug[m + 1] * avnorm).abs();
                let err_est = if phi1 == 0.0 && phi2 == 0.0 {
                    0.0
                } else if phi1 > 10.0 * phi2 {
                    phi2
                } else if phi1 > phi2 {
                    (phi1 * phi2) / (phi1 - phi2).max(1e-300)
                } else {
                    phi1
                };
                // First m+1 entries (includes rank-1 correction term from v_{m+1})
                let c: Vec<f64> = (0..=m).map(|i| beta * exp_aug[i]).collect();
                (c, err_est)
            };

            let target_err = DELTA * (tau / t_abs) * tol * beta.max(1.0);
            if happy_breakdown || err_loc <= target_err || tau <= 1e-15 * t_abs {
                // Combine basis columns on GPU: w <- V[:, 0..coeffs.len()] * coeffs
                let mut c_full = vec![F::new(0.0); m + 1];
                for (i, &val) in coeffs.iter().enumerate() {
                    c_full[i] = f_from::<F>(val);
                }
                let c_dev = DeviceVec::<F>::from_slice(client, &c_full);
                gemv(
                    client,
                    Transpose::NoTrans,
                    F::new(1.0),
                    &basis,
                    &c_dev,
                    F::new(0.0),
                    &mut w,
                )?;

                t_cur += tau;
                substeps += 1;
                err_total += err_loc;
                beta = num_traits::ToPrimitive::to_f64(&nrm2(client, &w)?).unwrap_or(0.0);

                // Grow tau for next substep
                if err_loc > 0.0 {
                    let fac = GAMMA
                        * ((tau * tol * beta.max(1.0) / t_abs) / err_loc).powf(1.0 / (m as f64));
                    tau *= fac.clamp(0.2, 5.0);
                } else {
                    tau *= 2.0;
                }
                accepted = true;
                break;
            } else {
                // Shrink tau and retry with the same Krylov basis!
                let fac = GAMMA
                    * ((tau * tol * beta.max(1.0) / t_abs) / err_loc.max(1e-300))
                        .powf(1.0 / (m as f64));
                tau *= fac.clamp(0.1, 0.5);
            }
        }

        if !accepted || beta == 0.0 {
            break;
        }
    }

    Ok(ExpmvResult {
        w,
        substeps,
        matvecs,
        error_estimate: err_total,
        converged: t_cur >= t_abs * (1.0 - 1e-12) || beta == 0.0,
    })
}

/// Compute the sparse/matrix-free matrix exponential action `w = exp(t A) v` on GPU for
/// a general (non-symmetric) [`LinearOperator`].
///
/// Evaluates `exp(t A) v` without ever forming the dense matrix `exp(t A)`, using GPU
/// Arnoldi Krylov projection (with two-pass `CGS2` reorthogonalization) and Sidje's (1998)
/// Expokit adaptive sub-stepping. Each substep projects `A` onto an `m`-dimensional Krylov
/// subspace, forms the augmented `(m + 2) × (m + 2)` Hessenberg matrix on host, computes
/// its exponential via `[13/13]` Padé scaling-and-squaring in `f64` for two-term error
/// estimation, and reuses the existing GPU Krylov basis whenever a substep is rejected
/// (zero extra matvecs on rejection).
///
/// Works directly with `CsrMatrix`, `CsrMatrix64`, `BsrMatrix`, `VbsrMatrix`, or custom
/// matrix-free operators implementing [`LinearOperator`].
///
/// # Parameters
///
/// - `client`: CubeCL GPU compute client.
/// - `op`: General `n × n` linear operator `A` implementing [`LinearOperator`].
/// - `t`: Real scalar evolution time / scaling factor `t` (may be positive, negative, or
///   zero).
/// - `v`: Input GPU vector `v ∈ ℝ^n`.
/// - `config`: [`ExpmvConfig`] controlling Krylov subspace dimension, tolerance, maximum
///   substeps, and optional operator norm hint.
///
/// # Returns
///
/// An [`ExpmvResult`] containing `w ≈ exp(t A) v`, accepted substep count, total matvec
/// count, cumulative error estimate, and convergence flag. Returns `v` cloned with `0`
/// matvecs when `n == 0`, `t == 0.0`, or `‖v‖₂ == 0`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `v.len() != op.nrows()`.
/// - [`LibreSparseError::SingularMatrix`] if the host Padé denominator is singular.
/// - Operator evaluation or GPU BLAS/transfer errors propagated from `op.apply` and
///   underlying CubeCL primitives.
///
/// # References
///
/// - R. B. Sidje (1998), *Expokit: A Software Package for Computing Matrix Exponentials*,
///   ACM Trans. Math. Softw. 24(1), 130–156.
/// - Y. Saad (1992), *Analysis of Some Krylov Subspace Approximations to the Matrix
///   Exponential Operator*, SIAM J. Numer. Anal. 29(1), 209–228.
pub fn expmv<F, Op>(
    client: &Client,
    op: &Op,
    t: f64,
    v: &DeviceVec<F>,
    config: &ExpmvConfig,
) -> Result<ExpmvResult<F>>
where
    F: Float + CubeElement + num_traits::Float,
    Op: LinearOperator<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "expmv")?;
    expmv_core(client, op, t, v, config, false)
}

/// Compute the sparse/matrix-free matrix exponential action `w = exp(t A) v` on GPU for a
/// **symmetric** [`LinearOperator`].
///
/// Exploits symmetry of `A = Aᵀ` by seeding the symmetric three-term Lanczos recurrence
/// followed by full two-pass `CGS2` reorthogonalization for finite-precision stability,
/// combined with Sidje's (1998) Expokit adaptive sub-stepping and augmented `(m + 2) × (m + 2)`
/// Padé error estimation.
///
/// # Parameters
///
/// - `client`: CubeCL GPU compute client.
/// - `op`: Symmetric `n × n` linear operator `A = Aᵀ` implementing [`LinearOperator`].
/// - `t`: Real scalar evolution time / scaling factor `t`.
/// - `v`: Input GPU vector `v ∈ ℝ^n`.
/// - `config`: [`ExpmvConfig`] controlling Krylov subspace dimension, tolerance, maximum
///   substeps, and optional operator norm hint.
///
/// # Returns
///
/// An [`ExpmvResult`] containing `w ≈ exp(t A) v`, accepted substep count, total matvec
/// count, cumulative error estimate, and convergence flag.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `v.len() != op.nrows()`.
/// - [`LibreSparseError::SingularMatrix`] if the host Padé denominator is singular.
/// - Operator evaluation or GPU BLAS/transfer errors propagated from `op.apply` and
///   underlying CubeCL primitives.
///
/// # References
///
/// - R. B. Sidje (1998), *Expokit: A Software Package for Computing Matrix Exponentials*,
///   ACM Trans. Math. Softw. 24(1), 130–156.
/// - E. Gallopoulos and Y. Saad (1992), *Efficient Solution of Parabolic Equations by
///   Krylov Approximation Methods*, SIAM J. Sci. Stat. Comput. 13(5), 1236–1264.
pub fn expmv_symmetric<F, Op>(
    client: &Client,
    op: &Op,
    t: f64,
    v: &DeviceVec<F>,
    config: &ExpmvConfig,
) -> Result<ExpmvResult<F>>
where
    F: Float + CubeElement + num_traits::Float,
    Op: LinearOperator<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "expmv_symmetric")?;
    expmv_core(client, op, t, v, config, true)
}

/// Compute the complex sparse/matrix-free matrix exponential action `w = exp(t A) v` on
/// GPU for any [`ComplexLinearOperator`] and complex scalar `t ∈ ℂ`.
///
/// Complex counterpart of [`expmv`] using complex Arnoldi projection (two-pass `CGS2`
/// with Hermitian inner products `zdotc`), host complex `[13/13]` Padé exponentiation on
/// the augmented `(m + 2) × (m + 2)` Hessenberg matrix, and Sidje's (1998) Expokit
/// adaptive sub-stepping along the ray `t / |t|`. Well suited for unitary Schrödinger
/// time evolution `exp(−i Δt H) ψ` by setting `t = Complex::new(0.0, −dt)`.
///
/// # Parameters
///
/// - `client`: CubeCL GPU compute client.
/// - `op`: Complex `n × n` linear operator `A` implementing [`ComplexLinearOperator`].
/// - `t`: Complex scalar multiplier `t ∈ ℂ`.
/// - `v`: Input complex GPU vector `v ∈ ℂ^n`.
/// - `config`: [`ExpmvConfig`] controlling Krylov subspace dimension, tolerance, maximum
///   substeps, and optional operator norm hint.
///
/// # Returns
///
/// A [`ComplexExpmvResult`] containing `w ≈ exp(t A) v`, accepted substep count, total
/// matvec count, cumulative error estimate, and convergence flag. Returns `v` cloned with
/// `0` matvecs when `n == 0`, `|t| == 0`, or `‖v‖₂ == 0`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `v.len() != op.nrows()`.
/// - [`LibreSparseError::SingularMatrix`] if the complex host Padé denominator is singular.
/// - Operator evaluation or GPU complex BLAS/transfer errors propagated from `op.apply`
///   and underlying CubeCL primitives.
///
/// # References
///
/// - R. B. Sidje (1998), *Expokit: A Software Package for Computing Matrix Exponentials*,
///   ACM Trans. Math. Softw. 24(1), 130–156.
/// - Y. Saad (1992), *Analysis of Some Krylov Subspace Approximations to the Matrix
///   Exponential Operator*, SIAM J. Numer. Anal. 29(1), 209–228.
pub fn zexpmv<F, Op>(
    client: &Client,
    op: &Op,
    t: Complex<f64>,
    v: &ComplexDeviceVec<F>,
    config: &ExpmvConfig,
) -> Result<ComplexExpmvResult<F>>
where
    F: Float + CubeElement + num_traits::Float,
    Op: ComplexLinearOperator<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "zexpmv")?;
    let n = op.nrows();
    if v.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zexpmv (vector length vs operator dimension)",
            expected: n,
            actual: v.len(),
        });
    }
    let mut w = v.clone_device(client)?;
    let t_abs = t.norm();
    if n == 0 || t_abs == 0.0 {
        return Ok(ComplexExpmvResult {
            w,
            substeps: 0,
            matvecs: 0,
            error_estimate: 0.0,
            converged: true,
        });
    }

    let is_f64 = size_of::<F>() >= 8;
    let eps = if is_f64 {
        f64::EPSILON
    } else {
        f32::EPSILON as f64
    };
    let tol = if config.tol > 0.0 {
        config.tol
    } else if is_f64 {
        1e-10
    } else {
        1e-5
    };
    let m = config.krylov_dim.clamp(1, n);
    let t_dir = c_scale(t, 1.0 / t_abs);
    let breakdown_tol = 1e-14_f64.max(10.0 * eps);

    let mut beta = num_traits::ToPrimitive::to_f64(&znrm2(client, &w)?).unwrap_or(0.0);
    if beta == 0.0 {
        return Ok(ComplexExpmvResult {
            w,
            substeps: 0,
            matvecs: 0,
            error_estimate: 0.0,
            converged: true,
        });
    }

    let mut basis = ComplexDenseMatrix::<F>::zeros(client, n, m + 1);
    let mut p = ComplexDeviceVec::<F>::zeros(client, n);
    let mut q_cur = ComplexDeviceVec::<F>::zeros(client, n);
    let mut q_j = ComplexDeviceVec::<F>::zeros(client, n);

    let mut t_cur = 0.0_f64;
    let mut tau = if config.norm_hint > 0.0 {
        let est = (m as f64 / (std::f64::consts::E * config.norm_hint)).max(1e-6);
        est.min(t_abs)
    } else {
        t_abs
    };
    let mut substeps = 0usize;
    let mut matvecs = 0usize;
    let mut err_total = 0.0_f64;

    const GAMMA: f64 = 0.9;
    const DELTA: f64 = 1.2;

    while t_cur < t_abs && substeps < config.max_substeps {
        let rem = t_abs - t_cur;
        if tau > rem {
            tau = rem;
        }

        q_cur.copy_from(client, &w)?;
        zscal(
            client,
            Complex::new(f_from::<F>(1.0 / beta), F::new(0.0)),
            &mut q_cur,
        );
        z_write_basis_col(client, &q_cur, &mut basis, 0);

        let mut h = vec![Complex::<f64>::zero(); (m + 1) * m];
        let mut k_eff = m;
        let mut happy_breakdown = false;

        for j in 0..m {
            op.apply(client, &q_cur, &mut p)?;
            matvecs += 1;

            for _pass in 0..2 {
                for i in 0..=j {
                    z_read_basis_col(client, &basis, i, &mut q_j);
                    let d = zdotc(client, &q_j, &p)?;
                    let hij = Complex::new(
                        num_traits::ToPrimitive::to_f64(&d.re).unwrap_or(0.0),
                        num_traits::ToPrimitive::to_f64(&d.im).unwrap_or(0.0),
                    );
                    h[i + j * (m + 1)] += hij;
                    if hij.re != 0.0 || hij.im != 0.0 {
                        zaxpy(
                            client,
                            Complex::new(f_from::<F>(-hij.re), f_from::<F>(-hij.im)),
                            &q_j,
                            &mut p,
                        )?;
                    }
                }
            }

            let h_next = num_traits::ToPrimitive::to_f64(&znrm2(client, &p)?).unwrap_or(0.0);
            h[(j + 1) + j * (m + 1)] = Complex::new(h_next, 0.0);
            if h_next <= breakdown_tol {
                k_eff = j + 1;
                happy_breakdown = true;
                break;
            }

            q_cur.copy_from(client, &p)?;
            zscal(
                client,
                Complex::new(f_from::<F>(1.0 / h_next), F::new(0.0)),
                &mut q_cur,
            );
            z_write_basis_col(client, &q_cur, &mut basis, j + 1);
        }

        let avnorm = if !happy_breakdown {
            op.apply(client, &q_cur, &mut p)?;
            matvecs += 1;
            num_traits::ToPrimitive::to_f64(&znrm2(client, &p)?).unwrap_or(0.0)
        } else {
            0.0
        };

        let mut accepted = false;
        for _reject in 0..32 {
            let tau_c = c_scale(t_dir, tau);
            let (coeffs, err_loc) = if happy_breakdown {
                let mut hm = vec![Complex::<f64>::zero(); k_eff * k_eff];
                for j in 0..k_eff {
                    for i in 0..k_eff {
                        hm[i + j * k_eff] = tau_c * h[i + j * (m + 1)];
                    }
                }
                let exp_h = host_zexpm_f64(k_eff, &hm)?;
                let c: Vec<Complex<f64>> = (0..k_eff).map(|i| c_scale(exp_h[i], beta)).collect();
                (c, 0.0_f64)
            } else {
                let dim = m + 2;
                let mut h_aug = vec![Complex::<f64>::zero(); dim * dim];
                for j in 0..m {
                    for i in 0..=j.min(m - 1) {
                        h_aug[i + j * dim] = tau_c * h[i + j * (m + 1)];
                    }
                    if j + 1 < m {
                        h_aug[(j + 1) + j * dim] = tau_c * h[(j + 1) + j * (m + 1)];
                    }
                }
                h_aug[m + (m - 1) * dim] = tau_c * h[m + (m - 1) * (m + 1)];
                h_aug[(m + 1) + m * dim] = Complex::one();

                let exp_aug = host_zexpm_f64(dim, &h_aug)?;
                let phi1 = beta * exp_aug[m].norm();
                let phi2 = beta * exp_aug[m + 1].norm() * avnorm;
                let err_est = if phi1 == 0.0 && phi2 == 0.0 {
                    0.0
                } else if phi1 > 10.0 * phi2 {
                    phi2
                } else if phi1 > phi2 {
                    (phi1 * phi2) / (phi1 - phi2).max(1e-300)
                } else {
                    phi1
                };
                let c: Vec<Complex<f64>> = (0..=m).map(|i| c_scale(exp_aug[i], beta)).collect();
                (c, err_est)
            };

            let target_err = DELTA * (tau / t_abs) * tol * beta.max(1.0);
            if happy_breakdown || err_loc <= target_err || tau <= 1e-15 * t_abs {
                let mut c_full = vec![Complex::<F>::zero(); m + 1];
                for (i, &val) in coeffs.iter().enumerate() {
                    c_full[i] = Complex::new(f_from::<F>(val.re), f_from::<F>(val.im));
                }
                let c_dev = ComplexDeviceVec::<F>::from_slice(client, &c_full);
                zgemv(
                    client,
                    ComplexOp::NoTrans,
                    Complex::one(),
                    &basis,
                    &c_dev,
                    Complex::zero(),
                    &mut w,
                )?;

                t_cur += tau;
                substeps += 1;
                err_total += err_loc;
                beta = num_traits::ToPrimitive::to_f64(&znrm2(client, &w)?).unwrap_or(0.0);

                if err_loc > 0.0 {
                    let fac = GAMMA
                        * ((tau * tol * beta.max(1.0) / t_abs) / err_loc).powf(1.0 / (m as f64));
                    tau *= fac.clamp(0.2, 5.0);
                } else {
                    tau *= 2.0;
                }
                accepted = true;
                break;
            } else {
                let fac = GAMMA
                    * ((tau * tol * beta.max(1.0) / t_abs) / err_loc.max(1e-300))
                        .powf(1.0 / (m as f64));
                tau *= fac.clamp(0.1, 0.5);
            }
        }

        if !accepted || beta == 0.0 {
            break;
        }
    }

    Ok(ComplexExpmvResult {
        w,
        substeps,
        matvecs,
        error_estimate: err_total,
        converged: t_cur >= t_abs * (1.0 - 1e-12) || beta == 0.0,
    })
}

// ============================================================================
// 5. Dense Matrix Logarithm: `logm` & `zlogm` (Inverse Scaling & Squaring + Gauss-Legendre Padé)
// ============================================================================

/// Configuration for dense principal matrix logarithm routines ([`logm`] and [`zlogm`]).
///
/// # Common Use Cases
///
/// - Lie-group / Lie-algebra mappings (`SE(3)`, `SO(3)`, `GL(n)`) in robotics and physics.
/// - Extracting continuous-time generators from discrete-time Markov transition matrices.
/// - Riemannian geometry on symmetric positive definite (SPD) manifolds and matrix powers
///   ([`powm`], [`zpowm`]).
#[derive(Debug, Clone)]
pub struct LogmConfig {
    /// Maximum number of square-root argument reduction steps `s` performed before
    /// Gauss–Legendre Padé evaluation (default: `32`).
    pub max_sqrt_steps: usize,
    /// Stopping threshold `θ` on `‖A^(2^(−s)) − I‖₁` for terminating square-root reduction
    /// (`≤ 0.0` uses precision defaults: `0.25` for `f64`, `0.30` for `f32`).
    pub theta: f64,
    /// Convergence tolerance forwarded to the inner [`sqrtm`] / [`zsqrtm`] Denman–Beavers
    /// solver (`≤ 0.0` uses precision default).
    pub sqrt_tol: f64,
    /// Maximum Denman–Beavers iterations per inner square root (default: `50`).
    pub sqrt_max_iters: usize,
}

impl Default for LogmConfig {
    fn default() -> Self {
        Self {
            max_sqrt_steps: 32,
            theta: 0.0,
            sqrt_tol: 0.0,
            sqrt_max_iters: 50,
        }
    }
}

/// Output of [`logm`]: real principal matrix logarithm `L = log(A)`.
pub struct LogmResult<F: Float> {
    /// Principal matrix logarithm `L = log(A)` satisfying `exp(L) ≈ A`, with eigenvalues
    /// having imaginary parts in `(−π, π)`.
    pub log: DenseMatrix<F>,
    /// Number of square-root argument reduction steps `s` performed.
    pub sqrt_steps: usize,
    /// Diagonal Padé degree `[m/m]` (number of Gauss–Legendre quadrature nodes) evaluated
    /// (`0` if `A` or `A^(2^(−s))` equaled `I`).
    pub pade_degree: usize,
}

/// Output of [`zlogm`]: complex principal matrix logarithm `L = log(A)`.
pub struct ComplexLogmResult<F: Float> {
    /// Complex principal matrix logarithm `L = log(A)` satisfying `exp(L) ≈ A`, with
    /// eigenvalues having imaginary parts in `(−π, π)`.
    pub log: ComplexDenseMatrix<F>,
    /// Number of square-root argument reduction steps `s` performed.
    pub sqrt_steps: usize,
    /// Diagonal Padé degree `[m/m]` (number of Gauss–Legendre quadrature nodes) evaluated
    /// (`0` if `A` or `A^(2^(−s))` equaled `I`).
    pub pade_degree: usize,
}

/// Gauss–Legendre quadrature nodes and weights `(t_j, w_j)` on `[0, 1]`.
/// Evaluating `Σ_{j=1}^m w_j (I + t_j X)⁻¹ X` yields the exact diagonal `[m/m]` Padé
/// approximant to `log(I + X)`.
const GL_NODES_3: [(f64, f64); 3] = [
    (1.127_016_653_792_583e-1, 2.777_777_777_777_778e-1),
    (5e-1, 4.444_444_444_444_444e-1),
    (8.872_983_346_207_417e-1, 2.777_777_777_777_778e-1),
];

const GL_NODES_5: [(f64, f64); 5] = [
    (4.691_007_703_066_802e-2, 1.184_634_425_280_945e-1),
    (2.307_653_449_471_584e-1, 2.393_143_352_496_832e-1),
    (5e-1, 2.844_444_444_444_444e-1),
    (7.692_346_550_528_415e-1, 2.393_143_352_496_832e-1),
    (9.530_899_229_693_319e-1, 1.184_634_425_280_945e-1),
];

const GL_NODES_7: [(f64, f64); 7] = [
    (2.544_604_382_862_076e-2, 6.474_248_308_443_484e-2),
    (1.292_344_072_003_028e-1, 1.398_526_957_446_384e-1),
    (2.970_774_243_113_014e-1, 1.909_150_252_525_595e-1),
    (5e-1, 2.089_795_918_367_347e-1),
    (7.029_225_756_886_985e-1, 1.909_150_252_525_595e-1),
    (8.707_655_927_996_972e-1, 1.398_526_957_446_384e-1),
    (9.745_539_561_713_792e-1, 6.474_248_308_443_484e-2),
];

const GL_NODES_8: [(f64, f64); 8] = [
    (1.985_507_175_123_186e-2, 5.061_426_814_518_809e-2),
    (1.016_667_612_931_866e-1, 1.111_905_172_266_872e-1),
    (2.372_337_950_418_355e-1, 1.568_533_229_389_437e-1),
    (4.082_826_787_521_751e-1, 1.813_418_916_891_81e-1),
    (5.917_173_212_478_25e-1, 1.813_418_916_891_81e-1),
    (7.627_662_049_581_645e-1, 1.568_533_229_389_437e-1),
    (8.983_332_387_068_135e-1, 1.111_905_172_266_872e-1),
    (9.801_449_282_487_682e-1, 5.061_426_814_518_809e-2),
];

/// Compute `out = c0 * I + c1 * x` for square `n x n` real column-major matrix.
#[cube(launch_unchecked)]
fn dense_shift_scale_eye_kernel<F: Float + CubeElement>(
    x: &[F],
    out: &mut [F],
    c0: InputScalar,
    c1: InputScalar,
    n_u32: u32,
) {
    let c0 = c0.get::<F>();
    let c1 = c1.get::<F>();
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let total = n * n;
    while idx < total {
        let r = idx % n;
        let c = idx / n;
        let mut v = c1 * x[idx];
        if r == c {
            v += c0;
        }
        out[idx] = v;
        idx += stride;
    }
}

fn dense_shift_scale_eye<F: Float + CubeElement>(
    client: &Client,
    x: &DenseMatrix<F>,
    c0: F,
    c1: F,
    out: &mut DenseMatrix<F>,
) {
    let n = x.nrows();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n * n);
    unsafe {
        dense_shift_scale_eye_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            x.as_array_arg(),
            out.as_array_arg(),
            InputScalar::new(c0, F::elem_type_native()),
            InputScalar::new(c1, F::elem_type_native()),
            n as u32,
        );
    }
}

fn z_dense_shift_scale_eye<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    x: &ComplexDenseMatrix<F>,
    c0: F,
    c1: F,
    out: &mut ComplexDenseMatrix<F>,
) {
    let n = x.nrows();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n * n);
    unsafe {
        dense_shift_scale_eye_kernel::launch_unchecked::<F>(
            client,
            cc.clone(),
            cd,
            x.re().as_array_arg(),
            out.re().as_array_arg(),
            InputScalar::new(c0, F::elem_type_native()),
            InputScalar::new(c1, F::elem_type_native()),
            n as u32,
        );
        dense_scale_copy_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            x.im().as_array_arg(),
            out.im().as_array_arg(),
            InputScalar::new(c1, F::elem_type_native()),
            (n * n) as u32,
        );
    }
}

/// Compute the real principal matrix logarithm `L = log(A)` on GPU.
///
/// Uses Higham & Al-Mohy's inverse scaling-and-squaring method: repeatedly computes the
/// principal square root via [`sqrtm`] (`s` times) until `‖A^(2^(−s)) − I‖₁ ≤ θ` (or
/// `s == config.max_sqrt_steps`), evaluates the diagonal `[m/m]` Padé approximant to
/// `log(I + X)` (`X = A^(2^(−s)) − I`) in partial-fraction Gauss–Legendre quadrature form
///
/// `log(I + X) ≈ Σ_{j=1}^m w_j (I + t_j X)⁻¹ X`
///
/// via GPU LU solves (`getrf` + `getrs`) with `m ∈ {5, 7, 8}` (`f64`) or `m ∈ {3, 5}`
/// (`f32`), and rescales `log(A) = 2^s log(A^(2^(−s)))`.
///
/// Requires `A ∈ ℝ^(n × n)` to have no eigenvalues on the closed negative real axis
/// `(−∞, 0]`.
///
/// # Parameters
///
/// - `client`: CubeCL GPU compute client.
/// - `a`: Square `n × n` real dense matrix `A` on GPU with no eigenvalues on `(−∞, 0]`.
/// - `config`: [`LogmConfig`] controlling square-root reduction steps, threshold `θ`, and
///   inner Denman–Beavers square-root settings.
///
/// # Returns
///
/// A [`LogmResult`] containing `log = log(A)`, the number of square-root steps `s`, and
/// the diagonal Padé degree `m` used. Returns an empty `0 × 0` matrix when `n == 0`, and
/// the zero matrix with `pade_degree = 0` when `A = I`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::SingularMatrix`] if an inner [`sqrtm`] iterate or a quadrature
///   factor `(I + t_j X)` is singular during GPU LU factorization (`getrf`).
/// - GPU BLAS/LAPACK or device-transfer errors propagated from underlying primitives.
///
/// # References
///
/// - N. J. Higham (2008), *Functions of Matrices: Theory and Computation*, Chapter 11, SIAM.
/// - A. H. Al-Mohy and N. J. Higham (2012), *Improved Inverse Scaling and Squaring
///   Algorithms for the Matrix Logarithm*, SIAM J. Sci. Comput. 34(4), C153–C169.
pub fn logm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    config: &LogmConfig,
) -> Result<LogmResult<F>> {
    crate::context::require_float_support::<F>(client, "logm")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "logm (matrix must be square)",
            expected: n,
            actual: a.ncols(),
        });
    }
    if n == 0 {
        return Ok(LogmResult {
            log: DenseMatrix::zeros(client, 0, 0),
            sqrt_steps: 0,
            pade_degree: 0,
        });
    }

    let is_f64 = size_of::<F>() >= 8;
    let theta = if config.theta > 0.0 {
        config.theta
    } else if is_f64 {
        0.25
    } else {
        0.30
    };

    let sqrt_cfg = SqrtmConfig {
        max_iters: config.sqrt_max_iters,
        tol: config.sqrt_tol,
        determinantal_scaling: true,
    };

    let mut cur = a.clone_device(client);
    let mut x = DenseMatrix::<F>::uninit(client, n, n);
    let mut s = 0usize;

    loop {
        // X = cur - I
        dense_shift_scale_eye(client, &cur, F::new(-1.0), F::new(1.0), &mut x);
        let x_norm = dense_one_norm(client, &x)?;
        if x_norm == 0.0 {
            return Ok(LogmResult {
                log: DenseMatrix::zeros(client, n, n),
                sqrt_steps: s,
                pade_degree: 0,
            });
        }
        if x_norm <= theta || s >= config.max_sqrt_steps {
            let nodes: &[(f64, f64)] = if is_f64 {
                if x_norm <= 0.05 {
                    &GL_NODES_5
                } else if x_norm <= 0.25 {
                    &GL_NODES_7
                } else {
                    &GL_NODES_8
                }
            } else if x_norm <= 0.14 {
                &GL_NODES_3
            } else {
                &GL_NODES_5
            };

            let scale_s = if s > 0 { 2.0_f64.powi(s as i32) } else { 1.0 };
            let mut acc = DenseMatrix::<F>::uninit(client, n, n);
            let mut lhs = DenseMatrix::<F>::uninit(client, n, n);
            let mut rhs = DenseMatrix::<F>::uninit(client, n, n);
            let mut statuses = Vec::with_capacity(nodes.len());
            let one = F::new(1.0);
            for (idx, &(tj, wj)) in nodes.iter().enumerate() {
                // Solve (I + t_j * X) Y_j = X on GPU
                dense_shift_scale_eye(client, &x, one, f_from::<F>(tj), &mut lhs);
                rhs.copy_from(client, &x)?;
                let (piv, status) = getrf_device_status(client, &mut lhs)?;
                statuses.push(status);
                getrs(client, Transpose::NoTrans, &lhs, &piv, &mut rhs)?;
                let w_scaled = f_from::<F>(wj * scale_s);
                if idx == 0 {
                    let (cc, cd) = launch_config_1d(n * n);
                    unsafe {
                        dense_scale_copy_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            cd,
                            rhs.as_array_arg(),
                            acc.as_array_arg(),
                            InputScalar::new(w_scaled, F::elem_type_native()),
                            (n * n) as u32,
                        );
                    }
                } else {
                    dense_axpby(client, w_scaled, &rhs, one, &mut acc);
                }
            }

            for status in statuses {
                status.check(client)?;
            }
            return Ok(LogmResult {
                log: acc,
                sqrt_steps: s,
                pade_degree: nodes.len(),
            });
        }

        let sr = sqrtm_inner(client, &cur, &sqrt_cfg, false)?;
        cur = sr.sqrt;
        s += 1;
    }
}

/// Compute the complex principal matrix logarithm `L = log(A)` on GPU.
///
/// Complex counterpart of [`logm`], using inverse scaling-and-squaring via [`zsqrtm`]
/// followed by Gauss–Legendre partial-fraction diagonal Padé solves (`zgetrf` + `zgetrs`)
/// and rescaling `log(A) = 2^s log(A^(2^(−s)))`.
///
/// Requires `A ∈ ℂ^(n × n)` to have no eigenvalues on the closed negative real axis
/// `(−∞, 0]`.
///
/// # Parameters
///
/// - `client`: CubeCL GPU compute client.
/// - `a`: Square `n × n` complex dense matrix `A ∈ ℂ^(n × n)` on GPU with no eigenvalues
///   on `(−∞, 0]`.
/// - `config`: [`LogmConfig`] controlling square-root reduction steps, threshold `θ`, and
///   inner complex Denman–Beavers square-root settings.
///
/// # Returns
///
/// A [`ComplexLogmResult`] containing `log = log(A)`, the number of square-root steps `s`,
/// and the diagonal Padé degree `m` used. Returns an empty `0 × 0` matrix when `n == 0`,
/// and the zero matrix with `pade_degree = 0` when `A = I`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::SingularMatrix`] if an inner [`zsqrtm`] iterate or a quadrature
///   factor `(I + t_j X)` is singular during GPU complex LU factorization (`zgetrf`).
/// - GPU complex BLAS/LAPACK or device-transfer errors propagated from underlying ops.
///
/// # References
///
/// - N. J. Higham (2008), *Functions of Matrices: Theory and Computation*, Chapter 11, SIAM.
/// - A. H. Al-Mohy and N. J. Higham (2012), *Improved Inverse Scaling and Squaring
///   Algorithms for the Matrix Logarithm*, SIAM J. Sci. Comput. 34(4), C153–C169.
pub fn zlogm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &ComplexDenseMatrix<F>,
    config: &LogmConfig,
) -> Result<ComplexLogmResult<F>> {
    crate::context::require_float_support::<F>(client, "zlogm")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zlogm (matrix must be square)",
            expected: n,
            actual: a.ncols(),
        });
    }
    if n == 0 {
        return Ok(ComplexLogmResult {
            log: ComplexDenseMatrix::zeros(client, 0, 0),
            sqrt_steps: 0,
            pade_degree: 0,
        });
    }

    let is_f64 = size_of::<F>() >= 8;
    let theta = if config.theta > 0.0 {
        config.theta
    } else if is_f64 {
        0.25
    } else {
        0.30
    };

    let sqrt_cfg = SqrtmConfig {
        max_iters: config.sqrt_max_iters,
        tol: config.sqrt_tol,
        determinantal_scaling: true,
    };

    let mut cur = a.clone_device(client)?;
    let mut x = ComplexDenseMatrix::<F>::zeros(client, n, n);
    let mut s = 0usize;

    loop {
        z_dense_shift_scale_eye(client, &cur, F::new(-1.0), F::new(1.0), &mut x);
        let x_norm = z_dense_one_norm(client, &x)?;
        if x_norm == 0.0 {
            return Ok(ComplexLogmResult {
                log: ComplexDenseMatrix::zeros(client, n, n),
                sqrt_steps: s,
                pade_degree: 0,
            });
        }
        if x_norm <= theta || s >= config.max_sqrt_steps {
            let nodes: &[(f64, f64)] = if is_f64 {
                if x_norm <= 0.05 {
                    &GL_NODES_5
                } else if x_norm <= 0.25 {
                    &GL_NODES_7
                } else {
                    &GL_NODES_8
                }
            } else if x_norm <= 0.14 {
                &GL_NODES_3
            } else {
                &GL_NODES_5
            };

            let mut acc = ComplexDenseMatrix::<F>::zeros(client, n, n);
            let mut lhs = ComplexDenseMatrix::<F>::zeros(client, n, n);
            let one = F::new(1.0);
            for &(tj, wj) in nodes {
                z_dense_shift_scale_eye(client, &x, one, f_from::<F>(tj), &mut lhs);
                let mut rhs = x.clone_device(client)?;
                let piv = zgetrf(client, &mut lhs)?;
                zgetrs(client, ComplexOp::NoTrans, &lhs, &piv, &mut rhs)?;
                z_dense_axpby_real(client, f_from::<F>(wj), &rhs, one, &mut acc);
            }

            let log = if s > 0 {
                let scale = f_from::<F>(2.0_f64.powi(s as i32));
                z_dense_scale_real_copy(client, &acc, scale)
            } else {
                acc
            };
            return Ok(ComplexLogmResult {
                log,
                sqrt_steps: s,
                pade_degree: nodes.len(),
            });
        }

        let sr = zsqrtm(client, &cur, &sqrt_cfg)?;
        cur = sr.sqrt;
        s += 1;
    }
}

// ============================================================================
// 6. Arbitrary Real Matrix Power: `powm` & `zpowm`
// ============================================================================

/// Configuration for arbitrary real matrix power routines ([`powm`] and [`zpowm`]).
///
/// # Common Use Cases
///
/// - Fractional matrix powers `A^p` for covariance interpolation, geodesic paths on the
///   SPD manifold (`A^t`), and fractional diffusion operators.
/// - Exact integer matrix powers `A^k` (including negative exponents `A^(−|k|)`) via GPU
///   binary exponentiation.
#[derive(Debug, Clone, Default)]
pub struct PowmConfig {
    /// Configuration forwarded to [`logm`] / [`zlogm`] for fractional exponents (and its
    /// `sqrt_tol` / `sqrt_max_iters` settings forwarded to [`sqrtm`] / [`zsqrtm`] when
    /// `p = ±0.5`).
    pub logm: LogmConfig,
}

/// Output of [`powm`]: real matrix power `A^p`.
pub struct PowmResult<F: Float> {
    /// Computed matrix power `A^p` on GPU.
    pub power: DenseMatrix<F>,
    /// Number of inner matrix square roots performed (`0` for integer powers, `1` for
    /// `p = ±0.5`, or the `sqrt_steps` from [`logm`] for general fractional exponents).
    pub sqrt_steps: usize,
}

/// Output of [`zpowm`]: complex matrix power `A^p`.
pub struct ComplexPowmResult<F: Float> {
    /// Computed complex matrix power `A^p` on GPU.
    pub power: ComplexDenseMatrix<F>,
    /// Number of inner complex matrix square roots performed (`0` for integer powers, `1`
    /// for `p = ±0.5`, or the `sqrt_steps` from [`zlogm`] for general fractional exponents).
    pub sqrt_steps: usize,
}

fn dense_int_pow<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    k: i64,
) -> Result<DenseMatrix<F>> {
    let n = a.nrows();
    if k == 0 {
        return Ok(dense_eye(client, n));
    }
    let mut base = if k < 0 {
        let mut a_lu = a.clone_device(client);
        let piv = getrf(client, &mut a_lu)?;
        let mut inv = dense_eye::<F>(client, n);
        getrs(client, Transpose::NoTrans, &a_lu, &piv, &mut inv)?;
        inv
    } else {
        a.clone_device(client)
    };
    let mut exp = k.unsigned_abs();
    if exp == 1 {
        return Ok(base);
    }

    let one = F::new(1.0);
    let zero = F::new(0.0);
    let mut res = dense_eye::<F>(client, n);
    let mut tmp = DenseMatrix::<F>::zeros(client, n, n);
    let mut has_res = false;

    while exp > 0 {
        if (exp & 1) == 1 {
            if !has_res {
                res = base.clone_device(client);
                has_res = true;
            } else {
                gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    one,
                    &res,
                    &base,
                    zero,
                    &mut tmp,
                )?;
                core::mem::swap(&mut res, &mut tmp);
            }
        }
        exp >>= 1;
        if exp > 0 {
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &base,
                &base,
                zero,
                &mut tmp,
            )?;
            core::mem::swap(&mut base, &mut tmp);
        }
    }
    Ok(res)
}

fn z_dense_int_pow<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &ComplexDenseMatrix<F>,
    k: i64,
) -> Result<ComplexDenseMatrix<F>> {
    let n = a.nrows();
    if k == 0 {
        return Ok(z_dense_eye(client, n));
    }
    let mut base = if k < 0 {
        let mut a_lu = a.clone_device(client)?;
        let piv = zgetrf(client, &mut a_lu)?;
        let mut inv = z_dense_eye::<F>(client, n);
        zgetrs(client, ComplexOp::NoTrans, &a_lu, &piv, &mut inv)?;
        inv
    } else {
        a.clone_device(client)?
    };
    let mut exp = k.unsigned_abs();
    if exp == 1 {
        return Ok(base);
    }

    let mut res = z_dense_eye::<F>(client, n);
    let mut tmp = ComplexDenseMatrix::<F>::zeros(client, n, n);
    let mut has_res = false;

    while exp > 0 {
        if (exp & 1) == 1 {
            if !has_res {
                res = base.clone_device(client)?;
                has_res = true;
            } else {
                zgemm(
                    client,
                    ComplexOp::NoTrans,
                    ComplexOp::NoTrans,
                    Complex::one(),
                    &res,
                    &base,
                    Complex::zero(),
                    &mut tmp,
                )?;
                core::mem::swap(&mut res, &mut tmp);
            }
        }
        exp >>= 1;
        if exp > 0 {
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                Complex::one(),
                &base,
                &base,
                Complex::zero(),
                &mut tmp,
            )?;
            core::mem::swap(&mut base, &mut tmp);
        }
    }
    Ok(res)
}

/// Compute an arbitrary real matrix power `A^p` on GPU for a real square matrix `A`.
///
/// Dispatches to the most accurate and efficient strategy for exponent `p`:
/// - `p == 0`: returns the `n × n` identity matrix immediately.
/// - Integer `p` with `|p| ≤ 10⁹`: exact binary exponentiation on GPU via `gemm` (plus a
///   single LU inversion `getrf` + `getrs` when `p < 0`).
/// - `p = ±0.5`: direct [`sqrtm`] returning `A^(1/2)` or `A^(−1/2)`.
/// - General real `p`: splits `p = k + α` with `k = round(p)` (when `|p| ≤ 10⁹`, else
///   `k = 0`) and `|α| ≤ 0.5`, computes `A^α = exp(α log(A))` via [`logm`] and [`expm`],
///   and multiplies `A^k · A^α` to minimize exponential error amplification.
///
/// Non-integer exponents require `A ∈ ℝ^(n × n)` to have no eigenvalues on `(−∞, 0]`.
///
/// # Parameters
///
/// - `client`: CubeCL GPU compute client.
/// - `a`: Square `n × n` real dense matrix `A` on GPU.
/// - `p`: Finite real exponent `p`.
/// - `config`: [`PowmConfig`] supplying inner [`LogmConfig`] / square-root parameters.
///
/// # Returns
///
/// A [`PowmResult`] containing `power = A^p` and the number of inner matrix square roots
/// performed. Returns an empty `0 × 0` matrix when `n == 0`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::InvalidConfig`] if `p` is `NaN` or infinite.
/// - [`LibreSparseError::SingularMatrix`] if `A` is singular for `p < 0`, or if an inner
///   [`sqrtm`]/[`logm`]/[`expm`] LU solve encounters a singular matrix.
/// - GPU BLAS/LAPACK or device-transfer errors propagated from underlying primitives.
///
/// # References
///
/// - N. J. Higham and L. Lin (2011), *A Schur–Padé Algorithm for Fractional Powers of a
///   Matrix*, SIAM J. Matrix Anal. Appl. 32(3), 1056–1078.
/// - N. J. Higham (2008), *Functions of Matrices: Theory and Computation*, Chapter 7, SIAM.
pub fn powm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    p: f64,
    config: &PowmConfig,
) -> Result<PowmResult<F>> {
    crate::context::require_float_support::<F>(client, "powm")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "powm (matrix must be square)",
            expected: n,
            actual: a.ncols(),
        });
    }
    if !p.is_finite() {
        return Err(LibreSparseError::InvalidConfig(
            "powm: exponent p must be finite".to_string(),
        ));
    }
    if n == 0 {
        return Ok(PowmResult {
            power: DenseMatrix::zeros(client, 0, 0),
            sqrt_steps: 0,
        });
    }
    if p == 0.0 {
        return Ok(PowmResult {
            power: dense_eye(client, n),
            sqrt_steps: 0,
        });
    }
    if p.fract() == 0.0 && p.abs() <= 1e9 {
        return Ok(PowmResult {
            power: dense_int_pow(client, a, p as i64)?,
            sqrt_steps: 0,
        });
    }
    if (p - 0.5).abs() == 0.0 || (p + 0.5).abs() == 0.0 {
        let sqrt_cfg = SqrtmConfig {
            max_iters: config.logm.sqrt_max_iters,
            tol: config.logm.sqrt_tol,
            determinantal_scaling: true,
        };
        let sr = sqrtm(client, a, &sqrt_cfg)?;
        return Ok(PowmResult {
            power: if p > 0.0 { sr.sqrt } else { sr.inv_sqrt },
            sqrt_steps: 1,
        });
    }

    let k = if p.abs() <= 1e9 { p.round() as i64 } else { 0 };
    let alpha = p - (k as f64);

    let lr = logm(client, a, &config.logm)?;
    let scaled_log = dense_scale_copy(client, &lr.log, f_from::<F>(alpha));
    let frac_pow = expm(client, &scaled_log)?;

    if k == 0 {
        return Ok(PowmResult {
            power: frac_pow,
            sqrt_steps: lr.sqrt_steps,
        });
    }
    let int_pow = dense_int_pow(client, a, k)?;
    let mut out = DenseMatrix::<F>::zeros(client, n, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        &int_pow,
        &frac_pow,
        F::new(0.0),
        &mut out,
    )?;
    Ok(PowmResult {
        power: out,
        sqrt_steps: lr.sqrt_steps,
    })
}

/// Compute an arbitrary real matrix power `A^p` on GPU for a complex square matrix
/// `A ∈ ℂ^(n × n)`.
///
/// Complex counterpart of [`powm`]: uses exact GPU binary exponentiation (`zgemm`, plus
/// `zgetrf` + `zgetrs` for `p < 0`) for integer `p` (`|p| ≤ 10⁹`), direct [`zsqrtm`] for
/// `p = ±0.5`, and the split `A^p = A^k exp(α log(A))` (`p = k + α`, `|α| ≤ 0.5`) via
/// [`zlogm`] and [`zexpm`] for general real exponents.
///
/// Non-integer exponents require `A ∈ ℂ^(n × n)` to have no eigenvalues on `(−∞, 0]`.
///
/// # Parameters
///
/// - `client`: CubeCL GPU compute client.
/// - `a`: Square `n × n` complex dense matrix `A ∈ ℂ^(n × n)` on GPU.
/// - `p`: Finite real exponent `p`.
/// - `config`: [`PowmConfig`] supplying inner [`LogmConfig`] / square-root parameters.
///
/// # Returns
///
/// A [`ComplexPowmResult`] containing `power = A^p` and the number of inner complex matrix
/// square roots performed. Returns an empty `0 × 0` matrix when `n == 0`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::InvalidConfig`] if `p` is `NaN` or infinite.
/// - [`LibreSparseError::SingularMatrix`] if `A` is singular for `p < 0`, or if an inner
///   [`zsqrtm`]/[`zlogm`]/[`zexpm`] complex LU solve encounters a singular matrix.
/// - GPU complex BLAS/LAPACK or device-transfer errors propagated from underlying ops.
///
/// # References
///
/// - N. J. Higham and L. Lin (2011), *A Schur–Padé Algorithm for Fractional Powers of a
///   Matrix*, SIAM J. Matrix Anal. Appl. 32(3), 1056–1078.
/// - N. J. Higham (2008), *Functions of Matrices: Theory and Computation*, Chapter 7, SIAM.
pub fn zpowm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &ComplexDenseMatrix<F>,
    p: f64,
    config: &PowmConfig,
) -> Result<ComplexPowmResult<F>> {
    crate::context::require_float_support::<F>(client, "zpowm")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zpowm (matrix must be square)",
            expected: n,
            actual: a.ncols(),
        });
    }
    if !p.is_finite() {
        return Err(LibreSparseError::InvalidConfig(
            "zpowm: exponent p must be finite".to_string(),
        ));
    }
    if n == 0 {
        return Ok(ComplexPowmResult {
            power: ComplexDenseMatrix::zeros(client, 0, 0),
            sqrt_steps: 0,
        });
    }
    if p == 0.0 {
        return Ok(ComplexPowmResult {
            power: z_dense_eye(client, n),
            sqrt_steps: 0,
        });
    }
    if p.fract() == 0.0 && p.abs() <= 1e9 {
        return Ok(ComplexPowmResult {
            power: z_dense_int_pow(client, a, p as i64)?,
            sqrt_steps: 0,
        });
    }
    if (p - 0.5).abs() == 0.0 || (p + 0.5).abs() == 0.0 {
        let sqrt_cfg = SqrtmConfig {
            max_iters: config.logm.sqrt_max_iters,
            tol: config.logm.sqrt_tol,
            determinantal_scaling: true,
        };
        let sr = zsqrtm(client, a, &sqrt_cfg)?;
        return Ok(ComplexPowmResult {
            power: if p > 0.0 { sr.sqrt } else { sr.inv_sqrt },
            sqrt_steps: 1,
        });
    }

    let k = if p.abs() <= 1e9 { p.round() as i64 } else { 0 };
    let alpha = p - (k as f64);

    let lr = zlogm(client, a, &config.logm)?;
    let scaled_log = z_dense_scale_real_copy(client, &lr.log, f_from::<F>(alpha));
    let frac_pow = zexpm(client, &scaled_log)?;

    if k == 0 {
        return Ok(ComplexPowmResult {
            power: frac_pow,
            sqrt_steps: lr.sqrt_steps,
        });
    }
    let int_pow = z_dense_int_pow(client, a, k)?;
    let mut out = ComplexDenseMatrix::<F>::zeros(client, n, n);
    zgemm(
        client,
        ComplexOp::NoTrans,
        ComplexOp::NoTrans,
        Complex::one(),
        &int_pow,
        &frac_pow,
        Complex::zero(),
        &mut out,
    )?;
    Ok(ComplexPowmResult {
        power: out,
        sqrt_steps: lr.sqrt_steps,
    })
}

// ============================================================================
// 7. Fréchet Derivative of the Matrix Exponential: `expm_frechet`
// ============================================================================

/// Output of [`expm_frechet`]: matrix exponential `exp(A)` and its directional Fréchet
/// derivative `L_exp(A, E)`.
pub struct ExpmFrechetResult<F: Float> {
    /// Matrix exponential `exp(A)` on GPU.
    pub expm: DenseMatrix<F>,
    /// Fréchet derivative `L_exp(A, E) = (d/dt) exp(A + t E)|_{t=0}` on GPU.
    pub frechet: DenseMatrix<F>,
    /// Number of scaling-and-squaring steps `s` performed.
    pub squarings: u32,
}

/// Compute the real matrix exponential `exp(A)` and its directional Fréchet derivative
/// `L_exp(A, E) = (d/dt) exp(A + t E)|_{t=0}` simultaneously on GPU.
///
/// Implements Al-Mohy & Higham's (2009) coupled scaling-and-squaring Padé differentiation
/// algorithm. Scales both `B = 2^(−s) A` and `E_s = 2^(−s) E` using the optimal Padé
/// degree (`[3/3]..=[13/13]` for `f64`, `[3/3]..=[7/7]` for `f32`) determined from `‖A‖₁`,
/// evaluates the Padé polynomials `(U, V)` together with their directional derivatives
/// `(L_U, L_V)`, reuses a **single** GPU LU factorization (`getrf`) of `V − U` to solve
/// both `(V − U) R₀ = V + U` and `(V − U) L₀ = (L_V + L_U) − (L_V − L_U) R₀`, and applies
/// `s` coupled squarings `L_{k+1} = R_k L_k + L_k R_k`, `R_{k+1} = R_k²`.
///
/// # Parameters
///
/// - `client`: CubeCL GPU compute client.
/// - `a`: Square `n × n` real dense matrix `A` on GPU.
/// - `e`: Square `n × n` real dense direction matrix `E` on GPU (same shape as `a`).
///
/// # Returns
///
/// An [`ExpmFrechetResult`] containing `expm = exp(A)`, `frechet = L_exp(A, E)`, and the
/// squaring count `s`. Returns empty `0 × 0` matrices when `n == 0`, and `(I, E, 0)` when
/// `‖A‖₁ == 0`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `e` does not have the
///   same `n × n` dimensions as `a`.
/// - [`LibreSparseError::SingularMatrix`] if the Padé denominator `V − U` is numerically
///   singular during GPU LU factorization (`getrf`).
/// - GPU BLAS/LAPACK or device-transfer errors propagated from underlying primitives.
///
/// # References
///
/// - A. H. Al-Mohy and N. J. Higham (2009), *Computing the Fréchet Derivative of the Matrix
///   Exponential, with an Application to Condition Number Estimation*, SIAM J. Matrix Anal.
///   Appl. 30(4), 1639–1657.
/// - N. J. Higham (2008), *Functions of Matrices: Theory and Computation*, Chapter 3 and
///   Chapter 10, SIAM.
pub fn expm_frechet<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    e: &DenseMatrix<F>,
) -> Result<ExpmFrechetResult<F>> {
    crate::context::require_float_support::<F>(client, "expm_frechet")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "expm_frechet: A must be square",
            expected: n,
            actual: a.ncols(),
        });
    }
    if e.nrows() != n || e.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "expm_frechet: E must have same dimensions as A",
            expected: n * n,
            actual: e.nrows() * e.ncols(),
        });
    }
    if n == 0 {
        return Ok(ExpmFrechetResult {
            expm: DenseMatrix::zeros(client, 0, 0),
            frechet: DenseMatrix::zeros(client, 0, 0),
            squarings: 0,
        });
    }

    let norm1 = dense_one_norm(client, a)?;
    if norm1 == 0.0 {
        return Ok(ExpmFrechetResult {
            expm: dense_eye(client, n),
            frechet: e.clone_device(client),
            squarings: 0,
        });
    }

    let is_f64 = size_of::<F>() >= 8;
    let (deg, s) = select_pade_degree_and_squarings(norm1, is_f64);

    let b_scaled;
    let e_scaled;
    let (b, es): (&DenseMatrix<F>, &DenseMatrix<F>) = if s > 0 {
        let scale = f_from::<F>(0.5_f64.powi(s as i32));
        b_scaled = dense_scale_copy(client, a, scale);
        e_scaled = dense_scale_copy(client, e, scale);
        (&b_scaled, &e_scaled)
    } else {
        (a, e)
    };

    let one = F::new(1.0);
    let zero = F::new(0.0);

    // B2 = B^2, M2 = B*E + E*B
    let mut b2 = DenseMatrix::<F>::uninit(client, n, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        one,
        b,
        b,
        zero,
        &mut b2,
    )?;
    let mut m2 = DenseMatrix::<F>::uninit(client, n, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        one,
        b,
        es,
        zero,
        &mut m2,
    )?;
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        one,
        es,
        b,
        one,
        &mut m2,
    )?;

    let mut u = DenseMatrix::<F>::uninit(client, n, n);
    let mut v = DenseMatrix::<F>::uninit(client, n, n);
    let mut lu = DenseMatrix::<F>::uninit(client, n, n);
    let mut lv = DenseMatrix::<F>::uninit(client, n, n);
    let mut w = DenseMatrix::<F>::uninit(client, n, n);
    let mut lw = DenseMatrix::<F>::uninit(client, n, n);

    match deg {
        PadeDegree::D3 => {
            dense_pade_comb4(
                client,
                n,
                f_from(PADE3[1]),
                f_from(PADE3[3]),
                &b2,
                zero,
                &b2,
                zero,
                &b2,
                &mut w,
            );
            dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE3[3]),
                &m2,
                zero,
                &m2,
                zero,
                &m2,
                &mut lw,
            );
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b,
                &w,
                zero,
                &mut u,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &es,
                &w,
                zero,
                &mut lu,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b,
                &lw,
                one,
                &mut lu,
            )?;

            dense_pade_comb4(
                client,
                n,
                f_from(PADE3[0]),
                f_from(PADE3[2]),
                &b2,
                zero,
                &b2,
                zero,
                &b2,
                &mut v,
            );
            dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE3[2]),
                &m2,
                zero,
                &m2,
                zero,
                &m2,
                &mut lv,
            );
        }
        PadeDegree::D5 => {
            let mut b4 = DenseMatrix::<F>::uninit(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &b2,
                zero,
                &mut b4,
            )?;
            let mut m4 = DenseMatrix::<F>::uninit(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &m2,
                zero,
                &mut m4,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &m2,
                &b2,
                one,
                &mut m4,
            )?;

            dense_pade_comb4(
                client,
                n,
                f_from(PADE5[1]),
                f_from(PADE5[3]),
                &b2,
                f_from(PADE5[5]),
                &b4,
                zero,
                &b2,
                &mut w,
            );
            dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE5[3]),
                &m2,
                f_from(PADE5[5]),
                &m4,
                zero,
                &m2,
                &mut lw,
            );
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b,
                &w,
                zero,
                &mut u,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &es,
                &w,
                zero,
                &mut lu,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b,
                &lw,
                one,
                &mut lu,
            )?;

            dense_pade_comb4(
                client,
                n,
                f_from(PADE5[0]),
                f_from(PADE5[2]),
                &b2,
                f_from(PADE5[4]),
                &b4,
                zero,
                &b2,
                &mut v,
            );
            dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE5[2]),
                &m2,
                f_from(PADE5[4]),
                &m4,
                zero,
                &m2,
                &mut lv,
            );
        }
        PadeDegree::D7 => {
            let mut b4 = DenseMatrix::<F>::uninit(client, n, n);
            let mut b6 = DenseMatrix::<F>::uninit(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &b2,
                zero,
                &mut b4,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &b4,
                zero,
                &mut b6,
            )?;
            let mut m4 = DenseMatrix::<F>::uninit(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &m2,
                zero,
                &mut m4,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &m2,
                &b2,
                one,
                &mut m4,
            )?;
            let mut m6 = DenseMatrix::<F>::uninit(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &m4,
                zero,
                &mut m6,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &m2,
                &b4,
                one,
                &mut m6,
            )?;

            dense_pade_comb4(
                client,
                n,
                f_from(PADE7[1]),
                f_from(PADE7[3]),
                &b2,
                f_from(PADE7[5]),
                &b4,
                f_from(PADE7[7]),
                &b6,
                &mut w,
            );
            dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE7[3]),
                &m2,
                f_from(PADE7[5]),
                &m4,
                f_from(PADE7[7]),
                &m6,
                &mut lw,
            );
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b,
                &w,
                zero,
                &mut u,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &es,
                &w,
                zero,
                &mut lu,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b,
                &lw,
                one,
                &mut lu,
            )?;

            dense_pade_comb4(
                client,
                n,
                f_from(PADE7[0]),
                f_from(PADE7[2]),
                &b2,
                f_from(PADE7[4]),
                &b4,
                f_from(PADE7[6]),
                &b6,
                &mut v,
            );
            dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE7[2]),
                &m2,
                f_from(PADE7[4]),
                &m4,
                f_from(PADE7[6]),
                &m6,
                &mut lv,
            );
        }
        PadeDegree::D9 => {
            let mut b4 = DenseMatrix::<F>::uninit(client, n, n);
            let mut b6 = DenseMatrix::<F>::uninit(client, n, n);
            let mut b8 = DenseMatrix::<F>::uninit(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &b2,
                zero,
                &mut b4,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &b4,
                zero,
                &mut b6,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b4,
                &b4,
                zero,
                &mut b8,
            )?;

            let mut m4 = DenseMatrix::<F>::uninit(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &m2,
                zero,
                &mut m4,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &m2,
                &b2,
                one,
                &mut m4,
            )?;
            let mut m6 = DenseMatrix::<F>::uninit(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &m4,
                zero,
                &mut m6,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &m2,
                &b4,
                one,
                &mut m6,
            )?;
            let mut m8 = DenseMatrix::<F>::uninit(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b4,
                &m4,
                zero,
                &mut m8,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &m4,
                &b4,
                one,
                &mut m8,
            )?;

            dense_pade_comb4(
                client,
                n,
                f_from(PADE9[1]),
                f_from(PADE9[3]),
                &b2,
                f_from(PADE9[5]),
                &b4,
                f_from(PADE9[7]),
                &b6,
                &mut w,
            );
            dense_axpby(client, f_from(PADE9[9]), &b8, one, &mut w);
            dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE9[3]),
                &m2,
                f_from(PADE9[5]),
                &m4,
                f_from(PADE9[7]),
                &m6,
                &mut lw,
            );
            dense_axpby(client, f_from(PADE9[9]), &m8, one, &mut lw);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b,
                &w,
                zero,
                &mut u,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &es,
                &w,
                zero,
                &mut lu,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b,
                &lw,
                one,
                &mut lu,
            )?;

            dense_pade_comb4(
                client,
                n,
                f_from(PADE9[0]),
                f_from(PADE9[2]),
                &b2,
                f_from(PADE9[4]),
                &b4,
                f_from(PADE9[6]),
                &b6,
                &mut v,
            );
            dense_axpby(client, f_from(PADE9[8]), &b8, one, &mut v);
            dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE9[2]),
                &m2,
                f_from(PADE9[4]),
                &m4,
                f_from(PADE9[6]),
                &m6,
                &mut lv,
            );
            dense_axpby(client, f_from(PADE9[8]), &m8, one, &mut lv);
        }
        PadeDegree::D13 => {
            let mut b4 = DenseMatrix::<F>::uninit(client, n, n);
            let mut b6 = DenseMatrix::<F>::uninit(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &b2,
                zero,
                &mut b4,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &b4,
                zero,
                &mut b6,
            )?;
            let mut m4 = DenseMatrix::<F>::uninit(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &m2,
                zero,
                &mut m4,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &m2,
                &b2,
                one,
                &mut m4,
            )?;
            let mut m6 = DenseMatrix::<F>::uninit(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b2,
                &m4,
                zero,
                &mut m6,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &m2,
                &b4,
                one,
                &mut m6,
            )?;

            let mut hi = DenseMatrix::<F>::uninit(client, n, n);
            let mut lhi = DenseMatrix::<F>::uninit(client, n, n);

            // U and L_U
            dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE13[9]),
                &b2,
                f_from(PADE13[11]),
                &b4,
                f_from(PADE13[13]),
                &b6,
                &mut hi,
            );
            dense_pade_comb4(
                client,
                n,
                f_from(PADE13[1]),
                f_from(PADE13[3]),
                &b2,
                f_from(PADE13[5]),
                &b4,
                f_from(PADE13[7]),
                &b6,
                &mut w,
            );
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b6,
                &hi,
                one,
                &mut w,
            )?;

            dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE13[9]),
                &m2,
                f_from(PADE13[11]),
                &m4,
                f_from(PADE13[13]),
                &m6,
                &mut lhi,
            );
            dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE13[3]),
                &m2,
                f_from(PADE13[5]),
                &m4,
                f_from(PADE13[7]),
                &m6,
                &mut lw,
            );
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &m6,
                &hi,
                one,
                &mut lw,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b6,
                &lhi,
                one,
                &mut lw,
            )?;

            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b,
                &w,
                zero,
                &mut u,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &es,
                &w,
                zero,
                &mut lu,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b,
                &lw,
                one,
                &mut lu,
            )?;

            // V and L_V
            dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE13[8]),
                &b2,
                f_from(PADE13[10]),
                &b4,
                f_from(PADE13[12]),
                &b6,
                &mut hi,
            );
            dense_pade_comb4(
                client,
                n,
                f_from(PADE13[0]),
                f_from(PADE13[2]),
                &b2,
                f_from(PADE13[4]),
                &b4,
                f_from(PADE13[6]),
                &b6,
                &mut v,
            );
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b6,
                &hi,
                one,
                &mut v,
            )?;

            dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE13[8]),
                &m2,
                f_from(PADE13[10]),
                &m4,
                f_from(PADE13[12]),
                &m6,
                &mut lhi,
            );
            dense_pade_comb4(
                client,
                n,
                zero,
                f_from(PADE13[2]),
                &m2,
                f_from(PADE13[4]),
                &m4,
                f_from(PADE13[6]),
                &m6,
                &mut lv,
            );
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &m6,
                &hi,
                one,
                &mut lv,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &b6,
                &lhi,
                one,
                &mut lv,
            )?;
        }
    }

    // Single LU factorization of (V - U) solves BOTH:
    //   (V - U) R_0 = V + U
    //   (V - U) L_0 = (L_V + L_U) - (L_V - L_U) * R_0
    // Form pairs in-place: v <- V - U, u <- V + U, lv <- L_V - L_U, lu <- L_V + L_U.
    let total = n * n;
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        dense_pade_vu_pair_inplace_kernel::launch_unchecked::<F>(
            client,
            cc.clone(),
            cd,
            v.as_array_arg(),
            u.as_array_arg(),
            total as u32,
        );
        dense_pade_vu_pair_inplace_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            lv.as_array_arg(),
            lu.as_array_arg(),
            total as u32,
        );
    }
    let mut lhs = v;
    let mut r = u;
    let lv_minus_lu = lv;
    let mut l_mat = lu;

    let (ipiv, status) = getrf_device_status(client, &mut lhs)?;
    getrs(client, Transpose::NoTrans, &lhs, &ipiv, &mut r)?;

    // l_mat <- (L_V + L_U) - (L_V - L_U) * R_0
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(-1.0),
        &lv_minus_lu,
        &r,
        one,
        &mut l_mat,
    )?;
    getrs(client, Transpose::NoTrans, &lhs, &ipiv, &mut l_mat)?;

    // Coupled repeated squaring:
    //   L_{k+1} = R_k * L_k + L_k * R_k
    //   R_{k+1} = R_k^2
    if s > 0 {
        let mut r_next = DenseMatrix::<F>::uninit(client, n, n);
        let mut l_next = DenseMatrix::<F>::uninit(client, n, n);
        for _ in 0..s {
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &r,
                &l_mat,
                zero,
                &mut l_next,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &l_mat,
                &r,
                one,
                &mut l_next,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &r,
                &r,
                zero,
                &mut r_next,
            )?;
            core::mem::swap(&mut l_mat, &mut l_next);
            core::mem::swap(&mut r, &mut r_next);
        }
    }

    status.check(client)?;
    Ok(ExpmFrechetResult {
        expm: r,
        frechet: l_mat,
        squarings: s,
    })
}
