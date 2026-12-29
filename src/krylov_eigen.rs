//! Krylov spectral eigensolvers for large sparse or matrix-free operators (ARPACK / SLEPc parity).
//!
//! # Solvers
//! - **Thick-Restart Lanczos** ([`lanczos_eig`] and `B`-inner-product [`lanczos_eig_b_inner`]) for
//!   symmetric operators (Wu & Simon 2000). Supports standard symmetric eigenproblems `A x = λ x`
//!   and `B`-symmetric spectral transformations `M x = μ x` (`Mᵀ B = B M`, such as shift-and-invert
//!   `(A - σ B)⁻¹ B`) under the `B`-inner product `⟨u, v⟩_B = uᵀ B v`.
//! - **Krylov–Schur / Implicitly Restarted Arnoldi** ([`arnoldi_eig`]) for general non-symmetric
//!   operators (Stewart 2001, 2002; Sorensen 1992). Mathematically equivalent to ARPACK's
//!   Implicitly Restarted Arnoldi (`dnaupd`), with unconditionally backward-stable real-Schur
//!   thick restarts and LAPACK `dgeev` column packing for complex conjugate eigenpairs.
//!
//! # GPU Architecture
//! Both solvers keep the Krylov basis `V` (`n × (m + 1)`) entirely GPU-resident, perform full
//! two-pass Classical Gram–Schmidt (CGS2) reorthogonalization via GPU BLAS-2 `gemv_submatrix`,
//! execute thick restarts via GPU BLAS-3 `gemm` into pre-allocated scratch buffers, and solve
//! only the small `m × m` projected eigen/Schur problems in `f64` on CPU.
//!
//! # References
//! - Lanczos, C. (1950). An iteration method for the solution of the eigenvalue problem of linear
//!   differential and integral operators. *Journal of Research of the National Bureau of
//!   Standards*, 45(4), 255–282.
//! - Arnoldi, W. E. (1951). The principle of minimized iterations in the solution of the matrix
//!   eigenvalue problem. *Quarterly of Applied Mathematics*, 9(1), 17–29.
//! - Sorensen, D. C. (1992). Implicit application of polynomial filters in a k-step Arnoldi
//!   method. *SIAM Journal on Matrix Analysis and Applications*, 13(1), 357–385.
//! - Lehoucq, R. B., Sorensen, D. C., & Yang, C. (1998). *ARPACK Users' Guide: Solution of
//!   Large-Scale Eigenvalue Problems with Implicitly Restarted Arnoldi Methods*. SIAM.
//! - Wu, K., & Simon, H. (2000). Thick-restart Lanczos method for large symmetric eigenvalue
//!   problems. *SIAM Journal on Matrix Analysis and Applications*, 22(2), 602–616.
//! - Stewart, G. W. (2001, 2002). A Krylov–Schur algorithm for large eigenproblems; Addendum.
//!   *SIAM Journal on Matrix Analysis and Applications*, 23(3), 601–614; 24(2), 599–601.

use cubecl::prelude::*;

use crate::blas1::{REDUCE_BLOCK_SIZE, axpy, block_reduce_sum, dot, nrm2, plane_reduce_params};
use crate::blas3::gemm;
use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::spectral_common::{
    EigenTarget, NonSymEigenResult, NonSymEigenTarget, SparseEigenResult, cpu_real_schur,
    cpu_reorder_real_schur, cpu_schur_eigenvectors, cpu_sym_eigen, f64_col_major_to_dense,
    f64_to_scalar, nonsym_target_better, random_gaussian_vec, scalar_eps, sym_target_better,
};
use crate::traits::LinearOperator;
use crate::types::DeviceVec;

// ============================================================================
// High-Occupancy Tall-Skinny Fused CGS2 GPU Kernels
// ============================================================================

/// Maximum columns cached in shared memory per 32-row tile for the fused Pass-1 update + Pass-2
/// dot kernel (`32 * 48 * 8 B = 12,288 B`, total SMEM = `15,040 B < 16 KB` even in `f64`).
const CGS2_MAX_SMEM_COLS: usize = 48;
/// Padded warp-reduction stride (`32 + 1`) to avoid SMEM bank conflicts.
const CGS2_WPART_STRIDE: usize = 33;

/// Reduce a value across the 32 threads (`tx = 0..32`) sharing row `ty` of a `(32, 8)` CTA.
/// Uses zero-SMEM `plane_sum` on 32-lane plane backends and a WGSL-uniform SMEM tree otherwise.
#[cube]
fn cgs2_warp_sum_32<F: Float>(
    val: F,
    s_red: &mut Shared<[F]>,
    tx: usize,
    ty: usize,
    #[comptime] use_plane: bool,
) -> F {
    if comptime!(use_plane) {
        plane_sum(val)
    } else {
        let base = ty * CGS2_WPART_STRIDE;
        s_red[base + tx] = val;
        sync_cube();
        if tx < 16 {
            let rhs = s_red[base + tx + 16];
            s_red[base + tx] += rhs;
        }
        sync_cube();
        if tx < 8 {
            let rhs = s_red[base + tx + 8];
            s_red[base + tx] += rhs;
        }
        sync_cube();
        if tx < 4 {
            let rhs = s_red[base + tx + 4];
            s_red[base + tx] += rhs;
        }
        sync_cube();
        if tx < 2 {
            let rhs = s_red[base + tx + 2];
            s_red[base + tx] += rhs;
        }
        sync_cube();
        if tx == 0 {
            let rhs = s_red[base + 1];
            s_red[base] += rhs;
        }
        sync_cube();
        s_red[base]
    }
}

/// Split-M multi-column tall-skinny dot product `partials[block, c] = bv[chunk, c]^T * w[chunk]`.
///
/// Launches `num_chunks` CTAs of `CubeDim(32, 8)` saturating all SMs even for tiny `ncols = 1..48`,
/// unrolling 4 columns per warp (`c, c+8, c+16, c+24`) to reuse `w[r]` 4x in registers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn cgs2_dot_split_kernel<F: Float + CubeElement>(
    bv: &[F],
    w: &[F],
    partials: &mut [F],
    n_u32: u32,
    ld_u32: u32,
    ncols_u32: u32,
    stride_u32: u32,
    chunk_rows_u32: u32,
    #[comptime] use_plane: bool,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let block_id = CUBE_POS_X as usize;
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;
    let ncols = ncols_u32 as usize;
    let stride = stride_u32 as usize;
    let chunk_rows = chunk_rows_u32 as usize;

    let r_start = block_id * chunk_rows;
    let mut r_end = r_start + chunk_rows;
    if r_end > n {
        r_end = n;
    }

    let mut s_red = Shared::<[F]>::new_slice(comptime!(8 * CGS2_WPART_STRIDE));

    let mut c_base = 0usize;
    while c_base < ncols {
        let c0 = c_base + ty;
        let c1 = c0 + 8;
        let c2 = c0 + 16;
        let c3 = c0 + 24;

        let mut a0 = F::new(0.0_f32);
        let mut a1 = F::new(0.0_f32);
        let mut a2 = F::new(0.0_f32);
        let mut a3 = F::new(0.0_f32);

        if c3 < ncols {
            let b0 = c0 * ld;
            let b1 = c1 * ld;
            let b2 = c2 * ld;
            let b3 = c3 * ld;
            let mut r = r_start + tx;
            while r < r_end {
                let wr = w[r];
                a0 = fma(bv[b0 + r], wr, a0);
                a1 = fma(bv[b1 + r], wr, a1);
                a2 = fma(bv[b2 + r], wr, a2);
                a3 = fma(bv[b3 + r], wr, a3);
                r += 32;
            }
        } else if c2 < ncols {
            let b0 = c0 * ld;
            let b1 = c1 * ld;
            let b2 = c2 * ld;
            let mut r = r_start + tx;
            while r < r_end {
                let wr = w[r];
                a0 = fma(bv[b0 + r], wr, a0);
                a1 = fma(bv[b1 + r], wr, a1);
                a2 = fma(bv[b2 + r], wr, a2);
                r += 32;
            }
        } else if c1 < ncols {
            let b0 = c0 * ld;
            let b1 = c1 * ld;
            let mut r = r_start + tx;
            while r < r_end {
                let wr = w[r];
                a0 = fma(bv[b0 + r], wr, a0);
                a1 = fma(bv[b1 + r], wr, a1);
                r += 32;
            }
        } else if c0 < ncols {
            let b0 = c0 * ld;
            let mut r = r_start + tx;
            while r < r_end {
                a0 = fma(bv[b0 + r], w[r], a0);
                r += 32;
            }
        }

        let s0 = cgs2_warp_sum_32::<F>(a0, &mut s_red, tx, ty, use_plane);
        let s1 = cgs2_warp_sum_32::<F>(a1, &mut s_red, tx, ty, use_plane);
        let s2 = cgs2_warp_sum_32::<F>(a2, &mut s_red, tx, ty, use_plane);
        let s3 = cgs2_warp_sum_32::<F>(a3, &mut s_red, tx, ty, use_plane);

        if tx == 0 {
            let out_base = block_id * stride;
            if c0 < ncols {
                partials[out_base + c0] = s0;
            }
            if c1 < ncols {
                partials[out_base + c1] = s1;
            }
            if c2 < ncols {
                partials[out_base + c2] = s2;
            }
            if c3 < ncols {
                partials[out_base + c3] = s3;
            }
        }

        c_base += 32;
    }
}

/// Reduce split-M partial dot products across `num_chunks` blocks for each column `c in 0..ncols`.
/// When `accum_total` is true, also stores `h_tot[c] = h1[c] + dst[c]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn cgs2_reduce_partials_kernel<F: Float + CubeElement>(
    partials: &[F],
    h1: &[F],
    dst: &mut [F],
    h_tot: &mut [F],
    num_chunks_u32: u32,
    stride_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] accum_total: bool,
) {
    let tid = UNIT_POS_X as usize;
    let col = CUBE_POS_X as usize;
    let num_chunks = num_chunks_u32 as usize;
    let stride = stride_u32 as usize;

    let mut acc = F::new(0.0_f32);
    let mut b = tid;
    while b < num_chunks {
        acc += partials[b * stride + col];
        b += block_size;
    }
    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if tid == 0 {
        dst[col] = total;
        if comptime!(accum_total) {
            h_tot[col] = h1[col] + total;
        }
    }
}

/// Fused Pass-1 orthogonal update (`w1 = w0 - V * h1`) + Pass-2 dot (`h2_part = V^T * w1`)
/// reading the Krylov basis `V` **ONLY ONCE** from DRAM.
///
/// Keeps `v0..v5` and `h0..h5` purely in per-thread registers (zero `s_v` SMEM — only ~2.4 KB
/// total SMEM even in `f64` for maximum occupancy) and needs only 2 `sync_cube()` barriers per
/// 32-row tile. Supports `ncols <= CGS2_MAX_SMEM_COLS` (48).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn cgs2_update_and_dot_fused_kernel<F: Float + CubeElement>(
    v: &[F],
    h1: &[F],
    w: &mut [F],
    partials: &mut [F],
    n_u32: u32,
    ld_u32: u32,
    ncols_u32: u32,
    stride_u32: u32,
    chunk_rows_u32: u32,
    #[comptime] use_plane: bool,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let block_id = CUBE_POS_X as usize;
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;
    let ncols = ncols_u32 as usize;
    let stride = stride_u32 as usize;
    let chunk_rows = chunk_rows_u32 as usize;

    let r_start = block_id * chunk_rows;
    let mut r_end = r_start + chunk_rows;
    if r_end > n {
        r_end = n;
    }

    let mut s_wpart = Shared::<[F]>::new_slice(comptime!(8 * CGS2_WPART_STRIDE));
    let mut s_w = Shared::<[F]>::new_slice(32usize);

    let c0 = ty;
    let c1 = ty + 8;
    let c2 = ty + 16;
    let c3 = ty + 24;
    let c4 = ty + 32;
    let c5 = ty + 40;

    let h0 = if c0 < ncols { h1[c0] } else { F::new(0.0_f32) };
    let h1_v = if c1 < ncols { h1[c1] } else { F::new(0.0_f32) };
    let h2 = if c2 < ncols { h1[c2] } else { F::new(0.0_f32) };
    let h3 = if c3 < ncols { h1[c3] } else { F::new(0.0_f32) };
    let h4 = if c4 < ncols { h1[c4] } else { F::new(0.0_f32) };
    let h5 = if c5 < ncols { h1[c5] } else { F::new(0.0_f32) };

    let b0 = c0 * ld;
    let b1 = c1 * ld;
    let b2 = c2 * ld;
    let b3 = c3 * ld;
    let b4 = c4 * ld;
    let b5 = c5 * ld;

    let mut a0 = F::new(0.0_f32);
    let mut a1 = F::new(0.0_f32);
    let mut a2 = F::new(0.0_f32);
    let mut a3 = F::new(0.0_f32);
    let mut a4 = F::new(0.0_f32);
    let mut a5 = F::new(0.0_f32);

    let mut r0 = r_start;
    while r0 < r_end {
        let r = r0 + tx;
        let mut v0 = F::new(0.0_f32);
        let mut v1 = F::new(0.0_f32);
        let mut v2 = F::new(0.0_f32);
        let mut v3 = F::new(0.0_f32);
        let mut v4 = F::new(0.0_f32);
        let mut v5 = F::new(0.0_f32);
        let mut wp = F::new(0.0_f32);
        if r < r_end {
            if c0 < ncols {
                v0 = v[b0 + r];
                wp = fma(v0, h0, wp);
            }
            if c1 < ncols {
                v1 = v[b1 + r];
                wp = fma(v1, h1_v, wp);
            }
            if c2 < ncols {
                v2 = v[b2 + r];
                wp = fma(v2, h2, wp);
            }
            if c3 < ncols {
                v3 = v[b3 + r];
                wp = fma(v3, h3, wp);
            }
            if c4 < ncols {
                v4 = v[b4 + r];
                wp = fma(v4, h4, wp);
            }
            if c5 < ncols {
                v5 = v[b5 + r];
                wp = fma(v5, h5, wp);
            }
        }
        s_wpart[ty * CGS2_WPART_STRIDE + tx] = wp;
        sync_cube();

        if ty == 0 {
            if r < r_end {
                let sum_wp = s_wpart[tx]
                    + s_wpart[CGS2_WPART_STRIDE + tx]
                    + s_wpart[2 * CGS2_WPART_STRIDE + tx]
                    + s_wpart[3 * CGS2_WPART_STRIDE + tx]
                    + s_wpart[4 * CGS2_WPART_STRIDE + tx]
                    + s_wpart[5 * CGS2_WPART_STRIDE + tx]
                    + s_wpart[6 * CGS2_WPART_STRIDE + tx]
                    + s_wpart[7 * CGS2_WPART_STRIDE + tx];
                let w1 = w[r] - sum_wp;
                s_w[tx] = w1;
                w[r] = w1;
            } else {
                s_w[tx] = F::new(0.0_f32);
            }
        }
        sync_cube();

        if r < r_end {
            let w1 = s_w[tx];
            a0 = fma(v0, w1, a0);
            a1 = fma(v1, w1, a1);
            a2 = fma(v2, w1, a2);
            a3 = fma(v3, w1, a3);
            a4 = fma(v4, w1, a4);
            a5 = fma(v5, w1, a5);
        }

        r0 += 32;
    }

    let s0 = cgs2_warp_sum_32::<F>(a0, &mut s_wpart, tx, ty, use_plane);
    let s1 = cgs2_warp_sum_32::<F>(a1, &mut s_wpart, tx, ty, use_plane);
    let s2 = cgs2_warp_sum_32::<F>(a2, &mut s_wpart, tx, ty, use_plane);
    let s3 = cgs2_warp_sum_32::<F>(a3, &mut s_wpart, tx, ty, use_plane);
    let s4 = cgs2_warp_sum_32::<F>(a4, &mut s_wpart, tx, ty, use_plane);
    let s5 = cgs2_warp_sum_32::<F>(a5, &mut s_wpart, tx, ty, use_plane);

    if tx == 0 {
        let out_base = block_id * stride;
        if c0 < ncols {
            partials[out_base + c0] = s0;
        }
        if c1 < ncols {
            partials[out_base + c1] = s1;
        }
        if c2 < ncols {
            partials[out_base + c2] = s2;
        }
        if c3 < ncols {
            partials[out_base + c3] = s3;
        }
        if c4 < ncols {
            partials[out_base + c4] = s4;
        }
        if c5 < ncols {
            partials[out_base + c5] = s5;
        }
    }
}

/// Barrier-free 1D tall-skinny orthogonal update `w -= V[:, 0..ncols] * h` for arbitrary `ncols`,
/// optionally fused with `||w||_2^2` partial accumulation into `norm_partials[block]`.
///
/// Each thread owns independent rows (`r_start + tid + 256*k`), streaming coalesced 256-wide
/// loads from `V` with 4-way column unrolling and zero barriers inside the row loop.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn cgs2_update_and_norm_kernel<F: Float + CubeElement>(
    v: &[F],
    h: &[F],
    w: &mut [F],
    norm_partials: &mut [F],
    n_u32: u32,
    ld_u32: u32,
    ncols_u32: u32,
    chunk_rows_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] compute_norm: bool,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let block_id = CUBE_POS_X as usize;
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;
    let ncols = ncols_u32 as usize;
    let chunk_rows = chunk_rows_u32 as usize;

    let r_start = block_id * chunk_rows;
    let mut r_end = r_start + chunk_rows;
    if r_end > n {
        r_end = n;
    }

    let mut s_h = Shared::<[F]>::new_slice(64usize);
    if tid < 64 && tid < ncols {
        s_h[tid] = h[tid];
    }
    sync_cube();

    let mut norm_acc = F::new(0.0_f32);
    let mut r = r_start + tid;
    while r < r_end {
        let mut wn = w[r];
        let mut c = 0usize;
        let smem_lim = if ncols < 64 { ncols } else { 64usize };
        while c + 4 <= smem_lim {
            wn = fma(-v[c * ld + r], s_h[c], wn);
            wn = fma(-v[(c + 1) * ld + r], s_h[c + 1], wn);
            wn = fma(-v[(c + 2) * ld + r], s_h[c + 2], wn);
            wn = fma(-v[(c + 3) * ld + r], s_h[c + 3], wn);
            c += 4;
        }
        while c < smem_lim {
            wn = fma(-v[c * ld + r], s_h[c], wn);
            c += 1;
        }
        while c < ncols {
            wn = fma(-v[c * ld + r], h[c], wn);
            c += 1;
        }
        w[r] = wn;
        if comptime!(compute_norm) {
            norm_acc = fma(wn, wn, norm_acc);
        }
        r += block_size;
    }

    if comptime!(compute_norm) {
        let blk_norm = block_reduce_sum::<F>(norm_acc, block_size, use_plane, num_warps);
        if tid == 0 {
            norm_partials[block_id] = blk_norm;
        }
    }
}

/// Final single-CTA reduction of `||w||_2^2` partials, appended directly into `h_tot[out_slot]`
/// so a single D2H transfer returns both `h_col[0..ncols]` and `||w||_2^2`.
#[cube(launch_unchecked)]
fn cgs2_finish_norm_kernel<F: Float + CubeElement>(
    norm_partials: &[F],
    h_tot: &mut [F],
    num_chunks_u32: u32,
    out_slot_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let num_chunks = num_chunks_u32 as usize;
    let mut acc = F::new(0.0_f32);
    let mut b = tid;
    while b < num_chunks {
        acc += norm_partials[b];
        b += block_size;
    }
    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if tid == 0 {
        h_tot[out_slot_u32 as usize] = total;
    }
}

/// Fused normalization write: `v[r, col] = inv_beta * src[r]` and `cur_v[r] = inv_beta * src[r]`,
/// eliminating separate `scal`, `copy_vec_to_col`, and next-step `copy_col_to_vec` passes.
#[cube(launch_unchecked)]
fn copy_scaled_vec_to_col_and_cur_kernel<F: Float + CubeElement>(
    src: &[F],
    v_mat: &mut [F],
    cur_v: &mut [F],
    scale: InputScalar,
    n_u32: u32,
    col_offset_u32: u32,
) {
    let idx = ABSOLUTE_POS;
    let n = n_u32 as usize;
    if idx < n {
        let val = scale.get::<F>() * src[idx];
        v_mat[col_offset_u32 as usize + idx] = val;
        cur_v[idx] = val;
    }
}

/// Fused normalization write into a single column `dst_mat[r, col] = scale * src[r]`.
#[cube(launch_unchecked)]
fn copy_scaled_vec_to_col_kernel<F: Float + CubeElement>(
    src: &[F],
    dst_mat: &mut [F],
    scale: InputScalar,
    n_u32: u32,
    col_offset_u32: u32,
) {
    let idx = ABSOLUTE_POS;
    let n = n_u32 as usize;
    if idx < n {
        dst_mat[col_offset_u32 as usize + idx] = scale.get::<F>() * src[idx];
    }
}

/// Reusable GPU workspace for zero-allocation tall-skinny fused CGS2 orthogonalization.
struct Cgs2Workspace<F: Float + CubeElement> {
    num_chunks: usize,
    chunk_rows: usize,
    stride: usize,
    partials: DeviceVec<F>,
    h1_dev: DeviceVec<F>,
    h2_dev: DeviceVec<F>,
    h_tot_dev: DeviceVec<F>,
}

impl<F: Float + CubeElement + num_traits::Float> Cgs2Workspace<F> {
    fn new(client: &Client, n: usize, max_cols: usize) -> Self {
        let num_chunks = n.div_ceil(512).clamp(1, 256);
        let chunk_rows = n.div_ceil(num_chunks).div_ceil(32) * 32;
        let stride = (max_cols + 2).max(4);
        Self {
            num_chunks,
            chunk_rows,
            stride,
            partials: DeviceVec::uninit(client, num_chunks * stride),
            h1_dev: DeviceVec::uninit(client, stride),
            h2_dev: DeviceVec::uninit(client, stride),
            h_tot_dev: DeviceVec::uninit(client, stride),
        }
    }
}

/// Launch `copy_scaled_vec_to_col_and_cur_kernel`: writes `scale * src` to both `v[:, col]`
/// and `cur_v` in one coalesced pass.
fn copy_scaled_vec_to_col_and_cur<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    src: &DeviceVec<F>,
    v: &mut DenseMatrix<F>,
    col: usize,
    cur_v: &mut DeviceVec<F>,
    scale: F,
) {
    let n = v.nrows();
    if n == 0 {
        return;
    }
    let blocks = n.div_ceil(256) as u32;
    let col_off = (col * v.ld()) as u32;
    unsafe {
        copy_scaled_vec_to_col_and_cur_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(256),
            src.as_array_arg(),
            v.as_array_arg(),
            cur_v.as_array_arg(),
            InputScalar::new(scale, F::elem_type_native()),
            n as u32,
            col_off,
        );
    }
}

/// Launch `copy_scaled_vec_to_col_kernel`: writes `scale * src` to `dst[:, col]`.
fn copy_scaled_vec_to_col<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    src: &DeviceVec<F>,
    dst: &mut DenseMatrix<F>,
    col: usize,
    scale: F,
) {
    let n = dst.nrows();
    if n == 0 {
        return;
    }
    let blocks = n.div_ceil(256) as u32;
    let col_off = (col * dst.ld()) as u32;
    unsafe {
        copy_scaled_vec_to_col_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new_1d(256),
            src.as_array_arg(),
            dst.as_array_arg(),
            InputScalar::new(scale, F::elem_type_native()),
            n as u32,
            col_off,
        );
    }
}

/// Perform full CGS2 orthogonalization of `w` against the first `ncols` columns of `v`
/// using inner product `bv[:, 0..ncols]^T * w` (`is_euclidean == true` when `bv == v`).
///
/// When `compute_euclidean_norm` is true (`is_euclidean == true`), fuses Pass-1 update + Pass-2
/// dot into a single DRAM read of `V` (for `ncols <= 48`), fuses Pass-2 update with `||w||_2^2`,
/// and returns `Some(beta)` alongside `h_accum[0..ncols]` in **one single GPU->CPU sync**.
#[allow(clippy::too_many_arguments)]
fn cgs2_ortho_vec<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    v: &DenseMatrix<F>,
    bv: &DenseMatrix<F>,
    is_euclidean: bool,
    compute_euclidean_norm: bool,
    ncols: usize,
    w: &mut DeviceVec<F>,
    ws: &mut Cgs2Workspace<F>,
    h_accum: &mut [f64],
) -> Result<Option<f64>> {
    if ncols == 0 {
        return Ok(None);
    }
    let n = v.nrows();
    let (use_plane_raw, num_warps) = plane_reduce_params(client);
    let use_plane_32 = use_plane_raw && num_warps == 8;
    let nc = ws.num_chunks as u32;
    let cr = ws.chunk_rows as u32;
    let st = ws.stride as u32;

    // Pass 1 dot: h1[0..ncols] = bv[:, 0..ncols]^T * w
    unsafe {
        cgs2_dot_split_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(nc, 1, 1),
            CubeDim::new_2d(32, 8),
            bv.as_array_arg(),
            w.as_array_arg(),
            ws.partials.as_array_arg(),
            n as u32,
            bv.ld() as u32,
            ncols as u32,
            st,
            cr,
            use_plane_32,
        );
        cgs2_reduce_partials_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(ncols as u32, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            ws.partials.as_array_arg(),
            ws.h2_dev.as_array_arg(),
            ws.h1_dev.as_array_arg(),
            ws.h_tot_dev.as_array_arg(),
            nc,
            st,
            REDUCE_BLOCK_SIZE as usize,
            use_plane_raw,
            num_warps,
            false,
        );
    }

    // Pass 1 update + Pass 2 dot:
    // Fused single-DRAM-read path when Euclidean (`bv == v`) and `ncols <= CGS2_MAX_SMEM_COLS`.
    if is_euclidean && ncols <= CGS2_MAX_SMEM_COLS {
        unsafe {
            cgs2_update_and_dot_fused_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(nc, 1, 1),
                CubeDim::new_2d(32, 8),
                v.as_array_arg(),
                ws.h1_dev.as_array_arg(),
                w.as_array_arg(),
                ws.partials.as_array_arg(),
                n as u32,
                v.ld() as u32,
                ncols as u32,
                st,
                cr,
                use_plane_32,
            );
        }
    } else {
        unsafe {
            cgs2_update_and_norm_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(nc, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                v.as_array_arg(),
                ws.h1_dev.as_array_arg(),
                w.as_array_arg(),
                ws.partials.as_array_arg(),
                n as u32,
                v.ld() as u32,
                ncols as u32,
                cr,
                REDUCE_BLOCK_SIZE as usize,
                false,
                use_plane_raw,
                num_warps,
            );
            cgs2_dot_split_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(nc, 1, 1),
                CubeDim::new_2d(32, 8),
                bv.as_array_arg(),
                w.as_array_arg(),
                ws.partials.as_array_arg(),
                n as u32,
                bv.ld() as u32,
                ncols as u32,
                st,
                cr,
                use_plane_32,
            );
        }
    }

    // Reduce Pass 2 partials into h2_dev AND accumulate h_tot_dev = h1_dev + h2_dev.
    unsafe {
        cgs2_reduce_partials_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(ncols as u32, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            ws.partials.as_array_arg(),
            ws.h1_dev.as_array_arg(),
            ws.h2_dev.as_array_arg(),
            ws.h_tot_dev.as_array_arg(),
            nc,
            st,
            REDUCE_BLOCK_SIZE as usize,
            use_plane_raw,
            num_warps,
            true,
        );
    }

    // Pass 2 update: w -= V * h2, optionally fused with ||w||_2^2 reduction into h_tot_dev[ncols].
    unsafe {
        cgs2_update_and_norm_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(nc, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            v.as_array_arg(),
            ws.h2_dev.as_array_arg(),
            w.as_array_arg(),
            ws.partials.as_array_arg(),
            n as u32,
            v.ld() as u32,
            ncols as u32,
            cr,
            REDUCE_BLOCK_SIZE as usize,
            compute_euclidean_norm,
            use_plane_raw,
            num_warps,
        );
    }

    if compute_euclidean_norm {
        unsafe {
            cgs2_finish_norm_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                ws.partials.as_array_arg(),
                ws.h_tot_dev.as_array_arg(),
                nc,
                ncols as u32,
                REDUCE_BLOCK_SIZE as usize,
                use_plane_raw,
                num_warps,
            );
        }
    }

    // Single D2H readback of h_tot_dev (returns h_accum[0..ncols] and optional ||w||_2^2).
    let h_host = ws.h_tot_dev.to_vec(client)?;
    for i in 0..ncols {
        h_accum[i] = num_traits::ToPrimitive::to_f64(&h_host[i]).unwrap_or(0.0);
    }
    if compute_euclidean_norm {
        let nrm_sq = num_traits::ToPrimitive::to_f64(&h_host[ncols]).unwrap_or(0.0);
        Ok(Some(nrm_sq.max(0.0).sqrt()))
    } else {
        Ok(None)
    }
}

// ============================================================================
// Thick-Restart Lanczos (Symmetric Operators)
// ============================================================================

/// Configuration for [`lanczos_eig`] and [`lanczos_eig_b_inner`] (Thick-Restart Lanczos).
///
/// Controls the number of wanted symmetric eigenpairs, the spectral target, Krylov basis
/// dimension `ncv` before restart, relative residual tolerance, restart budget, and PRNG seed.
#[derive(Debug, Clone)]
pub struct LanczosConfig {
    /// Number of eigenpairs `k` to compute (`1 <= k <= n`).
    pub num_eigenvalues: usize,
    /// Target portion of the real spectrum (`SmallestAlgebraic`, `LargestAlgebraic`,
    /// `LargestMagnitude`, or `SmallestMagnitude`).
    pub target: EigenTarget,
    /// Maximum Krylov subspace dimension `m` before thick restart (ARPACK `NCV`).
    ///
    /// Larger `ncv` reduces restart count at the cost of `O(n · m)` GPU memory and CGS2
    /// reorthogonalization work. Defaults to `None` -> `max(2 * k + 8, 24).min(n)`, clamped to
    /// `[min(k + 2, n), n]`.
    pub ncv: Option<usize>,
    /// Relative residual convergence tolerance: eigenpair `j` is considered converged when
    /// `‖A xⱼ - λⱼ xⱼ‖₂ ≤ tol_eff · (1 + |λⱼ|)` (where `tol_eff = max(tol, 4 · ε)`).
    pub tol: f64,
    /// Maximum number of thick-restart cycles (`max(1)` cycles are always executed).
    pub max_restarts: usize,
    /// Deterministic PRNG seed for the initial Krylov starting vector and invariant-subspace
    /// random restarts.
    pub seed: u64,
}

impl Default for LanczosConfig {
    fn default() -> Self {
        Self {
            num_eigenvalues: 6,
            target: EigenTarget::LargestAlgebraic,
            ncv: None,
            tol: 1.0e-8,
            max_restarts: 200,
            seed: 0x9e37_79b9_7f4a_7c15,
        }
    }
}

/// Compute `||w||_B` (where `bw = B * w` if `b_op` is `Some`, or `||w||_2` if `None`).
fn b_norm_vec<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    b_op: Option<&dyn LinearOperator<F>>,
    w: &DeviceVec<F>,
    bw_scratch: &mut DeviceVec<F>,
) -> Result<f64> {
    if let Some(b) = b_op {
        b.apply(client, w, bw_scratch)?;
        let d = dot(client, w, bw_scratch)?.to_host(client)?;
        let d_f64 = num_traits::ToPrimitive::to_f64(&d).unwrap_or(0.0);
        Ok(d_f64.max(0.0).sqrt())
    } else {
        let nrm = nrm2(client, w)?;
        Ok(num_traits::ToPrimitive::to_f64(&nrm).unwrap_or(0.0))
    }
}

/// Compute `k` eigenpairs of a symmetric sparse or matrix-free operator `A` via
/// **Thick-Restart Lanczos** (Wu & Simon 2000).
///
/// Supports all four [`EigenTarget`]s (`SmallestAlgebraic`, `LargestAlgebraic`,
/// `LargestMagnitude`, `SmallestMagnitude`) with full GPU-resident CGS2 reorthogonalization.
/// Delegates to [`lanczos_eig_b_inner`] with `b_op = None` (Euclidean inner product).
///
/// # Algorithm
/// Builds an `m`-dimensional Lanczos factorization `A Vₘ = Vₘ Hₘ + βₘ vₘ₊₁ eₘᵀ` on GPU with
/// full two-pass Classical Gram–Schmidt (CGS2) reorthogonalization, solves the small `m × m`
/// projected eigenproblem in `f64`, and thick-restarts by retaining the `p` best Ritz vectors in
/// an arrowhead projected matrix until all `k` wanted eigenpairs converge.
///
/// # Parameters
/// - `client`: CubeCL compute client used to allocate the Krylov basis and launch GPU kernels.
/// - `a`: Symmetric `n × n` sparse or matrix-free [`LinearOperator`].
/// - `config`: Lanczos configuration ([`LanczosConfig`]) specifying `num_eigenvalues`, `target`,
///   `ncv`, `tol`, `max_restarts`, and `seed`.
///
/// # Returns
/// A [`SparseEigenResult`] containing the `k` eigenvalues sorted by `config.target`,
/// Euclidean-orthonormal eigenvectors (`Vᵀ V = Iₖ`), exact residual 2-norms `‖A xⱼ - λⱼ xⱼ‖₂`,
/// convergence status, restart cycle count, and total matvecs.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `n == 0`, `num_eigenvalues == 0`,
///   `num_eigenvalues > n`, or the random starting vector has zero norm.
///
/// # References
/// - Lanczos, C. (1950). An iteration method for the solution of the eigenvalue problem of linear
///   differential and integral operators. *J. Res. Natl. Bur. Stand.*, 45(4), 255–282.
/// - Wu, K., & Simon, H. (2000). Thick-restart Lanczos method for large symmetric eigenvalue
///   problems. *SIAM Journal on Matrix Analysis and Applications*, 22(2), 602–616.
/// - Lehoucq, R. B., Sorensen, D. C., & Yang, C. (1998). *ARPACK Users' Guide*. SIAM.
pub fn lanczos_eig<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &dyn LinearOperator<F>,
    config: &LanczosConfig,
) -> Result<SparseEigenResult<F>> {
    crate::context::require_float_support::<F>(client, "lanczos_eig")?;
    lanczos_eig_b_inner(client, a, None, config)
}

/// Compute `k` eigenpairs of a `B`-symmetric operator `M` (satisfying `Mᵀ B = B M`, such as the
/// shift-and-invert operator `M = (A - σ B)⁻¹ B`) using **Thick-Restart Lanczos** in the
/// `B`-inner product `⟨u, v⟩_B = uᵀ B v`.
///
/// When `b_op` is `None`, reduces identically to Euclidean [`lanczos_eig`]. Returned eigenvectors
/// satisfy `Xᵀ B X = Iₖ` (or `Xᵀ X = Iₖ` when `b_op` is `None`).
///
/// # Algorithm
/// 1. Generates a deterministic unit-`B`-norm starting vector `v₀` on GPU and maintains both the
///    Krylov basis `V` (`n × (m + 1)`) and (when `b_op` is `Some`) `B V` on GPU.
/// 2. At each step `j`, applies `w = op(vⱼ)`, performs full CGS2 `B`-reorthogonalization
///    against `V[:, 0..=j]` via `B V[:, 0..=j]ᵀ w`, handles invariant-subspace breakdowns by
///    injecting fresh `B`-orthogonal random directions, and normalizes `vⱼ₊₁ = w / ‖w‖_B`.
/// 3. Solves the small symmetric `m × m` projected eigenproblem `H Q = Q Θ` in `f64`, checks Ritz
///    residual bounds `|β_last · Q[m - 1, idx]| ≤ tol_eff · (1 + |θ|)`, and performs a Wu–Simon
///    thick restart keeping `p = clamp((max(k, conv) + m) / 2, k, m - 1)` Ritz vectors via GPU
///    BLAS-3 `gemm` while forming the symmetric arrowhead projected matrix.
/// 4. Lifts the final `k` eigenvectors `X = V Qₖ` via GPU `gemm` and computes exact Euclidean
///    residuals `‖op(xⱼ) - λⱼ xⱼ‖₂`.
///
/// # Parameters
/// - `client`: CubeCL compute client used to allocate GPU buffers and launch kernels.
/// - `op`: `B`-symmetric `n × n` [`LinearOperator`] (e.g., [`crate::ShiftInvertSymOperator`] or a
///   standard symmetric matrix when `b_op` is `None`).
/// - `b_op`: Optional symmetric positive-definite `n × n` inner-product operator `B` (`None` for
///   standard Euclidean inner product).
/// - `config`: Lanczos configuration ([`LanczosConfig`]).
///
/// # Returns
/// A [`SparseEigenResult`] containing the `k` eigenvalues of `op` ordered by `config.target`,
/// `B`-orthonormal eigenvectors `X` (`Xᵀ B X = Iₖ`), exact residuals `‖op(xⱼ) - λⱼ xⱼ‖₂`, and
/// solver telemetry.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `n == 0`, `num_eigenvalues == 0`,
///   `num_eigenvalues > n`, or the starting vector has zero `B`-norm.
/// - [`LibreSparseError::DimensionMismatch`] if `b_op` is `Some` and `b_op.nrows() != op.nrows()`.
///
/// # References
/// - Wu, K., & Simon, H. (2000). Thick-restart Lanczos method for large symmetric eigenvalue
///   problems. *SIAM Journal on Matrix Analysis and Applications*, 22(2), 602–616.
/// - Ericsson, T., & Ruhe, A. (1980). The spectral transformation Lanczos method for the
///   numerical solution of large sparse generalized symmetric eigenvalue problems. *Mathematics
///   of Computation*, 35(152), 1251–1268.
pub fn lanczos_eig_b_inner<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    op: &dyn LinearOperator<F>,
    b_op: Option<&dyn LinearOperator<F>>,
    config: &LanczosConfig,
) -> Result<SparseEigenResult<F>> {
    crate::context::require_float_support::<F>(client, "lanczos_eig_b_inner")?;
    let n = op.nrows();
    let k = config.num_eigenvalues;
    if n == 0 || k == 0 {
        return Err(LibreSparseError::InvalidConfig(
            "lanczos_eig requires n > 0 and num_eigenvalues > 0".to_string(),
        ));
    }
    if k > n {
        return Err(LibreSparseError::InvalidConfig(format!(
            "lanczos_eig requested num_eigenvalues={k} > n={n}"
        )));
    }
    if let Some(b) = b_op
        && b.nrows() != n
    {
        return Err(LibreSparseError::DimensionMismatch {
            context: "lanczos_eig_b_inner (B dim)",
            expected: n,
            actual: b.nrows(),
        });
    }

    let default_m = (2 * k + 8).max(24).min(n);
    let m = config.ncv.unwrap_or(default_m).max((k + 2).min(n)).min(n);

    let eps = scalar_eps::<F>();
    let eff_tol = config.tol.max(eps * 4.0);
    let brk_floor = eps * 64.0;

    // GPU Krylov basis V (n x (m + 1)), double-buffer scratch, and optional BV = B * V.
    let mut v = DenseMatrix::<F>::zeros(client, n, m + 1);
    let mut v_scratch = DenseMatrix::<F>::uninit(client, n, m + 1);
    let mut bv_opt = b_op.map(|_| DenseMatrix::<F>::zeros(client, n, m + 1));
    let mut bv_scratch_opt = b_op.map(|_| DenseMatrix::<F>::uninit(client, n, m + 1));

    let is_euclidean = b_op.is_none();
    let mut cur_v = DeviceVec::<F>::zeros(client, n);
    let mut w = DeviceVec::<F>::zeros(client, n);
    let mut bw_scratch = DeviceVec::<F>::zeros(client, n);
    let mut cgs2_ws = Cgs2Workspace::<F>::new(client, n, m + 1);
    let mut h_col = vec![0.0f64; m + 1];

    // Initialize starting vector v_0 with unit B-norm (populates both V[:, 0] and cur_v).
    let mut seed_state = config.seed;
    {
        let v0 = random_gaussian_vec::<F>(client, n, seed_state);
        seed_state = seed_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let nrm = b_norm_vec(client, b_op, &v0, &mut bw_scratch)?;
        if nrm == 0.0 {
            return Err(LibreSparseError::InvalidConfig(
                "lanczos_eig: initial vector has zero B-norm".to_string(),
            ));
        }
        let inv_nrm = f64_to_scalar::<F>(1.0 / nrm);
        copy_scaled_vec_to_col_and_cur(client, &v0, &mut v, 0, &mut cur_v, inv_nrm);
        if let Some(ref mut bv) = bv_opt {
            copy_scaled_vec_to_col(client, &bw_scratch, bv, 0, inv_nrm);
        }
    }

    // Small m x m symmetric projected matrix H (column-major, f64 on host).
    let mut h_mat = vec![0.0f64; m * m];
    let mut start_j = 0usize;
    let mut matvecs = 0usize;
    let mut iterations = 0usize;
    let mut converged = false;
    let mut num_converged = 0usize;

    // Final eigenpair data from the last Rayleigh-Ritz solve.
    let mut final_m_act = m;
    let mut final_evals = vec![0.0f64; k];
    let mut final_q_cols = vec![0.0f64; m * k];

    let max_cycles = config.max_restarts.max(1);

    for cycle in 0..max_cycles {
        let mut beta_last = 0.0f64;
        let mut m_act = m;

        // Expand Krylov subspace from j = start_j .. m (`cur_v` always holds `V[:, j]`).
        for j in start_j..m {
            op.apply(client, &cur_v, &mut w)?;
            matvecs += 1;

            // Full CGS2 reorthogonalization against V[:, 0..=j] (fused with ||w||_2 in Euclidean case).
            let beta_opt = {
                let bv_ref = bv_opt.as_ref().unwrap_or(&v);
                cgs2_ortho_vec(
                    client,
                    &v,
                    bv_ref,
                    is_euclidean,
                    is_euclidean,
                    j + 1,
                    &mut w,
                    &mut cgs2_ws,
                    &mut h_col,
                )?
            };

            // Maintain strict symmetric arrowhead-tridiagonal projected matrix H.
            h_mat[j + j * m] = h_col[j];
            if j == start_j && start_j > 0 {
                for (i, &val) in h_col.iter().enumerate().take(start_j) {
                    let avg = 0.5 * (h_mat[j + i * m] + val);
                    h_mat[i + j * m] = avg;
                    h_mat[j + i * m] = avg;
                }
            }

            let beta = match beta_opt {
                Some(b) => b,
                None => b_norm_vec(client, b_op, &w, &mut bw_scratch)?,
            };
            let h_scale = h_col[..=j]
                .iter()
                .fold(0.0f64, |acc, &x| acc.max(x.abs()))
                .max(1.0);

            if beta <= brk_floor * h_scale {
                // Invariant subspace reached!
                if j + 1 >= k && j + 1 == n {
                    m_act = j + 1;
                    beta_last = 0.0;
                    break;
                }
                // Check whether we can inject a fresh orthogonal random vector to keep expanding.
                if j + 1 < m && j + 1 < n {
                    let mut injected = false;
                    for _ in 0..4 {
                        let mut rvec = random_gaussian_vec::<F>(client, n, seed_state);
                        seed_state = seed_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                        let rnrm_opt = {
                            let bv_ref = bv_opt.as_ref().unwrap_or(&v);
                            cgs2_ortho_vec(
                                client,
                                &v,
                                bv_ref,
                                is_euclidean,
                                is_euclidean,
                                j + 1,
                                &mut rvec,
                                &mut cgs2_ws,
                                &mut h_col,
                            )?
                        };
                        let rnrm = match rnrm_opt {
                            Some(b) => b,
                            None => b_norm_vec(client, b_op, &rvec, &mut bw_scratch)?,
                        };
                        if rnrm > brk_floor {
                            let inv_r = f64_to_scalar::<F>(1.0 / rnrm);
                            copy_scaled_vec_to_col_and_cur(
                                client,
                                &rvec,
                                &mut v,
                                j + 1,
                                &mut cur_v,
                                inv_r,
                            );
                            if let Some(ref mut bv) = bv_opt {
                                copy_scaled_vec_to_col(client, &bw_scratch, bv, j + 1, inv_r);
                            }
                            h_mat[(j + 1) + j * m] = 0.0;
                            h_mat[j + (j + 1) * m] = 0.0;
                            injected = true;
                            break;
                        }
                    }
                    if !injected {
                        m_act = j + 1;
                        beta_last = 0.0;
                        break;
                    }
                } else {
                    m_act = j + 1;
                    beta_last = 0.0;
                    break;
                }
            } else {
                let inv_beta = f64_to_scalar::<F>(1.0 / beta);
                copy_scaled_vec_to_col_and_cur(client, &w, &mut v, j + 1, &mut cur_v, inv_beta);
                if let Some(ref mut bv) = bv_opt {
                    copy_scaled_vec_to_col(client, &bw_scratch, bv, j + 1, inv_beta);
                }
                if j + 1 < m {
                    h_mat[(j + 1) + j * m] = beta;
                    h_mat[j + (j + 1) * m] = beta;
                } else {
                    beta_last = beta;
                }
            }
        }

        iterations = cycle + 1;

        // Solve small m_act x m_act symmetric eigenproblem H_act * Q = Q * Theta.
        let h_sub: Vec<f64> = if m_act == m {
            h_mat.clone()
        } else {
            let mut sub = vec![0.0f64; m_act * m_act];
            for c in 0..m_act {
                for r in 0..m_act {
                    sub[r + c * m_act] = h_mat[r + c * m];
                }
            }
            sub
        };
        let (evals, evecs) = cpu_sym_eigen(m_act, &h_sub);

        // Sort eigenvalues according to config.target.
        let mut order: Vec<usize> = (0..m_act).collect();
        order.sort_by(|&i, &j| {
            if sym_target_better(config.target, evals[i], evals[j]) {
                core::cmp::Ordering::Less
            } else if sym_target_better(config.target, evals[j], evals[i]) {
                core::cmp::Ordering::Greater
            } else {
                i.cmp(&j)
            }
        });

        // Compute Ritz residual estimates |beta_last * Q[m_act - 1, idx]|.
        let mut conv_k = 0usize;
        for &idx in order.iter().take(k) {
            let ritz_res = (beta_last * evecs[(m_act - 1) + idx * m_act]).abs();
            let thresh = eff_tol * (1.0 + evals[idx].abs());
            if ritz_res <= thresh {
                conv_k += 1;
            }
        }
        num_converged = conv_k;

        // Save best k eigenpairs in case this is the final cycle.
        final_m_act = m_act;
        final_q_cols.resize(m_act * k, 0.0);
        for (out_c, &idx) in order.iter().take(k).enumerate() {
            final_evals[out_c] = evals[idx];
            for r in 0..m_act {
                final_q_cols[r + out_c * m_act] = evecs[r + idx * m_act];
            }
        }

        if conv_k >= k || m_act < m || m == n || cycle + 1 == max_cycles {
            if conv_k >= k {
                converged = true;
            }
            break;
        }

        // Thick restart: keep `p` wanted Ritz vectors + v_{m} as column `p`.
        let p = ((k.max(conv_k) + m) / 2).min(m - 1).max(k);
        let mut q_keep_host = vec![0.0f64; m * p];
        let mut b_arrow = vec![0.0f64; p];
        let mut kept_evals = vec![0.0f64; p];
        for (new_c, &idx) in order.iter().take(p).enumerate() {
            kept_evals[new_c] = evals[idx];
            b_arrow[new_c] = beta_last * evecs[(m - 1) + idx * m];
            for r in 0..m {
                q_keep_host[r + new_c * m] = evecs[r + idx * m];
            }
        }
        let q_keep_dev = f64_col_major_to_dense::<F>(client, m, p, &q_keep_host)?;

        // Rotate V_new[:, 0..p] = V[:, 0..m] * Q_keep via BLAS-3 GEMM into pre-allocated scratch.
        {
            let v_prefix = v.prefix_cols_view(m);
            let mut v_dst = v_scratch.prefix_cols_view(p);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                &v_prefix,
                &q_keep_dev,
                F::new(0.0),
                &mut v_dst,
            )?;
        }
        // `cur_v` already holds v_{m} from step j = m - 1; copy into V_scratch[:, p] and swap.
        v_scratch.copy_vec_to_col(client, p, &cur_v)?;
        core::mem::swap(&mut v, &mut v_scratch);

        if let (Some(bv), Some(bv_scratch)) = (bv_opt.as_mut(), bv_scratch_opt.as_mut()) {
            {
                let bv_prefix = bv.prefix_cols_view(m);
                let mut bv_dst = bv_scratch.prefix_cols_view(p);
                gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    F::new(1.0),
                    &bv_prefix,
                    &q_keep_dev,
                    F::new(0.0),
                    &mut bv_dst,
                )?;
            }
            bv.copy_col_to_vec(client, m, &mut bw_scratch)?;
            bv_scratch.copy_vec_to_col(client, p, &bw_scratch)?;
            core::mem::swap(bv, bv_scratch);
        }

        // Build arrow-head H_new: diag(kept_evals) on 0..p, b_arrow on row/col p.
        h_mat.fill(0.0);
        for i in 0..p {
            h_mat[i + i * m] = kept_evals[i];
            h_mat[p + i * m] = b_arrow[i];
            h_mat[i + p * m] = b_arrow[i];
        }
        start_j = p;
    }

    // Form final eigenvectors X = V[:, 0..final_m_act] * Q_k via BLAS-3 GEMM.
    let q_k_dev = f64_col_major_to_dense::<F>(client, final_m_act, k, &final_q_cols)?;
    let v_act = v.prefix_cols_view(final_m_act);
    let mut x_k = DenseMatrix::<F>::zeros(client, n, k);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        &v_act,
        &q_k_dev,
        F::new(0.0),
        &mut x_k,
    )?;

    // Compute exact Euclidean residual norms ||op(x_j) - lambda_j * x_j||_2.
    let mut residual_norms = Vec::with_capacity(k);
    let mut final_conv = 0usize;
    for (j, &lam) in final_evals.iter().enumerate() {
        x_k.copy_col_to_vec(client, j, &mut cur_v)?;
        op.apply(client, &cur_v, &mut w)?;
        matvecs += 1;
        axpy(client, f64_to_scalar(-lam), &cur_v, &mut w)?;
        let rnrm = nrm2(client, &w)?;
        let r_f64 = num_traits::ToPrimitive::to_f64(&rnrm).unwrap_or(0.0);
        residual_norms.push(r_f64);
        if r_f64 <= eff_tol * (1.0 + lam.abs()) {
            final_conv += 1;
        }
    }
    if final_conv >= k {
        converged = true;
    }
    num_converged = final_conv.max(num_converged.min(k));

    Ok(SparseEigenResult {
        eigenvalues: final_evals,
        eigenvectors: x_k,
        residual_norms,
        converged,
        num_converged,
        iterations,
        matvecs,
    })
}

// ============================================================================
// Krylov–Schur / Implicitly Restarted Arnoldi (General Non-Symmetric Operators)
// ============================================================================

/// Configuration for [`arnoldi_eig`] (Krylov–Schur / Implicitly Restarted Arnoldi).
///
/// Controls the number of wanted non-symmetric eigenpairs, complex spectral target (`LM`, `SM`,
/// `LR`, `SR`, `LI`), Krylov subspace dimension `ncv`, relative residual tolerance, restart
/// budget, and PRNG seed.
#[derive(Debug, Clone)]
pub struct ArnoldiConfig {
    /// Number of eigenpairs `k` to compute (`1 <= k <= n`).
    ///
    /// Note: if the `k`-th wanted eigenvalue is the first member of a complex conjugate pair,
    /// `k + 1` eigenpairs are returned so conjugate pairs are never split.
    pub num_eigenvalues: usize,
    /// Target portion of the complex spectrum ([`NonSymEigenTarget`]: `LargestMagnitude`,
    /// `SmallestMagnitude`, `LargestReal`, `SmallestReal`, or `LargestImag`).
    pub target: NonSymEigenTarget,
    /// Maximum Krylov subspace dimension `m` before Krylov–Schur restart (ARPACK `NCV`).
    ///
    /// Defaults to `None` -> `max(2 * k + 10, 28).min(n)`, clamped to `[min(k + 3, n), n]`.
    pub ncv: Option<usize>,
    /// Relative residual convergence tolerance: eigenpair `j` is considered converged when
    /// `‖A xⱼ - λⱼ xⱼ‖₂ ≤ tol_eff · (1 + |λⱼ|)` (where `tol_eff = max(tol, 8 · ε)`).
    pub tol: f64,
    /// Maximum number of Krylov–Schur restart cycles (`max(1)` cycles are always executed).
    pub max_restarts: usize,
    /// Deterministic PRNG seed for the initial Krylov starting vector and invariant-subspace
    /// random restarts.
    pub seed: u64,
}

impl Default for ArnoldiConfig {
    fn default() -> Self {
        Self {
            num_eigenvalues: 6,
            target: NonSymEigenTarget::LargestMagnitude,
            ncv: None,
            tol: 1.0e-8,
            max_restarts: 300,
            seed: 0x243f_6a88_85a3_08d3,
        }
    }
}

/// Compute `k` eigenpairs of a general non-symmetric sparse or matrix-free operator `A` via
/// **Krylov–Schur** (Stewart 2001, 2002) — mathematically equivalent to ARPACK's Implicitly
/// Restarted Arnoldi (`dnaupd`) with unconditionally backward-stable real-Schur thick restarts.
///
/// Complex conjugate eigenpairs are kept intact and returned using standard LAPACK `dgeev`
/// real/imaginary column packing in [`NonSymEigenResult`].
///
/// # Algorithm
/// 1. Initializes a deterministic unit-2-norm starting vector `v₀` on GPU and expands an
///    `m`-step Arnoldi / Krylov–Schur relation `A Vₘ = Vₘ Hₘ + βₘ vₘ₊₁ eₘᵀ` using GPU-resident
///    CGS2 full reorthogonalization (injecting orthogonal random vectors upon invariant-subspace
///    breakdown).
/// 2. Computes the real Schur decomposition `Hₘ = Q S Qᵀ` of the small `m × m` projected matrix
///    in `f64`, reorders the `p` wanted Schur blocks to the top-left according to `config.target`
///    without splitting `2 × 2` conjugate blocks, and computes right eigenvectors and Ritz
///    residuals `‖b_trans · yⱼ‖` of the top-left `p × p` Schur block.
/// 3. If not yet converged, performs a Stewart Krylov–Schur thick restart by rotating
///    `V_new[:, 0..p] = V[:, 0..m] Q[:, 0..p]` via GPU BLAS-3 `gemm`, appending `vₘ`, and
///    updating the projected matrix with `S[0..p, 0..p]` and `b_trans`.
/// 4. Lifts the final eigenvectors `X = V Z` via GPU `gemm`, sorts eigenpairs strictly by
///    `config.target` (keeping conjugate pairs together), and computes exact residuals
///    `‖A xⱼ - λⱼ xⱼ‖₂`.
///
/// # Parameters
/// - `client`: CubeCL compute client used to allocate the Krylov basis and launch GPU kernels.
/// - `a`: General (possibly non-symmetric) `n × n` sparse or matrix-free [`LinearOperator`].
/// - `config`: Solver configuration ([`ArnoldiConfig`]) specifying `num_eigenvalues`, `target`,
///   `ncv`, `tol`, `max_restarts`, and `seed`.
///
/// # Returns
/// A [`NonSymEigenResult`] containing the `k` (or `k + 1` if a conjugate pair straddles index
/// `k - 1`) real/imaginary eigenvalue parts sorted by `config.target`, eigenvectors in LAPACK
/// `dgeev` column packing, exact residual 2-norms, convergence flags, and restart/matvec counts.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `n == 0`, `num_eigenvalues == 0`,
///   `num_eigenvalues > n`, or the random starting vector has zero norm.
///
/// # References
/// - Arnoldi, W. E. (1951). The principle of minimized iterations in the solution of the matrix
///   eigenvalue problem. *Quarterly of Applied Mathematics*, 9(1), 17–29.
/// - Sorensen, D. C. (1992). Implicit application of polynomial filters in a k-step Arnoldi
///   method. *SIAM Journal on Matrix Analysis and Applications*, 13(1), 357–385.
/// - Stewart, G. W. (2001, 2002). A Krylov–Schur algorithm for large eigenproblems; Addendum.
///   *SIAM Journal on Matrix Analysis and Applications*, 23(3), 601–614; 24(2), 599–601.
/// - Lehoucq, R. B., Sorensen, D. C., & Yang, C. (1998). *ARPACK Users' Guide*. SIAM.
pub fn arnoldi_eig<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &dyn LinearOperator<F>,
    config: &ArnoldiConfig,
) -> Result<NonSymEigenResult<F>> {
    crate::context::require_float_support::<F>(client, "arnoldi_eig")?;
    let n = a.nrows();
    let k = config.num_eigenvalues;
    if n == 0 || k == 0 {
        return Err(LibreSparseError::InvalidConfig(
            "arnoldi_eig requires n > 0 and num_eigenvalues > 0".to_string(),
        ));
    }
    if k > n {
        return Err(LibreSparseError::InvalidConfig(format!(
            "arnoldi_eig requested num_eigenvalues={k} > n={n}"
        )));
    }

    let default_m = (2 * k + 10).max(28).min(n);
    let m = config.ncv.unwrap_or(default_m).max((k + 3).min(n)).min(n);

    let eps = scalar_eps::<F>();
    let eff_tol = config.tol.max(eps * 8.0);
    let brk_floor = eps * 64.0;

    let mut v = DenseMatrix::<F>::zeros(client, n, m + 1);
    let mut v_scratch = DenseMatrix::<F>::uninit(client, n, m + 1);
    let mut cur_v = DeviceVec::<F>::zeros(client, n);
    let mut w = DeviceVec::<F>::zeros(client, n);
    let mut cgs2_ws = Cgs2Workspace::<F>::new(client, n, m + 1);
    let mut h_col = vec![0.0f64; m + 1];

    // Starting vector v_0 with unit Euclidean norm (populates both V[:, 0] and cur_v).
    let mut seed_state = config.seed;
    {
        let v0 = random_gaussian_vec::<F>(client, n, seed_state);
        seed_state = seed_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let nrm = num_traits::ToPrimitive::to_f64(&nrm2(client, &v0)?).unwrap_or(0.0);
        if nrm == 0.0 {
            return Err(LibreSparseError::InvalidConfig(
                "arnoldi_eig: initial vector has zero norm".to_string(),
            ));
        }
        copy_scaled_vec_to_col_and_cur(
            client,
            &v0,
            &mut v,
            0,
            &mut cur_v,
            f64_to_scalar(1.0 / nrm),
        );
    }

    // m x m projected Krylov-Schur matrix H (column-major f64 on host).
    let mut h_mat = vec![0.0f64; m * m];
    let mut start_j = 0usize;
    let mut matvecs = 0usize;
    let mut iterations = 0usize;
    let mut converged = false;
    let mut num_converged = 0usize;

    let mut final_m_act = m;
    let mut final_k_ret = k;
    let mut final_re = vec![0.0f64; k];
    let mut final_im = vec![0.0f64; k];
    let mut final_z_mat = vec![0.0f64; m * k];

    let max_cycles = config.max_restarts.max(1);

    for cycle in 0..max_cycles {
        let mut beta_last = 0.0f64;
        let mut m_act = m;

        // Expand Krylov-Schur factorization from j = start_j .. m (`cur_v` always holds `V[:, j]`).
        for j in start_j..m {
            a.apply(client, &cur_v, &mut w)?;
            matvecs += 1;

            // Full CGS2 reorthogonalization against V[:, 0..=j] fused with ||w||_2.
            let beta = cgs2_ortho_vec(
                client,
                &v,
                &v,
                true,
                true,
                j + 1,
                &mut w,
                &mut cgs2_ws,
                &mut h_col,
            )?
            .unwrap_or(0.0);
            for (i, &val) in h_col.iter().enumerate().take(j + 1) {
                h_mat[i + j * m] = val;
            }

            let h_scale = h_col[..=j]
                .iter()
                .fold(0.0f64, |acc, &x| acc.max(x.abs()))
                .max(1.0);

            if beta <= brk_floor * h_scale {
                if j + 1 >= k && j + 1 == n {
                    m_act = j + 1;
                    beta_last = 0.0;
                    break;
                }
                if j + 1 < m && j + 1 < n {
                    let mut injected = false;
                    for _ in 0..4 {
                        let mut rvec = random_gaussian_vec::<F>(client, n, seed_state);
                        seed_state = seed_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                        let rnrm = cgs2_ortho_vec(
                            client,
                            &v,
                            &v,
                            true,
                            true,
                            j + 1,
                            &mut rvec,
                            &mut cgs2_ws,
                            &mut h_col,
                        )?
                        .unwrap_or(0.0);
                        if rnrm > brk_floor {
                            copy_scaled_vec_to_col_and_cur(
                                client,
                                &rvec,
                                &mut v,
                                j + 1,
                                &mut cur_v,
                                f64_to_scalar(1.0 / rnrm),
                            );
                            h_mat[(j + 1) + j * m] = 0.0;
                            injected = true;
                            break;
                        }
                    }
                    if !injected {
                        m_act = j + 1;
                        beta_last = 0.0;
                        break;
                    }
                } else {
                    m_act = j + 1;
                    beta_last = 0.0;
                    break;
                }
            } else {
                copy_scaled_vec_to_col_and_cur(
                    client,
                    &w,
                    &mut v,
                    j + 1,
                    &mut cur_v,
                    f64_to_scalar(1.0 / beta),
                );
                if j + 1 < m {
                    h_mat[(j + 1) + j * m] = beta;
                } else {
                    beta_last = beta;
                }
            }
        }

        iterations = cycle + 1;

        // Real Schur decomposition of active m_act x m_act projected matrix H_sub.
        let h_sub: Vec<f64> = if m_act == m {
            h_mat.clone()
        } else {
            let mut sub = vec![0.0f64; m_act * m_act];
            for c in 0..m_act {
                for r in 0..m_act {
                    sub[r + c * m_act] = h_mat[r + c * m];
                }
            }
            sub
        };
        let (mut s, mut q, _, _) = cpu_real_schur(m_act, &h_sub);

        // Decide how many Schur vectors `p_want` to move to the top-left (never splitting a 2x2 pair).
        let p_want = if m_act == m && m < n {
            ((k + m) / 2).min(m.saturating_sub(2)).max(k)
        } else {
            k.min(m_act)
        };
        let p = cpu_reorder_real_schur(m_act, &mut s, &mut q, p_want, config.target);

        // Compute right eigenvectors of the top-left p x p Schur block and exact Ritz residuals.
        let (eigs_re, eigs_im, y_top) = cpu_schur_eigenvectors(p, &s, m_act);
        let mut b_trans = vec![0.0f64; p];
        for c in 0..p {
            b_trans[c] = beta_last * q[(m_act - 1) + c * m_act];
        }

        // Determine k_ret (k, or k + 1 if eigenvalue k - 1 is the first of a conjugate pair).
        let mut k_ret = k.min(p);
        if k_ret > 0 && k_ret < p && eigs_im[k_ret - 1] > 0.0 && eigs_im[k_ret] < 0.0 {
            k_ret += 1;
        }

        // Evaluate Ritz residuals on 0..k_ret.
        let mut conv_k = 0usize;
        let mut idx = 0usize;
        while idx < k_ret {
            let mag = eigs_re[idx].hypot(eigs_im[idx]);
            let thresh = eff_tol * (1.0 + mag);
            if eigs_im[idx] > 0.0 && idx + 1 < k_ret {
                let mut rr = 0.0f64;
                let mut ri = 0.0f64;
                for c in 0..p {
                    rr += b_trans[c] * y_top[c + idx * p];
                    ri += b_trans[c] * y_top[c + (idx + 1) * p];
                }
                let res = rr.hypot(ri);
                if res <= thresh {
                    conv_k += 2;
                }
                idx += 2;
            } else {
                let mut rr = 0.0f64;
                for c in 0..p {
                    rr += b_trans[c] * y_top[c + idx * p];
                }
                if rr.abs() <= thresh {
                    conv_k += 1;
                }
                idx += 1;
            }
        }
        num_converged = conv_k;

        // Check termination (converged, full space reached, invariant breakdown, or max cycles).
        if conv_k >= k_ret || m_act < m || m == n || cycle + 1 == max_cycles || p >= m_act {
            if conv_k >= k_ret {
                converged = true;
            }
            // Build Z = Q[:, 0..p] * Y_top[:, 0..k_ret] (m_act x k_ret) on CPU.
            final_m_act = m_act;
            final_k_ret = k_ret;
            final_re = eigs_re[..k_ret].to_vec();
            final_im = eigs_im[..k_ret].to_vec();
            final_z_mat = vec![0.0f64; m_act * k_ret];
            for col in 0..k_ret {
                for row in 0..m_act {
                    let mut acc = 0.0f64;
                    for t in 0..p {
                        acc += q[row + t * m_act] * y_top[t + col * p];
                    }
                    final_z_mat[row + col * m_act] = acc;
                }
            }
            break;
        }

        // Krylov–Schur Thick Restart: V_new[:, 0..p] = V[:, 0..m] * Q[:, 0..p], V_new[:, p] = V[:, m].
        let mut q_keep_host = vec![0.0f64; m * p];
        for c in 0..p {
            for r in 0..m {
                q_keep_host[r + c * m] = q[r + c * m];
            }
        }
        let q_keep_dev = f64_col_major_to_dense::<F>(client, m, p, &q_keep_host)?;
        {
            let v_prefix = v.prefix_cols_view(m);
            let mut v_dst = v_scratch.prefix_cols_view(p);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                &v_prefix,
                &q_keep_dev,
                F::new(0.0),
                &mut v_dst,
            )?;
        }
        // `cur_v` already holds v_{m} from step j = m - 1; copy into V_scratch[:, p] and swap.
        v_scratch.copy_vec_to_col(client, p, &cur_v)?;
        core::mem::swap(&mut v, &mut v_scratch);

        // Rebuild H_new: top-left p x p = S[0..p, 0..p], row p cols 0..p = b_trans[0..p].
        h_mat.fill(0.0);
        for c in 0..p {
            for r in 0..p {
                h_mat[r + c * m] = s[r + c * m];
            }
            h_mat[p + c * m] = b_trans[c];
        }
        start_j = p;
    }

    // Form final eigenvectors X = V[:, 0..final_m_act] * Z (n x final_k_ret) via BLAS-3 GEMM.
    let z_dev = f64_col_major_to_dense::<F>(client, final_m_act, final_k_ret, &final_z_mat)?;
    let v_act = v.prefix_cols_view(final_m_act);
    let mut x_ret = DenseMatrix::<F>::zeros(client, n, final_k_ret);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        &v_act,
        &z_dev,
        F::new(0.0),
        &mut x_ret,
    )?;

    // Sort returned eigenpairs (keeping conjugate pairs intact) strictly according to config.target
    // and compute exact true residual norms ||A x - lambda x||_2.
    let mut pair_blocks: Vec<(usize, usize, f64, f64)> = Vec::new();
    {
        let mut i = 0usize;
        while i < final_k_ret {
            if final_im[i] > 0.0 && i + 1 < final_k_ret {
                pair_blocks.push((i, 2, final_re[i], final_im[i]));
                i += 2;
            } else {
                pair_blocks.push((i, 1, final_re[i], 0.0));
                i += 1;
            }
        }
    }
    pair_blocks.sort_by(|a, b| {
        if nonsym_target_better(config.target, (a.2, a.3), (b.2, b.3)) {
            core::cmp::Ordering::Less
        } else if nonsym_target_better(config.target, (b.2, b.3), (a.2, a.3)) {
            core::cmp::Ordering::Greater
        } else {
            a.0.cmp(&b.0)
        }
    });

    let mut perm_cols = Vec::with_capacity(final_k_ret);
    let mut sorted_re = Vec::with_capacity(final_k_ret);
    let mut sorted_im = Vec::with_capacity(final_k_ret);
    for &(start, sz, _, _) in &pair_blocks {
        for off in 0..sz {
            perm_cols.push(start + off);
            sorted_re.push(final_re[start + off]);
            sorted_im.push(final_im[start + off]);
        }
    }
    let x_sorted = crate::spectral_common::gather_dense_cols(client, &x_ret, &perm_cols)?;

    // Exact residual evaluation (handles both real and complex conjugate pairs).
    let mut residual_norms = vec![0.0f64; final_k_ret];
    let mut cur_vi = DeviceVec::<F>::zeros(client, n);
    let mut wi = DeviceVec::<F>::zeros(client, n);
    let mut final_conv = 0usize;
    let mut idx = 0usize;
    while idx < final_k_ret {
        let re = sorted_re[idx];
        let im = sorted_im[idx];
        let mag = re.hypot(im);
        let thresh = eff_tol * (1.0 + mag);
        if im > 0.0 && idx + 1 < final_k_ret {
            // Complex eigenvector x_r + i x_i:
            // r_r = A x_r - re * x_r + im * x_i
            // r_i = A x_i - im * x_r - re * x_i
            x_sorted.copy_col_to_vec(client, idx, &mut cur_v)?;
            x_sorted.copy_col_to_vec(client, idx + 1, &mut cur_vi)?;
            a.apply(client, &cur_v, &mut w)?;
            a.apply(client, &cur_vi, &mut wi)?;
            matvecs += 2;
            axpy(client, f64_to_scalar(-re), &cur_v, &mut w)?;
            axpy(client, f64_to_scalar(im), &cur_vi, &mut w)?;
            axpy(client, f64_to_scalar(-im), &cur_v, &mut wi)?;
            axpy(client, f64_to_scalar(-re), &cur_vi, &mut wi)?;
            let nr = num_traits::ToPrimitive::to_f64(&nrm2(client, &w)?).unwrap_or(0.0);
            let ni = num_traits::ToPrimitive::to_f64(&nrm2(client, &wi)?).unwrap_or(0.0);
            let res = nr.hypot(ni);
            residual_norms[idx] = res;
            residual_norms[idx + 1] = res;
            if res <= thresh {
                final_conv += 2;
            }
            idx += 2;
        } else {
            x_sorted.copy_col_to_vec(client, idx, &mut cur_v)?;
            a.apply(client, &cur_v, &mut w)?;
            matvecs += 1;
            axpy(client, f64_to_scalar(-re), &cur_v, &mut w)?;
            let res = num_traits::ToPrimitive::to_f64(&nrm2(client, &w)?).unwrap_or(0.0);
            residual_norms[idx] = res;
            if res <= thresh {
                final_conv += 1;
            }
            idx += 1;
        }
    }
    if final_conv >= final_k_ret {
        converged = true;
    }
    num_converged = final_conv.max(num_converged.min(final_k_ret));

    Ok(NonSymEigenResult {
        eigenvalues_re: sorted_re,
        eigenvalues_im: sorted_im,
        eigenvectors: x_sorted,
        residual_norms,
        converged,
        num_converged,
        iterations,
        matvecs,
    })
}
