//! Two-stage band reduction (`sy2sb` + `sb2st` + `ormsb` and `ge2gb` + `gb2bd`) for dense
//! symmetric eigensolvers (`syevd` / `sygvd`) and singular value decomposition (`gesvd`).
//!
//! Replaces O(n) serial BLAS-2 `latrd`/`labrd` launches (500–2,000+ dispatches at `n = 512`) with:
//! 1. **Stage 1 (GPU BLAS-3)**: Reduce full matrix to band width `b = 32` using fused 1-CTA
//!    panel QR + compact-WY `T` construction and BLAS-3 trailing GEMM updates (~60–120 total
//!    launches at `n = 512`, 100% 4-aligned for `vec4`).
//! 2. **Stage 2 (CPU L2-resident pipelined AVX2 bulge-chasing)**: Reduce the tiny `n × (b + 1)`
//!    band (~67 KB for `n = 512, f32`) to tridiagonal/bidiagonal form using block-Householder
//!    bulge-chasing (`sb2st` / `gb2bd`), grouping reflectors into commuting wavefront blocks
//!    `(p, s)`.
//! 3. **Stage 2 Back-Transform (GPU SMEM-fused wave kernel `ormsb_wave_kernel`)**: Apply all
//!    disjoint blocks in each wavefront in a single batched GPU dispatch with `<= 14 KB` SMEM
//!    in `f32` (WebGPU/WGSL portable).

use core::mem::size_of;
use std::sync::atomic::{AtomicUsize, Ordering};

use cubecl::prelude::*;

use crate::blas1::{REDUCE_BLOCK_SIZE, block_reduce_max, block_reduce_sum, plane_reduce_params};
use crate::blas3::{gemm_submatrix, gemm_tri_submatrix};
use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::{Transpose, Uplo};
use crate::eigen::{StedcPool, mirror_lower_to_upper_sub_kernel, stedc_pool};
use crate::error::Result;
use crate::types::{DeviceVec, launch_config_1d};

/// Half-bandwidth `b` for two-stage symmetric (`sy2sb`) and bidiagonal (`ge2gb`) reduction.
/// Multiple of 4 for 100% `vec4` GEMM alignment and sized so compact-WY `T` (`32 x 32`) +
/// working tiles fit cleanly within WebGPU's 16 KB shared-memory limit in `f32`.
pub(crate) const TWO_STAGE_BAND: usize = 32;
const BAND_STRIDE: usize = TWO_STAGE_BAND + 1; // 33 (avoids SMEM bank conflicts)

/// Minimum matrix dimension for using two-stage symmetric tridiagonalization.
/// Below this size, single-CTA `sytrd_l2_kernel` completes in 1 launch.
pub(crate) const SY2SB_MIN_N: usize = 97;

// ============================================================================
// Portable 8-lane subgroup sum helper (plane-accelerated on plane_dim >= 8 GPUs
// including Intel Mesa ANV SIMD8/16/32, NVIDIA/AMD/Apple; 3-barrier SMEM on WGSL)
// ============================================================================

#[inline]
fn supports_plane8(client: &Client) -> bool {
    client
        .features()
        .plane
        .contains(cubecl::features::Plane::Ops)
        && client.properties().hardware.plane_size_min >= 8
}

#[cube]
fn group8_reduce_sum<F: Float>(
    val: F,
    tid: usize,
    sred: &mut Shared<[F]>,
    #[comptime] use_plane8: bool,
) -> F {
    if comptime!(use_plane8) {
        let p = UNIT_POS_PLANE;
        let mut v = val;
        v = v + plane_shuffle(v, p ^ 4u32);
        v = v + plane_shuffle(v, p ^ 2u32);
        v = v + plane_shuffle(v, p ^ 1u32);
        v
    } else {
        let sub = tid & 7usize;
        let base = (tid >> 3usize) << 3usize;
        sred[tid] = val;
        sync_cube();
        if sub < 4usize {
            sred[tid] = sred[tid] + sred[tid + 4usize];
        }
        sync_cube();
        if sub < 2usize {
            sred[tid] = sred[tid] + sred[tid + 2usize];
        }
        sync_cube();
        if sub == 0usize {
            sred[tid] = sred[tid] + sred[tid + 1usize];
        }
        sync_cube();
        sred[base]
    }
}

/// 256-thread block max reduction using 2-stage 8-lane subgroup shuffles (2 barriers instead of 8)
/// on `plane_dim >= 8` GPUs whose variable subgroup width disables `plane_reduce_params` (e.g.
/// Intel Mesa ANV SIMD8/16/32), delegating to `block_reduce_max` elsewhere.
#[cube]
fn block_reduce_max_256<F: Float>(
    val: F,
    tid: usize,
    sred: &mut Shared<[F]>,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] use_plane8: bool,
) -> F {
    if comptime!(use_plane) {
        block_reduce_max::<F>(val, 256usize, true, num_warps)
    } else if comptime!(use_plane8) {
        let p = UNIT_POS_PLANE;
        let sub = tid & 7usize;
        let grp = tid >> 3usize;
        let mut v = val;
        let s4 = plane_shuffle(v, p ^ 4u32);
        if s4 > v {
            v = s4;
        }
        let s2 = plane_shuffle(v, p ^ 2u32);
        if s2 > v {
            v = s2;
        }
        let s1 = plane_shuffle(v, p ^ 1u32);
        if s1 > v {
            v = s1;
        }
        if sub == 0usize {
            sred[grp] = v;
        }
        sync_cube();
        let mut v2 = if tid < 32usize {
            sred[tid]
        } else {
            F::new(0.0_f32)
        };
        let t4 = plane_shuffle(v2, p ^ 4u32);
        if t4 > v2 {
            v2 = t4;
        }
        let t2 = plane_shuffle(v2, p ^ 2u32);
        if t2 > v2 {
            v2 = t2;
        }
        let t1 = plane_shuffle(v2, p ^ 1u32);
        if t1 > v2 {
            v2 = t1;
        }
        if tid < 32usize && sub == 0usize {
            sred[32usize + grp] = v2;
        }
        sync_cube();
        let mut res = sred[32usize];
        let r1 = sred[33usize];
        if r1 > res {
            res = r1;
        }
        let r2 = sred[34usize];
        if r2 > res {
            res = r2;
        }
        let r3 = sred[35usize];
        if r3 > res {
            res = r3;
        }
        res
    } else {
        block_reduce_max::<F>(val, 256usize, false, 0usize)
    }
}

/// 256-thread block sum reduction using 2-stage 8-lane subgroup shuffles (2 barriers instead of 8)
/// on `plane_dim >= 8` GPUs whose variable subgroup width disables `plane_reduce_params` (e.g.
/// Intel Mesa ANV SIMD8/16/32), delegating to `block_reduce_sum` elsewhere.
#[cube]
fn block_reduce_sum_256<F: Float>(
    val: F,
    tid: usize,
    sred: &mut Shared<[F]>,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] use_plane8: bool,
) -> F {
    if comptime!(use_plane) {
        block_reduce_sum::<F>(val, 256usize, true, num_warps)
    } else if comptime!(use_plane8) {
        let p = UNIT_POS_PLANE;
        let sub = tid & 7usize;
        let grp = tid >> 3usize;
        let mut v = val;
        v = v + plane_shuffle(v, p ^ 4u32);
        v = v + plane_shuffle(v, p ^ 2u32);
        v = v + plane_shuffle(v, p ^ 1u32);
        if sub == 0usize {
            sred[grp] = v;
        }
        sync_cube();
        let mut v2 = if tid < 32usize {
            sred[tid]
        } else {
            F::new(0.0_f32)
        };
        v2 = v2 + plane_shuffle(v2, p ^ 4u32);
        v2 = v2 + plane_shuffle(v2, p ^ 2u32);
        v2 = v2 + plane_shuffle(v2, p ^ 1u32);
        if tid < 32usize && sub == 0usize {
            sred[32usize + grp] = v2;
        }
        sync_cube();
        (sred[32usize] + sred[33usize]) + (sred[34usize] + sred[35usize])
    } else {
        block_reduce_sum::<F>(val, 256usize, false, 0usize)
    }
}

// ============================================================================
// Stage 1 (Symmetric): Full Symmetric -> Lower Band width `b = 32` (`sy2sb`)
// ============================================================================

/// Copy triangle `uplo` of `src` (`n x n`, `ld_src`) into a full symmetric `n x n` matrix
/// inside `dst` (`ld_dst x n`), zeroing padding rows `n..ld_dst`.
#[cube(launch_unchecked)]
fn copy_sym_full_pad_kernel<F: Float>(
    src: &[F],
    dst: &mut [F],
    n_u32: u32,
    ld_src_u32: u32,
    ld_dst_u32: u32,
    #[comptime] is_lower: bool,
) {
    let n = n_u32 as usize;
    let ld_src = ld_src_u32 as usize;
    let ld_dst = ld_dst_u32 as usize;
    let total = ld_dst * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let zero = F::new(0.0_f32);
    while idx < total {
        let r = idx % ld_dst;
        let c = idx / ld_dst;
        dst[r + c * ld_dst] = if r < n {
            if comptime!(is_lower) {
                if r >= c {
                    src[r + c * ld_src]
                } else {
                    src[c + r * ld_src]
                }
            } else if r <= c {
                src[r + c * ld_src]
            } else {
                src[c + r * ld_src]
            }
        } else {
            zero
        };
        idx += stride;
    }
}

/// Fused 1-CTA panel Householder QR + compact-WY `T` builder for `sy2sb` (5 storage buffers).
///
/// Factorizes `a[r0..r0+m_p, k..k+b]` (`jb = min(b, m_p - 1)` reflectors), leaving the upper
/// band `R` in `a` (`r <= c`), storing reflector tails in `a` (`r > c`), packing unit-lower
/// `V` (`pm_pad x jb_pad`) into `vw_panel[:, 0..jb_pad]` and `wv_panel[:, jb_pad..2*jb_pad]`,
/// writing `tau[k..k+jb]`, and writing upper-triangular `T` (`jb_pad x jb_pad`) to `t_out`.
///
/// Uses a fused 32×8 single-pass dot product for all remaining panel columns (`c+1..b`) and
/// compact-WY `V[:, 0..c]^T v_c` simultaneously (0 barriers on `plane_dim >= 8` GPUs including
/// Intel Mesa ANV SIMD8/16/32; 4 barriers on WGSL). All `sync_cube()` calls are unconditionally
/// workgroup-uniform for strict WGSL compliance.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn sy2sb_panel_qr_and_t_kernel<F: Float>(
    a: &mut [F],
    vw_panel: &mut [F],
    wv_panel: &mut [F],
    t_out: &mut [F],
    tau_out: &mut [F],
    m_p_u32: u32,
    pm_pad_u32: u32,
    lda_u32: u32,
    k_u32: u32,
    r0_u32: u32,
    b_u32: u32,
    jb_u32: u32,
    jb_pad_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] use_plane8: bool,
    #[comptime] sred_len: usize,
) {
    let tid = UNIT_POS_X as usize;
    let sub_lane = tid & 7usize;
    let col_grp = tid >> 3usize;
    let m_p = m_p_u32 as usize;
    let pm_pad = pm_pad_u32 as usize;
    let lda = lda_u32 as usize;
    let k0 = k_u32 as usize;
    let r0 = r0_u32 as usize;
    let b_cols = b_u32 as usize;
    let jb = jb_u32 as usize;
    let jb_pad = jb_pad_u32 as usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut s_t = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_dots = Shared::<[F]>::new_slice(TWO_STAGE_BAND);
    let mut s_scalar = Shared::<[F]>::new_slice(4usize);
    let mut s_red = Shared::<[F]>::new_slice(sred_len);

    // Zero s_t.
    let mut iz = tid;
    while iz < comptime!(TWO_STAGE_BAND * BAND_STRIDE) {
        s_t[iz] = zero;
        iz += 256usize;
    }
    sync_cube();

    let mut c = 0usize;
    while c < jb {
        let col_base = (k0 + c) * lda;

        // 1. Householder norm & parameters for column k0 + c in rows r0 + c .. r0 + m_p.
        let mut local_max = zero;
        let mut r = c + tid;
        while r < m_p {
            let av = F::abs(a[(r0 + r) + col_base]);
            if av > local_max {
                local_max = av;
            }
            r += 256usize;
        }
        let max_abs =
            block_reduce_max_256::<F>(local_max, tid, &mut s_red, use_plane, num_warps, use_plane8);
        if tid == 0usize {
            s_scalar[0] = max_abs;
        }
        sync_cube();
        let max_val = s_scalar[0];
        let inv_max = if max_val > zero { one / max_val } else { zero };

        let mut local_sq = zero;
        let mut r2 = c + 1usize + tid;
        while r2 < m_p {
            let s = a[(r0 + r2) + col_base] * inv_max;
            local_sq += s * s;
            r2 += 256usize;
        }
        let tail_sq =
            block_reduce_sum_256::<F>(local_sq, tid, &mut s_red, use_plane, num_warps, use_plane8);

        if tid == 0usize {
            let alpha = a[(r0 + c) + col_base];
            if max_val == zero || tail_sq == zero {
                tau_out[k0 + c] = zero;
                s_scalar[1] = zero;
                s_scalar[2] = zero;
            } else {
                let alpha_s = alpha * inv_max;
                let norm = max_val * F::sqrt(alpha_s * alpha_s + tail_sq);
                let beta = if alpha >= zero { -norm } else { norm };
                let tau = (beta - alpha) / beta;
                let inv_denom = one / (alpha - beta);
                a[(r0 + c) + col_base] = beta;
                tau_out[k0 + c] = tau;
                s_scalar[1] = inv_denom;
                s_scalar[2] = tau;
            }
        }
        sync_cube();
        let inv_denom = s_scalar[1];
        let tau_c = s_scalar[2];

        // 2. Write V[:, c] into vw_panel[:, c] and wv_panel[:, jb_pad + c] and reflector tail into A.
        let v_col_vw = c * pm_pad;
        let v_col_wv = (jb_pad + c) * pm_pad;
        let mut rr = tid;
        while rr < pm_pad {
            let val = if rr < c || rr >= m_p {
                zero
            } else if rr == c {
                one
            } else if inv_denom != zero {
                let vi = a[(r0 + rr) + col_base] * inv_denom;
                a[(r0 + rr) + col_base] = vi;
                vi
            } else {
                zero
            };
            vw_panel[v_col_vw + rr] = val;
            wv_panel[v_col_wv + rr] = val;
            rr += 256usize;
        }
        sync_cube();

        // 3. Fused single-pass 32×8 dot products for BOTH:
        //    - col_grp < c:       V[:, col_grp]^T * v_c  (compact-WY T build)
        //    - col_grp in c+1..b: v_c^T * A[:, k0 + col_grp] (panel trailing update)
        let mut acc = zero;
        if tau_c != zero && col_grp < b_cols && col_grp != c {
            if col_grp < c {
                let vq_base = col_grp * pm_pad;
                let mut r3 = c + sub_lane;
                while r3 < m_p {
                    acc = fma(vw_panel[vq_base + r3], vw_panel[v_col_vw + r3], acc);
                    r3 += 8usize;
                }
            } else {
                let target_base = (k0 + col_grp) * lda;
                let mut r3 = c + sub_lane;
                while r3 < m_p {
                    acc = fma(vw_panel[v_col_vw + r3], a[(r0 + r3) + target_base], acc);
                    r3 += 8usize;
                }
            }
        }
        let d = group8_reduce_sum::<F>(acc, tid, &mut s_red, use_plane8);
        if sub_lane == 0usize && col_grp < b_cols {
            s_dots[col_grp] = if col_grp > c { tau_c * d } else { d };
        }
        sync_cube();

        // 4. Simultaneously apply (I - tau_c * v_c * v_c^T) to A[:, k0+c+1..k0+b] AND
        //    update column c of compact-WY upper-triangular factor T in s_t.
        let rem_cols = b_cols - (c + 1usize);
        if tau_c != zero && rem_cols > 0usize {
            let rows_rem = m_p - c;
            if rows_rem >= 128usize {
                let mut r_loc = c + tid;
                while r_loc < m_p {
                    let v_r = vw_panel[v_col_vw + r_loc];
                    let row_g = r0 + r_loc;
                    let mut dc = c + 1usize;
                    while dc < b_cols {
                        a[row_g + (k0 + dc) * lda] -= v_r * s_dots[dc];
                        dc += 1usize;
                    }
                    r_loc += 256usize;
                }
            } else {
                let r_lane = tid & 31usize;
                let c_grp = tid >> 5usize;
                let mut dc = c + 1usize + c_grp;
                while dc < b_cols {
                    let dot_dc = s_dots[dc];
                    let dst_col = (k0 + dc) * lda;
                    let mut r_loc = c + r_lane;
                    while r_loc < m_p {
                        a[(r0 + r_loc) + dst_col] -= vw_panel[v_col_vw + r_loc] * dot_dc;
                        r_loc += 32usize;
                    }
                    dc += 8usize;
                }
            }
        }
        if tid < c {
            let r_t = tid;
            let mut t_acc = zero;
            if tau_c != zero {
                let mut q = r_t;
                while q < c {
                    t_acc = fma(s_t[q * BAND_STRIDE + r_t], s_dots[q], t_acc);
                    q += 1usize;
                }
            }
            s_t[c * BAND_STRIDE + r_t] = (zero - tau_c) * t_acc;
        } else if tid == c {
            s_t[c * BAND_STRIDE + c] = tau_c;
        }
        sync_cube();

        c += 1usize;
    }

    // Zero any padded columns jb..jb_pad in V.
    if jb < jb_pad {
        let pad_cols = jb_pad - jb;
        let total_pad = pm_pad * pad_cols;
        let mut p = tid;
        while p < total_pad {
            let rr = p % pm_pad;
            let dc = p / pm_pad;
            let col = jb + dc;
            vw_panel[col * pm_pad + rr] = zero;
            wv_panel[(jb_pad + col) * pm_pad + rr] = zero;
            p += 256usize;
        }
    }

    // Write T (jb_pad x jb_pad) to t_out.
    let t_total = jb_pad * jb_pad;
    let mut it = tid;
    while it < t_total {
        let r = it % jb_pad;
        let col = it / jb_pad;
        t_out[r + col * jb_pad] = if r <= col && col < jb {
            s_t[col * BAND_STRIDE + r]
        } else {
            zero
        };
        it += 256usize;
    }
}

/// Fused 1-CTA `sy2sb` W-builder (4 storage buffers, `<= 12.8 KB` SMEM in `f32`):
/// Given `V = vw_panel[:, 0..jb_pad]`, `P = A_trail * V`, and upper-triangular `T`,
/// computes in a single launch:
///   1. `X = P * T` (cached into `vw_panel[:, jb_pad..2*jb_pad]`)
///   2. `G = V^T * X` (accumulated in registers from 16-row SMEM tiles)
///   3. `M = -0.5 * T^T * G`
///   4. `W = X + V * M` (written to both `vw_panel[:, jb_pad..2*jb_pad]` and `wv_panel[:, 0..jb_pad]`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn sy2sb_finish_w_kernel<F: Float>(
    vw_panel: &mut [F],
    wv_panel: &mut [F],
    p_panel: &[F],
    t_in: &[F],
    m_p_u32: u32,
    pm_pad_u32: u32,
    jb_u32: u32,
    jb_pad_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let m_p = m_p_u32 as usize;
    let pm_pad = pm_pad_u32 as usize;
    let jb = jb_u32 as usize;
    let jb_pad = jb_pad_u32 as usize;
    let zero = F::new(0.0_f32);
    let neg_half = F::new(-0.5_f32);

    // SMEM: s_t (32*33) + s_g (32*33) + s_v (32*17) + s_x (32*17) = 3200 elems = 12.8 KB (f32).
    let mut s_t = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_g = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_v = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * 17usize));
    let mut s_x = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * 17usize));

    // Load T into s_t.
    let mut it = tid;
    while it < comptime!(TWO_STAGE_BAND * TWO_STAGE_BAND) {
        let r = it & 31usize;
        let c = it >> 5usize;
        s_t[c * BAND_STRIDE + r] = if r <= c && c < jb {
            t_in[r + c * jb_pad]
        } else {
            zero
        };
        it += 256usize;
    }
    sync_cube();

    // Thread (tx, ty) in 16 x 16 owns 4 entries of G (32 x 32):
    // (i0, j0), (i1, j0), (i0, j1), (i1, j1) where i0=tx, i1=tx+16, j0=ty, j1=ty+16.
    let tx = tid & 15usize;
    let ty = tid >> 4usize;
    let i0 = tx;
    let i1 = tx + 16usize;
    let j0 = ty;
    let j1 = ty + 16usize;
    let mut g00 = zero;
    let mut g10 = zero;
    let mut g01 = zero;
    let mut g11 = zero;

    // Pass 1: Tile rows in strips of 16 -> load P & V, compute X = P * T, accumulate G = V^T * X.
    let mut row0 = 0usize;
    while row0 < m_p {
        let mut tile_h = m_p - row0;
        if tile_h > 16usize {
            tile_h = 16usize;
        }

        // Load P_tile into s_x temporarily, and V_tile into s_v (2 elems/thread, coalesced along rows).
        // tid -> (rr = tid & 15, c0 = tid >> 4, c1 = c0 + 16).
        let rr = tx;
        let c0 = ty;
        let c1 = ty + 16usize;
        let r_g = row0 + rr;
        let r_ok = rr < tile_h;
        s_v[c0 * 17usize + rr] = if r_ok && c0 < jb {
            vw_panel[c0 * pm_pad + r_g]
        } else {
            zero
        };
        s_v[c1 * 17usize + rr] = if r_ok && c1 < jb {
            vw_panel[c1 * pm_pad + r_g]
        } else {
            zero
        };
        s_x[c0 * 17usize + rr] = if r_ok && c0 < jb {
            p_panel[c0 * pm_pad + r_g]
        } else {
            zero
        };
        s_x[c1 * 17usize + rr] = if r_ok && c1 < jb {
            p_panel[c1 * pm_pad + r_g]
        } else {
            zero
        };
        sync_cube();

        // Compute X_tile[rr, c] = sum_{q = 0..=c} P_tile[rr, q] * T[q, c] for c0 and c1.
        let mut x_c0 = zero;
        if r_ok && c0 < jb {
            let mut q = 0usize;
            while q <= c0 {
                x_c0 = fma(s_x[q * 17usize + rr], s_t[c0 * BAND_STRIDE + q], x_c0);
                q += 1usize;
            }
        }
        let mut x_c1 = zero;
        if r_ok && c1 < jb {
            let mut q = 0usize;
            while q <= c1 {
                x_c1 = fma(s_x[q * 17usize + rr], s_t[c1 * BAND_STRIDE + q], x_c1);
                q += 1usize;
            }
        }
        sync_cube();

        // Store X_tile back to s_x and to vw_panel[:, jb_pad..2*jb_pad].
        s_x[c0 * 17usize + rr] = x_c0;
        s_x[c1 * 17usize + rr] = x_c1;
        if r_ok && c0 < jb {
            vw_panel[(jb_pad + c0) * pm_pad + r_g] = x_c0;
        }
        if r_ok && c1 < jb {
            vw_panel[(jb_pad + c1) * pm_pad + r_g] = x_c1;
        }
        sync_cube();

        // Accumulate G += V_tile^T * X_tile (16-step inner loop).
        let vi0_base = i0 * 17usize;
        let vi1_base = i1 * 17usize;
        let xj0_base = j0 * 17usize;
        let xj1_base = j1 * 17usize;
        let mut p = 0usize;
        while p < tile_h {
            let v0 = s_v[vi0_base + p];
            let v1 = s_v[vi1_base + p];
            let x0 = s_x[xj0_base + p];
            let x1 = s_x[xj1_base + p];
            g00 = fma(v0, x0, g00);
            g10 = fma(v1, x0, g10);
            g01 = fma(v0, x1, g01);
            g11 = fma(v1, x1, g11);
            p += 1usize;
        }
        sync_cube();

        row0 += 16usize;
    }

    // Write G into s_g.
    s_g[j0 * BAND_STRIDE + i0] = g00;
    s_g[j0 * BAND_STRIDE + i1] = g10;
    s_g[j1 * BAND_STRIDE + i0] = g01;
    s_g[j1 * BAND_STRIDE + i1] = g11;
    sync_cube();

    // Pass 2: Compute M = -0.5 * T^T * G (T^T[i, q] = T[q, i], non-zero for q <= i).
    let mut m00 = zero;
    let mut m10 = zero;
    let mut m01 = zero;
    let mut m11 = zero;
    if i0 < jb {
        let t_i0 = i0 * BAND_STRIDE;
        let mut q = 0usize;
        while q <= i0 {
            let tq = s_t[t_i0 + q];
            m00 = fma(tq, s_g[j0 * BAND_STRIDE + q], m00);
            m01 = fma(tq, s_g[j1 * BAND_STRIDE + q], m01);
            q += 1usize;
        }
    }
    if i1 < jb {
        let t_i1 = i1 * BAND_STRIDE;
        let mut q = 0usize;
        while q <= i1 {
            let tq = s_t[t_i1 + q];
            m10 = fma(tq, s_g[j0 * BAND_STRIDE + q], m10);
            m11 = fma(tq, s_g[j1 * BAND_STRIDE + q], m11);
            q += 1usize;
        }
    }
    sync_cube();

    // Store M into s_t.
    s_t[j0 * BAND_STRIDE + i0] = neg_half * m00;
    s_t[j0 * BAND_STRIDE + i1] = neg_half * m10;
    s_t[j1 * BAND_STRIDE + i0] = neg_half * m01;
    s_t[j1 * BAND_STRIDE + i1] = neg_half * m11;
    sync_cube();

    // Pass 3: Compute W = X + V * M in 16-row tiles and write to both vw_panel and wv_panel.
    let rr = tx;
    let c0 = ty;
    let c1 = ty + 16usize;
    let mut row1 = 0usize;
    while row1 < m_p {
        let mut tile_h = m_p - row1;
        if tile_h > 16usize {
            tile_h = 16usize;
        }
        let r_g = row1 + rr;
        let r_ok = rr < tile_h;
        s_v[c0 * 17usize + rr] = if r_ok && c0 < jb {
            vw_panel[c0 * pm_pad + r_g]
        } else {
            zero
        };
        s_v[c1 * 17usize + rr] = if r_ok && c1 < jb {
            vw_panel[c1 * pm_pad + r_g]
        } else {
            zero
        };
        sync_cube();

        if r_ok && c0 < jb {
            let mut acc = vw_panel[(jb_pad + c0) * pm_pad + r_g];
            let m_base = c0 * BAND_STRIDE;
            let mut q = 0usize;
            while q < jb {
                acc = fma(s_v[q * 17usize + rr], s_t[m_base + q], acc);
                q += 1usize;
            }
            vw_panel[(jb_pad + c0) * pm_pad + r_g] = acc;
            wv_panel[c0 * pm_pad + r_g] = acc;
        }
        if r_ok && c1 < jb {
            let mut acc = vw_panel[(jb_pad + c1) * pm_pad + r_g];
            let m_base = c1 * BAND_STRIDE;
            let mut q = 0usize;
            while q < jb {
                acc = fma(s_v[q * 17usize + rr], s_t[m_base + q], acc);
                q += 1usize;
            }
            vw_panel[(jb_pad + c1) * pm_pad + r_g] = acc;
            wv_panel[c1 * pm_pad + r_g] = acc;
        }
        sync_cube();
        row1 += 16usize;
    }

    // Zero any padded rows m_p..pm_pad and padded cols jb..jb_pad in W.
    let total_w = pm_pad * jb_pad;
    let mut iz = tid;
    while iz < total_w {
        let r = iz % pm_pad;
        let c = iz / pm_pad;
        if r >= m_p || c >= jb {
            vw_panel[(jb_pad + c) * pm_pad + r] = zero;
            wv_panel[c * pm_pad + r] = zero;
        }
        iz += 256usize;
    }
}

/// Extract lower symmetric band `work[c + d, c]` (`0 <= c < n`, `0 <= d <= b`) into compact
/// column-major `band_out[c * (b + 1) + d]`.
#[cube(launch_unchecked)]
fn extract_lower_band_kernel<F: Float>(
    work: &[F],
    band_out: &mut [F],
    n_u32: u32,
    lda_u32: u32,
    b_u32: u32,
) {
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let b = b_u32 as usize;
    let stride_b = b + 1usize;
    let total = n * stride_b;
    let mut idx = ABSOLUTE_POS;
    let gstride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let zero = F::new(0.0_f32);
    while idx < total {
        let d = idx % stride_b;
        let c = idx / stride_b;
        band_out[idx] = if c + d < n {
            work[(c + d) + c * lda]
        } else {
            zero
        };
        idx += gstride;
    }
}

pub(crate) struct Sy2sbOutput<F: Float> {
    pub work: DeviceVec<F>,
    pub ld_work: usize,
    pub tau_dev: DeviceVec<F>,
    pub band_dev: DeviceVec<F>,
    pub n_ref: usize,
}

/// Stage 1 GPU BLAS-3 reduction of a real symmetric `n x n` matrix `a` to lower symmetric band
/// form of half-bandwidth `b = TWO_STAGE_BAND (32)`.
pub(crate) fn sy2sb_gpu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    a: &DenseMatrix<F>,
) -> Result<Sy2sbOutput<F>> {
    let n = a.nrows();
    let b = TWO_STAGE_BAND;
    debug_assert!(n > b + 1);

    // Pad ld_work so it is a multiple of 8 (4-aligned vec4 + 64B aligned f64) and not a
    // multiple of 16 (avoids power-of-two L1/L2 set conflicts), and >= n.next_multiple_of(4).
    let min_ld = n.next_multiple_of(8);
    let ld_work = if min_ld.is_multiple_of(16) {
        min_ld + 8
    } else {
        min_ld
    };
    let work_len = (ld_work * n).next_multiple_of(4);
    let work = DeviceVec::<F>::uninit(client, work_len);

    // Copy triangle `uplo` into full symmetric `work`, zeroing padding rows `n..ld_work`.
    let (gc, dc) = launch_config_1d(ld_work * n);
    unsafe {
        copy_sym_full_pad_kernel::launch_unchecked::<F>(
            client,
            gc,
            dc,
            a.as_array_arg(),
            work.as_array_arg(),
            n as u32,
            a.ld() as u32,
            ld_work as u32,
            uplo == Uplo::Lower,
        );
    }

    let n_ref = n - b - 1;
    let tau_len = (n - b).next_multiple_of(4).max(1);
    let tau_dev = DeviceVec::<F>::zeros(client, tau_len);

    let (use_plane, num_warps) = plane_reduce_params(client);
    let use_plane8 = supports_plane8(client);
    let sred_len = if !use_plane8 {
        256usize
    } else if !use_plane {
        36usize
    } else {
        1usize
    };

    let max_pm_pad = (n - b).next_multiple_of(4);
    let vw_panel = DeviceVec::<F>::uninit(client, max_pm_pad * 2 * b);
    let wv_panel = DeviceVec::<F>::uninit(client, max_pm_pad * 2 * b);
    let p_panel = DeviceVec::<F>::uninit(client, max_pm_pad * b);
    let t_panel = DeviceVec::<F>::uninit(client, b * b);

    let a_buf = RawBuf::new(work.handle(), work.len());
    let vw_buf = RawBuf::new(vw_panel.handle(), vw_panel.len());
    let wv_buf = RawBuf::new(wv_panel.handle(), wv_panel.len());
    let p_buf = RawBuf::new(p_panel.handle(), p_panel.len());
    let t_buf = RawBuf::new(t_panel.handle(), t_panel.len());
    let tau_buf = RawBuf::new(tau_dev.handle(), tau_dev.len());

    let one = F::new(1.0);
    let zero = F::new(0.0);
    let neg_one = F::new(-1.0);

    let mut k = 0usize;
    while k + b + 1 < n {
        let r0 = k + b;
        let m_p = n - r0;
        let pm_pad = m_p.next_multiple_of(4);
        let jb = b.min(m_p - 1);
        let jb_pad = jb.next_multiple_of(4);

        // 1. Panel QR + T build in 1 CTA launch.
        unsafe {
            sy2sb_panel_qr_and_t_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                a_buf.as_arg(),
                vw_buf.as_arg(),
                wv_buf.as_arg(),
                t_buf.as_arg(),
                tau_buf.as_arg(),
                m_p as u32,
                pm_pad as u32,
                ld_work as u32,
                k as u32,
                r0 as u32,
                b as u32,
                jb as u32,
                jb_pad as u32,
                use_plane,
                num_warps,
                use_plane8,
                sred_len,
            );
        }

        // 2. P = A_trail * V (BLAS-3 GEMM).
        let trail_off = r0 + r0 * ld_work;
        gemm_submatrix::<F>(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            m_p,
            jb_pad,
            m_p,
            one,
            a_buf,
            trail_off,
            ld_work,
            vw_buf,
            0,
            pm_pad,
            zero,
            p_buf,
            0,
            pm_pad,
        );

        // 3. Fused W = P*T - 0.5 * V * (T^T * V^T * P * T) in 1 CTA launch.
        unsafe {
            sy2sb_finish_w_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                vw_buf.as_arg(),
                wv_buf.as_arg(),
                p_buf.as_arg(),
                t_buf.as_arg(),
                m_p as u32,
                pm_pad as u32,
                jb as u32,
                jb_pad as u32,
            );
        }

        // 4. Symmetric rank-2k trailing update: A_trail -= [V, W] * [W, V]^T.
        if m_p <= 512 {
            gemm_submatrix::<F>(
                client,
                Transpose::NoTrans,
                Transpose::Trans,
                m_p,
                m_p,
                2 * jb_pad,
                neg_one,
                vw_buf,
                0,
                pm_pad,
                wv_buf,
                0,
                pm_pad,
                one,
                a_buf,
                trail_off,
                ld_work,
            );
        } else {
            gemm_tri_submatrix::<F>(
                client,
                Uplo::Lower,
                Transpose::NoTrans,
                m_p,
                2 * jb_pad,
                neg_one,
                vw_buf,
                0,
                pm_pad,
                wv_buf,
                0,
                pm_pad,
                one,
                a_buf,
                trail_off,
                ld_work,
            );
            let (gm, dm) = launch_config_1d(m_p * m_p);
            unsafe {
                mirror_lower_to_upper_sub_kernel::launch_unchecked::<F>(
                    client,
                    gm,
                    dm,
                    a_buf.as_arg(),
                    r0 as u32,
                    m_p as u32,
                    ld_work as u32,
                );
            }
        }

        k += b;
    }

    // 5. Extract compact lower band (n x (b + 1)) for Stage 2.
    let band_dev = DeviceVec::<F>::uninit(client, n * (b + 1));
    let (gb, db) = launch_config_1d(n * (b + 1));
    unsafe {
        extract_lower_band_kernel::launch_unchecked::<F>(
            client,
            gb,
            db,
            work.as_array_arg(),
            band_dev.as_array_arg(),
            n as u32,
            ld_work as u32,
            b as u32,
        );
    }

    Ok(Sy2sbOutput {
        work,
        ld_work,
        tau_dev,
        band_dev,
        n_ref,
    })
}

// ============================================================================
// Stage 2 (CPU): Pipelined AVX2 Householder Bulge-Chasing (`sb2st`)
// ============================================================================

/// Cache-line padded atomic counter to prevent cross-core false sharing during pipelined
/// Stage-2 bulge-chasing (`sb2st_cpu` / `gb2bd_cpu`).
#[repr(align(64))]
struct CachePaddedAtomic(AtomicUsize);

/// Native-precision `(V_packed[b*b], T[b*b])` buffer for GPU Stage-2 back-transformation (`ormsb`),
/// eliminating redundant `v_store -> vt_data -> vt_f32` copies and `f64 <-> f32` conversions.
pub(crate) enum BandVtData {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

/// Packed compact-WY wavefront schedule for GPU Stage-2 back-transformation (`ormsb`).
pub(crate) struct BandBackTransform {
    /// Flat array of `(V_packed[b*b], T[b*b])` pairs in native precision (`f32` or `f64`).
    /// Each block occupies `2 * b * b` entries.
    pub vt_data: BandVtData,
    /// Flat wave metadata `[r0, h, m, blk_idx]` (4 `u32`s per block, ordered by wave).
    pub wave_meta: Vec<u32>,
    /// `(meta_block_offset, num_blocks)` for each wave in execution order `W = 0..num_waves`.
    pub waves: Vec<(usize, usize)>,
}

/// Precomputed wavefront schedule mapping each active `(p, s)` bulge block directly to its final
/// compacted `blk_idx` in `vt_data` so Stage-2 workers write Householder vectors directly in place.
struct Stage2Schedule {
    b: usize,
    s_max: usize,
    /// Cache-line-aligned per-sweep stride (`>= s_max`, multiple of 8 `f64`s = 64 bytes) for
    /// `tau_store[k * tau_stride + s]`, eliminating cross-core false sharing during bulge-chasing.
    tau_stride: usize,
    /// Maps `p * s_max + s` -> compacted `blk_idx` (`u32::MAX` if inactive).
    block_map: Vec<u32>,
    /// Active reflector count `m` per compacted `blk_idx`.
    block_m: Vec<u32>,
    /// `(p, s)` coordinates per compacted `blk_idx` for indexing `tau_store`.
    block_ps: Vec<(u32, u32)>,
    wave_meta: Vec<u32>,
    waves: Vec<(usize, usize)>,
    total_blks: usize,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn build_t_block_f32_avx2(
    v_out: &[f32],
    t_out: &mut [f32],
    tau_store: &[f64],
    k0: usize,
    s: usize,
    tau_stride: usize,
    m: usize,
) {
    use core::arch::x86_64::*;
    let b = TWO_STAGE_BAND;
    let vp = v_out.as_ptr();
    let tp = t_out.as_mut_ptr();
    let mut g = [0.0f32; TWO_STAGE_BAND];

    for t in 0..m {
        let tau_t = tau_store[(k0 + t) * tau_stride + s] as f32;
        if tau_t == 0.0 {
            continue;
        }
        let vt_ptr = unsafe { vp.add(t * b) };
        for q in 0..t {
            let shift = t - q;
            let ov = b - shift;
            let vq_ptr = unsafe { vp.add(q * b + shift) };
            let mut acc = _mm256_setzero_ps();
            let mut j = 0usize;
            while j + 8 <= ov {
                unsafe {
                    acc = _mm256_fmadd_ps(
                        _mm256_loadu_ps(vq_ptr.add(j)),
                        _mm256_loadu_ps(vt_ptr.add(j)),
                        acc,
                    );
                }
                j += 8;
            }
            let mut dot = unsafe { hsum256_ps(acc) };
            while j < ov {
                unsafe {
                    dot = (*vq_ptr.add(j)).mul_add(*vt_ptr.add(j), dot);
                }
                j += 1;
            }
            g[q] = dot;
        }

        // Column-oriented AXPY: t_col[0..t] = -tau_t * sum_{q=0..t} g[q] * T[0..=q, q].
        // Since T is upper-triangular with zeros at r > q, iterating q = 0..t touches contiguous
        // rows 0..t in 4 AVX2 registers!
        let mut c0 = _mm256_setzero_ps();
        let mut c1 = _mm256_setzero_ps();
        let mut c2 = _mm256_setzero_ps();
        let mut c3 = _mm256_setzero_ps();
        for q in 0..t {
            let gq = _mm256_set1_ps(g[q]);
            let tq = unsafe { tp.add(q * b) };
            unsafe {
                c0 = _mm256_fmadd_ps(gq, _mm256_loadu_ps(tq), c0);
                if q >= 8 {
                    c1 = _mm256_fmadd_ps(gq, _mm256_loadu_ps(tq.add(8)), c1);
                }
                if q >= 16 {
                    c2 = _mm256_fmadd_ps(gq, _mm256_loadu_ps(tq.add(16)), c2);
                }
                if q >= 24 {
                    c3 = _mm256_fmadd_ps(gq, _mm256_loadu_ps(tq.add(24)), c3);
                }
            }
        }
        let ntau = _mm256_set1_ps(-tau_t);
        let td = unsafe { tp.add(t * b) };
        unsafe {
            _mm256_storeu_ps(td, _mm256_mul_ps(ntau, c0));
            if t >= 8 {
                _mm256_storeu_ps(td.add(8), _mm256_mul_ps(ntau, c1));
            }
            if t >= 16 {
                _mm256_storeu_ps(td.add(16), _mm256_mul_ps(ntau, c2));
            }
            if t >= 24 {
                _mm256_storeu_ps(td.add(24), _mm256_mul_ps(ntau, c3));
            }
            *td.add(t) = tau_t;
        }
    }
}

impl Stage2Schedule {
    fn new(n: usize, b: usize) -> Self {
        let p_count = n.saturating_sub(2).div_ceil(b);
        let s_max = n.saturating_sub(1).div_ceil(b);
        let tau_stride = s_max.max(1).next_multiple_of(8);
        let max_wave = p_count + s_max;
        let mut wave_blocks: Vec<Vec<(usize, usize)>> = vec![Vec::new(); max_wave];
        for p in 0..p_count {
            let k0 = p * b;
            let k_end = (k0 + b).min(n.saturating_sub(2));
            if k0 < k_end {
                let first_i1 = k0 + 1;
                let max_s = (n - 1 - first_i1).div_ceil(b);
                for s in 0..max_s {
                    if first_i1 + s * b + 1 < n {
                        let w = (p_count - 1 - p) + s;
                        wave_blocks[w].push((p, s));
                    }
                }
            }
        }

        let mut block_map = vec![u32::MAX; p_count * s_max];
        let cap = p_count * (p_count + 1) / 2;
        let mut block_m: Vec<u32> = Vec::with_capacity(cap);
        let mut block_ps: Vec<(u32, u32)> = Vec::with_capacity(cap);
        let mut waves: Vec<(usize, usize)> = Vec::with_capacity(max_wave);
        let mut wave_meta: Vec<u32> = Vec::with_capacity(cap * 4);

        for wb in &wave_blocks {
            if wb.is_empty() {
                continue;
            }
            let wave_off = block_m.len();
            for &(p, s) in wb {
                let k0 = p * b;
                let k_end = (k0 + b).min(n.saturating_sub(2));
                let r0 = k0 + 1 + s * b;
                let mut m = 0usize;
                for t in 0..(k_end - k0) {
                    if r0 + t + 1 < n {
                        m = t + 1;
                    }
                }
                if m == 0 {
                    continue;
                }
                let h = (n - r0).min(m - 1 + b);
                let blk_idx = block_m.len() as u32;
                block_map[p * s_max + s] = blk_idx;
                block_m.push(m as u32);
                block_ps.push((p as u32, s as u32));
                wave_meta.push(r0 as u32);
                wave_meta.push(h as u32);
                wave_meta.push(m as u32);
                wave_meta.push(blk_idx);
            }
            let wave_cnt = block_m.len() - wave_off;
            if wave_cnt > 0 {
                waves.push((wave_off, wave_cnt));
            }
        }

        let total_blks = block_m.len();
        Self {
            b,
            s_max,
            tau_stride,
            block_map,
            block_m,
            block_ps,
            wave_meta,
            waves,
            total_blks,
        }
    }

    /// Build compact-WY upper-triangular `T` matrices in place inside `vt_data` (`f32`) from
    /// already-packed `V_packed` slices and per-sweep `tau_store`.
    fn build_t_f32(&self, vt_data: &mut [f32], tau_store: &[f64], pool: &StedcPool) {
        let b = self.b;
        let bb = b * b;
        let tau_stride = self.tau_stride;
        let vt_ptr = vt_data.as_mut_ptr() as usize;
        let block_m_ref = &self.block_m;
        let block_ps_ref = &self.block_ps;
        let use_avx2 = {
            #[cfg(target_arch = "x86_64")]
            {
                b == TWO_STAGE_BAND
                    && std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        };
        pool.parallel_for(self.total_blks, |bi| {
            let m = block_m_ref[bi] as usize;
            let (p, s) = block_ps_ref[bi];
            let k0 = (p as usize) * b;
            let s = s as usize;
            let dst_base = bi * 2 * bb;
            // SAFETY: each `bi` exclusively accesses its disjoint `2 * bb` slice.
            let dst = unsafe {
                core::slice::from_raw_parts_mut((vt_ptr as *mut f32).add(dst_base), 2 * bb)
            };
            let (v_out, t_out) = dst.split_at_mut(bb);

            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    build_t_block_f32_avx2(v_out, t_out, tau_store, k0, s, tau_stride, m);
                }
                return;
            }
            let _ = use_avx2;

            let mut g = [0.0f32; TWO_STAGE_BAND];
            for t in 0..m {
                let tau_t = tau_store[(k0 + t) * tau_stride + s] as f32;
                if tau_t == 0.0 {
                    continue;
                }
                let vt = &v_out[t * b..(t + 1) * b];
                for q in 0..t {
                    let shift = t - q;
                    let ov = b - shift;
                    let vq = &v_out[q * b + shift..q * b + b];
                    let mut dot = 0.0f32;
                    for j in 0..ov {
                        dot = vq[j].mul_add(vt[j], dot);
                    }
                    g[q] = dot;
                }
                for r in 0..t {
                    let mut acc = 0.0f32;
                    for q in r..t {
                        acc = t_out[q * b + r].mul_add(g[q], acc);
                    }
                    t_out[t * b + r] = -tau_t * acc;
                }
                t_out[t * b + t] = tau_t;
            }
        });
    }

    /// Build compact-WY upper-triangular `T` matrices in place inside `vt_data` (`f64`) from
    /// already-packed `V_packed` slices and per-sweep `tau_store`.
    fn build_t_f64(&self, vt_data: &mut [f64], tau_store: &[f64], pool: &StedcPool) {
        let b = self.b;
        let bb = b * b;
        let tau_stride = self.tau_stride;
        let vt_ptr = vt_data.as_mut_ptr() as usize;
        let block_m_ref = &self.block_m;
        let block_ps_ref = &self.block_ps;
        pool.parallel_for(self.total_blks, |bi| {
            let m = block_m_ref[bi] as usize;
            let (p, s) = block_ps_ref[bi];
            let k0 = (p as usize) * b;
            let s = s as usize;
            let dst_base = bi * 2 * bb;
            // SAFETY: each `bi` exclusively accesses its disjoint `2 * bb` slice.
            let dst = unsafe {
                core::slice::from_raw_parts_mut((vt_ptr as *mut f64).add(dst_base), 2 * bb)
            };
            let (v_out, t_out) = dst.split_at_mut(bb);

            let mut g = [0.0f64; TWO_STAGE_BAND];
            for t in 0..m {
                let tau_t = tau_store[(k0 + t) * tau_stride + s];
                if tau_t == 0.0 {
                    continue;
                }
                let vt = &v_out[t * b..(t + 1) * b];
                for q in 0..t {
                    let shift = t - q;
                    let ov = b - shift;
                    let vq = &v_out[q * b + shift..q * b + b];
                    let mut dot = 0.0f64;
                    for j in 0..ov {
                        dot = vq[j].mul_add(vt[j], dot);
                    }
                    g[q] = dot;
                }
                for r in 0..t {
                    let mut acc = 0.0f64;
                    for q in r..t {
                        acc = t_out[q * b + r].mul_add(g[q], acc);
                    }
                    t_out[t * b + r] = -tau_t * acc;
                }
                t_out[t * b + t] = tau_t;
            }
        });
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_ps(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s);
    let s2 = _mm_add_ps(s, shuf);
    let hi64 = _mm_movehl_ps(shuf, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, hi64))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_pd(v: core::arch::x86_64::__m256d) -> f64 {
    use core::arch::x86_64::*;
    let hi = _mm256_extractf128_pd::<1>(v);
    let lo = _mm256_castpd256_pd128(v);
    let s = _mm_add_pd(lo, hi);
    let hi64 = _mm_unpackhi_pd(s, s);
    _mm_cvtsd_f64(_mm_add_sd(s, hi64))
}

/// Core inner step of `sb2st` bulge-chasing in `f64` for sweep `k`, bulge index `s`.
///
/// SAFETY: Callers invoking concurrent sweeps must ensure `progress[k - 1] >= s + 3`, which
/// guarantees disjoint column ownership of `ab` across all active threads.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn sb2st_step_f64(
    ab_ptr: *mut f64,
    ld_ab: usize,
    n: usize,
    b: usize,
    k: usize,
    s: usize,
    d_out: *mut f64,
    e_out: *mut f64,
    v_dst_ptr: *mut f64,
    tau_dst_ptr: *mut f64,
    record_vecs: bool,
) {
    let i1 = k + 1 + s * b;
    if i1 >= n {
        return;
    }
    if s == 0 {
        unsafe {
            *d_out.add(k) = *ab_ptr.add(k * ld_ab);
        }
    }
    let i2 = (i1 + b).min(n);
    let len = i2 - i1;
    if len <= 1 {
        if s == 0 && i1 < n {
            unsafe {
                *e_out.add(k) = *ab_ptr.add(k * ld_ab + 1);
            }
        }
        return;
    }

    let col_elim = if s == 0 { k } else { i1 - b };
    let elim_off = i1 - col_elim;

    let mut v = [0.0f64; TWO_STAGE_BAND];
    let mut p_vec = [0.0f64; TWO_STAGE_BAND];
    let mut w_vec = [0.0f64; TWO_STAGE_BAND];
    let mut y_vec = [0.0f64; TWO_STAGE_BAND];

    let elim_col =
        unsafe { core::slice::from_raw_parts_mut(ab_ptr.add(col_elim * ld_ab + elim_off), len) };
    let mut max_abs = 0.0f64;
    for &x in elim_col.iter() {
        let a = x.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let tau = if max_abs == 0.0 {
        if s == 0 {
            unsafe { *e_out.add(k) = 0.0 };
        }
        0.0
    } else {
        let inv_max = 1.0 / max_abs;
        let mut tail_sq = 0.0f64;
        for &x in &elim_col[1..] {
            let xs = x * inv_max;
            tail_sq = xs.mul_add(xs, tail_sq);
        }
        let alpha = elim_col[0];
        if tail_sq == 0.0 {
            if s == 0 {
                unsafe { *e_out.add(k) = alpha };
            }
            0.0
        } else {
            let alpha_s = alpha * inv_max;
            let norm = max_abs * (alpha_s * alpha_s + tail_sq).sqrt();
            let beta = if alpha >= 0.0 { -norm } else { norm };
            let tau_val = (beta - alpha) / beta;
            let inv_denom = 1.0 / (alpha - beta);
            elim_col[0] = beta;
            v[0] = 1.0;
            for r in 1..len {
                v[r] = elim_col[r] * inv_denom;
                elim_col[r] = 0.0;
            }
            if s == 0 {
                unsafe { *e_out.add(k) = beta };
            }
            tau_val
        }
    };

    if tau == 0.0 {
        return;
    }

    if record_vecs {
        unsafe {
            *tau_dst_ptr = tau;
            let v_dst = core::slice::from_raw_parts_mut(v_dst_ptr, len);
            v_dst.copy_from_slice(&v[..len]);
        }
    }

    if s >= 1 {
        for c in (col_elim + 1)..i1 {
            let off = i1 - c;
            let col = unsafe { core::slice::from_raw_parts_mut(ab_ptr.add(c * ld_ab + off), len) };
            let mut dot = 0.0f64;
            for r in 0..len {
                dot = v[r].mul_add(col[r], dot);
            }
            let scale = -tau * dot;
            for r in 0..len {
                col[r] = scale.mul_add(v[r], col[r]);
            }
        }
    }

    for j in 0..len {
        let col_len = len - j;
        let col = unsafe { core::slice::from_raw_parts(ab_ptr.add((i1 + j) * ld_ab), col_len) };
        let vj = v[j];
        let mut pj = col[0].mul_add(vj, p_vec[j]);
        for t in 1..col_len {
            let a_val = col[t];
            pj = a_val.mul_add(v[j + t], pj);
            p_vec[j + t] = a_val.mul_add(vj, p_vec[j + t]);
        }
        p_vec[j] = pj;
    }
    let mut pv = 0.0f64;
    for r in 0..len {
        let pr = tau * p_vec[r];
        p_vec[r] = pr;
        pv = pr.mul_add(v[r], pv);
    }
    let alpha_w = -0.5 * tau * pv;
    for r in 0..len {
        w_vec[r] = alpha_w.mul_add(v[r], p_vec[r]);
    }
    for j in 0..len {
        let col_len = len - j;
        let col = unsafe { core::slice::from_raw_parts_mut(ab_ptr.add((i1 + j) * ld_ab), col_len) };
        let neg_wj = -w_vec[j];
        let neg_vj = -v[j];
        for t in 0..col_len {
            let cur = col[t];
            col[t] = neg_vj.mul_add(w_vec[j + t], neg_wj.mul_add(v[j + t], cur));
        }
    }

    if i2 < n {
        let i3 = (i2 + b).min(n);
        let rows = i3 - i2;
        for j in 0..len {
            let c = i1 + j;
            let off = i2 - c;
            let col = unsafe { core::slice::from_raw_parts(ab_ptr.add(c * ld_ab + off), rows) };
            let vj = v[j];
            for r in 0..rows {
                y_vec[r] = vj.mul_add(col[r], y_vec[r]);
            }
        }
        for j in 0..len {
            let c = i1 + j;
            let off = i2 - c;
            let col = unsafe { core::slice::from_raw_parts_mut(ab_ptr.add(c * ld_ab + off), rows) };
            let neg_tv = -tau * v[j];
            for r in 0..rows {
                col[r] = neg_tv.mul_add(y_vec[r], col[r]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn sb2st_step_f64_avx2(
    ab_ptr: *mut f64,
    ld_ab: usize,
    n: usize,
    b: usize,
    k: usize,
    s: usize,
    d_out: *mut f64,
    e_out: *mut f64,
    v_dst_ptr: *mut f64,
    tau_dst_ptr: *mut f64,
    record_vecs: bool,
) {
    use core::arch::x86_64::*;

    let i1 = k + 1 + s * b;
    if i1 >= n {
        return;
    }
    let i2 = (i1 + b).min(n);
    let len = i2 - i1;
    if len != TWO_STAGE_BAND || b != TWO_STAGE_BAND {
        unsafe {
            sb2st_step_f64(
                ab_ptr,
                ld_ab,
                n,
                b,
                k,
                s,
                d_out,
                e_out,
                v_dst_ptr,
                tau_dst_ptr,
                record_vecs,
            );
        }
        return;
    }
    if s == 0 {
        unsafe {
            *d_out.add(k) = *ab_ptr.add(k * ld_ab);
        }
    }

    let col_elim = if s == 0 { k } else { i1 - 32 };
    let elim_off = i1 - col_elim;
    let elim_ptr = unsafe { ab_ptr.add(col_elim * ld_ab + elim_off) };

    let mut v = [0.0f64; 36];
    let mut p_vec = [0.0f64; 36];
    let mut w_vec = [0.0f64; 36];

    let mut max_abs = 0.0f64;
    for r in 0..32 {
        let a = unsafe { (*elim_ptr.add(r)).abs() };
        if a > max_abs {
            max_abs = a;
        }
    }
    let tau = if max_abs == 0.0 {
        if s == 0 {
            unsafe { *e_out.add(k) = 0.0 };
        }
        0.0
    } else {
        let inv_max = 1.0 / max_abs;
        let mut tail_sq = 0.0f64;
        for r in 1..32 {
            let xs = unsafe { *elim_ptr.add(r) } * inv_max;
            tail_sq = xs.mul_add(xs, tail_sq);
        }
        let alpha = unsafe { *elim_ptr };
        if tail_sq == 0.0 {
            if s == 0 {
                unsafe { *e_out.add(k) = alpha };
            }
            0.0
        } else {
            let alpha_s = alpha * inv_max;
            let norm = max_abs * (alpha_s * alpha_s + tail_sq).sqrt();
            let beta = if alpha >= 0.0 { -norm } else { norm };
            let tau_val = (beta - alpha) / beta;
            let inv_denom = 1.0 / (alpha - beta);
            let inv_v = _mm256_set1_pd(inv_denom);
            let z_v = _mm256_setzero_pd();
            unsafe {
                for blk in 0..8 {
                    let off = blk * 4;
                    let x = _mm256_loadu_pd(elim_ptr.add(off));
                    _mm256_storeu_pd(v.as_mut_ptr().add(off), _mm256_mul_pd(x, inv_v));
                    _mm256_storeu_pd(elim_ptr.add(off), z_v);
                }
                *elim_ptr = beta;
                v[0] = 1.0;
                if s == 0 {
                    *e_out.add(k) = beta;
                }
            }
            tau_val
        }
    };

    if tau == 0.0 {
        return;
    }

    let vp = v.as_ptr();
    let v0 = unsafe { _mm256_loadu_pd(vp) };
    let v1 = unsafe { _mm256_loadu_pd(vp.add(4)) };
    let v2 = unsafe { _mm256_loadu_pd(vp.add(8)) };
    let v3 = unsafe { _mm256_loadu_pd(vp.add(12)) };
    let v4 = unsafe { _mm256_loadu_pd(vp.add(16)) };
    let v5 = unsafe { _mm256_loadu_pd(vp.add(20)) };
    let v6 = unsafe { _mm256_loadu_pd(vp.add(24)) };
    let v7 = unsafe { _mm256_loadu_pd(vp.add(28)) };

    if record_vecs {
        unsafe {
            *tau_dst_ptr = tau;
            _mm256_storeu_pd(v_dst_ptr, v0);
            _mm256_storeu_pd(v_dst_ptr.add(4), v1);
            _mm256_storeu_pd(v_dst_ptr.add(8), v2);
            _mm256_storeu_pd(v_dst_ptr.add(12), v3);
            _mm256_storeu_pd(v_dst_ptr.add(16), v4);
            _mm256_storeu_pd(v_dst_ptr.add(20), v5);
            _mm256_storeu_pd(v_dst_ptr.add(24), v6);
            _mm256_storeu_pd(v_dst_ptr.add(28), v7);
        }
    }

    // 2. Left Householder update on remaining bulge columns `col_elim + 1 .. i1`.
    if s >= 1 {
        for c in (col_elim + 1)..i1 {
            let col_p = unsafe { ab_ptr.add(c * ld_ab + (i1 - c)) };
            unsafe {
                let c0 = _mm256_loadu_pd(col_p);
                let c1 = _mm256_loadu_pd(col_p.add(4));
                let c2 = _mm256_loadu_pd(col_p.add(8));
                let c3 = _mm256_loadu_pd(col_p.add(12));
                let c4 = _mm256_loadu_pd(col_p.add(16));
                let c5 = _mm256_loadu_pd(col_p.add(20));
                let c6 = _mm256_loadu_pd(col_p.add(24));
                let c7 = _mm256_loadu_pd(col_p.add(28));

                let mut d0 = _mm256_mul_pd(v0, c0);
                let mut d1 = _mm256_mul_pd(v1, c1);
                d0 = _mm256_fmadd_pd(v2, c2, d0);
                d1 = _mm256_fmadd_pd(v3, c3, d1);
                d0 = _mm256_fmadd_pd(v4, c4, d0);
                d1 = _mm256_fmadd_pd(v5, c5, d1);
                d0 = _mm256_fmadd_pd(v6, c6, d0);
                d1 = _mm256_fmadd_pd(v7, c7, d1);
                let dot = hsum256_pd(_mm256_add_pd(d0, d1));
                let sc = _mm256_set1_pd(-tau * dot);

                _mm256_storeu_pd(col_p, _mm256_fmadd_pd(sc, v0, c0));
                _mm256_storeu_pd(col_p.add(4), _mm256_fmadd_pd(sc, v1, c1));
                _mm256_storeu_pd(col_p.add(8), _mm256_fmadd_pd(sc, v2, c2));
                _mm256_storeu_pd(col_p.add(12), _mm256_fmadd_pd(sc, v3, c3));
                _mm256_storeu_pd(col_p.add(16), _mm256_fmadd_pd(sc, v4, c4));
                _mm256_storeu_pd(col_p.add(20), _mm256_fmadd_pd(sc, v5, c5));
                _mm256_storeu_pd(col_p.add(24), _mm256_fmadd_pd(sc, v6, c6));
                _mm256_storeu_pd(col_p.add(28), _mm256_fmadd_pd(sc, v7, c7));
            }
        }
    }

    // 3. Two-sided symmetric update on lower diagonal block B[i1..i1+32, i1..i1+32].
    // `v[32..36]` and `w_vec[32..36]` stay zero so 4-wide loads/updates need no scalar tails.
    let pp = p_vec.as_mut_ptr();
    for j in 0..32 {
        let col_len = 32 - j;
        let col_p = unsafe { ab_ptr.add((i1 + j) * ld_ab) };
        let vj = v[j];
        let vj_v = _mm256_set1_pd(vj);
        let mut pj_v = _mm256_setzero_pd();
        let mut pj = unsafe { (*col_p).mul_add(vj, *pp.add(j)) };
        let mut t = 1usize;
        while t < col_len {
            unsafe {
                let a_v = _mm256_loadu_pd(col_p.add(t));
                let vv = _mm256_loadu_pd(vp.add(j + t));
                let pv = _mm256_loadu_pd(pp.add(j + t));
                pj_v = _mm256_fmadd_pd(a_v, vv, pj_v);
                _mm256_storeu_pd(pp.add(j + t), _mm256_fmadd_pd(a_v, vj_v, pv));
            }
            t += 4;
        }
        pj += unsafe { hsum256_pd(pj_v) };
        unsafe {
            *pp.add(j) = pj;
        }
    }

    let tau_v = _mm256_set1_pd(tau);
    unsafe {
        let p0 = _mm256_mul_pd(tau_v, _mm256_loadu_pd(pp));
        let p1 = _mm256_mul_pd(tau_v, _mm256_loadu_pd(pp.add(4)));
        let p2 = _mm256_mul_pd(tau_v, _mm256_loadu_pd(pp.add(8)));
        let p3 = _mm256_mul_pd(tau_v, _mm256_loadu_pd(pp.add(12)));
        let p4 = _mm256_mul_pd(tau_v, _mm256_loadu_pd(pp.add(16)));
        let p5 = _mm256_mul_pd(tau_v, _mm256_loadu_pd(pp.add(20)));
        let p6 = _mm256_mul_pd(tau_v, _mm256_loadu_pd(pp.add(24)));
        let p7 = _mm256_mul_pd(tau_v, _mm256_loadu_pd(pp.add(28)));

        let mut s0 = _mm256_mul_pd(p0, v0);
        let mut s1 = _mm256_mul_pd(p1, v1);
        s0 = _mm256_fmadd_pd(p2, v2, s0);
        s1 = _mm256_fmadd_pd(p3, v3, s1);
        s0 = _mm256_fmadd_pd(p4, v4, s0);
        s1 = _mm256_fmadd_pd(p5, v5, s1);
        s0 = _mm256_fmadd_pd(p6, v6, s0);
        s1 = _mm256_fmadd_pd(p7, v7, s1);
        let pv = hsum256_pd(_mm256_add_pd(s0, s1));
        let aw = _mm256_set1_pd(-0.5 * tau * pv);
        let wp = w_vec.as_mut_ptr();
        _mm256_storeu_pd(wp, _mm256_fmadd_pd(aw, v0, p0));
        _mm256_storeu_pd(wp.add(4), _mm256_fmadd_pd(aw, v1, p1));
        _mm256_storeu_pd(wp.add(8), _mm256_fmadd_pd(aw, v2, p2));
        _mm256_storeu_pd(wp.add(12), _mm256_fmadd_pd(aw, v3, p3));
        _mm256_storeu_pd(wp.add(16), _mm256_fmadd_pd(aw, v4, p4));
        _mm256_storeu_pd(wp.add(20), _mm256_fmadd_pd(aw, v5, p5));
        _mm256_storeu_pd(wp.add(24), _mm256_fmadd_pd(aw, v6, p6));
        _mm256_storeu_pd(wp.add(28), _mm256_fmadd_pd(aw, v7, p7));
    }

    let wp = w_vec.as_ptr();
    for j in 0..32 {
        let col_len = 32 - j;
        let col_p = unsafe { ab_ptr.add((i1 + j) * ld_ab) };
        let neg_wj = -w_vec[j];
        let neg_vj = -v[j];
        let nwj_v = _mm256_set1_pd(neg_wj);
        let nvj_v = _mm256_set1_pd(neg_vj);
        let mut t = 0usize;
        while t < col_len {
            unsafe {
                let cur = _mm256_loadu_pd(col_p.add(t));
                let vv = _mm256_loadu_pd(vp.add(j + t));
                let wv = _mm256_loadu_pd(wp.add(j + t));
                let res = _mm256_fmadd_pd(nvj_v, wv, _mm256_fmadd_pd(nwj_v, vv, cur));
                _mm256_storeu_pd(col_p.add(t), res);
            }
            t += 4;
        }
    }

    // 4. Right Householder update on next bulge block B[i2..i3, i1..i2].
    if i2 < n {
        let i3 = (i2 + 32).min(n);
        let rows = i3 - i2;
        if rows == 32 {
            let mut y0 = _mm256_setzero_pd();
            let mut y1 = _mm256_setzero_pd();
            let mut y2 = _mm256_setzero_pd();
            let mut y3 = _mm256_setzero_pd();
            let mut y4 = _mm256_setzero_pd();
            let mut y5 = _mm256_setzero_pd();
            let mut y6 = _mm256_setzero_pd();
            let mut y7 = _mm256_setzero_pd();
            for j in 0..32 {
                let col_p = unsafe { ab_ptr.add((i1 + j) * ld_ab + (32 - j)) };
                let vj = _mm256_set1_pd(v[j]);
                unsafe {
                    y0 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(col_p), y0);
                    y1 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(col_p.add(4)), y1);
                    y2 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(col_p.add(8)), y2);
                    y3 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(col_p.add(12)), y3);
                    y4 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(col_p.add(16)), y4);
                    y5 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(col_p.add(20)), y5);
                    y6 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(col_p.add(24)), y6);
                    y7 = _mm256_fmadd_pd(vj, _mm256_loadu_pd(col_p.add(28)), y7);
                }
            }
            for j in 0..32 {
                let col_p = unsafe { ab_ptr.add((i1 + j) * ld_ab + (32 - j)) };
                let ntv = _mm256_set1_pd(-tau * v[j]);
                unsafe {
                    _mm256_storeu_pd(col_p, _mm256_fmadd_pd(ntv, y0, _mm256_loadu_pd(col_p)));
                    _mm256_storeu_pd(
                        col_p.add(4),
                        _mm256_fmadd_pd(ntv, y1, _mm256_loadu_pd(col_p.add(4))),
                    );
                    _mm256_storeu_pd(
                        col_p.add(8),
                        _mm256_fmadd_pd(ntv, y2, _mm256_loadu_pd(col_p.add(8))),
                    );
                    _mm256_storeu_pd(
                        col_p.add(12),
                        _mm256_fmadd_pd(ntv, y3, _mm256_loadu_pd(col_p.add(12))),
                    );
                    _mm256_storeu_pd(
                        col_p.add(16),
                        _mm256_fmadd_pd(ntv, y4, _mm256_loadu_pd(col_p.add(16))),
                    );
                    _mm256_storeu_pd(
                        col_p.add(20),
                        _mm256_fmadd_pd(ntv, y5, _mm256_loadu_pd(col_p.add(20))),
                    );
                    _mm256_storeu_pd(
                        col_p.add(24),
                        _mm256_fmadd_pd(ntv, y6, _mm256_loadu_pd(col_p.add(24))),
                    );
                    _mm256_storeu_pd(
                        col_p.add(28),
                        _mm256_fmadd_pd(ntv, y7, _mm256_loadu_pd(col_p.add(28))),
                    );
                }
            }
        } else {
            let mut y_vec = [0.0f64; 32];
            for j in 0..32 {
                let col_p = unsafe { ab_ptr.add((i1 + j) * ld_ab + (32 - j)) };
                let vj = v[j];
                let vj_v = _mm256_set1_pd(vj);
                let mut r = 0usize;
                while r + 4 <= rows {
                    unsafe {
                        let yv = _mm256_loadu_pd(y_vec.as_ptr().add(r));
                        let cv = _mm256_loadu_pd(col_p.add(r));
                        _mm256_storeu_pd(y_vec.as_mut_ptr().add(r), _mm256_fmadd_pd(vj_v, cv, yv));
                    }
                    r += 4;
                }
                while r < rows {
                    y_vec[r] = vj.mul_add(unsafe { *col_p.add(r) }, y_vec[r]);
                    r += 1;
                }
            }
            for j in 0..32 {
                let col_p = unsafe { ab_ptr.add((i1 + j) * ld_ab + (32 - j)) };
                let neg_tv = -tau * v[j];
                let ntv_v = _mm256_set1_pd(neg_tv);
                let mut r = 0usize;
                while r + 4 <= rows {
                    unsafe {
                        let yv = _mm256_loadu_pd(y_vec.as_ptr().add(r));
                        let cv = _mm256_loadu_pd(col_p.add(r));
                        _mm256_storeu_pd(col_p.add(r), _mm256_fmadd_pd(ntv_v, yv, cv));
                    }
                    r += 4;
                }
                while r < rows {
                    unsafe {
                        *col_p.add(r) = neg_tv.mul_add(y_vec[r], *col_p.add(r));
                    }
                    r += 1;
                }
            }
        }
    }
}

/// Core inner step of `sb2st` bulge-chasing in `f32` with `f64` Householder scalar norm/tau.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn sb2st_step_f32(
    ab_ptr: *mut f32,
    ld_ab: usize,
    n: usize,
    b: usize,
    k: usize,
    s: usize,
    d_out: *mut f64,
    e_out: *mut f64,
    v_dst_ptr: *mut f32,
    tau_dst_ptr: *mut f64,
    record_vecs: bool,
) {
    let i1 = k + 1 + s * b;
    if i1 >= n {
        return;
    }
    if s == 0 {
        unsafe {
            *d_out.add(k) = (*ab_ptr.add(k * ld_ab)) as f64;
        }
    }
    let i2 = (i1 + b).min(n);
    let len = i2 - i1;
    if len <= 1 {
        if s == 0 && i1 < n {
            unsafe {
                *e_out.add(k) = (*ab_ptr.add(k * ld_ab + 1)) as f64;
            }
        }
        return;
    }

    let col_elim = if s == 0 { k } else { i1 - b };
    let elim_off = i1 - col_elim;

    let mut v = [0.0f32; TWO_STAGE_BAND];
    let mut p_vec = [0.0f32; TWO_STAGE_BAND];
    let mut w_vec = [0.0f32; TWO_STAGE_BAND];
    let mut y_vec = [0.0f32; TWO_STAGE_BAND];

    let elim_col =
        unsafe { core::slice::from_raw_parts_mut(ab_ptr.add(col_elim * ld_ab + elim_off), len) };
    let mut max_abs = 0.0f64;
    for &x in elim_col.iter() {
        let a = (x as f64).abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let tau64 = if max_abs == 0.0 {
        if s == 0 {
            unsafe { *e_out.add(k) = 0.0 };
        }
        0.0
    } else {
        let inv_max = 1.0 / max_abs;
        let mut tail_sq = 0.0f64;
        for &x in &elim_col[1..] {
            let xs = (x as f64) * inv_max;
            tail_sq = xs.mul_add(xs, tail_sq);
        }
        let alpha = elim_col[0] as f64;
        if tail_sq == 0.0 {
            if s == 0 {
                unsafe { *e_out.add(k) = alpha };
            }
            0.0
        } else {
            let alpha_s = alpha * inv_max;
            let norm = max_abs * (alpha_s * alpha_s + tail_sq).sqrt();
            let beta = if alpha >= 0.0 { -norm } else { norm };
            let tau_val = (beta - alpha) / beta;
            let inv_denom = 1.0 / (alpha - beta);
            elim_col[0] = beta as f32;
            v[0] = 1.0f32;
            for r in 1..len {
                v[r] = ((elim_col[r] as f64) * inv_denom) as f32;
                elim_col[r] = 0.0f32;
            }
            if s == 0 {
                unsafe { *e_out.add(k) = beta };
            }
            tau_val
        }
    };

    if tau64 == 0.0 {
        return;
    }

    if record_vecs {
        unsafe {
            *tau_dst_ptr = tau64;
            let v_dst = core::slice::from_raw_parts_mut(v_dst_ptr, len);
            v_dst.copy_from_slice(&v[..len]);
        }
    }

    let tau = tau64 as f32;

    if s >= 1 {
        for c in (col_elim + 1)..i1 {
            let off = i1 - c;
            let col = unsafe { core::slice::from_raw_parts_mut(ab_ptr.add(c * ld_ab + off), len) };
            let mut dot = 0.0f32;
            for r in 0..len {
                dot = v[r].mul_add(col[r], dot);
            }
            let scale = -tau * dot;
            for r in 0..len {
                col[r] = scale.mul_add(v[r], col[r]);
            }
        }
    }

    for j in 0..len {
        let col_len = len - j;
        let col = unsafe { core::slice::from_raw_parts(ab_ptr.add((i1 + j) * ld_ab), col_len) };
        let vj = v[j];
        let mut pj = col[0].mul_add(vj, p_vec[j]);
        for t in 1..col_len {
            let a_val = col[t];
            pj = a_val.mul_add(v[j + t], pj);
            p_vec[j + t] = a_val.mul_add(vj, p_vec[j + t]);
        }
        p_vec[j] = pj;
    }
    let mut pv = 0.0f32;
    for r in 0..len {
        let pr = tau * p_vec[r];
        p_vec[r] = pr;
        pv = pr.mul_add(v[r], pv);
    }
    let alpha_w = -0.5f32 * tau * pv;
    for r in 0..len {
        w_vec[r] = alpha_w.mul_add(v[r], p_vec[r]);
    }
    for j in 0..len {
        let col_len = len - j;
        let col = unsafe { core::slice::from_raw_parts_mut(ab_ptr.add((i1 + j) * ld_ab), col_len) };
        let neg_wj = -w_vec[j];
        let neg_vj = -v[j];
        for t in 0..col_len {
            let cur = col[t];
            col[t] = neg_vj.mul_add(w_vec[j + t], neg_wj.mul_add(v[j + t], cur));
        }
    }

    if i2 < n {
        let i3 = (i2 + b).min(n);
        let rows = i3 - i2;
        for j in 0..len {
            let c = i1 + j;
            let off = i2 - c;
            let col = unsafe { core::slice::from_raw_parts(ab_ptr.add(c * ld_ab + off), rows) };
            let vj = v[j];
            for r in 0..rows {
                y_vec[r] = vj.mul_add(col[r], y_vec[r]);
            }
        }
        for j in 0..len {
            let c = i1 + j;
            let off = i2 - c;
            let col = unsafe { core::slice::from_raw_parts_mut(ab_ptr.add(c * ld_ab + off), rows) };
            let neg_tv = -tau * v[j];
            for r in 0..rows {
                col[r] = neg_tv.mul_add(y_vec[r], col[r]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn sb2st_step_f32_avx2(
    ab_ptr: *mut f32,
    ld_ab: usize,
    n: usize,
    b: usize,
    k: usize,
    s: usize,
    d_out: *mut f64,
    e_out: *mut f64,
    v_dst_ptr: *mut f32,
    tau_dst_ptr: *mut f64,
    record_vecs: bool,
) {
    use core::arch::x86_64::*;

    let i1 = k + 1 + s * b;
    if i1 >= n {
        return;
    }
    let i2 = (i1 + b).min(n);
    let len = i2 - i1;
    if len != TWO_STAGE_BAND || b != TWO_STAGE_BAND {
        unsafe {
            sb2st_step_f32(
                ab_ptr,
                ld_ab,
                n,
                b,
                k,
                s,
                d_out,
                e_out,
                v_dst_ptr,
                tau_dst_ptr,
                record_vecs,
            );
        }
        return;
    }
    if s == 0 {
        unsafe {
            *d_out.add(k) = (*ab_ptr.add(k * ld_ab)) as f64;
        }
    }

    let col_elim = if s == 0 { k } else { i1 - 32 };
    let elim_off = i1 - col_elim;
    let elim_ptr = unsafe { ab_ptr.add(col_elim * ld_ab + elim_off) };

    let mut v = [0.0f32; 40];
    let mut p_vec = [0.0f32; 40];
    let mut w_vec = [0.0f32; 40];

    // 1. Householder reflector (f64 scalar norm/tau, AVX2 vector scale & clear).
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let (e0, e1, e2, e3) = unsafe {
        (
            _mm256_loadu_ps(elim_ptr),
            _mm256_loadu_ps(elim_ptr.add(8)),
            _mm256_loadu_ps(elim_ptr.add(16)),
            _mm256_loadu_ps(elim_ptr.add(24)),
        )
    };
    let m01 = _mm256_max_ps(
        _mm256_andnot_ps(sign_mask, e0),
        _mm256_andnot_ps(sign_mask, e1),
    );
    let m23 = _mm256_max_ps(
        _mm256_andnot_ps(sign_mask, e2),
        _mm256_andnot_ps(sign_mask, e3),
    );
    let m_all = _mm256_max_ps(m01, m23);
    let m_hi = _mm256_extractf128_ps::<1>(m_all);
    let m_lo = _mm256_castps256_ps128(m_all);
    let m4 = _mm_max_ps(m_lo, m_hi);
    let m2 = _mm_max_ps(m4, _mm_movehdup_ps(m4));
    let m1 = _mm_max_ss(m2, _mm_movehl_ps(m2, m2));
    let max_abs = _mm_cvtss_f32(m1) as f64;

    let tau64 = if max_abs == 0.0 {
        if s == 0 {
            unsafe { *e_out.add(k) = 0.0 };
        }
        0.0
    } else {
        let inv_max = 1.0 / max_abs;
        let inv_f = _mm256_set1_ps(inv_max as f32);
        let s0 = _mm256_mul_ps(e0, inv_f);
        let s1 = _mm256_mul_ps(e1, inv_f);
        let s2 = _mm256_mul_ps(e2, inv_f);
        let s3 = _mm256_mul_ps(e3, inv_f);
        let sq0 = _mm256_fmadd_ps(s2, s2, _mm256_mul_ps(s0, s0));
        let sq1 = _mm256_fmadd_ps(s3, s3, _mm256_mul_ps(s1, s1));
        let total_sq = unsafe { hsum256_ps(_mm256_add_ps(sq0, sq1)) } as f64;
        let alpha = unsafe { *elim_ptr } as f64;
        let alpha_s = alpha * inv_max;
        let tail_sq = (total_sq - alpha_s * alpha_s).max(0.0);
        if tail_sq <= 1e-30 {
            // Recompute exact f64 tail_sq only when near-zero to avoid cancellation.
            let mut exact_tail = 0.0f64;
            for r in 1..32 {
                let xs = (unsafe { *elim_ptr.add(r) } as f64) * inv_max;
                exact_tail = xs.mul_add(xs, exact_tail);
            }
            if exact_tail == 0.0 {
                if s == 0 {
                    unsafe { *e_out.add(k) = alpha };
                }
                0.0
            } else {
                let norm = max_abs * (alpha_s * alpha_s + exact_tail).sqrt();
                let beta = if alpha >= 0.0 { -norm } else { norm };
                let tau_val = (beta - alpha) / beta;
                let inv_denom = (1.0 / (alpha - beta)) as f32;
                let id_v = _mm256_set1_ps(inv_denom);
                let z_v = _mm256_setzero_ps();
                unsafe {
                    _mm256_storeu_ps(v.as_mut_ptr(), _mm256_mul_ps(e0, id_v));
                    _mm256_storeu_ps(v.as_mut_ptr().add(8), _mm256_mul_ps(e1, id_v));
                    _mm256_storeu_ps(v.as_mut_ptr().add(16), _mm256_mul_ps(e2, id_v));
                    _mm256_storeu_ps(v.as_mut_ptr().add(24), _mm256_mul_ps(e3, id_v));
                    _mm256_storeu_ps(elim_ptr, z_v);
                    _mm256_storeu_ps(elim_ptr.add(8), z_v);
                    _mm256_storeu_ps(elim_ptr.add(16), z_v);
                    _mm256_storeu_ps(elim_ptr.add(24), z_v);
                    *elim_ptr = beta as f32;
                    v[0] = 1.0f32;
                    if s == 0 {
                        *e_out.add(k) = beta;
                    }
                }
                tau_val
            }
        } else {
            let norm = max_abs * (alpha_s * alpha_s + tail_sq).sqrt();
            let beta = if alpha >= 0.0 { -norm } else { norm };
            let tau_val = (beta - alpha) / beta;
            let inv_denom = (1.0 / (alpha - beta)) as f32;
            let id_v = _mm256_set1_ps(inv_denom);
            let z_v = _mm256_setzero_ps();
            unsafe {
                _mm256_storeu_ps(v.as_mut_ptr(), _mm256_mul_ps(e0, id_v));
                _mm256_storeu_ps(v.as_mut_ptr().add(8), _mm256_mul_ps(e1, id_v));
                _mm256_storeu_ps(v.as_mut_ptr().add(16), _mm256_mul_ps(e2, id_v));
                _mm256_storeu_ps(v.as_mut_ptr().add(24), _mm256_mul_ps(e3, id_v));
                _mm256_storeu_ps(elim_ptr, z_v);
                _mm256_storeu_ps(elim_ptr.add(8), z_v);
                _mm256_storeu_ps(elim_ptr.add(16), z_v);
                _mm256_storeu_ps(elim_ptr.add(24), z_v);
                *elim_ptr = beta as f32;
                v[0] = 1.0f32;
                if s == 0 {
                    *e_out.add(k) = beta;
                }
            }
            tau_val
        }
    };

    if tau64 == 0.0 {
        return;
    }

    let vp = v.as_ptr();
    let v0 = unsafe { _mm256_loadu_ps(vp) };
    let v1 = unsafe { _mm256_loadu_ps(vp.add(8)) };
    let v2 = unsafe { _mm256_loadu_ps(vp.add(16)) };
    let v3 = unsafe { _mm256_loadu_ps(vp.add(24)) };

    if record_vecs {
        unsafe {
            *tau_dst_ptr = tau64;
            _mm256_storeu_ps(v_dst_ptr, v0);
            _mm256_storeu_ps(v_dst_ptr.add(8), v1);
            _mm256_storeu_ps(v_dst_ptr.add(16), v2);
            _mm256_storeu_ps(v_dst_ptr.add(24), v3);
        }
    }

    let tau = tau64 as f32;

    // 2. Left Householder update on remaining bulge columns `col_elim + 1 .. i1` (2-way unrolled).
    if s >= 1 {
        let mut c = col_elim + 1;
        while c + 2 <= i1 {
            unsafe {
                let pa = ab_ptr.add(c * ld_ab + (i1 - c));
                let pb = ab_ptr.add((c + 1) * ld_ab + (i1 - (c + 1)));
                let a0 = _mm256_loadu_ps(pa);
                let a1 = _mm256_loadu_ps(pa.add(8));
                let a2 = _mm256_loadu_ps(pa.add(16));
                let a3 = _mm256_loadu_ps(pa.add(24));
                let b0 = _mm256_loadu_ps(pb);
                let b1 = _mm256_loadu_ps(pb.add(8));
                let b2 = _mm256_loadu_ps(pb.add(16));
                let b3 = _mm256_loadu_ps(pb.add(24));
                let da0 = _mm256_fmadd_ps(v2, a2, _mm256_mul_ps(v0, a0));
                let da1 = _mm256_fmadd_ps(v3, a3, _mm256_mul_ps(v1, a1));
                let db0 = _mm256_fmadd_ps(v2, b2, _mm256_mul_ps(v0, b0));
                let db1 = _mm256_fmadd_ps(v3, b3, _mm256_mul_ps(v1, b1));
                let sca = _mm256_set1_ps(-tau * hsum256_ps(_mm256_add_ps(da0, da1)));
                let scb = _mm256_set1_ps(-tau * hsum256_ps(_mm256_add_ps(db0, db1)));
                _mm256_storeu_ps(pa, _mm256_fmadd_ps(sca, v0, a0));
                _mm256_storeu_ps(pa.add(8), _mm256_fmadd_ps(sca, v1, a1));
                _mm256_storeu_ps(pa.add(16), _mm256_fmadd_ps(sca, v2, a2));
                _mm256_storeu_ps(pa.add(24), _mm256_fmadd_ps(sca, v3, a3));
                _mm256_storeu_ps(pb, _mm256_fmadd_ps(scb, v0, b0));
                _mm256_storeu_ps(pb.add(8), _mm256_fmadd_ps(scb, v1, b1));
                _mm256_storeu_ps(pb.add(16), _mm256_fmadd_ps(scb, v2, b2));
                _mm256_storeu_ps(pb.add(24), _mm256_fmadd_ps(scb, v3, b3));
            }
            c += 2;
        }
        if c < i1 {
            let col_p = unsafe { ab_ptr.add(c * ld_ab + (i1 - c)) };
            unsafe {
                let c0 = _mm256_loadu_ps(col_p);
                let c1 = _mm256_loadu_ps(col_p.add(8));
                let c2 = _mm256_loadu_ps(col_p.add(16));
                let c3 = _mm256_loadu_ps(col_p.add(24));
                let d0 = _mm256_fmadd_ps(v2, c2, _mm256_mul_ps(v0, c0));
                let d1 = _mm256_fmadd_ps(v3, c3, _mm256_mul_ps(v1, c1));
                let dot = hsum256_ps(_mm256_add_ps(d0, d1));
                let sc = _mm256_set1_ps(-tau * dot);
                _mm256_storeu_ps(col_p, _mm256_fmadd_ps(sc, v0, c0));
                _mm256_storeu_ps(col_p.add(8), _mm256_fmadd_ps(sc, v1, c1));
                _mm256_storeu_ps(col_p.add(16), _mm256_fmadd_ps(sc, v2, c2));
                _mm256_storeu_ps(col_p.add(24), _mm256_fmadd_ps(sc, v3, c3));
            }
        }
    }

    // 3. Two-sided symmetric update on lower diagonal block B[i1..i1+32, i1..i1+32].
    // Keep `p0..p3`, `v0..v3`, and `w0..w3` completely resident in YMM registers to eliminate
    // overlapping stack store-forwarding stalls on `p_vec`.
    // Note: `i1 = k + 1 + s * 32 >= 1` and `ld_ab = 64`, so `col_p.sub(r0)` (`r0 <= 7`) is
    // always strictly inside `ab` and exclusively owned by this thread.
    static MASK_GT: [[i32; 8]; 8] = [
        [0, -1, -1, -1, -1, -1, -1, -1],
        [0, 0, -1, -1, -1, -1, -1, -1],
        [0, 0, 0, -1, -1, -1, -1, -1],
        [0, 0, 0, 0, -1, -1, -1, -1],
        [0, 0, 0, 0, 0, -1, -1, -1],
        [0, 0, 0, 0, 0, 0, -1, -1],
        [0, 0, 0, 0, 0, 0, 0, -1],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ];
    static MASK_GE: [[i32; 8]; 8] = [
        [-1, -1, -1, -1, -1, -1, -1, -1],
        [0, -1, -1, -1, -1, -1, -1, -1],
        [0, 0, -1, -1, -1, -1, -1, -1],
        [0, 0, 0, -1, -1, -1, -1, -1],
        [0, 0, 0, 0, -1, -1, -1, -1],
        [0, 0, 0, 0, 0, -1, -1, -1],
        [0, 0, 0, 0, 0, 0, -1, -1],
        [0, 0, 0, 0, 0, 0, 0, -1],
    ];

    let mut p0 = _mm256_setzero_ps();
    let mut p1 = _mm256_setzero_ps();
    let mut p2 = _mm256_setzero_ps();
    let mut p3 = _mm256_setzero_ps();
    let pp = p_vec.as_mut_ptr();
    unsafe {
        for j in 0..8usize {
            let col_p = ab_ptr.add((i1 + j) * ld_ab);
            let vj = *vp.add(j);
            let vj_v = _mm256_set1_ps(vj);
            let m = _mm256_castsi256_ps(_mm256_loadu_si256(MASK_GT[j].as_ptr() as *const __m256i));
            let a0 = _mm256_and_ps(_mm256_loadu_ps(col_p.sub(j)), m);
            let a1 = _mm256_loadu_ps(col_p.add(8 - j));
            let a2 = _mm256_loadu_ps(col_p.add(16 - j));
            let a3 = _mm256_loadu_ps(col_p.add(24 - j));
            p0 = _mm256_fmadd_ps(a0, vj_v, p0);
            p1 = _mm256_fmadd_ps(a1, vj_v, p1);
            p2 = _mm256_fmadd_ps(a2, vj_v, p2);
            p3 = _mm256_fmadd_ps(a3, vj_v, p3);
            let d0 = _mm256_fmadd_ps(a2, v2, _mm256_mul_ps(a0, v0));
            let d1 = _mm256_fmadd_ps(a3, v3, _mm256_mul_ps(a1, v1));
            *pp.add(j) = (*col_p).mul_add(vj, hsum256_ps(_mm256_add_ps(d0, d1)));
        }
        for j in 8..16usize {
            let r0 = j - 8;
            let col_p = ab_ptr.add((i1 + j) * ld_ab);
            let vj = *vp.add(j);
            let vj_v = _mm256_set1_ps(vj);
            let m = _mm256_castsi256_ps(_mm256_loadu_si256(MASK_GT[r0].as_ptr() as *const __m256i));
            let a1 = _mm256_and_ps(_mm256_loadu_ps(col_p.sub(r0)), m);
            let a2 = _mm256_loadu_ps(col_p.add(16 - j));
            let a3 = _mm256_loadu_ps(col_p.add(24 - j));
            p1 = _mm256_fmadd_ps(a1, vj_v, p1);
            p2 = _mm256_fmadd_ps(a2, vj_v, p2);
            p3 = _mm256_fmadd_ps(a3, vj_v, p3);
            let d0 = _mm256_fmadd_ps(a3, v3, _mm256_mul_ps(a1, v1));
            let d1 = _mm256_mul_ps(a2, v2);
            *pp.add(j) = (*col_p).mul_add(vj, hsum256_ps(_mm256_add_ps(d0, d1)));
        }
        for j in 16..24usize {
            let r0 = j - 16;
            let col_p = ab_ptr.add((i1 + j) * ld_ab);
            let vj = *vp.add(j);
            let vj_v = _mm256_set1_ps(vj);
            let m = _mm256_castsi256_ps(_mm256_loadu_si256(MASK_GT[r0].as_ptr() as *const __m256i));
            let a2 = _mm256_and_ps(_mm256_loadu_ps(col_p.sub(r0)), m);
            let a3 = _mm256_loadu_ps(col_p.add(24 - j));
            p2 = _mm256_fmadd_ps(a2, vj_v, p2);
            p3 = _mm256_fmadd_ps(a3, vj_v, p3);
            let d0 = _mm256_fmadd_ps(a3, v3, _mm256_mul_ps(a2, v2));
            *pp.add(j) = (*col_p).mul_add(vj, hsum256_ps(d0));
        }
        for j in 24..31usize {
            let r0 = j - 24;
            let col_p = ab_ptr.add((i1 + j) * ld_ab);
            let vj = *vp.add(j);
            let vj_v = _mm256_set1_ps(vj);
            let m = _mm256_castsi256_ps(_mm256_loadu_si256(MASK_GT[r0].as_ptr() as *const __m256i));
            let a3 = _mm256_and_ps(_mm256_loadu_ps(col_p.sub(r0)), m);
            p3 = _mm256_fmadd_ps(a3, vj_v, p3);
            *pp.add(j) = (*col_p).mul_add(vj, hsum256_ps(_mm256_mul_ps(a3, v3)));
        }
        {
            let col_p = ab_ptr.add((i1 + 31) * ld_ab);
            *pp.add(31) = (*col_p) * (*vp.add(31));
        }
    }

    let tau_v = _mm256_set1_ps(tau);
    let (w0, w1, w2, w3) = unsafe {
        let p0 = _mm256_mul_ps(tau_v, _mm256_add_ps(p0, _mm256_loadu_ps(pp)));
        let p1 = _mm256_mul_ps(tau_v, _mm256_add_ps(p1, _mm256_loadu_ps(pp.add(8))));
        let p2 = _mm256_mul_ps(tau_v, _mm256_add_ps(p2, _mm256_loadu_ps(pp.add(16))));
        let p3 = _mm256_mul_ps(tau_v, _mm256_add_ps(p3, _mm256_loadu_ps(pp.add(24))));
        let s0 = _mm256_fmadd_ps(p2, v2, _mm256_mul_ps(p0, v0));
        let s1 = _mm256_fmadd_ps(p3, v3, _mm256_mul_ps(p1, v1));
        let pv = hsum256_ps(_mm256_add_ps(s0, s1));
        let aw = _mm256_set1_ps(-0.5f32 * tau * pv);
        let w0 = _mm256_fmadd_ps(aw, v0, p0);
        let w1 = _mm256_fmadd_ps(aw, v1, p1);
        let w2 = _mm256_fmadd_ps(aw, v2, p2);
        let w3 = _mm256_fmadd_ps(aw, v3, p3);
        let wp = w_vec.as_mut_ptr();
        _mm256_storeu_ps(wp, w0);
        _mm256_storeu_ps(wp.add(8), w1);
        _mm256_storeu_ps(wp.add(16), w2);
        _mm256_storeu_ps(wp.add(24), w3);
        (w0, w1, w2, w3)
    };

    let wp = w_vec.as_ptr();
    unsafe {
        for j in 0..8usize {
            let col_p = ab_ptr.add((i1 + j) * ld_ab);
            let nwj_v = _mm256_set1_ps(-*wp.add(j));
            let nvj_v = _mm256_set1_ps(-*vp.add(j));
            let m = _mm256_castsi256_ps(_mm256_loadu_si256(MASK_GE[j].as_ptr() as *const __m256i));
            let p_self = col_p.sub(j);
            let c0 = _mm256_loadu_ps(p_self);
            let u0 = _mm256_fmadd_ps(nvj_v, w0, _mm256_fmadd_ps(nwj_v, v0, c0));
            _mm256_storeu_ps(p_self, _mm256_blendv_ps(c0, u0, m));
            let p_1 = col_p.add(8 - j);
            _mm256_storeu_ps(
                p_1,
                _mm256_fmadd_ps(nvj_v, w1, _mm256_fmadd_ps(nwj_v, v1, _mm256_loadu_ps(p_1))),
            );
            let p_2 = col_p.add(16 - j);
            _mm256_storeu_ps(
                p_2,
                _mm256_fmadd_ps(nvj_v, w2, _mm256_fmadd_ps(nwj_v, v2, _mm256_loadu_ps(p_2))),
            );
            let p_3 = col_p.add(24 - j);
            _mm256_storeu_ps(
                p_3,
                _mm256_fmadd_ps(nvj_v, w3, _mm256_fmadd_ps(nwj_v, v3, _mm256_loadu_ps(p_3))),
            );
        }
        for j in 8..16usize {
            let r0 = j - 8;
            let col_p = ab_ptr.add((i1 + j) * ld_ab);
            let nwj_v = _mm256_set1_ps(-*wp.add(j));
            let nvj_v = _mm256_set1_ps(-*vp.add(j));
            let m = _mm256_castsi256_ps(_mm256_loadu_si256(MASK_GE[r0].as_ptr() as *const __m256i));
            let p_self = col_p.sub(r0);
            let c1 = _mm256_loadu_ps(p_self);
            let u1 = _mm256_fmadd_ps(nvj_v, w1, _mm256_fmadd_ps(nwj_v, v1, c1));
            _mm256_storeu_ps(p_self, _mm256_blendv_ps(c1, u1, m));
            let p_2 = col_p.add(16 - j);
            _mm256_storeu_ps(
                p_2,
                _mm256_fmadd_ps(nvj_v, w2, _mm256_fmadd_ps(nwj_v, v2, _mm256_loadu_ps(p_2))),
            );
            let p_3 = col_p.add(24 - j);
            _mm256_storeu_ps(
                p_3,
                _mm256_fmadd_ps(nvj_v, w3, _mm256_fmadd_ps(nwj_v, v3, _mm256_loadu_ps(p_3))),
            );
        }
        for j in 16..24usize {
            let r0 = j - 16;
            let col_p = ab_ptr.add((i1 + j) * ld_ab);
            let nwj_v = _mm256_set1_ps(-*wp.add(j));
            let nvj_v = _mm256_set1_ps(-*vp.add(j));
            let m = _mm256_castsi256_ps(_mm256_loadu_si256(MASK_GE[r0].as_ptr() as *const __m256i));
            let p_self = col_p.sub(r0);
            let c2 = _mm256_loadu_ps(p_self);
            let u2 = _mm256_fmadd_ps(nvj_v, w2, _mm256_fmadd_ps(nwj_v, v2, c2));
            _mm256_storeu_ps(p_self, _mm256_blendv_ps(c2, u2, m));
            let p_3 = col_p.add(24 - j);
            _mm256_storeu_ps(
                p_3,
                _mm256_fmadd_ps(nvj_v, w3, _mm256_fmadd_ps(nwj_v, v3, _mm256_loadu_ps(p_3))),
            );
        }
        for j in 24..32usize {
            let r0 = j - 24;
            let col_p = ab_ptr.add((i1 + j) * ld_ab);
            let nwj_v = _mm256_set1_ps(-*wp.add(j));
            let nvj_v = _mm256_set1_ps(-*vp.add(j));
            let m = _mm256_castsi256_ps(_mm256_loadu_si256(MASK_GE[r0].as_ptr() as *const __m256i));
            let p_self = col_p.sub(r0);
            let c3 = _mm256_loadu_ps(p_self);
            let u3 = _mm256_fmadd_ps(nvj_v, w3, _mm256_fmadd_ps(nwj_v, v3, c3));
            _mm256_storeu_ps(p_self, _mm256_blendv_ps(c3, u3, m));
        }
    }

    // 4. Right Householder update on next bulge block B[i2..i3, i1..i2].
    if i2 < n {
        let i3 = (i2 + 32).min(n);
        let rows = i3 - i2;
        if rows == 32 {
            let mut y0a = _mm256_setzero_ps();
            let mut y1a = _mm256_setzero_ps();
            let mut y2a = _mm256_setzero_ps();
            let mut y3a = _mm256_setzero_ps();
            let mut y0b = _mm256_setzero_ps();
            let mut y1b = _mm256_setzero_ps();
            let mut y2b = _mm256_setzero_ps();
            let mut y3b = _mm256_setzero_ps();
            let mut j = 0usize;
            while j < 32 {
                unsafe {
                    let col_a = ab_ptr.add((i1 + j) * ld_ab + (32 - j));
                    let col_b = ab_ptr.add((i1 + j + 1) * ld_ab + (31 - j));
                    let vja = _mm256_set1_ps(*vp.add(j));
                    let vjb = _mm256_set1_ps(*vp.add(j + 1));
                    y0a = _mm256_fmadd_ps(vja, _mm256_loadu_ps(col_a), y0a);
                    y1a = _mm256_fmadd_ps(vja, _mm256_loadu_ps(col_a.add(8)), y1a);
                    y2a = _mm256_fmadd_ps(vja, _mm256_loadu_ps(col_a.add(16)), y2a);
                    y3a = _mm256_fmadd_ps(vja, _mm256_loadu_ps(col_a.add(24)), y3a);
                    y0b = _mm256_fmadd_ps(vjb, _mm256_loadu_ps(col_b), y0b);
                    y1b = _mm256_fmadd_ps(vjb, _mm256_loadu_ps(col_b.add(8)), y1b);
                    y2b = _mm256_fmadd_ps(vjb, _mm256_loadu_ps(col_b.add(16)), y2b);
                    y3b = _mm256_fmadd_ps(vjb, _mm256_loadu_ps(col_b.add(24)), y3b);
                }
                j += 2;
            }
            let y0 = _mm256_add_ps(y0a, y0b);
            let y1 = _mm256_add_ps(y1a, y1b);
            let y2 = _mm256_add_ps(y2a, y2b);
            let y3 = _mm256_add_ps(y3a, y3b);
            for j in 0..32 {
                let col_p = unsafe { ab_ptr.add((i1 + j) * ld_ab + (32 - j)) };
                let ntv = _mm256_set1_ps(-tau * unsafe { *vp.add(j) });
                unsafe {
                    _mm256_storeu_ps(col_p, _mm256_fmadd_ps(ntv, y0, _mm256_loadu_ps(col_p)));
                    _mm256_storeu_ps(
                        col_p.add(8),
                        _mm256_fmadd_ps(ntv, y1, _mm256_loadu_ps(col_p.add(8))),
                    );
                    _mm256_storeu_ps(
                        col_p.add(16),
                        _mm256_fmadd_ps(ntv, y2, _mm256_loadu_ps(col_p.add(16))),
                    );
                    _mm256_storeu_ps(
                        col_p.add(24),
                        _mm256_fmadd_ps(ntv, y3, _mm256_loadu_ps(col_p.add(24))),
                    );
                }
            }
        } else {
            let mut y_vec = [0.0f32; 32];
            for j in 0..32 {
                let col_p = unsafe { ab_ptr.add((i1 + j) * ld_ab + (32 - j)) };
                let vj = v[j];
                let vj_v = _mm256_set1_ps(vj);
                let mut r = 0usize;
                while r + 8 <= rows {
                    unsafe {
                        let yv = _mm256_loadu_ps(y_vec.as_ptr().add(r));
                        let cv = _mm256_loadu_ps(col_p.add(r));
                        _mm256_storeu_ps(y_vec.as_mut_ptr().add(r), _mm256_fmadd_ps(vj_v, cv, yv));
                    }
                    r += 8;
                }
                while r < rows {
                    y_vec[r] = vj.mul_add(unsafe { *col_p.add(r) }, y_vec[r]);
                    r += 1;
                }
            }
            for j in 0..32 {
                let col_p = unsafe { ab_ptr.add((i1 + j) * ld_ab + (32 - j)) };
                let neg_tv = -tau * v[j];
                let ntv_v = _mm256_set1_ps(neg_tv);
                let mut r = 0usize;
                while r + 8 <= rows {
                    unsafe {
                        let yv = _mm256_loadu_ps(y_vec.as_ptr().add(r));
                        let cv = _mm256_loadu_ps(col_p.add(r));
                        _mm256_storeu_ps(col_p.add(r), _mm256_fmadd_ps(ntv_v, yv, cv));
                    }
                    r += 8;
                }
                while r < rows {
                    unsafe {
                        *col_p.add(r) = neg_tv.mul_add(y_vec[r], *col_p.add(r));
                    }
                    r += 1;
                }
            }
        }
    }
}

/// Stage 2 CPU pipelined multi-threaded Householder bulge-chasing (`sb2st`):
/// reduces compact lower symmetric band `band_host` (`n x (b + 1)`) to tridiagonal `(d, e)` in
/// `f64`, optionally recording compact-WY wavefront blocks in native precision for GPU `ormsb`.
pub(crate) fn sb2st_cpu<F: Float + num_traits::Float>(
    band_host: &[F],
    n: usize,
    b: usize,
    compute_vecs: bool,
) -> (Vec<f64>, Vec<f64>, Option<BandBackTransform>) {
    let mut d = vec![0.0f64; n];
    let mut e = vec![0.0f64; n.saturating_sub(1)];
    if n <= 1 {
        if n == 1 {
            d[0] = num_traits::ToPrimitive::to_f64(&band_host[0]).unwrap();
        }
        return (d, e, None);
    }

    let ld_ab = 2 * b;
    let stride_in = b + 1;
    let bb = b * b;
    let is_f32 = size_of::<F>() == 4;
    let pool = stedc_pool();

    let sched = if compute_vecs {
        Some(Stage2Schedule::new(n, b))
    } else {
        None
    };

    let n_sweeps = n.saturating_sub(2);
    // For n <= 512 the band workspace (<= 128 KB f32 / 256 KB f64) stays L2-resident on one
    // core; pipelining across cores incurs MESI cache-line bouncing that outweighs the small
    // pipeline speedup at n / b <= 16.
    let max_threads = if n <= 512 {
        1
    } else {
        ((n / b) / 4).clamp(1, pool.n_workers.min(8))
    };
    let use_avx2 = {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };

    let progress: Vec<CachePaddedAtomic> = if max_threads > 1 {
        (0..n_sweeps)
            .map(|_| CachePaddedAtomic(AtomicUsize::new(0)))
            .collect()
    } else {
        Vec::new()
    };
    let d_ptr = d.as_mut_ptr() as usize;
    let e_ptr = e.as_mut_ptr() as usize;

    let tau_stride = sched.as_ref().map_or(0, |sc| sc.tau_stride);
    let mut tau_store = if sched.is_some() {
        vec![0.0f64; n_sweeps * tau_stride]
    } else {
        Vec::new()
    };
    let tau_base_ptr = tau_store.as_mut_ptr() as usize;
    let (bmap_ptr, p_s_max) = if let Some(ref sc) = sched {
        (sc.block_map.as_ptr() as usize, sc.s_max)
    } else {
        (0usize, 0usize)
    };

    let bt = if is_f32 {
        let mut ab = vec![0.0f32; n * ld_ab];
        for c in 0..n {
            let src = &band_host[c * stride_in..(c + 1) * stride_in];
            let dst = &mut ab[c * ld_ab..c * ld_ab + stride_in];
            for r in 0..stride_in {
                dst[r] = num_traits::ToPrimitive::to_f32(&src[r]).unwrap();
            }
        }
        let ab_ptr = ab.as_mut_ptr() as usize;

        let mut vt_data = if let Some(ref sc) = sched {
            vec![0.0f32; sc.total_blks * 2 * bb]
        } else {
            Vec::new()
        };
        let vt_base_ptr = vt_data.as_mut_ptr() as usize;

        let run_step = |k: usize, s: usize| {
            let (v_dst, tau_dst, rec) = if compute_vecs {
                let bi = unsafe { *(bmap_ptr as *const u32).add((k / b) * p_s_max + s) };
                if bi != u32::MAX {
                    let bi = bi as usize;
                    let t = k % b;
                    (
                        unsafe { (vt_base_ptr as *mut f32).add(bi * 2 * bb + t * b) },
                        unsafe { (tau_base_ptr as *mut f64).add(k * tau_stride + s) },
                        true,
                    )
                } else {
                    (core::ptr::null_mut(), core::ptr::null_mut(), false)
                }
            } else {
                (core::ptr::null_mut(), core::ptr::null_mut(), false)
            };
            unsafe {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    sb2st_step_f32_avx2(
                        ab_ptr as *mut f32,
                        ld_ab,
                        n,
                        b,
                        k,
                        s,
                        d_ptr as *mut f64,
                        e_ptr as *mut f64,
                        v_dst,
                        tau_dst,
                        rec,
                    );
                } else {
                    sb2st_step_f32(
                        ab_ptr as *mut f32,
                        ld_ab,
                        n,
                        b,
                        k,
                        s,
                        d_ptr as *mut f64,
                        e_ptr as *mut f64,
                        v_dst,
                        tau_dst,
                        rec,
                    );
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = use_avx2;
                    sb2st_step_f32(
                        ab_ptr as *mut f32,
                        ld_ab,
                        n,
                        b,
                        k,
                        s,
                        d_ptr as *mut f64,
                        e_ptr as *mut f64,
                        v_dst,
                        tau_dst,
                        rec,
                    );
                }
            }
        };

        if max_threads <= 1 {
            for k in 0..n_sweeps {
                let mut s = 0usize;
                while k + 1 + s * b < n {
                    run_step(k, s);
                    s += 1;
                }
            }
        } else {
            let prog_ref = &progress;
            pool.parallel_for(max_threads, |tid| {
                let mut k = tid;
                while k < n_sweeps {
                    let mut s = 0usize;
                    while k + 1 + s * b < n {
                        if k > 0 {
                            let need = s + 3;
                            while prog_ref[k - 1].0.load(Ordering::Acquire) < need {
                                core::hint::spin_loop();
                            }
                        }
                        run_step(k, s);
                        s += 1;
                        prog_ref[k].0.store(s, Ordering::Release);
                    }
                    prog_ref[k].0.store(usize::MAX, Ordering::Release);
                    k += max_threads;
                }
            });
        }

        d[n - 2] = ab[(n - 2) * ld_ab] as f64;
        e[n - 2] = ab[(n - 2) * ld_ab + 1] as f64;
        d[n - 1] = ab[(n - 1) * ld_ab] as f64;

        sched.map(|sc| {
            sc.build_t_f32(&mut vt_data, &tau_store, pool);
            BandBackTransform {
                vt_data: BandVtData::F32(vt_data),
                wave_meta: sc.wave_meta,
                waves: sc.waves,
            }
        })
    } else {
        let mut ab = vec![0.0f64; n * ld_ab];
        for c in 0..n {
            let src = &band_host[c * stride_in..(c + 1) * stride_in];
            let dst = &mut ab[c * ld_ab..c * ld_ab + stride_in];
            for r in 0..stride_in {
                dst[r] = num_traits::ToPrimitive::to_f64(&src[r]).unwrap();
            }
        }
        let ab_ptr = ab.as_mut_ptr() as usize;

        let mut vt_data = if let Some(ref sc) = sched {
            vec![0.0f64; sc.total_blks * 2 * bb]
        } else {
            Vec::new()
        };
        let vt_base_ptr = vt_data.as_mut_ptr() as usize;

        let run_step = |k: usize, s: usize| {
            let (v_dst, tau_dst, rec) = if compute_vecs {
                let bi = unsafe { *(bmap_ptr as *const u32).add((k / b) * p_s_max + s) };
                if bi != u32::MAX {
                    let bi = bi as usize;
                    let t = k % b;
                    (
                        unsafe { (vt_base_ptr as *mut f64).add(bi * 2 * bb + t * b) },
                        unsafe { (tau_base_ptr as *mut f64).add(k * tau_stride + s) },
                        true,
                    )
                } else {
                    (core::ptr::null_mut(), core::ptr::null_mut(), false)
                }
            } else {
                (core::ptr::null_mut(), core::ptr::null_mut(), false)
            };
            unsafe {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    sb2st_step_f64_avx2(
                        ab_ptr as *mut f64,
                        ld_ab,
                        n,
                        b,
                        k,
                        s,
                        d_ptr as *mut f64,
                        e_ptr as *mut f64,
                        v_dst,
                        tau_dst,
                        rec,
                    );
                } else {
                    sb2st_step_f64(
                        ab_ptr as *mut f64,
                        ld_ab,
                        n,
                        b,
                        k,
                        s,
                        d_ptr as *mut f64,
                        e_ptr as *mut f64,
                        v_dst,
                        tau_dst,
                        rec,
                    );
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = use_avx2;
                    sb2st_step_f64(
                        ab_ptr as *mut f64,
                        ld_ab,
                        n,
                        b,
                        k,
                        s,
                        d_ptr as *mut f64,
                        e_ptr as *mut f64,
                        v_dst,
                        tau_dst,
                        rec,
                    );
                }
            }
        };

        if max_threads <= 1 {
            for k in 0..n_sweeps {
                let mut s = 0usize;
                while k + 1 + s * b < n {
                    run_step(k, s);
                    s += 1;
                }
            }
        } else {
            let prog_ref = &progress;
            pool.parallel_for(max_threads, |tid| {
                let mut k = tid;
                while k < n_sweeps {
                    let mut s = 0usize;
                    while k + 1 + s * b < n {
                        if k > 0 {
                            let need = s + 3;
                            while prog_ref[k - 1].0.load(Ordering::Acquire) < need {
                                core::hint::spin_loop();
                            }
                        }
                        run_step(k, s);
                        s += 1;
                        prog_ref[k].0.store(s, Ordering::Release);
                    }
                    prog_ref[k].0.store(usize::MAX, Ordering::Release);
                    k += max_threads;
                }
            });
        }

        d[n - 2] = ab[(n - 2) * ld_ab];
        e[n - 2] = ab[(n - 2) * ld_ab + 1];
        d[n - 1] = ab[(n - 1) * ld_ab];

        sched.map(|sc| {
            sc.build_t_f64(&mut vt_data, &tau_store, pool);
            BandBackTransform {
                vt_data: BandVtData::F64(vt_data),
                wave_meta: sc.wave_meta,
                waves: sc.waves,
            }
        })
    };

    (d, e, bt)
}

// ============================================================================
// Shared GPU Stage-2 Wave Back-Transform (`ormsb_wave_kernel`)
// ============================================================================

/// SMEM-fused register-tiled batched wavefront back-transform kernel: applies
/// `Z_sub -= V * (T * (V^T * Z_sub))` for all disjoint Stage-2 bulge blocks in a wave
/// simultaneously (3 storage buffers).
///
/// Grid: `(ceil(ncols / col_tile), num_blocks_in_wave, 1)`, Workgroup: `128` threads (`32 × 4`).
/// Each thread owns `col_tile / 4` columns (`4` in `f32`, `2` in `f64`), cutting `s_v`/`s_t` SMEM
/// reads by 4× in `f32`, broadcasting `s_w` across all 32 warp lanes, and fusing rows `rx` and
/// `rx + 32` in Step 5 so every thread executes exactly `m` active iterations (zero divergence).
/// Shared memory:
/// - `f32` (`col_tile = 16`): `32*33 + 32*32 + 64*16 + 32*16 = 3616` floats = `14.1 KB <= 16 KB` WGSL.
/// - `f64` (`col_tile = 8`):  `32*33 + 32*32 + 64*8  + 32*8  = 2848` doubles = `22.25 KB <= 32 KB`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn ormsb_wave_kernel<F: Float>(
    z: &mut [F],
    vt_data: &[F],
    meta: &[u32],
    ldz_u32: u32,
    ncols_u32: u32,
    wave_meta_off_u32: u32,
    #[comptime] col_tile: usize,
) {
    let tid = UNIT_POS_X as usize;
    let rx = tid & 31usize;
    let ty = tid >> 5usize;
    let c0 = (CUBE_POS_X as usize) * col_tile;
    let bi = (wave_meta_off_u32 as usize) + (CUBE_POS_Y as usize);
    let ldz = ldz_u32 as usize;
    let ncols = ncols_u32 as usize;
    let zero = F::new(0.0_f32);

    let m_base = bi * 4usize;
    let r0 = meta[m_base] as usize;
    let h = meta[m_base + 1usize] as usize;
    let m = meta[m_base + 2usize] as usize;
    let blk_idx = meta[m_base + 3usize] as usize;

    let bb = comptime!(TWO_STAGE_BAND * TWO_STAGE_BAND);
    let vt_base = blk_idx * 2usize * bb;

    // Pad s_v columns to BAND_STRIDE (33) to eliminate 32-way SMEM bank conflicts.
    let mut s_v = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_t = Shared::<[F]>::new_slice(bb);
    let mut s_z = Shared::<[F]>::new_slice(comptime!(2usize * TWO_STAGE_BAND * col_tile));
    let mut s_w = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * col_tile));

    // 1. Load V_packed (32 x 32) into padded s_v (32 x 33) and T (32 x 32) into s_t.
    let mut i = tid;
    while i < bb {
        let j_v = i & 31usize;
        let t_v = i >> 5usize;
        s_v[t_v * BAND_STRIDE + j_v] = vt_data[vt_base + i];
        s_t[i] = vt_data[vt_base + bb + i];
        i += 128usize;
    }

    // 2. Load Z[r0..r0+h, c0..c0+col_tile] into s_z (coalesced along rows).
    let z_total = comptime!(2usize * TWO_STAGE_BAND * col_tile);
    let mut iz = tid;
    while iz < z_total {
        let r = iz & 63usize;
        let dc = iz >> 6usize;
        let col = c0 + dc;
        s_z[iz] = if r < h && col < ncols {
            z[(r0 + r) + col * ldz]
        } else {
            zero
        };
        iz += 128usize;
    }
    sync_cube();

    if comptime!(col_tile == 16usize) {
        let dc0 = ty * 4usize;
        let dc1 = dc0 + 1usize;
        let dc2 = dc0 + 2usize;
        let dc3 = dc0 + 3usize;
        let z0_base = dc0 * 64usize;
        let z1_base = dc1 * 64usize;
        let z2_base = dc2 * 64usize;
        let z3_base = dc3 * 64usize;
        let w0_base = dc0 * TWO_STAGE_BAND;
        let w1_base = dc1 * TWO_STAGE_BAND;
        let w2_base = dc2 * TWO_STAGE_BAND;
        let w3_base = dc3 * TWO_STAGE_BAND;

        // 3. W = V^T * Z_tile (`m x 16`), 4 columns per thread (4× reuse of s_v).
        let mut w0 = zero;
        let mut w1 = zero;
        let mut w2 = zero;
        let mut w3 = zero;
        if rx < m {
            let v_col = rx * BAND_STRIDE;
            let mut j = 0usize;
            while j < TWO_STAGE_BAND {
                let v = s_v[v_col + j];
                let r = rx + j;
                w0 = fma(v, s_z[z0_base + r], w0);
                w1 = fma(v, s_z[z1_base + r], w1);
                w2 = fma(v, s_z[z2_base + r], w2);
                w3 = fma(v, s_z[z3_base + r], w3);
                j += 1usize;
            }
        }
        s_w[w0_base + rx] = w0;
        s_w[w1_base + rx] = w1;
        s_w[w2_base + rx] = w2;
        s_w[w3_base + rx] = w3;
        sync_cube();

        // 4. Y = T * W (`m x 16`, upper-triangular T), 4 columns per thread (4× reuse of s_t).
        let mut y0 = zero;
        let mut y1 = zero;
        let mut y2 = zero;
        let mut y3 = zero;
        if rx < m {
            let mut q = rx;
            while q < m {
                let tv = s_t[q * TWO_STAGE_BAND + rx];
                y0 = fma(tv, s_w[w0_base + q], y0);
                y1 = fma(tv, s_w[w1_base + q], y1);
                y2 = fma(tv, s_w[w2_base + q], y2);
                y3 = fma(tv, s_w[w3_base + q], y3);
                q += 1usize;
            }
        }
        sync_cube();
        s_w[w0_base + rx] = y0;
        s_w[w1_base + rx] = y1;
        s_w[w2_base + rx] = y2;
        s_w[w3_base + rx] = y3;
        sync_cube();

        // 5. Z_tile -= V * Y fusing complementary rows r_a = rx and r_b = rx + 32:
        //    t <= rx updates r_a, t > rx updates r_b -> every lane does m active iterations.
        let r_a = rx;
        let r_b = rx + 32usize;
        let mut za0 = s_z[z0_base + r_a];
        let mut za1 = s_z[z1_base + r_a];
        let mut za2 = s_z[z2_base + r_a];
        let mut za3 = s_z[z3_base + r_a];
        let mut zb0 = s_z[z0_base + r_b];
        let mut zb1 = s_z[z1_base + r_b];
        let mut zb2 = s_z[z2_base + r_b];
        let mut zb3 = s_z[z3_base + r_b];
        let mut t = 0usize;
        while t < m {
            let yt0 = s_w[w0_base + t];
            let yt1 = s_w[w1_base + t];
            let yt2 = s_w[w2_base + t];
            let yt3 = s_w[w3_base + t];
            if t <= rx {
                let nv = zero - s_v[t * BAND_STRIDE + (rx - t)];
                za0 = fma(nv, yt0, za0);
                za1 = fma(nv, yt1, za1);
                za2 = fma(nv, yt2, za2);
                za3 = fma(nv, yt3, za3);
            } else {
                let nv = zero - s_v[t * BAND_STRIDE + (r_b - t)];
                zb0 = fma(nv, yt0, zb0);
                zb1 = fma(nv, yt1, zb1);
                zb2 = fma(nv, yt2, zb2);
                zb3 = fma(nv, yt3, zb3);
            }
            t += 1usize;
        }
        let col0 = c0 + dc0;
        let col1 = c0 + dc1;
        let col2 = c0 + dc2;
        let col3 = c0 + dc3;
        if r_a < h {
            if col0 < ncols {
                z[(r0 + r_a) + col0 * ldz] = za0;
            }
            if col1 < ncols {
                z[(r0 + r_a) + col1 * ldz] = za1;
            }
            if col2 < ncols {
                z[(r0 + r_a) + col2 * ldz] = za2;
            }
            if col3 < ncols {
                z[(r0 + r_a) + col3 * ldz] = za3;
            }
        }
        if r_b < h {
            if col0 < ncols {
                z[(r0 + r_b) + col0 * ldz] = zb0;
            }
            if col1 < ncols {
                z[(r0 + r_b) + col1 * ldz] = zb1;
            }
            if col2 < ncols {
                z[(r0 + r_b) + col2 * ldz] = zb2;
            }
            if col3 < ncols {
                z[(r0 + r_b) + col3 * ldz] = zb3;
            }
        }
    } else {
        // f64 path (col_tile = 8): 2 columns per thread.
        let dc0 = ty * 2usize;
        let dc1 = dc0 + 1usize;
        let z0_base = dc0 * 64usize;
        let z1_base = dc1 * 64usize;
        let w0_base = dc0 * TWO_STAGE_BAND;
        let w1_base = dc1 * TWO_STAGE_BAND;

        let mut w0 = zero;
        let mut w1 = zero;
        if rx < m {
            let v_col = rx * BAND_STRIDE;
            let mut j = 0usize;
            while j < TWO_STAGE_BAND {
                let v = s_v[v_col + j];
                let r = rx + j;
                w0 = fma(v, s_z[z0_base + r], w0);
                w1 = fma(v, s_z[z1_base + r], w1);
                j += 1usize;
            }
        }
        s_w[w0_base + rx] = w0;
        s_w[w1_base + rx] = w1;
        sync_cube();

        let mut y0 = zero;
        let mut y1 = zero;
        if rx < m {
            let mut q = rx;
            while q < m {
                let tv = s_t[q * TWO_STAGE_BAND + rx];
                y0 = fma(tv, s_w[w0_base + q], y0);
                y1 = fma(tv, s_w[w1_base + q], y1);
                q += 1usize;
            }
        }
        sync_cube();
        s_w[w0_base + rx] = y0;
        s_w[w1_base + rx] = y1;
        sync_cube();

        let r_a = rx;
        let r_b = rx + 32usize;
        let mut za0 = s_z[z0_base + r_a];
        let mut za1 = s_z[z1_base + r_a];
        let mut zb0 = s_z[z0_base + r_b];
        let mut zb1 = s_z[z1_base + r_b];
        let mut t = 0usize;
        while t < m {
            let yt0 = s_w[w0_base + t];
            let yt1 = s_w[w1_base + t];
            if t <= rx {
                let nv = zero - s_v[t * BAND_STRIDE + (rx - t)];
                za0 = fma(nv, yt0, za0);
                za1 = fma(nv, yt1, za1);
            } else {
                let nv = zero - s_v[t * BAND_STRIDE + (r_b - t)];
                zb0 = fma(nv, yt0, zb0);
                zb1 = fma(nv, yt1, zb1);
            }
            t += 1usize;
        }
        let col0 = c0 + dc0;
        let col1 = c0 + dc1;
        if r_a < h {
            if col0 < ncols {
                z[(r0 + r_a) + col0 * ldz] = za0;
            }
            if col1 < ncols {
                z[(r0 + r_a) + col1 * ldz] = za1;
            }
        }
        if r_b < h {
            if col0 < ncols {
                z[(r0 + r_b) + col0 * ldz] = zb0;
            }
            if col1 < ncols {
                z[(r0 + r_b) + col1 * ldz] = zb1;
            }
        }
    }
}

/// Single-launch SMEM-resident Stage-2 back-transform (`Z <- Q_2 * Z`) for `max_row <= 512`.
///
/// Each 64-thread CTA (`32 x 2`) owns 4 columns of `Z` (`col_tile = 4`), loads all `max_row`
/// rows of those 4 columns into SMEM once, loops through all `total_blks` blocks in `wave_meta`
/// in topological wave order, and writes the final columns back to global memory once.
///
/// Replaces `~31` sequential wave launches and `17x` redundant global `Z` traffic with a single
/// GPU launch saturating 128 CTAs at `ncols = 512`.
///
/// Shared memory (`max_rows = 512`):
/// `512*4 + 32*33 + 32*4 + 32*4 = 3360` elems = `13.125 KB` (`f32`, `<= 16 KB` WGSL) /
/// `26.25 KB` (`f64`, `<= 32 KB` CUDA/SPIR-V).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn ormsb_fused_kernel<F: Float>(
    z: &mut [F],
    vt_data: &[F],
    meta: &[u32],
    ldz_u32: u32,
    ncols_u32: u32,
    max_row_u32: u32,
    total_blks_u32: u32,
    #[comptime] max_rows: usize,
) {
    let tid = UNIT_POS_X as usize;
    let rx = tid & 31usize;
    let ty = tid >> 5usize; // 0 or 1
    let c0 = (CUBE_POS_X as usize) * 4usize;
    let c1 = c0 + 1usize;
    let c2 = c0 + 2usize;
    let c3 = c0 + 3usize;
    let ldz = ldz_u32 as usize;
    let ncols = ncols_u32 as usize;
    let max_row = max_row_u32 as usize;
    let total_blks = total_blks_u32 as usize;
    let zero = F::new(0.0_f32);
    let bb = comptime!(TWO_STAGE_BAND * TWO_STAGE_BAND);

    let mut s_z = Shared::<[F]>::new_slice(comptime!(max_rows * 4usize));
    let mut s_v = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_w = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * 4usize));
    let mut s_y = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * 4usize));

    // 1. Load Z[0..max_row, c0..c0+4] once into s_z (coalesced along rows).
    let mut r_ld = tid;
    while r_ld < max_row {
        s_z[r_ld] = if c0 < ncols { z[r_ld + c0 * ldz] } else { zero };
        s_z[comptime!(max_rows) + r_ld] = if c1 < ncols { z[r_ld + c1 * ldz] } else { zero };
        s_z[comptime!(2usize * max_rows) + r_ld] =
            if c2 < ncols { z[r_ld + c2 * ldz] } else { zero };
        s_z[comptime!(3usize * max_rows) + r_ld] =
            if c3 < ncols { z[r_ld + c3 * ldz] } else { zero };
        r_ld += 64usize;
    }
    sync_cube();

    // Thread (rx, ty) owns columns dc0 = ty*2 and dc1 = ty*2 + 1.
    let dc0 = ty * 2usize;
    let dc1 = dc0 + 1usize;
    let z0_base = dc0 * comptime!(max_rows);
    let z1_base = dc1 * comptime!(max_rows);
    let w0_base = dc0 * TWO_STAGE_BAND;
    let w1_base = dc1 * TWO_STAGE_BAND;

    let mut bi = 0usize;
    while bi < total_blks {
        let m_base = bi * 4usize;
        let r0 = meta[m_base] as usize;
        let h = meta[m_base + 1usize] as usize;
        let m = meta[m_base + 2usize] as usize;
        let blk_idx = meta[m_base + 3usize] as usize;
        let vt_base = blk_idx * 2usize * bb;

        // 2a. Load V_packed (32 x 32) into padded s_v (32 x 33).
        let mut iv = tid;
        while iv < bb {
            let j_v = iv & 31usize;
            let t_v = iv >> 5usize;
            s_v[t_v * BAND_STRIDE + j_v] = vt_data[vt_base + iv];
            iv += 64usize;
        }
        sync_cube();

        // 2b. W = V^T * Z_tile (`m x 4`), 2 columns per thread, strictly in-bounds `r < h`.
        let mut w0 = zero;
        let mut w1 = zero;
        if rx < m && rx < h {
            let v_col = rx * BAND_STRIDE;
            let mut j_lim = h - rx;
            if j_lim > TWO_STAGE_BAND {
                j_lim = TWO_STAGE_BAND;
            }
            let r_start = r0 + rx;
            let mut j = 0usize;
            while j < j_lim {
                let v = s_v[v_col + j];
                let rg = r_start + j;
                w0 = fma(v, s_z[z0_base + rg], w0);
                w1 = fma(v, s_z[z1_base + rg], w1);
                j += 1usize;
            }
        }
        s_w[w0_base + rx] = w0;
        s_w[w1_base + rx] = w1;
        sync_cube();

        // 2c. Y = T * W (`m x 4`, upper-triangular T read coalesced directly from L1/L2 vt_data).
        let t_base = vt_base + bb;
        let mut y0 = zero;
        let mut y1 = zero;
        if rx < m {
            let mut q = rx;
            while q < m {
                let tv = vt_data[t_base + q * TWO_STAGE_BAND + rx];
                y0 = fma(tv, s_w[w0_base + q], y0);
                y1 = fma(tv, s_w[w1_base + q], y1);
                q += 1usize;
            }
        }
        s_y[w0_base + rx] = y0;
        s_y[w1_base + rx] = y1;
        sync_cube();

        // 2d. Z_tile -= V * Y in place in s_z, fusing complementary rows r_a = rx and r_b = rx + 32.
        let r_a = rx;
        let r_b = rx + 32usize;
        let ra_ok = r_a < h;
        let rb_ok = r_b < h;
        let mut za0 = if ra_ok { s_z[z0_base + r0 + r_a] } else { zero };
        let mut za1 = if ra_ok { s_z[z1_base + r0 + r_a] } else { zero };
        let mut zb0 = if rb_ok { s_z[z0_base + r0 + r_b] } else { zero };
        let mut zb1 = if rb_ok { s_z[z1_base + r0 + r_b] } else { zero };
        let mut t = 0usize;
        while t < m {
            let yt0 = s_y[w0_base + t];
            let yt1 = s_y[w1_base + t];
            if t <= rx {
                let nv = zero - s_v[t * BAND_STRIDE + (rx - t)];
                za0 = fma(nv, yt0, za0);
                za1 = fma(nv, yt1, za1);
            } else {
                let nv = zero - s_v[t * BAND_STRIDE + (r_b - t)];
                zb0 = fma(nv, yt0, zb0);
                zb1 = fma(nv, yt1, zb1);
            }
            t += 1usize;
        }
        if ra_ok {
            s_z[z0_base + r0 + r_a] = za0;
            s_z[z1_base + r0 + r_a] = za1;
        }
        if rb_ok {
            s_z[z0_base + r0 + r_b] = zb0;
            s_z[z1_base + r0 + r_b] = zb1;
        }
        sync_cube();

        bi += 1usize;
    }

    // 3. Store updated Z[0..max_row, c0..c0+4] back to global memory once (coalesced along rows).
    let mut r_st = tid;
    while r_st < max_row {
        if c0 < ncols {
            z[r_st + c0 * ldz] = s_z[r_st];
        }
        if c1 < ncols {
            z[r_st + c1 * ldz] = s_z[comptime!(max_rows) + r_st];
        }
        if c2 < ncols {
            z[r_st + c2 * ldz] = s_z[comptime!(2usize * max_rows) + r_st];
        }
        if c3 < ncols {
            z[r_st + c3 * ldz] = s_z[comptime!(3usize * max_rows) + r_st];
        }
        r_st += 64usize;
    }
}

/// Apply a Stage-2 [`BandBackTransform`] (`Q_2`) in place to column-major matrix `z`
/// (`nrows x ncols`, leading dimension `ldz`) on GPU via single-launch SMEM-fused (`nrows <= 512`)
/// or wavefront-batched SMEM-fused (`nrows > 512`) kernels.
pub(crate) fn ormsb_gpu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    bt: &BandBackTransform,
    z_buf: RawBuf<'_>,
    ldz: usize,
    ncols: usize,
) {
    if bt.waves.is_empty() || ncols == 0 {
        return;
    }
    let is_f32 = size_of::<F>() == 4;
    let (vt_handle, vt_len) = match &bt.vt_data {
        BandVtData::F32(v) => {
            debug_assert!(is_f32);
            (client.create_from_slice(f32::as_bytes(v)), v.len())
        }
        BandVtData::F64(v) => {
            debug_assert!(!is_f32);
            (client.create_from_slice(f64::as_bytes(v)), v.len())
        }
    };
    let meta_handle = client.create_from_slice(u32::as_bytes(&bt.wave_meta));
    let vt_buf = RawBuf::new(&vt_handle, vt_len);
    let meta_buf = RawBuf::new(&meta_handle, bt.wave_meta.len());

    let total_blks = bt.wave_meta.len() / 4;
    let max_row = bt
        .wave_meta
        .chunks_exact(4)
        .map(|w| (w[0] + w[1]) as usize)
        .max()
        .unwrap_or(0);
    let max_smem = client.properties().hardware.max_shared_memory_size;
    let fused_smem_ok = if max_row <= 256 {
        is_f32 || max_smem >= 20 * 1024
    } else if max_row <= 512 {
        is_f32 || max_smem >= 28 * 1024
    } else {
        false
    };

    if max_row > 0 && fused_smem_ok {
        let max_rows_ct: usize = if max_row <= 256 { 256 } else { 512 };
        let num_col_tiles = ncols.div_ceil(4) as u32;
        unsafe {
            ormsb_fused_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(num_col_tiles, 1, 1),
                CubeDim::new_1d(64),
                z_buf.as_arg(),
                vt_buf.as_arg(),
                meta_buf.as_arg(),
                ldz as u32,
                ncols as u32,
                max_row as u32,
                total_blks as u32,
                max_rows_ct,
            );
        }
        return;
    }

    let col_tile: usize = if is_f32 { 16 } else { 8 };
    let num_col_tiles = ncols.div_ceil(col_tile) as u32;

    for &(wave_off, wave_cnt) in &bt.waves {
        unsafe {
            ormsb_wave_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(num_col_tiles, wave_cnt as u32, 1),
                CubeDim::new_1d(128),
                z_buf.as_arg(),
                vt_buf.as_arg(),
                meta_buf.as_arg(),
                ldz as u32,
                ncols as u32,
                wave_off as u32,
                col_tile,
            );
        }
    }
}

// ============================================================================
// Stage 1 (General SVD): General m x n (m >= n) -> Upper Band width `b = 32` (`ge2gb`)
// ============================================================================

/// Minimum column dimension `n` at which `gesvd` switches from single-stage `gebrd` to two-stage
/// `ge2gb` -> `gb2bd` -> `ormsb` + `ormqr`.
pub(crate) const GE2GB_MIN_N: usize = 97;

/// Copy general `m x n` column-major `src` (`ld_src`) into `dst` (`ld_dst x n`), zeroing padding
/// rows `m..ld_dst`.
#[cube(launch_unchecked)]
fn copy_general_pad_kernel<F: Float>(
    src: &[F],
    dst: &mut [F],
    m_u32: u32,
    n_u32: u32,
    ld_src_u32: u32,
    ld_dst_u32: u32,
) {
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let ld_src = ld_src_u32 as usize;
    let ld_dst = ld_dst_u32 as usize;
    let total = ld_dst * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let zero = F::new(0.0_f32);
    while idx < total {
        let r = idx % ld_dst;
        let c = idx / ld_dst;
        dst[r + c * ld_dst] = if r < m { src[r + c * ld_src] } else { zero };
        idx += stride;
    }
}

/// Fused 1-CTA left panel Householder QR + compact-WY `T` builder for `ge2gb` (4 storage buffers).
///
/// Factorizes `a[k0..k0+m_p, k0..k0+jb]`, storing upper-triangular `R` in `a` (`r <= c`) and
/// reflector tails in `a` (`r > c`), packing unit-lower `V_L` (`pm_pad x jb_pad`) into `v_out`,
/// writing `tau_q[k0..k0+jb]`, and writing upper-triangular `T_L` (`jb_pad x jb_pad`, stride
/// `jb_pad`) into `t_out`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn ge2gb_panel_qr_and_t_kernel<F: Float>(
    a: &mut [F],
    v_out: &mut [F],
    t_out: &mut [F],
    tau_out: &mut [F],
    m_p_u32: u32,
    pm_pad_u32: u32,
    lda_u32: u32,
    k_u32: u32,
    jb_u32: u32,
    jb_pad_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] use_plane8: bool,
    #[comptime] sred_len: usize,
) {
    let tid = UNIT_POS_X as usize;
    let sub_lane = tid & 7usize;
    let col_grp = tid >> 3usize;
    let m_p = m_p_u32 as usize;
    let pm_pad = pm_pad_u32 as usize;
    let lda = lda_u32 as usize;
    let k0 = k_u32 as usize;
    let jb = jb_u32 as usize;
    let jb_pad = jb_pad_u32 as usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut s_t = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_dots = Shared::<[F]>::new_slice(TWO_STAGE_BAND);
    let mut s_scalar = Shared::<[F]>::new_slice(4usize);
    let mut s_red = Shared::<[F]>::new_slice(sred_len);

    let mut iz = tid;
    while iz < comptime!(TWO_STAGE_BAND * BAND_STRIDE) {
        s_t[iz] = zero;
        iz += 256usize;
    }
    sync_cube();

    let mut c = 0usize;
    while c < jb {
        let col_base = (k0 + c) * lda;

        let mut local_max = zero;
        let mut r = c + tid;
        while r < m_p {
            let av = F::abs(a[(k0 + r) + col_base]);
            if av > local_max {
                local_max = av;
            }
            r += 256usize;
        }
        let max_abs =
            block_reduce_max_256::<F>(local_max, tid, &mut s_red, use_plane, num_warps, use_plane8);
        if tid == 0usize {
            s_scalar[0] = max_abs;
        }
        sync_cube();
        let max_val = s_scalar[0];
        let inv_max = if max_val > zero { one / max_val } else { zero };

        let mut local_sq = zero;
        let mut r2 = c + 1usize + tid;
        while r2 < m_p {
            let s = a[(k0 + r2) + col_base] * inv_max;
            local_sq += s * s;
            r2 += 256usize;
        }
        let tail_sq =
            block_reduce_sum_256::<F>(local_sq, tid, &mut s_red, use_plane, num_warps, use_plane8);

        if tid == 0usize {
            let alpha = a[(k0 + c) + col_base];
            if max_val == zero || tail_sq == zero {
                tau_out[k0 + c] = zero;
                s_scalar[1] = zero;
                s_scalar[2] = zero;
            } else {
                let alpha_s = alpha * inv_max;
                let norm = max_val * F::sqrt(alpha_s * alpha_s + tail_sq);
                let beta = if alpha >= zero { -norm } else { norm };
                let tau = (beta - alpha) / beta;
                let inv_denom = one / (alpha - beta);
                a[(k0 + c) + col_base] = beta;
                tau_out[k0 + c] = tau;
                s_scalar[1] = inv_denom;
                s_scalar[2] = tau;
            }
        }
        sync_cube();
        let inv_denom = s_scalar[1];
        let tau_c = s_scalar[2];

        // Pack V[:, c] into v_out[:, c] and store reflector tail into A.
        let v_col = c * pm_pad;
        let mut rr = tid;
        while rr < pm_pad {
            let val = if rr < c || rr >= m_p {
                zero
            } else if rr == c {
                one
            } else {
                let vr = a[(k0 + rr) + col_base] * inv_denom;
                a[(k0 + rr) + col_base] = vr;
                vr
            };
            v_out[v_col + rr] = val;
            rr += 256usize;
        }
        sync_cube();

        // Fused single-pass 32×8 dot products for BOTH V[:, 0..c]^T v_c AND v_c^T A[:, k0+c+1..k0+jb].
        let mut acc = zero;
        if tau_c != zero && col_grp < jb && col_grp != c {
            if col_grp < c {
                let q_col = col_grp * pm_pad;
                let mut r3 = c + sub_lane;
                while r3 < m_p {
                    acc = fma(v_out[q_col + r3], v_out[v_col + r3], acc);
                    r3 += 8usize;
                }
            } else {
                let j_base = (k0 + col_grp) * lda;
                let mut r3 = c + sub_lane;
                while r3 < m_p {
                    acc = fma(v_out[v_col + r3], a[(k0 + r3) + j_base], acc);
                    r3 += 8usize;
                }
            }
        }
        let d = group8_reduce_sum::<F>(acc, tid, &mut s_red, use_plane8);
        if sub_lane == 0usize && col_grp < jb {
            s_dots[col_grp] = if col_grp > c { tau_c * d } else { d };
        }
        sync_cube();

        // Simultaneously apply H_c to A[:, k0+c+1..k0+jb] AND update column c of compact-WY T.
        let rem_cols = jb - (c + 1usize);
        if tau_c != zero && rem_cols > 0usize {
            let rows_rem = m_p - c;
            if rows_rem >= 128usize {
                let mut r_loc = c + tid;
                while r_loc < m_p {
                    let v_r = v_out[v_col + r_loc];
                    let row_g = k0 + r_loc;
                    let mut dc = c + 1usize;
                    while dc < jb {
                        a[row_g + (k0 + dc) * lda] -= v_r * s_dots[dc];
                        dc += 1usize;
                    }
                    r_loc += 256usize;
                }
            } else {
                let r_lane = tid & 31usize;
                let c_grp = tid >> 5usize;
                let mut dc = c + 1usize + c_grp;
                while dc < jb {
                    let dot_dc = s_dots[dc];
                    let j_base = (k0 + dc) * lda;
                    let mut r_loc = c + r_lane;
                    while r_loc < m_p {
                        a[(k0 + r_loc) + j_base] -= v_out[v_col + r_loc] * dot_dc;
                        r_loc += 32usize;
                    }
                    dc += 8usize;
                }
            }
        }
        if tid < c {
            let mut t_acc = zero;
            if tau_c != zero {
                let mut q = tid;
                while q < c {
                    t_acc = fma(s_t[q * BAND_STRIDE + tid], s_dots[q], t_acc);
                    q += 1usize;
                }
            }
            s_t[c * BAND_STRIDE + tid] = -tau_c * t_acc;
        } else if tid == c {
            s_t[c * BAND_STRIDE + c] = tau_c;
        }
        sync_cube();

        c += 1usize;
    }

    // Zero padded columns jb..jb_pad in v_out.
    if jb < jb_pad {
        let mut cc = jb;
        while cc < jb_pad {
            let mut rr = tid;
            while rr < pm_pad {
                v_out[cc * pm_pad + rr] = zero;
                rr += 256usize;
            }
            cc += 1usize;
        }
    }

    // Write T (jb_pad x jb_pad, column-major stride jb_pad) to t_out.
    let total_t = jb_pad * jb_pad;
    let mut it = tid;
    while it < total_t {
        let r = it % jb_pad;
        let col = it / jb_pad;
        t_out[it] = if r < jb && col < jb {
            s_t[col * BAND_STRIDE + r]
        } else {
            zero
        };
        it += 256usize;
    }
}

/// Fused 1-CTA right panel Householder LQ + compact-WY `T` builder for `ge2gb` (5 storage buffers).
///
/// Factorizes `R_blk = a[k0..k0+jr, c0..c0+n_p]` (`c0 = k0 + b`) by running Householder QR on
/// `M = R_blk^T` (`n_p x jr`) directly inside `v_out`, storing lower-triangular `L_R` back into
/// `a[k0..k0+jr, c0..c0+n_p]` (zeroing strict upper entries `r > col`), storing right Householder
/// reflector tails into `p_work[(k0 + r) + (k0 + col) * ld_p]` (`r > col`), packing unit-lower
/// `V_R` (`pn_pad x jr_pad`) into `v_out`, writing `tau_p[k0..k0+jr]`, and writing upper-triangular
/// `T_R` (`jr_pad x jr_pad`, stride `jr_pad`) into `t_out`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn ge2gb_panel_lq_and_t_kernel<F: Float>(
    a: &mut [F],
    p_work: &mut [F],
    v_out: &mut [F],
    t_out: &mut [F],
    tau_p: &mut [F],
    n_p_u32: u32,
    pn_pad_u32: u32,
    lda_u32: u32,
    ld_p_u32: u32,
    k_u32: u32,
    c0_u32: u32,
    jr_u32: u32,
    jr_pad_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] use_plane8: bool,
    #[comptime] sred_len: usize,
) {
    let tid = UNIT_POS_X as usize;
    let sub_lane = tid & 7usize;
    let col_grp = tid >> 3usize;
    let n_p = n_p_u32 as usize;
    let pn_pad = pn_pad_u32 as usize;
    let lda = lda_u32 as usize;
    let ld_p = ld_p_u32 as usize;
    let k0 = k_u32 as usize;
    let c0 = c0_u32 as usize;
    let jr = jr_u32 as usize;
    let jr_pad = jr_pad_u32 as usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut s_t = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_dots = Shared::<[F]>::new_slice(TWO_STAGE_BAND);
    let mut s_scalar = Shared::<[F]>::new_slice(4usize);
    let mut s_red = Shared::<[F]>::new_slice(sred_len);

    // Zero s_t.
    let mut iz = tid;
    while iz < comptime!(TWO_STAGE_BAND * BAND_STRIDE) {
        s_t[iz] = zero;
        iz += 256usize;
    }

    // Load M = A[k0..k0+jr, c0..c0+n_p]^T (n_p x jr) into v_out (pn_pad x jr_pad).
    let total_v = pn_pad * jr_pad;
    let mut iv = tid;
    while iv < total_v {
        let r = iv % pn_pad;
        let col = iv / pn_pad;
        v_out[iv] = if r < n_p && col < jr {
            a[(k0 + col) + (c0 + r) * lda]
        } else {
            zero
        };
        iv += 256usize;
    }
    sync_cube();

    let mut c = 0usize;
    while c < jr {
        let col_off = c * pn_pad;

        // 1. Householder norm & parameters for column c of M in rows c..n_p.
        let mut local_max = zero;
        let mut r = c + tid;
        while r < n_p {
            let av = F::abs(v_out[col_off + r]);
            if av > local_max {
                local_max = av;
            }
            r += 256usize;
        }
        let max_abs =
            block_reduce_max_256::<F>(local_max, tid, &mut s_red, use_plane, num_warps, use_plane8);
        if tid == 0usize {
            s_scalar[0] = max_abs;
        }
        sync_cube();
        let max_val = s_scalar[0];
        let inv_max = if max_val > zero { one / max_val } else { zero };

        let mut local_sq = zero;
        let mut r2 = c + 1usize + tid;
        while r2 < n_p {
            let s = v_out[col_off + r2] * inv_max;
            local_sq += s * s;
            r2 += 256usize;
        }
        let tail_sq =
            block_reduce_sum_256::<F>(local_sq, tid, &mut s_red, use_plane, num_warps, use_plane8);

        if tid == 0usize {
            let alpha = v_out[col_off + c];
            if max_val == zero || tail_sq == zero {
                tau_p[k0 + c] = zero;
                s_scalar[1] = zero;
                s_scalar[2] = zero;
                s_scalar[3] = alpha;
            } else {
                let alpha_s = alpha * inv_max;
                let norm = max_val * F::sqrt(alpha_s * alpha_s + tail_sq);
                let beta = if alpha >= zero { -norm } else { norm };
                let tau = (beta - alpha) / beta;
                let inv_denom = one / (alpha - beta);
                tau_p[k0 + c] = tau;
                s_scalar[1] = inv_denom;
                s_scalar[2] = tau;
                s_scalar[3] = beta;
            }
        }
        sync_cube();
        let inv_denom = s_scalar[1];
        let tau_c = s_scalar[2];
        let diag_r = s_scalar[3];

        // 2. Write row (k0 + c) of lower-triangular L_R back into A[k0 + c, c0 .. c0 + n_p]
        //    (keeping r < c from earlier columns, diag_r at r == c, and 0 for r > c),
        //    store reflector tail into p_work[k0 + r, k0 + c], and normalize V_R[:, c] in v_out.
        let p_col_base = (k0 + c) * ld_p;
        let mut rr = tid;
        while rr < n_p {
            let m_val = v_out[col_off + rr];
            if rr < c {
                a[(k0 + c) + (c0 + rr) * lda] = m_val;
                v_out[col_off + rr] = zero;
            } else if rr == c {
                a[(k0 + c) + (c0 + rr) * lda] = diag_r;
                v_out[col_off + rr] = one;
            } else {
                let vr = m_val * inv_denom;
                a[(k0 + c) + (c0 + rr) * lda] = zero;
                p_work[(k0 + rr) + p_col_base] = vr;
                v_out[col_off + rr] = vr;
            }
            rr += 256usize;
        }
        sync_cube();

        // 3. Fused single-pass 32×8 dot products for BOTH V_R[:, 0..c]^T v_c AND v_c^T M[:, c+1..jr].
        let mut acc = zero;
        if tau_c != zero && col_grp < jr && col_grp != c {
            let g_off = col_grp * pn_pad;
            let mut r3 = c + sub_lane;
            while r3 < n_p {
                acc = fma(v_out[g_off + r3], v_out[col_off + r3], acc);
                r3 += 8usize;
            }
        }
        let d = group8_reduce_sum::<F>(acc, tid, &mut s_red, use_plane8);
        if sub_lane == 0usize && col_grp < jr {
            s_dots[col_grp] = if col_grp > c { tau_c * d } else { d };
        }
        sync_cube();

        // 4. Simultaneously apply H_c to M[:, c+1..jr] in v_out AND update column c of T_R in s_t.
        let rem_cols = jr - (c + 1usize);
        if tau_c != zero && rem_cols > 0usize {
            let rows_rem = n_p - c;
            if rows_rem >= 128usize {
                let mut r_loc = c + tid;
                while r_loc < n_p {
                    let v_r = v_out[col_off + r_loc];
                    let mut dc = c + 1usize;
                    while dc < jr {
                        v_out[dc * pn_pad + r_loc] -= v_r * s_dots[dc];
                        dc += 1usize;
                    }
                    r_loc += 256usize;
                }
            } else {
                let r_lane = tid & 31usize;
                let c_grp = tid >> 5usize;
                let mut dc = c + 1usize + c_grp;
                while dc < jr {
                    let dot_dc = s_dots[dc];
                    let j_off = dc * pn_pad;
                    let mut r_loc = c + r_lane;
                    while r_loc < n_p {
                        v_out[j_off + r_loc] -= v_out[col_off + r_loc] * dot_dc;
                        r_loc += 32usize;
                    }
                    dc += 8usize;
                }
            }
        }
        if tid < c {
            let mut t_acc = zero;
            if tau_c != zero {
                let mut q = tid;
                while q < c {
                    t_acc = fma(s_t[q * BAND_STRIDE + tid], s_dots[q], t_acc);
                    q += 1usize;
                }
            }
            s_t[c * BAND_STRIDE + tid] = -tau_c * t_acc;
        } else if tid == c {
            s_t[c * BAND_STRIDE + c] = tau_c;
        }
        sync_cube();

        c += 1usize;
    }

    // Write T_R (jr_pad x jr_pad, column-major stride jr_pad) to t_out.
    let total_t = jr_pad * jr_pad;
    let mut it = tid;
    while it < total_t {
        let r = it % jr_pad;
        let col = it / jr_pad;
        t_out[it] = if r < jr && col < jr {
            s_t[col * BAND_STRIDE + r]
        } else {
            zero
        };
        it += 256usize;
    }
}

/// Extract upper band `work[r + (r + d) * lda]` (`0 <= r < n`, `0 <= d <= b`) into row-major
/// `band_out[r * (b + 1) + d]`.
#[cube(launch_unchecked)]
fn extract_upper_band_kernel<F: Float>(
    work: &[F],
    band_out: &mut [F],
    n_u32: u32,
    lda_u32: u32,
    b_u32: u32,
) {
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let b = b_u32 as usize;
    let stride_b = b + 1usize;
    let total = n * stride_b;
    let mut idx = ABSOLUTE_POS;
    let gstride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let zero = F::new(0.0_f32);
    while idx < total {
        let d = idx % stride_b;
        let r = idx / stride_b;
        band_out[idx] = if r + d < n {
            work[r + (r + d) * lda]
        } else {
            zero
        };
        idx += gstride;
    }
}

pub(crate) struct Ge2gbOutput<F: Float> {
    pub work: DeviceVec<F>,
    pub ld_work: usize,
    pub tauq_dev: DeviceVec<F>,
    pub p_work: DeviceVec<F>,
    pub ld_p: usize,
    pub taup_dev: DeviceVec<F>,
    pub n_ref_p: usize,
    pub band_dev: DeviceVec<F>,
}

/// Stage 1 GPU BLAS-3 reduction of a general `m x n` (`m >= n`) matrix `a` to upper band form
/// `B_band` of upper bandwidth `b = TWO_STAGE_BAND (32)`: `A = Q_1 * B_band * P_1^T`.
pub(crate) fn ge2gb_gpu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
) -> Result<Ge2gbOutput<F>> {
    let m = a.nrows();
    let n = a.ncols();
    let b = TWO_STAGE_BAND;
    debug_assert!(m >= n && n > b + 1);

    let min_ld = m.next_multiple_of(8);
    let ld_work = if min_ld.is_multiple_of(16) {
        min_ld + 8
    } else {
        min_ld
    };
    let work = DeviceVec::<F>::uninit(client, (ld_work * n).next_multiple_of(4));
    let (gc, dc) = launch_config_1d(ld_work * n);
    unsafe {
        copy_general_pad_kernel::launch_unchecked::<F>(
            client,
            gc,
            dc,
            a.as_array_arg(),
            work.as_array_arg(),
            m as u32,
            n as u32,
            a.ld() as u32,
            ld_work as u32,
        );
    }

    let n_p_total = n - b;
    let ld_p = n_p_total.next_multiple_of(4);
    let p_work = DeviceVec::<F>::uninit(client, (ld_p * n_p_total).next_multiple_of(4));
    let tauq_dev = DeviceVec::<F>::zeros(client, n.next_multiple_of(4));
    let taup_dev = DeviceVec::<F>::zeros(client, n_p_total.next_multiple_of(4));
    let n_ref_p = n - b - 1;

    let (use_plane, num_warps) = plane_reduce_params(client);
    let use_plane8 = supports_plane8(client);
    let sred_len = if !use_plane8 {
        256usize
    } else if !use_plane {
        36usize
    } else {
        1usize
    };

    let max_m_pad = m.next_multiple_of(4);
    let v_panel = DeviceVec::<F>::uninit(client, max_m_pad * b);
    let w1_panel = DeviceVec::<F>::uninit(client, max_m_pad * b);
    let w2_panel = DeviceVec::<F>::uninit(client, max_m_pad * b);
    let t_panel = DeviceVec::<F>::uninit(client, b * b);

    let a_buf = RawBuf::new(work.handle(), work.len());
    let p_buf = RawBuf::new(p_work.handle(), p_work.len());
    let v_buf = RawBuf::new(v_panel.handle(), v_panel.len());
    let w1_buf = RawBuf::new(w1_panel.handle(), w1_panel.len());
    let w2_buf = RawBuf::new(w2_panel.handle(), w2_panel.len());
    let t_buf = RawBuf::new(t_panel.handle(), t_panel.len());
    let tauq_buf = RawBuf::new(tauq_dev.handle(), tauq_dev.len());
    let taup_buf = RawBuf::new(taup_dev.handle(), taup_dev.len());

    let one = F::new(1.0);
    let zero = F::new(0.0);
    let neg_one = F::new(-1.0);

    let mut k = 0usize;
    while k < n {
        let jb = b.min(n - k);
        let jb_pad = jb.next_multiple_of(4);
        let m_p = m - k;
        let pm_pad = m_p.next_multiple_of(4);

        // 1. Left panel QR on A[k..m, k..k+jb].
        unsafe {
            ge2gb_panel_qr_and_t_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                a_buf.as_arg(),
                v_buf.as_arg(),
                t_buf.as_arg(),
                tauq_buf.as_arg(),
                m_p as u32,
                pm_pad as u32,
                ld_work as u32,
                k as u32,
                jb as u32,
                jb_pad as u32,
                use_plane,
                num_warps,
                use_plane8,
                sred_len,
            );
        }

        // 2. Left trailing update: A[k..m, k+jb..n] <- (I - V_L * T_L^T * V_L^T) * A[k..m, k+jb..n].
        let c0 = k + jb;
        let n_rem = n - c0;
        if n_rem > 0 {
            let trail_off = k + c0 * ld_work;
            gemm_submatrix::<F>(
                client,
                Transpose::Trans,
                Transpose::NoTrans,
                jb_pad,
                n_rem,
                m_p,
                one,
                v_buf,
                0,
                pm_pad,
                a_buf,
                trail_off,
                ld_work,
                zero,
                w1_buf,
                0,
                jb_pad,
            );
            gemm_submatrix::<F>(
                client,
                Transpose::Trans,
                Transpose::NoTrans,
                jb_pad,
                n_rem,
                jb_pad,
                one,
                t_buf,
                0,
                jb_pad,
                w1_buf,
                0,
                jb_pad,
                zero,
                w2_buf,
                0,
                jb_pad,
            );
            gemm_submatrix::<F>(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                m_p,
                n_rem,
                jb_pad,
                neg_one,
                v_buf,
                0,
                pm_pad,
                w2_buf,
                0,
                jb_pad,
                one,
                a_buf,
                trail_off,
                ld_work,
            );
        }

        // 3. Right panel LQ on A[k..k+jr, c0..n] when n_rem > 1.
        if n_rem > 1 {
            let jr = jb.min(n_rem - 1);
            let jr_pad = jr.next_multiple_of(4);
            let pn_pad = n_rem.next_multiple_of(4);
            unsafe {
                ge2gb_panel_lq_and_t_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    a_buf.as_arg(),
                    p_buf.as_arg(),
                    v_buf.as_arg(),
                    t_buf.as_arg(),
                    taup_buf.as_arg(),
                    n_rem as u32,
                    pn_pad as u32,
                    ld_work as u32,
                    ld_p as u32,
                    k as u32,
                    c0 as u32,
                    jr as u32,
                    jr_pad as u32,
                    use_plane,
                    num_warps,
                    use_plane8,
                    sred_len,
                );
            }

            // 4. Right trailing update: A[k+jr..m, c0..n] <- A[k+jr..m, c0..n] * (I - V_R * T_R * V_R^T).
            let r_start = k + jr;
            let m_rem = m - r_start;
            if m_rem > 0 {
                let m_rem_pad = m_rem.next_multiple_of(4);
                let trail_off = r_start + c0 * ld_work;
                gemm_submatrix::<F>(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    m_rem,
                    jr_pad,
                    n_rem,
                    one,
                    a_buf,
                    trail_off,
                    ld_work,
                    v_buf,
                    0,
                    pn_pad,
                    zero,
                    w1_buf,
                    0,
                    m_rem_pad,
                );
                gemm_submatrix::<F>(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    m_rem,
                    jr_pad,
                    jr_pad,
                    one,
                    w1_buf,
                    0,
                    m_rem_pad,
                    t_buf,
                    0,
                    jr_pad,
                    zero,
                    w2_buf,
                    0,
                    m_rem_pad,
                );
                gemm_submatrix::<F>(
                    client,
                    Transpose::NoTrans,
                    Transpose::Trans,
                    m_rem,
                    n_rem,
                    jr_pad,
                    neg_one,
                    w2_buf,
                    0,
                    m_rem_pad,
                    v_buf,
                    0,
                    pn_pad,
                    one,
                    a_buf,
                    trail_off,
                    ld_work,
                );
            }
        }

        k += jb;
    }

    // 5. Extract compact upper band (n x (b + 1), row-major) for Stage 2.
    let band_dev = DeviceVec::<F>::uninit(client, n * (b + 1));
    let (gb, db) = launch_config_1d(n * (b + 1));
    unsafe {
        extract_upper_band_kernel::launch_unchecked::<F>(
            client,
            gb,
            db,
            work.as_array_arg(),
            band_dev.as_array_arg(),
            n as u32,
            ld_work as u32,
            b as u32,
        );
    }

    Ok(Ge2gbOutput {
        work,
        ld_work,
        tauq_dev,
        p_work,
        ld_p,
        taup_dev,
        n_ref_p,
        band_dev,
    })
}

// ============================================================================
// Stage 2 (CPU): Pipelined AVX2 Upper-Band -> Bidiagonal Bulge-Chasing (`gb2bd`)
// ============================================================================

/// Core inner step of `gb2bd` bulge-chasing in `f64` for sweep `k`, bulge index `s`.
///
/// Row-major shifted upper-band layout: `ab[r * ld_ab + (c + b - r)] = B[r, c]` with `ld_ab = 3 * b`,
/// supporting all offsets `-(b - 1) <= c - r <= 2*b - 1` with 100% contiguous row slices.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gb2bd_step_f64(
    ab_ptr: *mut f64,
    ld_ab: usize,
    n: usize,
    b: usize,
    k: usize,
    s: usize,
    d_out: *mut f64,
    e_out: *mut f64,
    vl_dst_ptr: *mut f64,
    taul_dst_ptr: *mut f64,
    vr_dst_ptr: *mut f64,
    taur_dst_ptr: *mut f64,
    record_vecs: bool,
) {
    let i1 = k + 1 + s * b;
    if i1 >= n {
        return;
    }
    if s == 0 {
        unsafe {
            *d_out.add(k) = *ab_ptr.add(k * ld_ab + b);
        }
    }
    let i2 = (i1 + b).min(n);
    let len = i2 - i1;
    if len <= 1 {
        if s == 0 && i1 < n {
            unsafe {
                *e_out.add(k) = *ab_ptr.add(k * ld_ab + b + 1);
            }
        }
        return;
    }

    let row_elim = if s == 0 { k } else { i1 - b };
    let elim_off = i1 + b - row_elim;

    let mut vr = [0.0f64; TWO_STAGE_BAND];
    let mut vl = [0.0f64; TWO_STAGE_BAND];
    let mut y_vec = [0.0f64; 2 * TWO_STAGE_BAND];

    let elim_row =
        unsafe { core::slice::from_raw_parts_mut(ab_ptr.add(row_elim * ld_ab + elim_off), len) };
    let mut max_abs = 0.0f64;
    for &x in elim_row.iter() {
        let a = x.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let tau_r = if max_abs == 0.0 {
        if s == 0 {
            unsafe { *e_out.add(k) = 0.0 };
        }
        0.0
    } else {
        let inv_max = 1.0 / max_abs;
        let mut tail_sq = 0.0f64;
        for &x in &elim_row[1..] {
            let xs = x * inv_max;
            tail_sq = xs.mul_add(xs, tail_sq);
        }
        let alpha = elim_row[0];
        if tail_sq == 0.0 {
            if s == 0 {
                unsafe { *e_out.add(k) = alpha };
            }
            0.0
        } else {
            let alpha_s = alpha * inv_max;
            let norm = max_abs * (alpha_s * alpha_s + tail_sq).sqrt();
            let beta = if alpha >= 0.0 { -norm } else { norm };
            let tau_val = (beta - alpha) / beta;
            let inv_denom = 1.0 / (alpha - beta);
            elim_row[0] = beta;
            vr[0] = 1.0;
            for j in 1..len {
                vr[j] = elim_row[j] * inv_denom;
                elim_row[j] = 0.0;
            }
            if s == 0 {
                unsafe { *e_out.add(k) = beta };
            }
            tau_val
        }
    };

    if tau_r != 0.0 {
        if record_vecs {
            unsafe {
                *taur_dst_ptr = tau_r;
                let dst = core::slice::from_raw_parts_mut(vr_dst_ptr, len);
                dst.copy_from_slice(&vr[..len]);
            }
        }
        for r in (row_elim + 1)..i2 {
            let off = i1 + b - r;
            let row = unsafe { core::slice::from_raw_parts_mut(ab_ptr.add(r * ld_ab + off), len) };
            let mut dot = 0.0f64;
            for j in 0..len {
                dot = vr[j].mul_add(row[j], dot);
            }
            let scale = -tau_r * dot;
            for j in 0..len {
                row[j] = scale.mul_add(vr[j], row[j]);
            }
        }
    }

    let mut col_buf = [0.0f64; TWO_STAGE_BAND];
    let mut max_l = 0.0f64;
    for r in 0..len {
        let val = unsafe { *ab_ptr.add((i1 + r) * ld_ab + (b - r)) };
        col_buf[r] = val;
        let a = val.abs();
        if a > max_l {
            max_l = a;
        }
    }
    let tau_l = if max_l == 0.0 {
        0.0
    } else {
        let inv_max = 1.0 / max_l;
        let mut tail_sq = 0.0f64;
        for &x in &col_buf[1..len] {
            let xs = x * inv_max;
            tail_sq = xs.mul_add(xs, tail_sq);
        }
        let alpha = col_buf[0];
        if tail_sq == 0.0 {
            0.0
        } else {
            let alpha_s = alpha * inv_max;
            let norm = max_l * (alpha_s * alpha_s + tail_sq).sqrt();
            let beta = if alpha >= 0.0 { -norm } else { norm };
            let tau_val = (beta - alpha) / beta;
            let inv_denom = 1.0 / (alpha - beta);
            unsafe {
                *ab_ptr.add(i1 * ld_ab + b) = beta;
            }
            vl[0] = 1.0;
            for r in 1..len {
                vl[r] = col_buf[r] * inv_denom;
                unsafe {
                    *ab_ptr.add((i1 + r) * ld_ab + (b - r)) = 0.0;
                }
            }
            tau_val
        }
    };

    if tau_l != 0.0 {
        if record_vecs {
            unsafe {
                *taul_dst_ptr = tau_l;
                let dst = core::slice::from_raw_parts_mut(vl_dst_ptr, len);
                dst.copy_from_slice(&vl[..len]);
            }
        }
        let i3 = (i2 + b).min(n);
        let ncols = i3 - (i1 + 1);
        for r in 0..len {
            let off = (i1 + 1) + b - (i1 + r);
            let row =
                unsafe { core::slice::from_raw_parts(ab_ptr.add((i1 + r) * ld_ab + off), ncols) };
            let vr_val = vl[r];
            for c in 0..ncols {
                y_vec[c] = vr_val.mul_add(row[c], y_vec[c]);
            }
        }
        for r in 0..len {
            let off = (i1 + 1) + b - (i1 + r);
            let row = unsafe {
                core::slice::from_raw_parts_mut(ab_ptr.add((i1 + r) * ld_ab + off), ncols)
            };
            let scale = -tau_l * vl[r];
            for c in 0..ncols {
                row[c] = scale.mul_add(y_vec[c], row[c]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gb2bd_step_f64_avx2(
    ab_ptr: *mut f64,
    ld_ab: usize,
    n: usize,
    b: usize,
    k: usize,
    s: usize,
    d_out: *mut f64,
    e_out: *mut f64,
    vl_dst_ptr: *mut f64,
    taul_dst_ptr: *mut f64,
    vr_dst_ptr: *mut f64,
    taur_dst_ptr: *mut f64,
    record_vecs: bool,
) {
    use core::arch::x86_64::*;

    let i1 = k + 1 + s * b;
    if i1 >= n {
        return;
    }
    let i2 = (i1 + b).min(n);
    let len = i2 - i1;
    if len != TWO_STAGE_BAND || b != TWO_STAGE_BAND {
        unsafe {
            gb2bd_step_f64(
                ab_ptr,
                ld_ab,
                n,
                b,
                k,
                s,
                d_out,
                e_out,
                vl_dst_ptr,
                taul_dst_ptr,
                vr_dst_ptr,
                taur_dst_ptr,
                record_vecs,
            );
        }
        return;
    }
    if s == 0 {
        unsafe {
            *d_out.add(k) = *ab_ptr.add(k * ld_ab + 32);
        }
    }

    let row_elim = if s == 0 { k } else { i1 - 32 };
    let elim_off = i1 + 32 - row_elim;
    let elim_ptr = unsafe { ab_ptr.add(row_elim * ld_ab + elim_off) };

    let mut vr = [0.0f64; 32];
    let mut vl = [0.0f64; 32];

    // 1. Right Householder reflector P_{k,s}.
    let mut max_abs = 0.0f64;
    for j in 0..32 {
        let a = unsafe { (*elim_ptr.add(j)).abs() };
        if a > max_abs {
            max_abs = a;
        }
    }
    let tau_r = if max_abs == 0.0 {
        if s == 0 {
            unsafe { *e_out.add(k) = 0.0 };
        }
        0.0
    } else {
        let inv_max = 1.0 / max_abs;
        let mut tail_sq = 0.0f64;
        for j in 1..32 {
            let xs = unsafe { *elim_ptr.add(j) } * inv_max;
            tail_sq = xs.mul_add(xs, tail_sq);
        }
        let alpha = unsafe { *elim_ptr };
        if tail_sq == 0.0 {
            if s == 0 {
                unsafe { *e_out.add(k) = alpha };
            }
            0.0
        } else {
            let alpha_s = alpha * inv_max;
            let norm = max_abs * (alpha_s * alpha_s + tail_sq).sqrt();
            let beta = if alpha >= 0.0 { -norm } else { norm };
            let tau_val = (beta - alpha) / beta;
            let inv_v = _mm256_set1_pd(1.0 / (alpha - beta));
            let z_v = _mm256_setzero_pd();
            unsafe {
                for blk in 0..8 {
                    let off = blk * 4;
                    let x = _mm256_loadu_pd(elim_ptr.add(off));
                    _mm256_storeu_pd(vr.as_mut_ptr().add(off), _mm256_mul_pd(x, inv_v));
                    _mm256_storeu_pd(elim_ptr.add(off), z_v);
                }
                *elim_ptr = beta;
                vr[0] = 1.0;
                if s == 0 {
                    *e_out.add(k) = beta;
                }
            }
            tau_val
        }
    };

    // 2. Apply P_{k,s} on the RIGHT to rows (row_elim + 1)..i2 (8 YMM registers for vr).
    if tau_r != 0.0 {
        let vp = vr.as_ptr();
        let v0 = unsafe { _mm256_loadu_pd(vp) };
        let v1 = unsafe { _mm256_loadu_pd(vp.add(4)) };
        let v2 = unsafe { _mm256_loadu_pd(vp.add(8)) };
        let v3 = unsafe { _mm256_loadu_pd(vp.add(12)) };
        let v4 = unsafe { _mm256_loadu_pd(vp.add(16)) };
        let v5 = unsafe { _mm256_loadu_pd(vp.add(20)) };
        let v6 = unsafe { _mm256_loadu_pd(vp.add(24)) };
        let v7 = unsafe { _mm256_loadu_pd(vp.add(28)) };

        if record_vecs {
            unsafe {
                *taur_dst_ptr = tau_r;
                _mm256_storeu_pd(vr_dst_ptr, v0);
                _mm256_storeu_pd(vr_dst_ptr.add(4), v1);
                _mm256_storeu_pd(vr_dst_ptr.add(8), v2);
                _mm256_storeu_pd(vr_dst_ptr.add(12), v3);
                _mm256_storeu_pd(vr_dst_ptr.add(16), v4);
                _mm256_storeu_pd(vr_dst_ptr.add(20), v5);
                _mm256_storeu_pd(vr_dst_ptr.add(24), v6);
                _mm256_storeu_pd(vr_dst_ptr.add(28), v7);
            }
        }

        for r in (row_elim + 1)..i2 {
            let row_p = unsafe { ab_ptr.add(r * ld_ab + (i1 + 32 - r)) };
            unsafe {
                let r0 = _mm256_loadu_pd(row_p);
                let r1 = _mm256_loadu_pd(row_p.add(4));
                let r2 = _mm256_loadu_pd(row_p.add(8));
                let r3 = _mm256_loadu_pd(row_p.add(12));
                let r4 = _mm256_loadu_pd(row_p.add(16));
                let r5 = _mm256_loadu_pd(row_p.add(20));
                let r6 = _mm256_loadu_pd(row_p.add(24));
                let r7 = _mm256_loadu_pd(row_p.add(28));

                let mut d0 = _mm256_mul_pd(v0, r0);
                let mut d1 = _mm256_mul_pd(v1, r1);
                d0 = _mm256_fmadd_pd(v2, r2, d0);
                d1 = _mm256_fmadd_pd(v3, r3, d1);
                d0 = _mm256_fmadd_pd(v4, r4, d0);
                d1 = _mm256_fmadd_pd(v5, r5, d1);
                d0 = _mm256_fmadd_pd(v6, r6, d0);
                d1 = _mm256_fmadd_pd(v7, r7, d1);
                let dot = hsum256_pd(_mm256_add_pd(d0, d1));
                let sc = _mm256_set1_pd(-tau_r * dot);

                _mm256_storeu_pd(row_p, _mm256_fmadd_pd(sc, v0, r0));
                _mm256_storeu_pd(row_p.add(4), _mm256_fmadd_pd(sc, v1, r1));
                _mm256_storeu_pd(row_p.add(8), _mm256_fmadd_pd(sc, v2, r2));
                _mm256_storeu_pd(row_p.add(12), _mm256_fmadd_pd(sc, v3, r3));
                _mm256_storeu_pd(row_p.add(16), _mm256_fmadd_pd(sc, v4, r4));
                _mm256_storeu_pd(row_p.add(20), _mm256_fmadd_pd(sc, v5, r5));
                _mm256_storeu_pd(row_p.add(24), _mm256_fmadd_pd(sc, v6, r6));
                _mm256_storeu_pd(row_p.add(28), _mm256_fmadd_pd(sc, v7, r7));
            }
        }
    }

    // 3. Left Householder reflector Q_{k,s}.
    let mut col_buf = [0.0f64; 32];
    let mut max_l = 0.0f64;
    for r in 0..32 {
        let val = unsafe { *ab_ptr.add((i1 + r) * ld_ab + (32 - r)) };
        col_buf[r] = val;
        let a = val.abs();
        if a > max_l {
            max_l = a;
        }
    }
    let tau_l = if max_l == 0.0 {
        0.0
    } else {
        let inv_max = 1.0 / max_l;
        let mut tail_sq = 0.0f64;
        for &x in &col_buf[1..32] {
            let xs = x * inv_max;
            tail_sq = xs.mul_add(xs, tail_sq);
        }
        let alpha = col_buf[0];
        if tail_sq == 0.0 {
            0.0
        } else {
            let alpha_s = alpha * inv_max;
            let norm = max_l * (alpha_s * alpha_s + tail_sq).sqrt();
            let beta = if alpha >= 0.0 { -norm } else { norm };
            let tau_val = (beta - alpha) / beta;
            let inv_denom = 1.0 / (alpha - beta);
            unsafe {
                *ab_ptr.add(i1 * ld_ab + 32) = beta;
            }
            vl[0] = 1.0;
            for r in 1..32 {
                vl[r] = col_buf[r] * inv_denom;
                unsafe {
                    *ab_ptr.add((i1 + r) * ld_ab + (32 - r)) = 0.0;
                }
            }
            tau_val
        }
    };

    // 4. Apply Q_{k,s} on the LEFT to columns (i1 + 1)..i3 (AVX2 4-wide FMA).
    if tau_l != 0.0 {
        if record_vecs {
            unsafe {
                *taul_dst_ptr = tau_l;
                core::ptr::copy_nonoverlapping(vl.as_ptr(), vl_dst_ptr, 32);
            }
        }
        let i3 = (i2 + 32).min(n);
        let ncols = i3 - (i1 + 1);
        let mut y_vec = [0.0f64; 64];
        let yp = y_vec.as_mut_ptr();
        for r in 0..32 {
            let row_p = unsafe { ab_ptr.add((i1 + r) * ld_ab + (33 - r)) };
            let vr_val = vl[r];
            let vr_v = _mm256_set1_pd(vr_val);
            let mut c = 0usize;
            while c + 8 <= ncols {
                unsafe {
                    let y0 = _mm256_loadu_pd(yp.add(c));
                    let y1 = _mm256_loadu_pd(yp.add(c + 4));
                    let a0 = _mm256_loadu_pd(row_p.add(c));
                    let a1 = _mm256_loadu_pd(row_p.add(c + 4));
                    _mm256_storeu_pd(yp.add(c), _mm256_fmadd_pd(vr_v, a0, y0));
                    _mm256_storeu_pd(yp.add(c + 4), _mm256_fmadd_pd(vr_v, a1, y1));
                }
                c += 8;
            }
            while c + 4 <= ncols {
                unsafe {
                    let y0 = _mm256_loadu_pd(yp.add(c));
                    let a0 = _mm256_loadu_pd(row_p.add(c));
                    _mm256_storeu_pd(yp.add(c), _mm256_fmadd_pd(vr_v, a0, y0));
                }
                c += 4;
            }
            while c < ncols {
                unsafe {
                    *yp.add(c) = vr_val.mul_add(*row_p.add(c), *yp.add(c));
                }
                c += 1;
            }
        }
        for r in 0..32 {
            let row_p = unsafe { ab_ptr.add((i1 + r) * ld_ab + (33 - r)) };
            let scale = -tau_l * vl[r];
            let sc_v = _mm256_set1_pd(scale);
            let mut c = 0usize;
            while c + 8 <= ncols {
                unsafe {
                    let y0 = _mm256_loadu_pd(yp.add(c));
                    let y1 = _mm256_loadu_pd(yp.add(c + 4));
                    let a0 = _mm256_loadu_pd(row_p.add(c));
                    let a1 = _mm256_loadu_pd(row_p.add(c + 4));
                    _mm256_storeu_pd(row_p.add(c), _mm256_fmadd_pd(sc_v, y0, a0));
                    _mm256_storeu_pd(row_p.add(c + 4), _mm256_fmadd_pd(sc_v, y1, a1));
                }
                c += 8;
            }
            while c + 4 <= ncols {
                unsafe {
                    let y0 = _mm256_loadu_pd(yp.add(c));
                    let a0 = _mm256_loadu_pd(row_p.add(c));
                    _mm256_storeu_pd(row_p.add(c), _mm256_fmadd_pd(sc_v, y0, a0));
                }
                c += 4;
            }
            while c < ncols {
                unsafe {
                    *row_p.add(c) = scale.mul_add(*yp.add(c), *row_p.add(c));
                }
                c += 1;
            }
        }
    }
}

/// Core inner step of `gb2bd` bulge-chasing in `f32` with `f64` Householder scalar norm/tau.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gb2bd_step_f32(
    ab_ptr: *mut f32,
    ld_ab: usize,
    n: usize,
    b: usize,
    k: usize,
    s: usize,
    d_out: *mut f64,
    e_out: *mut f64,
    vl_dst_ptr: *mut f32,
    taul_dst_ptr: *mut f64,
    vr_dst_ptr: *mut f32,
    taur_dst_ptr: *mut f64,
    record_vecs: bool,
) {
    let i1 = k + 1 + s * b;
    if i1 >= n {
        return;
    }
    if s == 0 {
        unsafe {
            *d_out.add(k) = (*ab_ptr.add(k * ld_ab + b)) as f64;
        }
    }
    let i2 = (i1 + b).min(n);
    let len = i2 - i1;
    if len <= 1 {
        if s == 0 && i1 < n {
            unsafe {
                *e_out.add(k) = (*ab_ptr.add(k * ld_ab + b + 1)) as f64;
            }
        }
        return;
    }

    let row_elim = if s == 0 { k } else { i1 - b };
    let elim_off = i1 + b - row_elim;

    let mut vr = [0.0f32; TWO_STAGE_BAND];
    let mut vl = [0.0f32; TWO_STAGE_BAND];
    let mut y_vec = [0.0f32; 2 * TWO_STAGE_BAND];

    let elim_row =
        unsafe { core::slice::from_raw_parts_mut(ab_ptr.add(row_elim * ld_ab + elim_off), len) };
    let mut max_abs = 0.0f64;
    for &x in elim_row.iter() {
        let a = (x as f64).abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let tau_r64 = if max_abs == 0.0 {
        if s == 0 {
            unsafe { *e_out.add(k) = 0.0 };
        }
        0.0
    } else {
        let inv_max = 1.0 / max_abs;
        let mut tail_sq = 0.0f64;
        for &x in &elim_row[1..] {
            let xs = (x as f64) * inv_max;
            tail_sq = xs.mul_add(xs, tail_sq);
        }
        let alpha = elim_row[0] as f64;
        if tail_sq == 0.0 {
            if s == 0 {
                unsafe { *e_out.add(k) = alpha };
            }
            0.0
        } else {
            let alpha_s = alpha * inv_max;
            let norm = max_abs * (alpha_s * alpha_s + tail_sq).sqrt();
            let beta = if alpha >= 0.0 { -norm } else { norm };
            let tau_val = (beta - alpha) / beta;
            let inv_denom = 1.0 / (alpha - beta);
            elim_row[0] = beta as f32;
            vr[0] = 1.0f32;
            for j in 1..len {
                vr[j] = ((elim_row[j] as f64) * inv_denom) as f32;
                elim_row[j] = 0.0f32;
            }
            if s == 0 {
                unsafe { *e_out.add(k) = beta };
            }
            tau_val
        }
    };

    if tau_r64 != 0.0 {
        if record_vecs {
            unsafe {
                *taur_dst_ptr = tau_r64;
                let dst = core::slice::from_raw_parts_mut(vr_dst_ptr, len);
                dst.copy_from_slice(&vr[..len]);
            }
        }
        let tau_r = tau_r64 as f32;
        for r in (row_elim + 1)..i2 {
            let off = i1 + b - r;
            let row = unsafe { core::slice::from_raw_parts_mut(ab_ptr.add(r * ld_ab + off), len) };
            let mut dot = 0.0f32;
            for j in 0..len {
                dot = vr[j].mul_add(row[j], dot);
            }
            let scale = -tau_r * dot;
            for j in 0..len {
                row[j] = scale.mul_add(vr[j], row[j]);
            }
        }
    }

    let mut col_buf = [0.0f64; TWO_STAGE_BAND];
    let mut max_l = 0.0f64;
    for r in 0..len {
        let val = unsafe { (*ab_ptr.add((i1 + r) * ld_ab + (b - r))) as f64 };
        col_buf[r] = val;
        let a = val.abs();
        if a > max_l {
            max_l = a;
        }
    }
    let tau_l64 = if max_l == 0.0 {
        0.0
    } else {
        let inv_max = 1.0 / max_l;
        let mut tail_sq = 0.0f64;
        for &x in &col_buf[1..len] {
            let xs = x * inv_max;
            tail_sq = xs.mul_add(xs, tail_sq);
        }
        let alpha = col_buf[0];
        if tail_sq == 0.0 {
            0.0
        } else {
            let alpha_s = alpha * inv_max;
            let norm = max_l * (alpha_s * alpha_s + tail_sq).sqrt();
            let beta = if alpha >= 0.0 { -norm } else { norm };
            let tau_val = (beta - alpha) / beta;
            let inv_denom = 1.0 / (alpha - beta);
            unsafe {
                *ab_ptr.add(i1 * ld_ab + b) = beta as f32;
            }
            vl[0] = 1.0f32;
            for r in 1..len {
                vl[r] = (col_buf[r] * inv_denom) as f32;
                unsafe {
                    *ab_ptr.add((i1 + r) * ld_ab + (b - r)) = 0.0f32;
                }
            }
            tau_val
        }
    };

    if tau_l64 != 0.0 {
        if record_vecs {
            unsafe {
                *taul_dst_ptr = tau_l64;
                let dst = core::slice::from_raw_parts_mut(vl_dst_ptr, len);
                dst.copy_from_slice(&vl[..len]);
            }
        }
        let tau_l = tau_l64 as f32;
        let i3 = (i2 + b).min(n);
        let ncols = i3 - (i1 + 1);
        for r in 0..len {
            let off = (i1 + 1) + b - (i1 + r);
            let row =
                unsafe { core::slice::from_raw_parts(ab_ptr.add((i1 + r) * ld_ab + off), ncols) };
            let vr_val = vl[r];
            for c in 0..ncols {
                y_vec[c] = vr_val.mul_add(row[c], y_vec[c]);
            }
        }
        for r in 0..len {
            let off = (i1 + 1) + b - (i1 + r);
            let row = unsafe {
                core::slice::from_raw_parts_mut(ab_ptr.add((i1 + r) * ld_ab + off), ncols)
            };
            let scale = -tau_l * vl[r];
            for c in 0..ncols {
                row[c] = scale.mul_add(y_vec[c], row[c]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gb2bd_step_f32_avx2(
    ab_ptr: *mut f32,
    ld_ab: usize,
    n: usize,
    b: usize,
    k: usize,
    s: usize,
    d_out: *mut f64,
    e_out: *mut f64,
    vl_dst_ptr: *mut f32,
    taul_dst_ptr: *mut f64,
    vr_dst_ptr: *mut f32,
    taur_dst_ptr: *mut f64,
    record_vecs: bool,
) {
    use core::arch::x86_64::*;

    let i1 = k + 1 + s * b;
    if i1 >= n {
        return;
    }
    let i2 = (i1 + b).min(n);
    let len = i2 - i1;
    if len != TWO_STAGE_BAND || b != TWO_STAGE_BAND {
        unsafe {
            gb2bd_step_f32(
                ab_ptr,
                ld_ab,
                n,
                b,
                k,
                s,
                d_out,
                e_out,
                vl_dst_ptr,
                taul_dst_ptr,
                vr_dst_ptr,
                taur_dst_ptr,
                record_vecs,
            );
        }
        return;
    }
    if s == 0 {
        unsafe {
            *d_out.add(k) = (*ab_ptr.add(k * ld_ab + 32)) as f64;
        }
    }

    let row_elim = if s == 0 { k } else { i1 - 32 };
    let elim_off = i1 + 32 - row_elim;
    let elim_ptr = unsafe { ab_ptr.add(row_elim * ld_ab + elim_off) };

    let mut vr = [0.0f32; 32];
    let mut vl = [0.0f32; 32];

    // 1. Right Householder reflector P_{k,s}.
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let (e0, e1, e2, e3) = unsafe {
        (
            _mm256_loadu_ps(elim_ptr),
            _mm256_loadu_ps(elim_ptr.add(8)),
            _mm256_loadu_ps(elim_ptr.add(16)),
            _mm256_loadu_ps(elim_ptr.add(24)),
        )
    };
    let m01 = _mm256_max_ps(
        _mm256_andnot_ps(sign_mask, e0),
        _mm256_andnot_ps(sign_mask, e1),
    );
    let m23 = _mm256_max_ps(
        _mm256_andnot_ps(sign_mask, e2),
        _mm256_andnot_ps(sign_mask, e3),
    );
    let m_all = _mm256_max_ps(m01, m23);
    let m4 = _mm_max_ps(
        _mm256_castps256_ps128(m_all),
        _mm256_extractf128_ps::<1>(m_all),
    );
    let m2 = _mm_max_ps(m4, _mm_movehdup_ps(m4));
    let max_abs = _mm_cvtss_f32(_mm_max_ss(m2, _mm_movehl_ps(m2, m2))) as f64;

    let tau_r64 = if max_abs == 0.0 {
        if s == 0 {
            unsafe { *e_out.add(k) = 0.0 };
        }
        0.0
    } else {
        let inv_max = 1.0 / max_abs;
        let inv_f = _mm256_set1_ps(inv_max as f32);
        let s0 = _mm256_mul_ps(e0, inv_f);
        let s1 = _mm256_mul_ps(e1, inv_f);
        let s2 = _mm256_mul_ps(e2, inv_f);
        let s3 = _mm256_mul_ps(e3, inv_f);
        let sq0 = _mm256_fmadd_ps(s2, s2, _mm256_mul_ps(s0, s0));
        let sq1 = _mm256_fmadd_ps(s3, s3, _mm256_mul_ps(s1, s1));
        let total_sq = unsafe { hsum256_ps(_mm256_add_ps(sq0, sq1)) } as f64;
        let alpha = unsafe { *elim_ptr } as f64;
        let alpha_s = alpha * inv_max;
        let mut tail_sq = (total_sq - alpha_s * alpha_s).max(0.0);
        if tail_sq <= 1e-30 {
            let mut exact = 0.0f64;
            for j in 1..32 {
                let xs = (unsafe { *elim_ptr.add(j) } as f64) * inv_max;
                exact = xs.mul_add(xs, exact);
            }
            tail_sq = exact;
        }
        if tail_sq == 0.0 {
            if s == 0 {
                unsafe { *e_out.add(k) = alpha };
            }
            0.0
        } else {
            let norm = max_abs * (alpha_s * alpha_s + tail_sq).sqrt();
            let beta = if alpha >= 0.0 { -norm } else { norm };
            let tau_val = (beta - alpha) / beta;
            let id_v = _mm256_set1_ps((1.0 / (alpha - beta)) as f32);
            let z_v = _mm256_setzero_ps();
            unsafe {
                _mm256_storeu_ps(vr.as_mut_ptr(), _mm256_mul_ps(e0, id_v));
                _mm256_storeu_ps(vr.as_mut_ptr().add(8), _mm256_mul_ps(e1, id_v));
                _mm256_storeu_ps(vr.as_mut_ptr().add(16), _mm256_mul_ps(e2, id_v));
                _mm256_storeu_ps(vr.as_mut_ptr().add(24), _mm256_mul_ps(e3, id_v));
                _mm256_storeu_ps(elim_ptr, z_v);
                _mm256_storeu_ps(elim_ptr.add(8), z_v);
                _mm256_storeu_ps(elim_ptr.add(16), z_v);
                _mm256_storeu_ps(elim_ptr.add(24), z_v);
                *elim_ptr = beta as f32;
                vr[0] = 1.0f32;
                if s == 0 {
                    *e_out.add(k) = beta;
                }
            }
            tau_val
        }
    };

    // 2. Apply P_{k,s} on the RIGHT to rows (row_elim + 1)..i2 (4 YMM registers for vr).
    if tau_r64 != 0.0 {
        let vp = vr.as_ptr();
        let v0 = unsafe { _mm256_loadu_ps(vp) };
        let v1 = unsafe { _mm256_loadu_ps(vp.add(8)) };
        let v2 = unsafe { _mm256_loadu_ps(vp.add(16)) };
        let v3 = unsafe { _mm256_loadu_ps(vp.add(24)) };

        if record_vecs {
            unsafe {
                *taur_dst_ptr = tau_r64;
                _mm256_storeu_ps(vr_dst_ptr, v0);
                _mm256_storeu_ps(vr_dst_ptr.add(8), v1);
                _mm256_storeu_ps(vr_dst_ptr.add(16), v2);
                _mm256_storeu_ps(vr_dst_ptr.add(24), v3);
            }
        }

        let tau_r = tau_r64 as f32;
        for r in (row_elim + 1)..i2 {
            let row_p = unsafe { ab_ptr.add(r * ld_ab + (i1 + 32 - r)) };
            unsafe {
                let r0 = _mm256_loadu_ps(row_p);
                let r1 = _mm256_loadu_ps(row_p.add(8));
                let r2 = _mm256_loadu_ps(row_p.add(16));
                let r3 = _mm256_loadu_ps(row_p.add(24));
                let d0 = _mm256_fmadd_ps(v2, r2, _mm256_mul_ps(v0, r0));
                let d1 = _mm256_fmadd_ps(v3, r3, _mm256_mul_ps(v1, r1));
                let dot = hsum256_ps(_mm256_add_ps(d0, d1));
                let sc = _mm256_set1_ps(-tau_r * dot);
                _mm256_storeu_ps(row_p, _mm256_fmadd_ps(sc, v0, r0));
                _mm256_storeu_ps(row_p.add(8), _mm256_fmadd_ps(sc, v1, r1));
                _mm256_storeu_ps(row_p.add(16), _mm256_fmadd_ps(sc, v2, r2));
                _mm256_storeu_ps(row_p.add(24), _mm256_fmadd_ps(sc, v3, r3));
            }
        }
    }

    // 3. Left Householder reflector Q_{k,s}.
    let mut col_buf = [0.0f64; 32];
    let mut max_l = 0.0f64;
    for r in 0..32 {
        let val = unsafe { (*ab_ptr.add((i1 + r) * ld_ab + (32 - r))) as f64 };
        col_buf[r] = val;
        let a = val.abs();
        if a > max_l {
            max_l = a;
        }
    }
    let tau_l64 = if max_l == 0.0 {
        0.0
    } else {
        let inv_max = 1.0 / max_l;
        let mut tail_sq = 0.0f64;
        for &x in &col_buf[1..32] {
            let xs = x * inv_max;
            tail_sq = xs.mul_add(xs, tail_sq);
        }
        let alpha = col_buf[0];
        if tail_sq == 0.0 {
            0.0
        } else {
            let alpha_s = alpha * inv_max;
            let norm = max_l * (alpha_s * alpha_s + tail_sq).sqrt();
            let beta = if alpha >= 0.0 { -norm } else { norm };
            let tau_val = (beta - alpha) / beta;
            let inv_denom = 1.0 / (alpha - beta);
            unsafe {
                *ab_ptr.add(i1 * ld_ab + 32) = beta as f32;
            }
            vl[0] = 1.0f32;
            for r in 1..32 {
                vl[r] = (col_buf[r] * inv_denom) as f32;
                unsafe {
                    *ab_ptr.add((i1 + r) * ld_ab + (32 - r)) = 0.0f32;
                }
            }
            tau_val
        }
    };

    // 4. Apply Q_{k,s} on the LEFT to columns (i1 + 1)..i3 (register-resident YMM for ncols == 63).
    if tau_l64 != 0.0 {
        if record_vecs {
            unsafe {
                *taul_dst_ptr = tau_l64;
                core::ptr::copy_nonoverlapping(vl.as_ptr(), vl_dst_ptr, 32);
            }
        }
        let tau_l = tau_l64 as f32;
        let i3 = (i2 + 32).min(n);
        let ncols = i3 - (i1 + 1);
        if ncols == 63 {
            let mut y0 = _mm256_setzero_ps();
            let mut y1 = _mm256_setzero_ps();
            let mut y2 = _mm256_setzero_ps();
            let mut y3 = _mm256_setzero_ps();
            let mut y4 = _mm256_setzero_ps();
            let mut y5 = _mm256_setzero_ps();
            let mut y6 = _mm256_setzero_ps();
            let mut y7 = _mm_setzero_ps();
            let mut ys0 = 0.0f32;
            let mut ys1 = 0.0f32;
            let mut ys2 = 0.0f32;
            for r in 0..32 {
                let row_p = unsafe { ab_ptr.add((i1 + r) * ld_ab + (33 - r)) };
                let vrv = vl[r];
                let vr256 = _mm256_set1_ps(vrv);
                let vr128 = _mm_set1_ps(vrv);
                unsafe {
                    y0 = _mm256_fmadd_ps(vr256, _mm256_loadu_ps(row_p), y0);
                    y1 = _mm256_fmadd_ps(vr256, _mm256_loadu_ps(row_p.add(8)), y1);
                    y2 = _mm256_fmadd_ps(vr256, _mm256_loadu_ps(row_p.add(16)), y2);
                    y3 = _mm256_fmadd_ps(vr256, _mm256_loadu_ps(row_p.add(24)), y3);
                    y4 = _mm256_fmadd_ps(vr256, _mm256_loadu_ps(row_p.add(32)), y4);
                    y5 = _mm256_fmadd_ps(vr256, _mm256_loadu_ps(row_p.add(40)), y5);
                    y6 = _mm256_fmadd_ps(vr256, _mm256_loadu_ps(row_p.add(48)), y6);
                    y7 = _mm_fmadd_ps(vr128, _mm_loadu_ps(row_p.add(56)), y7);
                    ys0 = vrv.mul_add(*row_p.add(60), ys0);
                    ys1 = vrv.mul_add(*row_p.add(61), ys1);
                    ys2 = vrv.mul_add(*row_p.add(62), ys2);
                }
            }
            for r in 0..32 {
                let row_p = unsafe { ab_ptr.add((i1 + r) * ld_ab + (33 - r)) };
                let sc = -tau_l * vl[r];
                let sc256 = _mm256_set1_ps(sc);
                let sc128 = _mm_set1_ps(sc);
                unsafe {
                    _mm256_storeu_ps(row_p, _mm256_fmadd_ps(sc256, y0, _mm256_loadu_ps(row_p)));
                    _mm256_storeu_ps(
                        row_p.add(8),
                        _mm256_fmadd_ps(sc256, y1, _mm256_loadu_ps(row_p.add(8))),
                    );
                    _mm256_storeu_ps(
                        row_p.add(16),
                        _mm256_fmadd_ps(sc256, y2, _mm256_loadu_ps(row_p.add(16))),
                    );
                    _mm256_storeu_ps(
                        row_p.add(24),
                        _mm256_fmadd_ps(sc256, y3, _mm256_loadu_ps(row_p.add(24))),
                    );
                    _mm256_storeu_ps(
                        row_p.add(32),
                        _mm256_fmadd_ps(sc256, y4, _mm256_loadu_ps(row_p.add(32))),
                    );
                    _mm256_storeu_ps(
                        row_p.add(40),
                        _mm256_fmadd_ps(sc256, y5, _mm256_loadu_ps(row_p.add(40))),
                    );
                    _mm256_storeu_ps(
                        row_p.add(48),
                        _mm256_fmadd_ps(sc256, y6, _mm256_loadu_ps(row_p.add(48))),
                    );
                    _mm_storeu_ps(
                        row_p.add(56),
                        _mm_fmadd_ps(sc128, y7, _mm_loadu_ps(row_p.add(56))),
                    );
                    *row_p.add(60) = sc.mul_add(ys0, *row_p.add(60));
                    *row_p.add(61) = sc.mul_add(ys1, *row_p.add(61));
                    *row_p.add(62) = sc.mul_add(ys2, *row_p.add(62));
                }
            }
        } else {
            let mut y_vec = [0.0f32; 64];
            let yp = y_vec.as_mut_ptr();
            for r in 0..32 {
                let row_p = unsafe { ab_ptr.add((i1 + r) * ld_ab + (33 - r)) };
                let vr_val = vl[r];
                let vr_v = _mm256_set1_ps(vr_val);
                let mut c = 0usize;
                while c + 8 <= ncols {
                    unsafe {
                        let y0 = _mm256_loadu_ps(yp.add(c));
                        let a0 = _mm256_loadu_ps(row_p.add(c));
                        _mm256_storeu_ps(yp.add(c), _mm256_fmadd_ps(vr_v, a0, y0));
                    }
                    c += 8;
                }
                while c < ncols {
                    unsafe {
                        *yp.add(c) = vr_val.mul_add(*row_p.add(c), *yp.add(c));
                    }
                    c += 1;
                }
            }
            for r in 0..32 {
                let row_p = unsafe { ab_ptr.add((i1 + r) * ld_ab + (33 - r)) };
                let scale = -tau_l * vl[r];
                let sc_v = _mm256_set1_ps(scale);
                let mut c = 0usize;
                while c + 8 <= ncols {
                    unsafe {
                        let y0 = _mm256_loadu_ps(yp.add(c));
                        let a0 = _mm256_loadu_ps(row_p.add(c));
                        _mm256_storeu_ps(row_p.add(c), _mm256_fmadd_ps(sc_v, y0, a0));
                    }
                    c += 8;
                }
                while c < ncols {
                    unsafe {
                        *row_p.add(c) = scale.mul_add(*yp.add(c), *row_p.add(c));
                    }
                    c += 1;
                }
            }
        }
    }
}

/// Stage 2 CPU pipelined multi-threaded Householder bulge-chasing (`gb2bd`):
/// reduces compact row-major upper band `band_host` (`n x (b + 1)`) to upper bidiagonal `(d, e)`
/// in `f64`, optionally recording both left (`Q_2`) and right (`P_2`) compact-WY wavefront
/// schedules in native precision for GPU back-transformation (`ormsb_gpu`).
pub(crate) fn gb2bd_cpu<F: Float + num_traits::Float>(
    band_host: &[F],
    n: usize,
    b: usize,
    compute_vecs: bool,
) -> (
    Vec<f64>,
    Vec<f64>,
    Option<(BandBackTransform, BandBackTransform)>,
) {
    let mut d = vec![0.0f64; n];
    let mut e = vec![0.0f64; n.saturating_sub(1)];
    if n <= 1 {
        if n == 1 {
            d[0] = num_traits::ToPrimitive::to_f64(&band_host[0]).unwrap();
        }
        return (d, e, None);
    }

    let ld_ab = 3 * b;
    let stride_in = b + 1;
    let bb = b * b;
    let is_f32 = size_of::<F>() == 4;
    let pool = stedc_pool();

    let sched = if compute_vecs {
        Some(Stage2Schedule::new(n, b))
    } else {
        None
    };

    let n_sweeps = n.saturating_sub(2);
    let max_threads = ((n / b) / 3).clamp(1, pool.n_workers.min(8));
    let use_avx2 = {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };

    let progress: Vec<CachePaddedAtomic> = (0..n_sweeps)
        .map(|_| CachePaddedAtomic(AtomicUsize::new(0)))
        .collect();
    let d_ptr = d.as_mut_ptr() as usize;
    let e_ptr = e.as_mut_ptr() as usize;

    let tau_stride = sched.as_ref().map_or(0, |sc| sc.tau_stride);
    let mut taul_store = if sched.is_some() {
        vec![0.0f64; n_sweeps * tau_stride]
    } else {
        Vec::new()
    };
    let mut taur_store = if sched.is_some() {
        vec![0.0f64; n_sweeps * tau_stride]
    } else {
        Vec::new()
    };
    let taul_base_ptr = taul_store.as_mut_ptr() as usize;
    let taur_base_ptr = taur_store.as_mut_ptr() as usize;
    let (bmap_ptr, p_s_max) = if let Some(ref sc) = sched {
        (sc.block_map.as_ptr() as usize, sc.s_max)
    } else {
        (0usize, 0usize)
    };

    let bt = if is_f32 {
        let mut ab = vec![0.0f32; n * ld_ab];
        for r in 0..n {
            let src = &band_host[r * stride_in..(r + 1) * stride_in];
            let dst = &mut ab[r * ld_ab + b..r * ld_ab + b + stride_in];
            for off in 0..stride_in {
                dst[off] = num_traits::ToPrimitive::to_f32(&src[off]).unwrap();
            }
        }
        let ab_ptr = ab.as_mut_ptr() as usize;

        let mut vtl_data = if let Some(ref sc) = sched {
            vec![0.0f32; sc.total_blks * 2 * bb]
        } else {
            Vec::new()
        };
        let mut vtr_data = if let Some(ref sc) = sched {
            vec![0.0f32; sc.total_blks * 2 * bb]
        } else {
            Vec::new()
        };
        let vtl_base_ptr = vtl_data.as_mut_ptr() as usize;
        let vtr_base_ptr = vtr_data.as_mut_ptr() as usize;

        let run_step = |k: usize, s: usize| {
            let (vl_dst, taul_dst, vr_dst, taur_dst, rec) = if compute_vecs {
                let bi = unsafe { *(bmap_ptr as *const u32).add((k / b) * p_s_max + s) };
                if bi != u32::MAX {
                    let bi = bi as usize;
                    let t = k % b;
                    let v_off = bi * 2 * bb + t * b;
                    let t_off = k * tau_stride + s;
                    (
                        unsafe { (vtl_base_ptr as *mut f32).add(v_off) },
                        unsafe { (taul_base_ptr as *mut f64).add(t_off) },
                        unsafe { (vtr_base_ptr as *mut f32).add(v_off) },
                        unsafe { (taur_base_ptr as *mut f64).add(t_off) },
                        true,
                    )
                } else {
                    (
                        core::ptr::null_mut(),
                        core::ptr::null_mut(),
                        core::ptr::null_mut(),
                        core::ptr::null_mut(),
                        false,
                    )
                }
            } else {
                (
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    false,
                )
            };
            unsafe {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    gb2bd_step_f32_avx2(
                        ab_ptr as *mut f32,
                        ld_ab,
                        n,
                        b,
                        k,
                        s,
                        d_ptr as *mut f64,
                        e_ptr as *mut f64,
                        vl_dst,
                        taul_dst,
                        vr_dst,
                        taur_dst,
                        rec,
                    );
                } else {
                    gb2bd_step_f32(
                        ab_ptr as *mut f32,
                        ld_ab,
                        n,
                        b,
                        k,
                        s,
                        d_ptr as *mut f64,
                        e_ptr as *mut f64,
                        vl_dst,
                        taul_dst,
                        vr_dst,
                        taur_dst,
                        rec,
                    );
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = use_avx2;
                    gb2bd_step_f32(
                        ab_ptr as *mut f32,
                        ld_ab,
                        n,
                        b,
                        k,
                        s,
                        d_ptr as *mut f64,
                        e_ptr as *mut f64,
                        vl_dst,
                        taul_dst,
                        vr_dst,
                        taur_dst,
                        rec,
                    );
                }
            }
        };

        if max_threads <= 1 {
            for k in 0..n_sweeps {
                let mut s = 0usize;
                while k + 1 + s * b < n {
                    run_step(k, s);
                    s += 1;
                }
            }
        } else {
            let prog_ref = &progress;
            pool.parallel_for(max_threads, |tid| {
                let mut k = tid;
                while k < n_sweeps {
                    let mut s = 0usize;
                    while k + 1 + s * b < n {
                        if k > 0 {
                            let need = s + 3;
                            while prog_ref[k - 1].0.load(Ordering::Acquire) < need {
                                core::hint::spin_loop();
                            }
                        }
                        run_step(k, s);
                        s += 1;
                        prog_ref[k].0.store(s, Ordering::Release);
                    }
                    prog_ref[k].0.store(usize::MAX, Ordering::Release);
                    k += max_threads;
                }
            });
        }

        d[n - 2] = ab[(n - 2) * ld_ab + b] as f64;
        e[n - 2] = ab[(n - 2) * ld_ab + b + 1] as f64;
        d[n - 1] = ab[(n - 1) * ld_ab + b] as f64;

        sched.map(|sc| {
            sc.build_t_f32(&mut vtl_data, &taul_store, pool);
            sc.build_t_f32(&mut vtr_data, &taur_store, pool);
            let bt_l = BandBackTransform {
                vt_data: BandVtData::F32(vtl_data),
                wave_meta: sc.wave_meta.clone(),
                waves: sc.waves.clone(),
            };
            let bt_r = BandBackTransform {
                vt_data: BandVtData::F32(vtr_data),
                wave_meta: sc.wave_meta,
                waves: sc.waves,
            };
            (bt_l, bt_r)
        })
    } else {
        let mut ab = vec![0.0f64; n * ld_ab];
        for r in 0..n {
            let src = &band_host[r * stride_in..(r + 1) * stride_in];
            let dst = &mut ab[r * ld_ab + b..r * ld_ab + b + stride_in];
            for off in 0..stride_in {
                dst[off] = num_traits::ToPrimitive::to_f64(&src[off]).unwrap();
            }
        }
        let ab_ptr = ab.as_mut_ptr() as usize;

        let mut vtl_data = if let Some(ref sc) = sched {
            vec![0.0f64; sc.total_blks * 2 * bb]
        } else {
            Vec::new()
        };
        let mut vtr_data = if let Some(ref sc) = sched {
            vec![0.0f64; sc.total_blks * 2 * bb]
        } else {
            Vec::new()
        };
        let vtl_base_ptr = vtl_data.as_mut_ptr() as usize;
        let vtr_base_ptr = vtr_data.as_mut_ptr() as usize;

        let run_step = |k: usize, s: usize| {
            let (vl_dst, taul_dst, vr_dst, taur_dst, rec) = if compute_vecs {
                let bi = unsafe { *(bmap_ptr as *const u32).add((k / b) * p_s_max + s) };
                if bi != u32::MAX {
                    let bi = bi as usize;
                    let t = k % b;
                    let v_off = bi * 2 * bb + t * b;
                    let t_off = k * tau_stride + s;
                    (
                        unsafe { (vtl_base_ptr as *mut f64).add(v_off) },
                        unsafe { (taul_base_ptr as *mut f64).add(t_off) },
                        unsafe { (vtr_base_ptr as *mut f64).add(v_off) },
                        unsafe { (taur_base_ptr as *mut f64).add(t_off) },
                        true,
                    )
                } else {
                    (
                        core::ptr::null_mut(),
                        core::ptr::null_mut(),
                        core::ptr::null_mut(),
                        core::ptr::null_mut(),
                        false,
                    )
                }
            } else {
                (
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    false,
                )
            };
            unsafe {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    gb2bd_step_f64_avx2(
                        ab_ptr as *mut f64,
                        ld_ab,
                        n,
                        b,
                        k,
                        s,
                        d_ptr as *mut f64,
                        e_ptr as *mut f64,
                        vl_dst,
                        taul_dst,
                        vr_dst,
                        taur_dst,
                        rec,
                    );
                } else {
                    gb2bd_step_f64(
                        ab_ptr as *mut f64,
                        ld_ab,
                        n,
                        b,
                        k,
                        s,
                        d_ptr as *mut f64,
                        e_ptr as *mut f64,
                        vl_dst,
                        taul_dst,
                        vr_dst,
                        taur_dst,
                        rec,
                    );
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = use_avx2;
                    gb2bd_step_f64(
                        ab_ptr as *mut f64,
                        ld_ab,
                        n,
                        b,
                        k,
                        s,
                        d_ptr as *mut f64,
                        e_ptr as *mut f64,
                        vl_dst,
                        taul_dst,
                        vr_dst,
                        taur_dst,
                        rec,
                    );
                }
            }
        };

        if max_threads <= 1 {
            for k in 0..n_sweeps {
                let mut s = 0usize;
                while k + 1 + s * b < n {
                    run_step(k, s);
                    s += 1;
                }
            }
        } else {
            let prog_ref = &progress;
            pool.parallel_for(max_threads, |tid| {
                let mut k = tid;
                while k < n_sweeps {
                    let mut s = 0usize;
                    while k + 1 + s * b < n {
                        if k > 0 {
                            let need = s + 3;
                            while prog_ref[k - 1].0.load(Ordering::Acquire) < need {
                                core::hint::spin_loop();
                            }
                        }
                        run_step(k, s);
                        s += 1;
                        prog_ref[k].0.store(s, Ordering::Release);
                    }
                    prog_ref[k].0.store(usize::MAX, Ordering::Release);
                    k += max_threads;
                }
            });
        }

        d[n - 2] = ab[(n - 2) * ld_ab + b];
        e[n - 2] = ab[(n - 2) * ld_ab + b + 1];
        d[n - 1] = ab[(n - 1) * ld_ab + b];

        sched.map(|sc| {
            sc.build_t_f64(&mut vtl_data, &taul_store, pool);
            sc.build_t_f64(&mut vtr_data, &taur_store, pool);
            let bt_l = BandBackTransform {
                vt_data: BandVtData::F64(vtl_data),
                wave_meta: sc.wave_meta.clone(),
                waves: sc.waves.clone(),
            };
            let bt_r = BandBackTransform {
                vt_data: BandVtData::F64(vtr_data),
                wave_meta: sc.wave_meta,
                waves: sc.waves,
            };
            (bt_l, bt_r)
        })
    };

    (d, e, bt)
}
