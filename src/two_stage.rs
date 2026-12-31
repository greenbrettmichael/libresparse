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
// Portable warp-32 sum helper (plane-accelerated on 32-lane GPUs, SMEM fallback otherwise)
// ============================================================================

#[cube]
fn warp32_reduce_sum<F: Float>(
    val: F,
    lane: usize,
    warp: usize,
    sred: &mut Shared<[F]>,
    #[comptime] use_plane32: bool,
) -> F {
    if comptime!(use_plane32) {
        plane_sum(val)
    } else {
        let base = warp * 32usize;
        sred[base + lane] = val;
        sync_cube();
        if lane < 16usize {
            sred[base + lane] = sred[base + lane] + sred[base + lane + 16usize];
        }
        sync_cube();
        if lane < 8usize {
            sred[base + lane] = sred[base + lane] + sred[base + lane + 8usize];
        }
        sync_cube();
        if lane < 4usize {
            sred[base + lane] = sred[base + lane] + sred[base + lane + 4usize];
        }
        sync_cube();
        if lane < 2usize {
            sred[base + lane] = sred[base + lane] + sred[base + lane + 2usize];
        }
        sync_cube();
        if lane == 0usize {
            sred[base] = sred[base] + sred[base + 1usize];
        }
        sync_cube();
        let res = sred[base];
        sync_cube();
        res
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
/// All `sync_cube()` calls are unconditionally workgroup-uniform for strict WGSL compliance.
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
    #[comptime] use_plane32: bool,
    #[comptime] sred_len: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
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
        let max_abs = block_reduce_max::<F>(local_max, 256usize, use_plane, num_warps);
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
        let tail_sq = block_reduce_sum::<F>(local_sq, 256usize, use_plane, num_warps);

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

        // 3. Apply (I - tau_c * v_c * v_c^T) from the left to remaining panel columns c+1..b_cols.
        let rem_cols = b_cols - (c + 1usize);
        let dot_steps = (rem_cols + 7usize) / 8usize;
        let mut step = 0usize;
        while step < dot_steps {
            let idx_c = warp + step * 8usize;
            let mut acc = zero;
            if tau_c != zero && idx_c < rem_cols {
                let target_base = (k0 + c + 1usize + idx_c) * lda;
                let mut r3 = c + lane;
                while r3 < m_p {
                    acc = fma(vw_panel[v_col_vw + r3], a[(r0 + r3) + target_base], acc);
                    r3 += 32usize;
                }
            }
            let d = warp32_reduce_sum::<F>(acc, lane, warp, &mut s_red, use_plane32);
            if idx_c < rem_cols && lane == 0usize {
                s_dots[idx_c] = tau_c * d;
            }
            step += 1usize;
        }
        sync_cube();

        if tau_c != zero && rem_cols > 0usize {
            let rows_rem = m_p - c;
            let total_upd = rows_rem * rem_cols;
            let mut u = tid;
            while u < total_upd {
                let dr = u % rows_rem;
                let dc = u / rows_rem;
                let r_loc = c + dr;
                let col_g = k0 + c + 1usize + dc;
                a[(r0 + r_loc) + col_g * lda] -= vw_panel[v_col_vw + r_loc] * s_dots[dc];
                u += 256usize;
            }
        }
        sync_cube();

        // 4. Build column c of compact-WY upper-triangular factor T:
        //    T[0..c, c] = -tau_c * T[0..c, 0..c] * (V[:, 0..c]^T * v_c), T[c, c] = tau_c.
        let g_steps = (c + 7usize) / 8usize;
        let mut gs = 0usize;
        while gs < g_steps {
            let q = warp + gs * 8usize;
            let mut acc = zero;
            if tau_c != zero && q < c {
                let vq_base = q * pm_pad;
                let mut r4 = c + lane;
                while r4 < m_p {
                    acc = fma(vw_panel[vq_base + r4], vw_panel[v_col_vw + r4], acc);
                    r4 += 32usize;
                }
            }
            let d = warp32_reduce_sum::<F>(acc, lane, warp, &mut s_red, use_plane32);
            if q < c && lane == 0usize {
                s_dots[q] = d;
            }
            gs += 1usize;
        }
        sync_cube();

        if tid < c {
            let r_t = tid;
            let mut acc = zero;
            if tau_c != zero {
                let mut q = r_t;
                while q < c {
                    acc = fma(s_t[q * BAND_STRIDE + r_t], s_dots[q], acc);
                    q += 1usize;
                }
            }
            s_t[c * BAND_STRIDE + r_t] = (zero - tau_c) * acc;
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
    let use_plane32 = use_plane && num_warps == 8;
    let sred_len = if use_plane32 { 1usize } else { 256usize };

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
                use_plane32,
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

/// Packed compact-WY wavefront schedule for GPU Stage-2 back-transformation (`ormsb`).
pub(crate) struct BandBackTransform {
    /// Flat array of `(V_packed[b*b], T[b*b])` pairs in `f64` (cast to `F` on upload).
    /// Each block occupies `2 * b * b` entries.
    pub vt_data: Vec<f64>,
    /// Flat wave metadata `[r0, h, m, blk_idx]` (4 `u32`s per block, ordered by wave).
    pub wave_meta: Vec<u32>,
    /// `(meta_block_offset, num_blocks)` for each wave in execution order `W = 0..num_waves`.
    pub waves: Vec<(usize, usize)>,
}

/// Raw Householder reflectors recorded during Stage 2 bulge-chasing, indexed by `(p, s)`.
struct ReflectorGrid {
    n: usize,
    b: usize,
    p_count: usize,
    s_max: usize,
    /// Per `(p, s)` block: `b` slots of `(v[0..b], tau)`.
    /// Flat index for `(p, s, t)` is `((p * s_max + s) * b + t)`.
    v_store: Vec<f64>, // length: p_count * s_max * b * b
    tau_store: Vec<f64>, // length: p_count * s_max * b
    /// Active reflector count `m` (`0..=b`) in block `(p, s)` (written once or derived analytically).
    has_block: Vec<bool>,
}

impl ReflectorGrid {
    fn new(n: usize, b: usize) -> Self {
        let p_count = n.saturating_sub(2).div_ceil(b);
        let s_max = n.saturating_sub(1).div_ceil(b);
        let num_blks = p_count * s_max;
        let mut has_block = vec![false; num_blks];
        for p in 0..p_count {
            let k0 = p * b;
            let k_end = (k0 + b).min(n.saturating_sub(2));
            if k0 < k_end {
                let first_i1 = k0 + 1;
                let max_s = (n - 1 - first_i1).div_ceil(b);
                for s in 0..max_s {
                    if first_i1 + s * b + 1 < n {
                        has_block[p * s_max + s] = true;
                    }
                }
            }
        }
        Self {
            n,
            b,
            p_count,
            s_max,
            v_store: vec![0.0f64; num_blks * b * b],
            tau_store: vec![0.0f64; num_blks * b],
            has_block,
        }
    }

    /// Build compact-WY `T` matrices in parallel across all active `(p, s)` blocks and arrange
    /// them into commuting wavefronts `W(p, s) = (P - 1 - p) + s` (ascending `W`).
    fn build_back_transform(&self, pool: &StedcPool) -> BandBackTransform {
        let n = self.n;
        let b = self.b;
        let bb = b * b;
        let p_count = self.p_count;
        let s_max = self.s_max;

        let max_wave = p_count + s_max;
        let mut wave_blocks: Vec<Vec<(usize, usize)>> = vec![Vec::new(); max_wave];
        for p in 0..p_count {
            for s in 0..s_max {
                if self.has_block[p * s_max + s] {
                    let w = (p_count - 1 - p) + s;
                    wave_blocks[w].push((p, s));
                }
            }
        }

        let mut active_blks: Vec<(usize, usize, u32, u32, u32)> = Vec::new();
        let mut waves: Vec<(usize, usize)> = Vec::new();
        let mut wave_meta: Vec<u32> = Vec::new();

        for wb in &wave_blocks {
            if wb.is_empty() {
                continue;
            }
            let wave_off = active_blks.len();
            for &(p, s) in wb {
                let k0 = p * b;
                let k_end = (k0 + b).min(n.saturating_sub(2));
                let r0 = k0 + 1 + s * b;
                // Count how many reflectors t in 0..(k_end - k0) actually satisfy r0 + t + 1 < n.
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
                let blk_idx = active_blks.len() as u32;
                active_blks.push((p, s, r0 as u32, h as u32, m as u32));
                wave_meta.push(r0 as u32);
                wave_meta.push(h as u32);
                wave_meta.push(m as u32);
                wave_meta.push(blk_idx);
            }
            let wave_cnt = active_blks.len() - wave_off;
            if wave_cnt > 0 {
                waves.push((wave_off, wave_cnt));
            }
        }

        let total_blks = active_blks.len();
        let mut vt_data = vec![0.0f64; total_blks * 2 * bb];
        let vt_ptr = vt_data.as_mut_ptr() as usize;
        let v_src = &self.v_store;
        let tau_src = &self.tau_store;
        let blks_ref = &active_blks;

        // Build (V_packed, T) for every block in parallel.
        // Recall Q_blk = H_0 * H_1 * ... * H_{m-1} = I - V * T * V^T with upper-triangular T:
        //   T[t, t] = tau_t
        //   T[0..t, t] = -tau_t * T[0..t, 0..t] * (V[:, 0..t]^T * v_t)
        // where reflector t lives in local rows [t .. t + b) with packed entries v_t[0..b].
        pool.parallel_for(total_blks, |bi| {
            let (p, s, _r0, _h, m_u32) = blks_ref[bi];
            let m = m_u32 as usize;
            let blk_base = (p * s_max + s) * b;
            let dst_base = bi * 2 * bb;
            // SAFETY: each `bi` writes to a disjoint `2 * bb` slice of `vt_data`.
            let dst = unsafe {
                core::slice::from_raw_parts_mut((vt_ptr as *mut f64).add(dst_base), 2 * bb)
            };
            let (v_out, t_out) = dst.split_at_mut(bb);

            // Copy V_packed (column-major b x b: col t is reflector t).
            for t in 0..m {
                let src_off = (blk_base + t) * b;
                v_out[t * b..(t + 1) * b].copy_from_slice(&v_src[src_off..src_off + b]);
            }

            // Compute upper-triangular T (column-major b x b).
            let mut g = [0.0f64; TWO_STAGE_BAND];
            for t in 0..m {
                let tau_t = tau_src[blk_base + t];
                if tau_t == 0.0 {
                    continue;
                }
                let vt = &v_out[t * b..(t + 1) * b];
                // Dot products g[q] = V[:, q]^T * V[:, t] for q = 0..t.
                // V[:, q] spans local rows [q .. q + b), V[:, t] spans [t .. t + b).
                // Overlap is rows [t .. q + b): local index in q is (t - q) + j, in t is j,
                // for j = 0 .. b - (t - q).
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

        BandBackTransform {
            vt_data,
            wave_meta,
            waves,
        }
    }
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
    v_store_ptr: *mut f64,
    tau_store_ptr: *mut f64,
    slot_idx: usize,
    record_vecs: bool,
) {
    let i1 = k + 1 + s * b;
    if i1 >= n {
        return;
    }
    if s == 0 {
        // SAFETY: sweep `k` exclusively owns column `k`.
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
    let elim_off = i1 - col_elim; // 1 for s==0, b for s>=1

    // 1. Compute Householder reflector (v[0..len], tau) on column `col_elim` rows `i1..i2`.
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

    if record_vecs {
        unsafe {
            *tau_store_ptr.add(slot_idx) = tau;
            let v_dst = core::slice::from_raw_parts_mut(v_store_ptr.add(slot_idx * b), b);
            v_dst[..len].copy_from_slice(&v[..len]);
            for slot in &mut v_dst[len..b] {
                *slot = 0.0;
            }
        }
    }

    if tau == 0.0 {
        return;
    }

    // 2. Left Householder update on remaining bulge columns `col_elim + 1 .. i1` (only when s >= 1).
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

    // 3. Two-sided symmetric update on lower diagonal block B[i1..i2, i1..i2].
    for r in 0..len {
        p_vec[r] = 0.0;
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

    // 4. Right Householder update on next bulge block B[i2..i3, i1..i2].
    if i2 < n {
        let i3 = (i2 + b).min(n);
        let rows = i3 - i2;
        for r in 0..rows {
            y_vec[r] = 0.0;
        }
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
    v_store_ptr: *mut f64,
    tau_store_ptr: *mut f64,
    slot_idx: usize,
    record_vecs: bool,
) {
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
            v_store_ptr,
            tau_store_ptr,
            slot_idx,
            record_vecs,
        );
    }
}

/// Core inner step of `sb2st` bulge-chasing in `f32` (8-wide AVX2 FMA) with `f64` Householder
/// scalar norm/tau, for `f32` `syevd`/`sygvd`.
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
    v_store_ptr: *mut f64,
    tau_store_ptr: *mut f64,
    slot_idx: usize,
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

    if record_vecs {
        unsafe {
            *tau_store_ptr.add(slot_idx) = tau64;
            let v_dst = core::slice::from_raw_parts_mut(v_store_ptr.add(slot_idx * b), b);
            for r in 0..len {
                v_dst[r] = v[r] as f64;
            }
            for slot in &mut v_dst[len..b] {
                *slot = 0.0;
            }
        }
    }

    if tau64 == 0.0 {
        return;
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

    for r in 0..len {
        p_vec[r] = 0.0f32;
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
        for r in 0..rows {
            y_vec[r] = 0.0f32;
        }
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
    v_store_ptr: *mut f64,
    tau_store_ptr: *mut f64,
    slot_idx: usize,
    record_vecs: bool,
) {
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
            v_store_ptr,
            tau_store_ptr,
            slot_idx,
            record_vecs,
        );
    }
}

/// Stage 2 CPU pipelined multi-threaded Householder bulge-chasing (`sb2st`):
/// reduces compact lower symmetric band `band_host` (`n x (b + 1)`) to tridiagonal `(d, e)` in
/// `f64`, optionally recording compact-WY wavefront blocks for GPU back-transformation.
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
    let is_f32 = size_of::<F>() == 4;
    let pool = stedc_pool();

    let mut grid = if compute_vecs {
        Some(ReflectorGrid::new(n, b))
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

    let progress: Vec<AtomicUsize> = (0..n_sweeps).map(|_| AtomicUsize::new(0)).collect();
    let d_ptr = d.as_mut_ptr() as usize;
    let e_ptr = e.as_mut_ptr() as usize;
    let (v_ptr, tau_ptr, p_s_max) = if let Some(ref mut g) = grid {
        (
            g.v_store.as_mut_ptr() as usize,
            g.tau_store.as_mut_ptr() as usize,
            g.s_max,
        )
    } else {
        (0usize, 0usize, 0usize)
    };

    if is_f32 {
        let mut ab = vec![0.0f32; n * ld_ab];
        for c in 0..n {
            let src = &band_host[c * stride_in..(c + 1) * stride_in];
            let dst = &mut ab[c * ld_ab..c * ld_ab + stride_in];
            for r in 0..stride_in {
                dst[r] = num_traits::ToPrimitive::to_f32(&src[r]).unwrap();
            }
        }
        let ab_ptr = ab.as_mut_ptr() as usize;

        if max_threads <= 1 {
            for k in 0..n_sweeps {
                let mut s = 0usize;
                while k + 1 + s * b < n {
                    let slot = if compute_vecs {
                        ((k / b) * p_s_max + s) * b + (k % b)
                    } else {
                        0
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
                                v_ptr as *mut f64,
                                tau_ptr as *mut f64,
                                slot,
                                compute_vecs,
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
                                v_ptr as *mut f64,
                                tau_ptr as *mut f64,
                                slot,
                                compute_vecs,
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
                                v_ptr as *mut f64,
                                tau_ptr as *mut f64,
                                slot,
                                compute_vecs,
                            );
                        }
                    }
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
                            while prog_ref[k - 1].load(Ordering::Acquire) < need {
                                core::hint::spin_loop();
                            }
                        }
                        let slot = if compute_vecs {
                            ((k / b) * p_s_max + s) * b + (k % b)
                        } else {
                            0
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
                                    v_ptr as *mut f64,
                                    tau_ptr as *mut f64,
                                    slot,
                                    compute_vecs,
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
                                    v_ptr as *mut f64,
                                    tau_ptr as *mut f64,
                                    slot,
                                    compute_vecs,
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
                                    v_ptr as *mut f64,
                                    tau_ptr as *mut f64,
                                    slot,
                                    compute_vecs,
                                );
                            }
                        }
                        s += 1;
                        prog_ref[k].store(s, Ordering::Release);
                    }
                    prog_ref[k].store(usize::MAX, Ordering::Release);
                    k += max_threads;
                }
            });
        }

        d[n - 2] = ab[(n - 2) * ld_ab] as f64;
        e[n - 2] = ab[(n - 2) * ld_ab + 1] as f64;
        d[n - 1] = ab[(n - 1) * ld_ab] as f64;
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

        if max_threads <= 1 {
            for k in 0..n_sweeps {
                let mut s = 0usize;
                while k + 1 + s * b < n {
                    let slot = if compute_vecs {
                        ((k / b) * p_s_max + s) * b + (k % b)
                    } else {
                        0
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
                                v_ptr as *mut f64,
                                tau_ptr as *mut f64,
                                slot,
                                compute_vecs,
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
                                v_ptr as *mut f64,
                                tau_ptr as *mut f64,
                                slot,
                                compute_vecs,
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
                                v_ptr as *mut f64,
                                tau_ptr as *mut f64,
                                slot,
                                compute_vecs,
                            );
                        }
                    }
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
                            while prog_ref[k - 1].load(Ordering::Acquire) < need {
                                core::hint::spin_loop();
                            }
                        }
                        let slot = if compute_vecs {
                            ((k / b) * p_s_max + s) * b + (k % b)
                        } else {
                            0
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
                                    v_ptr as *mut f64,
                                    tau_ptr as *mut f64,
                                    slot,
                                    compute_vecs,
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
                                    v_ptr as *mut f64,
                                    tau_ptr as *mut f64,
                                    slot,
                                    compute_vecs,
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
                                    v_ptr as *mut f64,
                                    tau_ptr as *mut f64,
                                    slot,
                                    compute_vecs,
                                );
                            }
                        }
                        s += 1;
                        prog_ref[k].store(s, Ordering::Release);
                    }
                    prog_ref[k].store(usize::MAX, Ordering::Release);
                    k += max_threads;
                }
            });
        }

        d[n - 2] = ab[(n - 2) * ld_ab];
        e[n - 2] = ab[(n - 2) * ld_ab + 1];
        d[n - 1] = ab[(n - 1) * ld_ab];
    }

    let bt = grid.map(|g| g.build_back_transform(pool));
    (d, e, bt)
}

// ============================================================================
// Shared GPU Stage-2 Wave Back-Transform (`ormsb_wave_kernel`)
// ============================================================================

/// SMEM-fused batched wavefront back-transform kernel: applies `Z_sub -= V * (T * (V^T * Z_sub))`
/// for all disjoint Stage-2 bulge blocks in a wave simultaneously (3 storage buffers).
///
/// Grid: `(ceil(ncols / col_tile), num_blocks_in_wave, 1)`, Workgroup: `256` threads.
/// Shared memory:
/// - `f32` (`col_tile = 16`): `32*32 + 32*32 + 64*16 + 32*16 = 3584` floats = `14.0 KB <= 16 KB` WGSL.
/// - `f64` (`col_tile = 8`):  `32*32 + 32*32 + 64*8  + 32*8  = 2816` doubles = `22.0 KB <= 32 KB`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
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

    let mut s_v = Shared::<[F]>::new_slice(bb);
    let mut s_t = Shared::<[F]>::new_slice(bb);
    let mut s_z = Shared::<[F]>::new_slice(comptime!(2usize * TWO_STAGE_BAND * col_tile));
    let mut s_w = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * col_tile));

    // 1. Load V_packed (32 x 32) and T (32 x 32) into SMEM (4 elems/thread).
    let mut i = tid;
    while i < bb {
        s_v[i] = vt_data[vt_base + i];
        s_t[i] = vt_data[vt_base + bb + i];
        i += 256usize;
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
        iz += 256usize;
    }
    sync_cube();

    // 3. Compute W = V^T * Z_tile (`m x col_tile`):
    //    W[t, dc] = sum_{j=0..b} V_packed[j, t] * Z_tile[t + j, dc].
    let w_total = comptime!(TWO_STAGE_BAND * col_tile);
    let mut iw = tid;
    while iw < w_total {
        let t = iw & 31usize;
        let dc = iw >> 5usize;
        let mut acc = zero;
        if t < m && c0 + dc < ncols {
            let v_col = t * TWO_STAGE_BAND;
            let z_col = dc * 64usize + t;
            let mut j = 0usize;
            while j < TWO_STAGE_BAND {
                acc = fma(s_v[v_col + j], s_z[z_col + j], acc);
                j += 1usize;
            }
        }
        s_w[iw] = acc;
        iw += 256usize;
    }
    sync_cube();

    // 4. Compute Y = T * W (`m x col_tile`, upper-triangular T) into registers, then overwrite s_w.
    //    Since w_total <= 512 and block_size = 256, each thread owns at most 2 entries!
    let t0 = tid & 31usize;
    let dc0 = tid >> 5usize;
    let mut y0 = zero;
    if dc0 < col_tile && t0 < m && c0 + dc0 < ncols {
        let w_col = dc0 * TWO_STAGE_BAND;
        let mut q = t0;
        while q < m {
            y0 = fma(s_t[q * TWO_STAGE_BAND + t0], s_w[w_col + q], y0);
            q += 1usize;
        }
    }
    let idx1 = tid + 256usize;
    let t1 = idx1 & 31usize;
    let dc1 = idx1 >> 5usize;
    let mut y1 = zero;
    if idx1 < w_total && dc1 < col_tile && t1 < m && c0 + dc1 < ncols {
        let w_col = dc1 * TWO_STAGE_BAND;
        let mut q = t1;
        while q < m {
            y1 = fma(s_t[q * TWO_STAGE_BAND + t1], s_w[w_col + q], y1);
            q += 1usize;
        }
    }
    sync_cube();

    if tid < w_total {
        s_w[tid] = y0;
    }
    if idx1 < w_total {
        s_w[idx1] = y1;
    }
    sync_cube();

    // 5. Update Z_tile -= V * Y and write directly back to global Z (coalesced along rows).
    let mut io = tid;
    while io < z_total {
        let r = io & 63usize;
        let dc = io >> 6usize;
        let col = c0 + dc;
        if r < h && col < ncols {
            let t_lo = if r >= TWO_STAGE_BAND {
                r - TWO_STAGE_BAND + 1usize
            } else {
                0usize
            };
            let mut t_hi = r + 1usize;
            if t_hi > m {
                t_hi = m;
            }
            let w_col = dc * TWO_STAGE_BAND;
            let mut acc = s_z[io];
            let mut t = t_lo;
            while t < t_hi {
                acc = fma(
                    zero - s_v[t * TWO_STAGE_BAND + (r - t)],
                    s_w[w_col + t],
                    acc,
                );
                t += 1usize;
            }
            z[(r0 + r) + col * ldz] = acc;
        }
        io += 256usize;
    }
}

/// Apply a Stage-2 [`BandBackTransform`] (`Q_2`) in place to column-major matrix `z`
/// (`nrows x ncols`, leading dimension `ldz`) on GPU via wavefront-batched SMEM-fused kernels.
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
    let vt_handle = if is_f32 {
        let pool = stedc_pool();
        let len = bt.vt_data.len();
        let mut vt_f32 = vec![0.0f32; len];
        let src_ref = &bt.vt_data;
        let dst_ptr = vt_f32.as_mut_ptr() as usize;
        let chunk = len.div_ceil(pool.n_workers).max(16_384);
        pool.parallel_for(len.div_ceil(chunk), |ci| {
            let s = ci * chunk;
            let e = (s + chunk).min(len);
            let dst =
                unsafe { core::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(s), e - s) };
            for (d, &v) in dst.iter_mut().zip(&src_ref[s..e]) {
                *d = v as f32;
            }
        });
        client.create_from_slice(f32::as_bytes(&vt_f32))
    } else {
        client.create_from_slice(f64::as_bytes(&bt.vt_data))
    };
    let meta_handle = client.create_from_slice(u32::as_bytes(&bt.wave_meta));
    let vt_buf = RawBuf::new(&vt_handle, bt.vt_data.len());
    let meta_buf = RawBuf::new(&meta_handle, bt.wave_meta.len());

    let col_tile: usize = if is_f32 { 16 } else { 8 };
    let num_col_tiles = ncols.div_ceil(col_tile) as u32;

    for &(wave_off, wave_cnt) in &bt.waves {
        unsafe {
            ormsb_wave_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(num_col_tiles, wave_cnt as u32, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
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
    #[comptime] use_plane32: bool,
    #[comptime] sred_len: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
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
        let max_abs = block_reduce_max::<F>(local_max, 256usize, use_plane, num_warps);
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
        let tail_sq = block_reduce_sum::<F>(local_sq, 256usize, use_plane, num_warps);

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

        // Apply H_c to remaining panel columns (c + 1)..jb.
        let mut pass = 0usize;
        while pass < 4usize {
            let j = c + 1usize + pass * 8usize + warp;
            let active = j < jb;
            let mut dot = zero;
            if active {
                let j_base = (k0 + j) * lda;
                let mut r3 = c + lane;
                while r3 < m_p {
                    dot = fma(v_out[v_col + r3], a[(k0 + r3) + j_base], dot);
                    r3 += 32usize;
                }
            }
            let sum = warp32_reduce_sum::<F>(dot, lane, warp, &mut s_red, use_plane32);
            if active {
                let scale = -tau_c * sum;
                let j_base = (k0 + j) * lda;
                let mut r4 = c + lane;
                while r4 < m_p {
                    let idx = (k0 + r4) + j_base;
                    a[idx] = fma(scale, v_out[v_col + r4], a[idx]);
                    r4 += 32usize;
                }
            }
            pass += 1usize;
        }
        sync_cube();

        // Update column c of compact-WY T in s_t.
        let mut p_pass = 0usize;
        while p_pass < 4usize {
            let q = p_pass * 8usize + warp;
            let q_active = q < c;
            let mut g_part = zero;
            if q_active {
                let q_col = q * pm_pad;
                let mut r5 = c + lane;
                while r5 < m_p {
                    g_part = fma(v_out[q_col + r5], v_out[v_col + r5], g_part);
                    r5 += 32usize;
                }
            }
            let g_sum = warp32_reduce_sum::<F>(g_part, lane, warp, &mut s_red, use_plane32);
            if q_active && lane == 0usize {
                s_dots[q] = g_sum;
            }
            p_pass += 1usize;
        }
        sync_cube();

        if tid < c {
            let mut acc = zero;
            let mut q = tid;
            while q < c {
                acc = fma(s_t[q * BAND_STRIDE + tid], s_dots[q], acc);
                q += 1usize;
            }
            s_t[c * BAND_STRIDE + tid] = -tau_c * acc;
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
    #[comptime] use_plane32: bool,
    #[comptime] sred_len: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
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
        let max_abs = block_reduce_max::<F>(local_max, 256usize, use_plane, num_warps);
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
        let tail_sq = block_reduce_sum::<F>(local_sq, 256usize, use_plane, num_warps);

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

        // 3. Apply H_c to remaining columns (c + 1)..jr of M in v_out.
        let mut pass = 0usize;
        while pass < 4usize {
            let j = c + 1usize + pass * 8usize + warp;
            let active = j < jr;
            let mut dot = zero;
            if active {
                let j_off = j * pn_pad;
                let mut r3 = c + lane;
                while r3 < n_p {
                    dot = fma(v_out[col_off + r3], v_out[j_off + r3], dot);
                    r3 += 32usize;
                }
            }
            let sum = warp32_reduce_sum::<F>(dot, lane, warp, &mut s_red, use_plane32);
            if active {
                let scale = -tau_c * sum;
                let j_off = j * pn_pad;
                let mut r4 = c + lane;
                while r4 < n_p {
                    v_out[j_off + r4] = fma(scale, v_out[col_off + r4], v_out[j_off + r4]);
                    r4 += 32usize;
                }
            }
            pass += 1usize;
        }
        sync_cube();

        // 4. Update column c of compact-WY T_R in s_t.
        let mut p_pass = 0usize;
        while p_pass < 4usize {
            let q = p_pass * 8usize + warp;
            let q_active = q < c;
            let mut g_part = zero;
            if q_active {
                let q_col = q * pn_pad;
                let mut r5 = c + lane;
                while r5 < n_p {
                    g_part = fma(v_out[q_col + r5], v_out[col_off + r5], g_part);
                    r5 += 32usize;
                }
            }
            let g_sum = warp32_reduce_sum::<F>(g_part, lane, warp, &mut s_red, use_plane32);
            if q_active && lane == 0usize {
                s_dots[q] = g_sum;
            }
            p_pass += 1usize;
        }
        sync_cube();

        if tid < c {
            let mut acc = zero;
            let mut q = tid;
            while q < c {
                acc = fma(s_t[q * BAND_STRIDE + tid], s_dots[q], acc);
                q += 1usize;
            }
            s_t[c * BAND_STRIDE + tid] = -tau_c * acc;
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
    let use_plane32 = use_plane && num_warps == 8;
    let sred_len = if use_plane32 { 1usize } else { 256usize };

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
                use_plane32,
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
                    use_plane32,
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
    vl_store_ptr: *mut f64,
    taul_store_ptr: *mut f64,
    vr_store_ptr: *mut f64,
    taur_store_ptr: *mut f64,
    slot_idx: usize,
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

    // 1. Right Householder reflector P_{k,s} on columns i1..i2 eliminating B[row_elim, i1+1..i2].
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

    if record_vecs {
        unsafe {
            *taur_store_ptr.add(slot_idx) = tau_r;
            let dst = core::slice::from_raw_parts_mut(vr_store_ptr.add(slot_idx * b), b);
            dst[..len].copy_from_slice(&vr[..len]);
            for slot in &mut dst[len..b] {
                *slot = 0.0;
            }
        }
    }

    // 2. Apply P_{k,s} on the RIGHT to rows (row_elim + 1)..i2 (remaining bulge rows + diag block).
    if tau_r != 0.0 {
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

    // 3. Left Householder reflector Q_{k,s} on rows i1..i2 eliminating column B[i1+1..i2, i1].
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

    if record_vecs {
        unsafe {
            *taul_store_ptr.add(slot_idx) = tau_l;
            let dst = core::slice::from_raw_parts_mut(vl_store_ptr.add(slot_idx * b), b);
            dst[..len].copy_from_slice(&vl[..len]);
            for slot in &mut dst[len..b] {
                *slot = 0.0;
            }
        }
    }

    // 4. Apply Q_{k,s} on the LEFT to columns (i1 + 1)..i3 (diag block + next upper band block).
    if tau_l != 0.0 {
        let i3 = (i2 + b).min(n);
        let ncols = i3 - (i1 + 1);
        for c in 0..ncols {
            y_vec[c] = 0.0;
        }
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
    vl_store_ptr: *mut f64,
    taul_store_ptr: *mut f64,
    vr_store_ptr: *mut f64,
    taur_store_ptr: *mut f64,
    slot_idx: usize,
    record_vecs: bool,
) {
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
            vl_store_ptr,
            taul_store_ptr,
            vr_store_ptr,
            taur_store_ptr,
            slot_idx,
            record_vecs,
        );
    }
}

/// Core inner step of `gb2bd` bulge-chasing in `f32` (8-wide AVX2 FMA) with `f64` Householder
/// scalar norm/tau, for `f32` `gesvd`.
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
    vl_store_ptr: *mut f64,
    taul_store_ptr: *mut f64,
    vr_store_ptr: *mut f64,
    taur_store_ptr: *mut f64,
    slot_idx: usize,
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

    // 1. Right Householder reflector P_{k,s}.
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

    if record_vecs {
        unsafe {
            *taur_store_ptr.add(slot_idx) = tau_r64;
            let dst = core::slice::from_raw_parts_mut(vr_store_ptr.add(slot_idx * b), b);
            for j in 0..len {
                dst[j] = vr[j] as f64;
            }
            for slot in &mut dst[len..b] {
                *slot = 0.0;
            }
        }
    }

    if tau_r64 != 0.0 {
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

    // 3. Left Householder reflector Q_{k,s}.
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

    if record_vecs {
        unsafe {
            *taul_store_ptr.add(slot_idx) = tau_l64;
            let dst = core::slice::from_raw_parts_mut(vl_store_ptr.add(slot_idx * b), b);
            for r in 0..len {
                dst[r] = vl[r] as f64;
            }
            for slot in &mut dst[len..b] {
                *slot = 0.0;
            }
        }
    }

    if tau_l64 != 0.0 {
        let tau_l = tau_l64 as f32;
        let i3 = (i2 + b).min(n);
        let ncols = i3 - (i1 + 1);
        for c in 0..ncols {
            y_vec[c] = 0.0f32;
        }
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
    vl_store_ptr: *mut f64,
    taul_store_ptr: *mut f64,
    vr_store_ptr: *mut f64,
    taur_store_ptr: *mut f64,
    slot_idx: usize,
    record_vecs: bool,
) {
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
            vl_store_ptr,
            taul_store_ptr,
            vr_store_ptr,
            taur_store_ptr,
            slot_idx,
            record_vecs,
        );
    }
}

/// Stage 2 CPU pipelined multi-threaded Householder bulge-chasing (`gb2bd`):
/// reduces compact row-major upper band `band_host` (`n x (b + 1)`) to upper bidiagonal `(d, e)`
/// in `f64`, optionally recording both left (`Q_2`) and right (`P_2`) compact-WY wavefront
/// schedules for GPU back-transformation (`ormsb_gpu`).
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
    let is_f32 = size_of::<F>() == 4;
    let pool = stedc_pool();

    let mut left_grid = if compute_vecs {
        Some(ReflectorGrid::new(n, b))
    } else {
        None
    };
    let mut right_grid = if compute_vecs {
        Some(ReflectorGrid::new(n, b))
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

    let progress: Vec<AtomicUsize> = (0..n_sweeps).map(|_| AtomicUsize::new(0)).collect();
    let d_ptr = d.as_mut_ptr() as usize;
    let e_ptr = e.as_mut_ptr() as usize;
    let (vl_ptr, taul_ptr, vr_ptr, taur_ptr, p_s_max) =
        if let (Some(lg), Some(rg)) = (left_grid.as_mut(), right_grid.as_mut()) {
            (
                lg.v_store.as_mut_ptr() as usize,
                lg.tau_store.as_mut_ptr() as usize,
                rg.v_store.as_mut_ptr() as usize,
                rg.tau_store.as_mut_ptr() as usize,
                lg.s_max,
            )
        } else {
            (0usize, 0usize, 0usize, 0usize, 0usize)
        };

    if is_f32 {
        let mut ab = vec![0.0f32; n * ld_ab];
        for r in 0..n {
            let src = &band_host[r * stride_in..(r + 1) * stride_in];
            let dst = &mut ab[r * ld_ab + b..r * ld_ab + b + stride_in];
            for off in 0..stride_in {
                dst[off] = num_traits::ToPrimitive::to_f32(&src[off]).unwrap();
            }
        }
        let ab_ptr = ab.as_mut_ptr() as usize;

        if max_threads <= 1 {
            for k in 0..n_sweeps {
                let mut s = 0usize;
                while k + 1 + s * b < n {
                    let slot = if compute_vecs {
                        ((k / b) * p_s_max + s) * b + (k % b)
                    } else {
                        0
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
                                vl_ptr as *mut f64,
                                taul_ptr as *mut f64,
                                vr_ptr as *mut f64,
                                taur_ptr as *mut f64,
                                slot,
                                compute_vecs,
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
                                vl_ptr as *mut f64,
                                taul_ptr as *mut f64,
                                vr_ptr as *mut f64,
                                taur_ptr as *mut f64,
                                slot,
                                compute_vecs,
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
                                vl_ptr as *mut f64,
                                taul_ptr as *mut f64,
                                vr_ptr as *mut f64,
                                taur_ptr as *mut f64,
                                slot,
                                compute_vecs,
                            );
                        }
                    }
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
                            while prog_ref[k - 1].load(Ordering::Acquire) < need {
                                core::hint::spin_loop();
                            }
                        }
                        let slot = if compute_vecs {
                            ((k / b) * p_s_max + s) * b + (k % b)
                        } else {
                            0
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
                                    vl_ptr as *mut f64,
                                    taul_ptr as *mut f64,
                                    vr_ptr as *mut f64,
                                    taur_ptr as *mut f64,
                                    slot,
                                    compute_vecs,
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
                                    vl_ptr as *mut f64,
                                    taul_ptr as *mut f64,
                                    vr_ptr as *mut f64,
                                    taur_ptr as *mut f64,
                                    slot,
                                    compute_vecs,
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
                                    vl_ptr as *mut f64,
                                    taul_ptr as *mut f64,
                                    vr_ptr as *mut f64,
                                    taur_ptr as *mut f64,
                                    slot,
                                    compute_vecs,
                                );
                            }
                        }
                        s += 1;
                        prog_ref[k].store(s, Ordering::Release);
                    }
                    prog_ref[k].store(usize::MAX, Ordering::Release);
                    k += max_threads;
                }
            });
        }

        d[n - 2] = ab[(n - 2) * ld_ab + b] as f64;
        e[n - 2] = ab[(n - 2) * ld_ab + b + 1] as f64;
        d[n - 1] = ab[(n - 1) * ld_ab + b] as f64;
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

        if max_threads <= 1 {
            for k in 0..n_sweeps {
                let mut s = 0usize;
                while k + 1 + s * b < n {
                    let slot = if compute_vecs {
                        ((k / b) * p_s_max + s) * b + (k % b)
                    } else {
                        0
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
                                vl_ptr as *mut f64,
                                taul_ptr as *mut f64,
                                vr_ptr as *mut f64,
                                taur_ptr as *mut f64,
                                slot,
                                compute_vecs,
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
                                vl_ptr as *mut f64,
                                taul_ptr as *mut f64,
                                vr_ptr as *mut f64,
                                taur_ptr as *mut f64,
                                slot,
                                compute_vecs,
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
                                vl_ptr as *mut f64,
                                taul_ptr as *mut f64,
                                vr_ptr as *mut f64,
                                taur_ptr as *mut f64,
                                slot,
                                compute_vecs,
                            );
                        }
                    }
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
                            while prog_ref[k - 1].load(Ordering::Acquire) < need {
                                core::hint::spin_loop();
                            }
                        }
                        let slot = if compute_vecs {
                            ((k / b) * p_s_max + s) * b + (k % b)
                        } else {
                            0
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
                                    vl_ptr as *mut f64,
                                    taul_ptr as *mut f64,
                                    vr_ptr as *mut f64,
                                    taur_ptr as *mut f64,
                                    slot,
                                    compute_vecs,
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
                                    vl_ptr as *mut f64,
                                    taul_ptr as *mut f64,
                                    vr_ptr as *mut f64,
                                    taur_ptr as *mut f64,
                                    slot,
                                    compute_vecs,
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
                                    vl_ptr as *mut f64,
                                    taul_ptr as *mut f64,
                                    vr_ptr as *mut f64,
                                    taur_ptr as *mut f64,
                                    slot,
                                    compute_vecs,
                                );
                            }
                        }
                        s += 1;
                        prog_ref[k].store(s, Ordering::Release);
                    }
                    prog_ref[k].store(usize::MAX, Ordering::Release);
                    k += max_threads;
                }
            });
        }

        d[n - 2] = ab[(n - 2) * ld_ab + b];
        e[n - 2] = ab[(n - 2) * ld_ab + b + 1];
        d[n - 1] = ab[(n - 1) * ld_ab + b];
    }

    let bt = match (left_grid, right_grid) {
        (Some(lg), Some(rg)) => {
            Some((lg.build_back_transform(pool), rg.build_back_transform(pool)))
        }
        _ => None,
    };

    (d, e, bt)
}
