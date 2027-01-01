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

use crate::blas1::REDUCE_BLOCK_SIZE;
use crate::blas3::{gemm_submatrix, gemm_tri_submatrix};
use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::{Transpose, Uplo};
use crate::eigen::{
    StedcPool, gemm_cpu_f32, gemm_cpu_f32_lower, mirror_lower_to_upper_cpu_f32,
    mirror_lower_to_upper_sub_kernel, padded_ld_f32, stedc_pool,
};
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

/// Runtime toggle (set only during one-shot benchmark stage profiling) for detailed per-stage
/// timing breakdown of `sy2sb_gpu`, `sb2st_cpu`, `ormsb_gpu`, `ge2gb_gpu`, and `gb2bd_cpu`.
pub(crate) static SPECTRAL_PROFILE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[inline]
pub(crate) fn spectral_profile_on() -> bool {
    SPECTRAL_PROFILE.load(Ordering::Relaxed)
}

// ============================================================================
// Register-resident 1-warp-per-column panel QR + fused Gram helpers
// ============================================================================

#[inline]
fn supports_reg_panel32(client: &Client) -> bool {
    let hw = &client.properties().hardware;
    client
        .features()
        .plane
        .contains(cubecl::features::Plane::Ops)
        && hw.plane_size_min == 32
        && hw.plane_size_max == 32
        && hw.max_units_per_cube >= 1024
        && hw.max_cube_dim.0 >= 32
        && hw.max_cube_dim.1 >= 32
}

/// Maximum panel height `h` and mode (`use_plane32`) supported by the 1024-thread 1-warp-per-column
/// register-resident panel QR/LQ kernels on this device and precision (`(0, false)` if unsupported).
///
/// - When `use_plane32 == true` (fixed 32-lane warps such as NVIDIA/Apple): 1 `sync_cube()`/col.
/// - When `use_plane32 == false` (portable 1024-thread SMEM reduction, e.g. Intel Mesa ANV SIMD8/16
///   or AMD wave64): 3 `sync_cube()`/col, zero `plane_*` ops, zero global memory traffic across
///   all 32 columns, `<= 12.8 KB` `f32` SMEM.
#[inline]
fn reg_panel_config<F: Float>(client: &Client) -> (usize, bool) {
    let hw = &client.properties().hardware;
    let max_smem = hw.max_shared_memory_size as usize;
    let elem = size_of::<F>();
    if supports_reg_panel32(client) {
        // SMEM: sv (2*max_h) + s_tau (32) + s_g (32*33) + s_t (32*33) = 2*max_h + 2144 elems.
        let fixed = TWO_STAGE_BAND + 2 * TWO_STAGE_BAND * BAND_STRIDE;
        let max_h = if elem == 4 && max_smem >= (2 * 1024 + fixed) * elem {
            1024
        } else if max_smem >= (2 * 512 + fixed) * elem {
            512
        } else if max_smem >= (2 * 256 + fixed) * elem {
            256
        } else if max_smem >= (2 * 128 + fixed) * elem {
            128
        } else {
            0
        };
        return (max_h, max_h > 0);
    }
    if hw.max_units_per_cube >= 1024 && hw.max_cube_dim.0 >= 32 && hw.max_cube_dim.1 >= 32 {
        // SMEM: sv (max_h) + s_dot_or_t (32*33) + s_g (32*33) + s_tau/s_top/s_c/s_c2 (4*32) + s_scalar (8)
        //     = max_h + 2248 elems (`10.78 KB` for f32 max_h=512, `12.78 KB` for f32 max_h=1024).
        let fixed = 4 * TWO_STAGE_BAND + 8 + 2 * TWO_STAGE_BAND * BAND_STRIDE;
        let max_h = if elem == 4 && max_smem >= (1024 + fixed) * elem {
            1024
        } else if max_smem >= (512 + fixed) * elem {
            512
        } else if max_smem >= (256 + fixed) * elem {
            256
        } else if max_smem >= (128 + fixed) * elem {
            128
        } else {
            0
        };
        return (max_h, false);
    }
    (0, false)
}

#[inline]
fn reg_r_per_lane(h: usize) -> usize {
    if h <= 128 {
        4
    } else if h <= 256 {
        8
    } else if h <= 512 {
        16
    } else {
        32
    }
}

#[inline]
fn portable_sv_cap<F: Float>(h: usize) -> usize {
    if h <= 512 {
        512
    } else if size_of::<F>() == 4 && h <= 1024 {
        1024
    } else {
        1
    }
}

/// One-warp-per-column register-resident Householder QR factorization + fused strictly-upper
/// Gram `G = V^T V` builder for an `h x n_cols` panel (`jb <= n_cols <= 32`, `h <= r_per_lane * 32`,
/// `CubeDim::new_2d(32, 32)` = 1024 threads).
///
/// Warp `w` owns column `w` in `reg[0..r_per_lane]`, and lane `l` owns rows `r = l + i * 32`.
/// Double-buffering `sv` yields **1 `sync_cube()` per column** with warps `w < c` accumulating
/// `s_g[c * BAND_STRIDE + w] = V[:, w]^T v_c` simultaneously while warps `w > c` apply `H_c`
/// to the remaining panel columns.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn two_stage_reg_qr_and_gram<F: Float>(
    reg: &Sequence<RuntimeCell<F>>,
    sv: &mut Shared<[F]>,
    s_tau: &mut Shared<[F]>,
    s_g: &mut Shared<[F]>,
    h: usize,
    n_cols: usize,
    jb: usize,
    #[comptime] r_per_lane: usize,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let max_h = comptime!(r_per_lane * 32usize);
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut c = 0usize;
    while c < jb {
        let buf_off = (c & 1usize) * max_h;

        if warp == c {
            let v0 = reg.index(0usize).read();
            let alpha = plane_shuffle(v0, c as u32);
            let mut max_v = select(lane >= c && lane < h, F::abs(v0), zero);
            let mut raw_sq = select(lane > c && lane < h, v0 * v0, zero);
            #[unroll]
            for i in 1..r_per_lane {
                let r = lane + i * 32usize;
                let val = reg.index(i).read();
                let valid = r < h;
                max_v = F::max(max_v, select(valid, F::abs(val), zero));
                raw_sq += select(valid, val * val, zero);
            }

            let blk_max = plane_max(max_v);
            let blk_raw_sq = plane_sum(raw_sq);

            let mut tau_c = zero;
            let mut v_scale = zero;
            let mut beta = alpha;

            if blk_max != zero {
                if blk_max >= F::new(1e-12_f32) && blk_max <= F::new(1e12_f32) {
                    if blk_raw_sq != zero {
                        let norm = F::sqrt(alpha * alpha + blk_raw_sq);
                        beta = select(alpha >= zero, zero - norm, norm);
                        tau_c = (beta - alpha) / beta;
                        v_scale = one / (alpha - beta);
                    }
                } else {
                    let inv_scale = one / blk_max;
                    let s0 = v0 * inv_scale;
                    let mut scaled_sq = select(lane > c && lane < h, s0 * s0, zero);
                    #[unroll]
                    for i in 1..r_per_lane {
                        let r = lane + i * 32usize;
                        let s = reg.index(i).read() * inv_scale;
                        scaled_sq += select(r < h, s * s, zero);
                    }
                    let blk_sq = plane_sum(scaled_sq);
                    if blk_sq != zero {
                        let alpha_s = alpha * inv_scale;
                        let norm = blk_max * F::sqrt(alpha_s * alpha_s + blk_sq);
                        beta = select(alpha >= zero, zero - norm, norm);
                        tau_c = (beta - alpha) / beta;
                        v_scale = one / (alpha - beta);
                    }
                }
            }

            if lane == 0usize {
                s_tau[c] = tau_c;
            }

            if tau_c != zero {
                let scaled0 = v0 * v_scale;
                let nv0 = select(lane == c, beta, select(lane > c && lane < h, scaled0, v0));
                reg.index(0usize).store(nv0);
                sv[buf_off + lane] =
                    select(lane == c, one, select(lane > c && lane < h, scaled0, zero));
                #[unroll]
                for i in 1..r_per_lane {
                    let r = lane + i * 32usize;
                    let scaled = reg.index(i).read() * v_scale;
                    reg.index(i).store(scaled);
                    if r < h {
                        sv[buf_off + r] = scaled;
                    }
                }
            } else {
                let nv0 = select(lane > c && lane < h, zero, v0);
                reg.index(0usize).store(nv0);
                #[unroll]
                for i in 1..r_per_lane {
                    reg.index(i).store(zero);
                }
            }
        }

        sync_cube();

        let tau_c = s_tau[c];
        if tau_c != zero {
            if warp < c {
                // Since warp < c, every row r >= c satisfies r > warp, so `reg` already holds the
                // exact reflector tail V[r, warp] on rows c..h.
                let v0 = reg.index(0usize).read();
                let mut acc = select(lane >= c && lane < h, v0 * sv[buf_off + lane], zero);
                #[unroll]
                for i in 1..r_per_lane {
                    let r = lane + i * 32usize;
                    if r < h {
                        acc = fma(reg.index(i).read(), sv[buf_off + r], acc);
                    }
                }
                let dot = plane_sum(acc);
                if lane == 0usize {
                    s_g[c * BAND_STRIDE + warp] = dot;
                }
            } else if warp > c && warp < n_cols {
                let v0 = reg.index(0usize).read();
                let top = plane_shuffle(v0, c as u32);
                let mut acc = select(lane > c && lane < h, sv[buf_off + lane] * v0, zero);
                #[unroll]
                for i in 1..r_per_lane {
                    let r = lane + i * 32usize;
                    if r < h {
                        acc = fma(sv[buf_off + r], reg.index(i).read(), acc);
                    }
                }
                let factor = tau_c * (top + plane_sum(acc));
                let new_v0 = select(
                    lane == c,
                    top - factor,
                    select(
                        lane > c && lane < h,
                        fma(zero - factor, sv[buf_off + lane], v0),
                        v0,
                    ),
                );
                reg.index(0usize).store(new_v0);
                #[unroll]
                for i in 1..r_per_lane {
                    let r = lane + i * 32usize;
                    if r < h {
                        let cur = reg.index(i).read();
                        reg.index(i).store(fma(zero - factor, sv[buf_off + r], cur));
                    }
                }
            }
        }

        c += 1usize;
    }
}

/// Portable 1024-thread (`32 x 32`) register-resident Householder QR + fused Gram `G = V^T V`
/// builder with **zero `plane_*` operations** and **zero global memory traffic across all 32
/// columns** (3 `sync_cube()` barriers/col, `10.8 KB` `f32` SMEM at `h <= 512`).
///
/// Safe on dynamic-subgroup GPUs such as Intel Mesa ANV (SIMD8/16/32) and AMD wave64.
/// Reuses `s_dot` (`32 x 33`) as `s_t` after the loop finishes.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn two_stage_reg_qr_and_gram_portable<F: Float>(
    reg: &Sequence<RuntimeCell<F>>,
    sv: &mut Shared<[F]>,
    s_tau: &mut Shared<[F]>,
    s_g: &mut Shared<[F]>,
    s_dot: &mut Shared<[F]>,
    h: usize,
    n_cols: usize,
    jb: usize,
    #[comptime] r_per_lane: usize,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut s_top = Shared::<[F]>::new_slice(TWO_STAGE_BAND);
    let mut s_c = Shared::<[F]>::new_slice(TWO_STAGE_BAND);
    let mut s_c2 = Shared::<[F]>::new_slice(TWO_STAGE_BAND);
    let mut s_scalar = Shared::<[F]>::new_slice(8usize);

    // 0. Prefetch column 0's (alpha, max_abs, raw_sq) from warp 0's registers.
    if jb > 0usize && warp == 0usize {
        let v0 = reg.index(0usize).read();
        if lane == 0usize {
            s_scalar[0] = v0;
        }
        let mut n_max = select(lane < h, F::abs(v0), zero);
        let mut n_sq = select(lane > 0usize && lane < h, v0 * v0, zero);
        #[unroll]
        for i in 1..r_per_lane {
            let r = lane + i * 32usize;
            let val = reg.index(i).read();
            let valid = r < h;
            n_max = F::max(n_max, select(valid, F::abs(val), zero));
            n_sq += select(valid, val * val, zero);
        }
        s_c[lane] = n_max;
        s_c2[lane] = n_sq;
    }
    sync_cube();

    let mut c = 0usize;
    while c < jb {
        // 1. Warp c computes Householder (beta, tau, v_scale) from prefetched s_c/s_c2,
        //    scales its registers, and writes v_c into sv[0..h].
        if warp == c {
            let mut blk_max = zero;
            let mut sq0 = zero;
            let mut sq1 = zero;
            let mut sq2 = zero;
            let mut sq3 = zero;
            let mut q = 0usize;
            while q < 32usize {
                let m0 = F::max(s_c[q], s_c[q + 1usize]);
                let m1 = F::max(s_c[q + 2usize], s_c[q + 3usize]);
                blk_max = F::max(blk_max, F::max(m0, m1));
                sq0 += s_c2[q];
                sq1 += s_c2[q + 1usize];
                sq2 += s_c2[q + 2usize];
                sq3 += s_c2[q + 3usize];
                q += 4usize;
            }
            let blk_raw_sq = (sq0 + sq1) + (sq2 + sq3);
            let alpha = s_scalar[0];

            if blk_max == zero || (blk_max >= F::new(1e-12_f32) && blk_max <= F::new(1e12_f32)) {
                let mut tau_c = zero;
                let mut v_scale = zero;
                let mut beta = alpha;
                if blk_max != zero && blk_raw_sq != zero {
                    let norm = F::sqrt(alpha * alpha + blk_raw_sq);
                    beta = select(alpha >= zero, zero - norm, norm);
                    tau_c = (beta - alpha) / beta;
                    v_scale = one / (alpha - beta);
                }
                if lane == 0usize {
                    s_tau[c] = tau_c;
                    s_scalar[4] = zero;
                }
                let v0 = reg.index(0usize).read();
                if tau_c != zero {
                    let scaled0 = v0 * v_scale;
                    let nv0 = select(lane == c, beta, select(lane > c && lane < h, scaled0, v0));
                    reg.index(0usize).store(nv0);
                    sv[lane] = select(lane == c, one, select(lane > c && lane < h, scaled0, zero));
                    #[unroll]
                    for i in 1..r_per_lane {
                        let r = lane + i * 32usize;
                        let scaled = reg.index(i).read() * v_scale;
                        reg.index(i).store(scaled);
                        if r < h {
                            sv[r] = scaled;
                        }
                    }
                } else {
                    let nv0 = select(lane > c && lane < h, zero, v0);
                    reg.index(0usize).store(nv0);
                    #[unroll]
                    for i in 1..r_per_lane {
                        reg.index(i).store(zero);
                    }
                }
            } else if lane == 0usize {
                s_scalar[1] = blk_max;
                s_scalar[4] = one;
            }
        }
        sync_cube();

        // Workgroup-uniform extreme-scale fallback (rarely taken).
        if s_scalar[4] != zero {
            let blk_max = s_scalar[1];
            let inv_scale = one / blk_max;
            if warp == c {
                let v0 = reg.index(0usize).read();
                let s0 = v0 * inv_scale;
                let mut scaled_sq = select(lane > c && lane < h, s0 * s0, zero);
                #[unroll]
                for i in 1..r_per_lane {
                    let r = lane + i * 32usize;
                    let s = reg.index(i).read() * inv_scale;
                    scaled_sq += select(r < h, s * s, zero);
                }
                s_c2[lane] = scaled_sq;
            }
            sync_cube();
            if warp == c {
                let mut blk_sq = zero;
                let mut q = 0usize;
                while q < 32usize {
                    blk_sq += s_c2[q];
                    q += 1usize;
                }
                let alpha = s_scalar[0];
                let mut tau_c = zero;
                let mut v_scale = zero;
                let mut beta = alpha;
                if blk_sq != zero {
                    let alpha_s = alpha * inv_scale;
                    let norm = blk_max * F::sqrt(alpha_s * alpha_s + blk_sq);
                    beta = select(alpha >= zero, zero - norm, norm);
                    tau_c = (beta - alpha) / beta;
                    v_scale = one / (alpha - beta);
                }
                if lane == 0usize {
                    s_tau[c] = tau_c;
                }
                let v0 = reg.index(0usize).read();
                if tau_c != zero {
                    let scaled0 = v0 * v_scale;
                    let nv0 = select(lane == c, beta, select(lane > c && lane < h, scaled0, v0));
                    reg.index(0usize).store(nv0);
                    sv[lane] = select(lane == c, one, select(lane > c && lane < h, scaled0, zero));
                    #[unroll]
                    for i in 1..r_per_lane {
                        let r = lane + i * 32usize;
                        let scaled = reg.index(i).read() * v_scale;
                        reg.index(i).store(scaled);
                        if r < h {
                            sv[r] = scaled;
                        }
                    }
                } else {
                    let nv0 = select(lane > c && lane < h, zero, v0);
                    reg.index(0usize).store(nv0);
                    #[unroll]
                    for i in 1..r_per_lane {
                        reg.index(i).store(zero);
                    }
                }
            }
            sync_cube();
        }

        // 2. All warps w != c compute partial dot products into s_dot[w * 33 + lane].
        let tau_c = s_tau[c];
        if tau_c != zero {
            if warp < c {
                let v0 = reg.index(0usize).read();
                let mut acc = select(lane >= c && lane < h, v0 * sv[lane], zero);
                #[unroll]
                for i in 1..r_per_lane {
                    let r = lane + i * 32usize;
                    if r < h {
                        acc = fma(reg.index(i).read(), sv[r], acc);
                    }
                }
                s_dot[warp * BAND_STRIDE + lane] = acc;
            } else if warp > c && warp < n_cols {
                let v0 = reg.index(0usize).read();
                if lane == c {
                    s_top[warp] = v0;
                }
                let mut acc = select(lane > c && lane < h, sv[lane] * v0, zero);
                #[unroll]
                for i in 1..r_per_lane {
                    let r = lane + i * 32usize;
                    if r < h {
                        acc = fma(sv[r], reg.index(i).read(), acc);
                    }
                }
                s_dot[warp * BAND_STRIDE + lane] = acc;
            }
        }
        sync_cube();

        // 3. Reduce dots in SMEM, write s_g[c, w], apply H_c to reg, and prefetch column c + 1.
        let next_c = c + 1usize;
        if tau_c != zero && warp < c {
            if lane == 0usize {
                let base = warp * BAND_STRIDE;
                let mut d0 = zero;
                let mut d1 = zero;
                let mut d2 = zero;
                let mut d3 = zero;
                let mut q = 0usize;
                while q < 32usize {
                    d0 += s_dot[base + q];
                    d1 += s_dot[base + q + 1usize];
                    d2 += s_dot[base + q + 2usize];
                    d3 += s_dot[base + q + 3usize];
                    q += 4usize;
                }
                s_g[c * BAND_STRIDE + warp] = (d0 + d1) + (d2 + d3);
            }
        } else if warp > c && warp < n_cols {
            if tau_c != zero {
                let base = warp * BAND_STRIDE;
                let mut d0 = zero;
                let mut d1 = zero;
                let mut d2 = zero;
                let mut d3 = zero;
                let mut q = 0usize;
                while q < 32usize {
                    d0 += s_dot[base + q];
                    d1 += s_dot[base + q + 1usize];
                    d2 += s_dot[base + q + 2usize];
                    d3 += s_dot[base + q + 3usize];
                    q += 4usize;
                }
                let factor = tau_c * (s_top[warp] + ((d0 + d1) + (d2 + d3)));
                let v0 = reg.index(0usize).read();
                let new_v0 = select(
                    lane == c,
                    v0 - factor,
                    select(lane > c && lane < h, fma(zero - factor, sv[lane], v0), v0),
                );
                reg.index(0usize).store(new_v0);
                #[unroll]
                for i in 1..r_per_lane {
                    let r = lane + i * 32usize;
                    if r < h {
                        let cur = reg.index(i).read();
                        reg.index(i).store(fma(zero - factor, sv[r], cur));
                    }
                }
            }
            if warp == next_c && next_c < jb {
                let nv0 = reg.index(0usize).read();
                if lane == next_c {
                    s_scalar[0] = nv0;
                }
                let mut n_max = select(lane >= next_c && lane < h, F::abs(nv0), zero);
                let mut n_sq = select(lane > next_c && lane < h, nv0 * nv0, zero);
                #[unroll]
                for i in 1..r_per_lane {
                    let r = lane + i * 32usize;
                    let val = reg.index(i).read();
                    let valid = r < h;
                    n_max = F::max(n_max, select(valid, F::abs(val), zero));
                    n_sq += select(valid, val * val, zero);
                }
                s_c[lane] = n_max;
                s_c2[lane] = n_sq;
            }
        }
        sync_cube();

        c += 1usize;
    }
}

/// Warp-0 compact-WY upper-triangular `T` builder from fused `s_tau` and `s_g` (0 barriers).
#[cube]
#[allow(clippy::collapsible_if)]
fn two_stage_reg_build_t<F: Float>(
    s_tau: &Shared<[F]>,
    s_g: &Shared<[F]>,
    s_t: &mut Shared<[F]>,
    t_out: &mut [F],
    jb: usize,
    jb_pad: usize,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let zero = F::new(0.0_f32);

    if warp == 0usize && lane < jb_pad {
        if lane < jb {
            let mut cz = 0usize;
            while cz < lane {
                t_out[lane + cz * jb_pad] = zero;
                cz += 1usize;
            }
            let mut ct = lane;
            while ct < jb {
                let tc = s_tau[ct];
                let val = if tc == zero {
                    zero
                } else if ct == lane {
                    tc
                } else {
                    let mut acc = zero;
                    let mut q = lane;
                    while q < ct {
                        acc = fma(s_t[q * BAND_STRIDE + lane], s_g[ct * BAND_STRIDE + q], acc);
                        q += 1usize;
                    }
                    (zero - tc) * acc
                };
                s_t[ct * BAND_STRIDE + lane] = val;
                t_out[lane + ct * jb_pad] = val;
                ct += 1usize;
            }
            let mut cp = jb;
            while cp < jb_pad {
                t_out[lane + cp * jb_pad] = zero;
                cp += 1usize;
            }
        } else {
            let mut cp = 0usize;
            while cp < jb_pad {
                t_out[lane + cp * jb_pad] = zero;
                cp += 1usize;
            }
        }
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

/// Register-resident 1-warp-per-column panel Householder QR + fused Gram + compact-WY `T` builder
/// for `sy2sb` (5 storage buffers, `CubeDim::new_2d(32, 32)` = 1024 threads):
/// - `use_plane32 == true`: 1 barrier/col via warp-32 plane ops.
/// - `use_plane32 == false`: 3 barriers/col via SMEM reduction (0 plane ops, 0 global bounce).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn sy2sb_panel_qr_reg_kernel<F: Float>(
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
    #[comptime] r_per_lane: usize,
    #[comptime] use_plane32: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32usize + lane;
    let max_h = comptime!(r_per_lane * 32usize);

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

    let sv_len = comptime!(if use_plane32 { 2usize * max_h } else { max_h });
    let mut sv = Shared::<[F]>::new_slice(sv_len);
    let mut s_tau = Shared::<[F]>::new_slice(TWO_STAGE_BAND);
    let mut s_g = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_t = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));

    // 1. Coalesced load of A[r0..r0+m_p, k0..k0+b_cols] into 1-warp-per-column registers.
    let col_base = (k0 + warp) * lda;
    let mut reg = Sequence::<RuntimeCell<F>>::new();
    #[unroll]
    for i in 0..r_per_lane {
        let r = lane + i * 32usize;
        let val = if warp < b_cols && r < m_p {
            a[(r0 + r) + col_base]
        } else {
            zero
        };
        reg.push(RuntimeCell::new(val));
    }

    // 2. Register-resident Householder QR + fused Gram G = V^T V.
    if comptime!(use_plane32) {
        two_stage_reg_qr_and_gram::<F>(
            &reg, &mut sv, &mut s_tau, &mut s_g, m_p, b_cols, jb, r_per_lane,
        );
        sync_cube();
    } else {
        two_stage_reg_qr_and_gram_portable::<F>(
            &reg, &mut sv, &mut s_tau, &mut s_g, &mut s_t, m_p, b_cols, jb, r_per_lane,
        );
    }

    // 3. Coalesced store of tau, A, and unit-lower V (including padded rows/cols).
    if tid < jb {
        tau_out[k0 + tid] = s_tau[tid];
    }
    if warp < b_cols {
        #[unroll]
        for i in 0..r_per_lane {
            let r = lane + i * 32usize;
            if r < m_p {
                a[(r0 + r) + col_base] = reg.index(i).read();
            }
        }
    }
    if warp < jb {
        let v_col_vw = warp * pm_pad;
        let v_col_wv = (jb_pad + warp) * pm_pad;
        #[unroll]
        for i in 0..r_per_lane {
            let r = lane + i * 32usize;
            if r < pm_pad {
                let val = if r >= m_p {
                    zero
                } else if comptime!(i == 0) {
                    select(
                        lane < warp,
                        zero,
                        select(lane == warp, one, reg.index(0usize).read()),
                    )
                } else {
                    reg.index(i).read()
                };
                vw_panel[v_col_vw + r] = val;
                wv_panel[v_col_wv + r] = val;
            }
        }
    } else if warp < jb_pad {
        let v_col_vw = warp * pm_pad;
        let v_col_wv = (jb_pad + warp) * pm_pad;
        #[unroll]
        for i in 0..r_per_lane {
            let r = lane + i * 32usize;
            if r < pm_pad {
                vw_panel[v_col_vw + r] = zero;
                wv_panel[v_col_wv + r] = zero;
            }
        }
    }

    // 4. Warp 0 builds upper-triangular T from s_g & s_tau and stores t_out.
    two_stage_reg_build_t::<F>(&s_tau, &s_g, &mut s_t, t_out, jb, jb_pad);
}

/// Portable 1-CTA 256-thread (`32 x 8`) panel Householder QR + compact-WY `T` builder for `sy2sb`
/// (5 storage buffers, `<= 9.5 KB` `f32` SMEM, **5 `sync_cube()` barriers per column**).
///
/// Caches the active reflector `v_c` in SMEM `s_v`, fuses next-column `(max_abs, raw_sq)` prefetch
/// directly into the Step-4 trailing update, and reduces 8-lane partial sums serially in SMEM
/// (1 barrier instead of 4/9) with a workgroup-uniform fallback for extreme scales (`< 1e-12` or
/// `> 1e12`). All `sync_cube()` calls are strictly workgroup-uniform for WGSL compliance.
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
    #[comptime] sv_cap: usize,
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
    let mut s_scalar = Shared::<[F]>::new_slice(8usize);
    let mut s_red = Shared::<[F]>::new_slice(256usize);
    let mut s_v = Shared::<[F]>::new_slice(sv_cap);

    // Zero s_t and prefetch column 0's (max_abs, raw_sq) in col_grp == 0.
    let mut iz = tid;
    while iz < comptime!(TWO_STAGE_BAND * BAND_STRIDE) {
        s_t[iz] = zero;
        iz += 256usize;
    }
    if jb > 0usize && col_grp == 0usize {
        let col0_base = k0 * lda;
        let mut n_max = zero;
        let mut n_sq = zero;
        let mut r = sub_lane;
        while r < m_p {
            let val = a[(r0 + r) + col0_base];
            let av = F::abs(val);
            if av > n_max {
                n_max = av;
            }
            if r > 0usize {
                n_sq = fma(val, val, n_sq);
            }
            r += 8usize;
        }
        s_red[sub_lane] = n_max;
        s_red[8usize + sub_lane] = n_sq;
    }
    sync_cube();

    let mut c = 0usize;
    while c < jb {
        let col_base = (k0 + c) * lda;

        // 1. Reduce prefetched 8-way (max_abs, raw_sq) in tid == 0 -> Householder parameters.
        if tid == 0usize {
            let mut max_val = zero;
            let mut raw_sq = zero;
            let mut i = 0usize;
            while i < 8usize {
                let mv = s_red[i];
                if mv > max_val {
                    max_val = mv;
                }
                raw_sq += s_red[8usize + i];
                i += 1usize;
            }
            let alpha = a[(r0 + c) + col_base];
            s_scalar[4] = zero;
            if max_val == zero {
                tau_out[k0 + c] = zero;
                s_scalar[1] = zero;
                s_scalar[2] = zero;
            } else if max_val >= F::new(1e-12_f32) && max_val <= F::new(1e12_f32) {
                if raw_sq == zero {
                    tau_out[k0 + c] = zero;
                    s_scalar[1] = zero;
                    s_scalar[2] = zero;
                } else {
                    let norm = F::sqrt(alpha * alpha + raw_sq);
                    let beta = if alpha >= zero { zero - norm } else { norm };
                    let tau = (beta - alpha) / beta;
                    let inv_denom = one / (alpha - beta);
                    a[(r0 + c) + col_base] = beta;
                    tau_out[k0 + c] = tau;
                    s_scalar[1] = inv_denom;
                    s_scalar[2] = tau;
                }
            } else {
                s_scalar[0] = max_val;
                s_scalar[4] = one;
            }
        }
        sync_cube();

        // Workgroup-uniform scaled norm fallback for extreme-scale columns (< 1e-12 or > 1e12).
        if s_scalar[4] != zero {
            let max_val = s_scalar[0];
            let inv_max = one / max_val;
            if col_grp == 0usize {
                let mut lsq = zero;
                let mut r2 = c + 1usize + sub_lane;
                while r2 < m_p {
                    let s = a[(r0 + r2) + col_base] * inv_max;
                    lsq = fma(s, s, lsq);
                    r2 += 8usize;
                }
                s_red[8usize + sub_lane] = lsq;
            }
            sync_cube();
            if tid == 0usize {
                let mut tail_sq = zero;
                let mut i = 0usize;
                while i < 8usize {
                    tail_sq += s_red[8usize + i];
                    i += 1usize;
                }
                let alpha = a[(r0 + c) + col_base];
                if tail_sq == zero {
                    tau_out[k0 + c] = zero;
                    s_scalar[1] = zero;
                    s_scalar[2] = zero;
                } else {
                    let alpha_s = alpha * inv_max;
                    let norm = max_val * F::sqrt(alpha_s * alpha_s + tail_sq);
                    let beta = if alpha >= zero { zero - norm } else { norm };
                    let tau = (beta - alpha) / beta;
                    let inv_denom = one / (alpha - beta);
                    a[(r0 + c) + col_base] = beta;
                    tau_out[k0 + c] = tau;
                    s_scalar[1] = inv_denom;
                    s_scalar[2] = tau;
                }
            }
            sync_cube();
        }

        let inv_denom = s_scalar[1];
        let tau_c = s_scalar[2];

        // 2. Write V[:, c] into vw_panel, wv_panel, A, and cache into SMEM s_v.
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
            if comptime!(sv_cap > 1usize) {
                if rr < m_p {
                    s_v[rr] = val;
                }
            }
            rr += 256usize;
        }
        sync_cube();

        // 3. Fused single-pass 32 x 8 dot products for BOTH V[:, 0..c]^T v_c AND v_c^T A[:, c+1..b]
        //    with 1-barrier serial 8-sum in sub_lane == 0.
        let mut acc = zero;
        if tau_c != zero && col_grp < b_cols && col_grp != c {
            if col_grp < c {
                let vq_base = col_grp * pm_pad;
                let mut r3 = c + sub_lane;
                while r3 < m_p {
                    let vc = if comptime!(sv_cap > 1usize) {
                        s_v[r3]
                    } else {
                        vw_panel[v_col_vw + r3]
                    };
                    acc = fma(vw_panel[vq_base + r3], vc, acc);
                    r3 += 8usize;
                }
            } else {
                let target_base = (k0 + col_grp) * lda;
                let mut r3 = c + sub_lane;
                while r3 < m_p {
                    let vc = if comptime!(sv_cap > 1usize) {
                        s_v[r3]
                    } else {
                        vw_panel[v_col_vw + r3]
                    };
                    acc = fma(vc, a[(r0 + r3) + target_base], acc);
                    r3 += 8usize;
                }
            }
        }
        s_red[tid] = acc;
        sync_cube();

        if sub_lane == 0usize && col_grp < b_cols {
            let base = col_grp * 8usize;
            let d = (s_red[base] + s_red[base + 1usize])
                + (s_red[base + 2usize] + s_red[base + 3usize])
                + (s_red[base + 4usize] + s_red[base + 5usize])
                + (s_red[base + 6usize] + s_red[base + 7usize]);
            s_dots[col_grp] = if col_grp > c { tau_c * d } else { d };
        }
        sync_cube();

        // 4. Simultaneously apply H_c to A[:, k0+c+1..k0+b], prefetch column c+1's (max, raw_sq)
        //    into s_red[0..16], and update column c of compact-WY T in s_t.
        let next_c = c + 1usize;
        if col_grp > c && col_grp < b_cols {
            let dot_dc = s_dots[col_grp];
            let dst_col = (k0 + col_grp) * lda;
            if col_grp == next_c && next_c < jb {
                let mut n_max = zero;
                let mut n_sq = zero;
                let mut r_loc = c + sub_lane;
                while r_loc < m_p {
                    let idx = (r0 + r_loc) + dst_col;
                    let cur = a[idx];
                    let new_val = if tau_c != zero {
                        let vr = if comptime!(sv_cap > 1usize) {
                            s_v[r_loc]
                        } else {
                            vw_panel[v_col_vw + r_loc]
                        };
                        let nv = fma(zero - dot_dc, vr, cur);
                        a[idx] = nv;
                        nv
                    } else {
                        cur
                    };
                    if r_loc >= next_c {
                        let av = F::abs(new_val);
                        if av > n_max {
                            n_max = av;
                        }
                    }
                    if r_loc > next_c {
                        n_sq = fma(new_val, new_val, n_sq);
                    }
                    r_loc += 8usize;
                }
                s_red[sub_lane] = n_max;
                s_red[8usize + sub_lane] = n_sq;
            } else if tau_c != zero {
                let mut r_loc = c + sub_lane;
                while r_loc < m_p {
                    let vr = if comptime!(sv_cap > 1usize) {
                        s_v[r_loc]
                    } else {
                        vw_panel[v_col_vw + r_loc]
                    };
                    let idx = (r0 + r_loc) + dst_col;
                    a[idx] = fma(zero - dot_dc, vr, a[idx]);
                    r_loc += 8usize;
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

/// Multi-CTA `sy2sb` W-builder pass 1 (4 storage buffers, `12.67 KB` `f32` SMEM, 3 barriers):
/// Each CTA owns a 32-row tile: computes `X_tile = P_tile * T`, stores `X_tile` to
/// `vw_panel[:, jb_pad..2*jb_pad]`, and writes its `32 x 32` partial Gram `V_tile^T * X_tile`
/// into `g_partials[tile_idx * 1024 ..]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn sy2sb_xt_and_g_partial_kernel<F: Float>(
    vw_panel: &mut [F],
    p_panel: &[F],
    t_in: &[F],
    g_partials: &mut [F],
    m_p_u32: u32,
    pm_pad_u32: u32,
    jb_u32: u32,
    jb_pad_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let tile_idx = CUBE_POS_X as usize;
    let row0 = tile_idx * 32usize;
    let m_p = m_p_u32 as usize;
    let pm_pad = pm_pad_u32 as usize;
    let jb = jb_u32 as usize;
    let jb_pad = jb_pad_u32 as usize;
    let zero = F::new(0.0_f32);

    // SMEM: s_t (32*33) + s_v (32*33) + s_x (32*33) = 3168 elems = 12.67 KB (f32).
    let mut s_t = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_v = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_x = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));

    let rx = tid & 31usize;
    let ty = tid >> 5usize;
    let r_g = row0 + rx;
    let r_ok = r_g < m_p;
    let c0 = ty;
    let c1 = ty + 8usize;
    let c2 = ty + 16usize;
    let c3 = ty + 24usize;

    // 1. Load T into s_t, V_tile into s_v, and P_tile into s_x (coalesced along rx).
    s_t[c0 * BAND_STRIDE + rx] = if rx <= c0 && c0 < jb {
        t_in[rx + c0 * jb_pad]
    } else {
        zero
    };
    s_t[c1 * BAND_STRIDE + rx] = if rx <= c1 && c1 < jb {
        t_in[rx + c1 * jb_pad]
    } else {
        zero
    };
    s_t[c2 * BAND_STRIDE + rx] = if rx <= c2 && c2 < jb {
        t_in[rx + c2 * jb_pad]
    } else {
        zero
    };
    s_t[c3 * BAND_STRIDE + rx] = if rx <= c3 && c3 < jb {
        t_in[rx + c3 * jb_pad]
    } else {
        zero
    };

    s_v[c0 * BAND_STRIDE + rx] = if r_ok && c0 < jb {
        vw_panel[c0 * pm_pad + r_g]
    } else {
        zero
    };
    s_v[c1 * BAND_STRIDE + rx] = if r_ok && c1 < jb {
        vw_panel[c1 * pm_pad + r_g]
    } else {
        zero
    };
    s_v[c2 * BAND_STRIDE + rx] = if r_ok && c2 < jb {
        vw_panel[c2 * pm_pad + r_g]
    } else {
        zero
    };
    s_v[c3 * BAND_STRIDE + rx] = if r_ok && c3 < jb {
        vw_panel[c3 * pm_pad + r_g]
    } else {
        zero
    };

    s_x[c0 * BAND_STRIDE + rx] = if r_ok && c0 < jb {
        p_panel[c0 * pm_pad + r_g]
    } else {
        zero
    };
    s_x[c1 * BAND_STRIDE + rx] = if r_ok && c1 < jb {
        p_panel[c1 * pm_pad + r_g]
    } else {
        zero
    };
    s_x[c2 * BAND_STRIDE + rx] = if r_ok && c2 < jb {
        p_panel[c2 * pm_pad + r_g]
    } else {
        zero
    };
    s_x[c3 * BAND_STRIDE + rx] = if r_ok && c3 < jb {
        p_panel[c3 * pm_pad + r_g]
    } else {
        zero
    };
    sync_cube();

    // 2. Compute X_tile[rx, c] = sum_{q = 0..=c} P_tile[rx, q] * T[q, c] for 4 columns/thread.
    let mut x0 = zero;
    if r_ok && c0 < jb {
        let t_base = c0 * BAND_STRIDE;
        let mut q = 0usize;
        while q <= c0 {
            x0 = fma(s_x[q * BAND_STRIDE + rx], s_t[t_base + q], x0);
            q += 1usize;
        }
    }
    let mut x1 = zero;
    if r_ok && c1 < jb {
        let t_base = c1 * BAND_STRIDE;
        let mut q = 0usize;
        while q <= c1 {
            x1 = fma(s_x[q * BAND_STRIDE + rx], s_t[t_base + q], x1);
            q += 1usize;
        }
    }
    let mut x2 = zero;
    if r_ok && c2 < jb {
        let t_base = c2 * BAND_STRIDE;
        let mut q = 0usize;
        while q <= c2 {
            x2 = fma(s_x[q * BAND_STRIDE + rx], s_t[t_base + q], x2);
            q += 1usize;
        }
    }
    let mut x3 = zero;
    if r_ok && c3 < jb {
        let t_base = c3 * BAND_STRIDE;
        let mut q = 0usize;
        while q <= c3 {
            x3 = fma(s_x[q * BAND_STRIDE + rx], s_t[t_base + q], x3);
            q += 1usize;
        }
    }
    sync_cube();

    // 3. Store X_tile back to s_x and to vw_panel[:, jb_pad..2*jb_pad].
    s_x[c0 * BAND_STRIDE + rx] = x0;
    s_x[c1 * BAND_STRIDE + rx] = x1;
    s_x[c2 * BAND_STRIDE + rx] = x2;
    s_x[c3 * BAND_STRIDE + rx] = x3;
    if r_ok {
        if c0 < jb {
            vw_panel[(jb_pad + c0) * pm_pad + r_g] = x0;
        }
        if c1 < jb {
            vw_panel[(jb_pad + c1) * pm_pad + r_g] = x1;
        }
        if c2 < jb {
            vw_panel[(jb_pad + c2) * pm_pad + r_g] = x2;
        }
        if c3 < jb {
            vw_panel[(jb_pad + c3) * pm_pad + r_g] = x3;
        }
    }
    sync_cube();

    // 4. Compute 32 x 32 partial Gram G_partial = V_tile^T * X_tile (16 x 16 grid, 2 x 2 / thread).
    let tx = tid & 15usize;
    let gy = tid >> 4usize;
    let i0 = tx;
    let i1 = tx + 16usize;
    let j0 = gy;
    let j1 = gy + 16usize;
    let mut tile_h = m_p - row0;
    if tile_h > 32usize {
        tile_h = 32usize;
    }

    let mut g00 = zero;
    let mut g10 = zero;
    let mut g01 = zero;
    let mut g11 = zero;
    let vi0_base = i0 * BAND_STRIDE;
    let vi1_base = i1 * BAND_STRIDE;
    let xj0_base = j0 * BAND_STRIDE;
    let xj1_base = j1 * BAND_STRIDE;
    let mut p = 0usize;
    while p < tile_h {
        let v0 = s_v[vi0_base + p];
        let v1 = s_v[vi1_base + p];
        let xv0 = s_x[xj0_base + p];
        let xv1 = s_x[xj1_base + p];
        g00 = fma(v0, xv0, g00);
        g10 = fma(v1, xv0, g10);
        g01 = fma(v0, xv1, g01);
        g11 = fma(v1, xv1, g11);
        p += 1usize;
    }

    let g_base = tile_idx * comptime!(TWO_STAGE_BAND * TWO_STAGE_BAND);
    g_partials[g_base + j0 * TWO_STAGE_BAND + i0] = g00;
    g_partials[g_base + j0 * TWO_STAGE_BAND + i1] = g10;
    g_partials[g_base + j1 * TWO_STAGE_BAND + i0] = g01;
    g_partials[g_base + j1 * TWO_STAGE_BAND + i1] = g11;
}

/// Multi-CTA `sy2sb` W-builder pass 2 (1 CTA, 3 storage buffers, `8.45 KB` `f32` SMEM, 1 barrier):
/// Sums `g_partials[0..num_tiles]` into `G` and computes `M = -0.5 * T^T * G` into `m_out`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn sy2sb_reduce_g_and_m_kernel<F: Float>(
    g_partials: &[F],
    t_in: &[F],
    m_out: &mut [F],
    num_tiles_u32: u32,
    jb_u32: u32,
    jb_pad_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let num_tiles = num_tiles_u32 as usize;
    let jb = jb_u32 as usize;
    let jb_pad = jb_pad_u32 as usize;
    let zero = F::new(0.0_f32);
    let neg_half = F::new(-0.5_f32);

    let mut s_t = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_g = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));

    let tx = tid & 15usize;
    let ty = tid >> 4usize;
    let i0 = tx;
    let i1 = tx + 16usize;
    let j0 = ty;
    let j1 = ty + 16usize;

    // Load T into s_t.
    s_t[j0 * BAND_STRIDE + i0] = if i0 <= j0 && j0 < jb {
        t_in[i0 + j0 * jb_pad]
    } else {
        zero
    };
    s_t[j0 * BAND_STRIDE + i1] = if i1 <= j0 && j0 < jb {
        t_in[i1 + j0 * jb_pad]
    } else {
        zero
    };
    s_t[j1 * BAND_STRIDE + i0] = if i0 <= j1 && j1 < jb {
        t_in[i0 + j1 * jb_pad]
    } else {
        zero
    };
    s_t[j1 * BAND_STRIDE + i1] = if i1 <= j1 && j1 < jb {
        t_in[i1 + j1 * jb_pad]
    } else {
        zero
    };

    // Reduce G partials across all tiles.
    let mut g00 = zero;
    let mut g10 = zero;
    let mut g01 = zero;
    let mut g11 = zero;
    let off00 = j0 * TWO_STAGE_BAND + i0;
    let off10 = j0 * TWO_STAGE_BAND + i1;
    let off01 = j1 * TWO_STAGE_BAND + i0;
    let off11 = j1 * TWO_STAGE_BAND + i1;
    let mut t = 0usize;
    while t < num_tiles {
        let base = t * comptime!(TWO_STAGE_BAND * TWO_STAGE_BAND);
        g00 += g_partials[base + off00];
        g10 += g_partials[base + off10];
        g01 += g_partials[base + off01];
        g11 += g_partials[base + off11];
        t += 1usize;
    }
    s_g[j0 * BAND_STRIDE + i0] = g00;
    s_g[j0 * BAND_STRIDE + i1] = g10;
    s_g[j1 * BAND_STRIDE + i0] = g01;
    s_g[j1 * BAND_STRIDE + i1] = g11;
    sync_cube();

    // Compute M = -0.5 * T^T * G (T^T[i, q] = T[q, i], non-zero for q <= i).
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

    m_out[off00] = neg_half * m00;
    m_out[off10] = neg_half * m10;
    m_out[off01] = neg_half * m01;
    m_out[off11] = neg_half * m11;
}

/// Multi-CTA `sy2sb` W-builder pass 3 (3 storage buffers, `8.45 KB` `f32` SMEM, 1 barrier):
/// Each CTA owns a 32-row tile of `pm_pad`: computes `W_tile = X_tile + V_tile * M` and writes to
/// both `vw_panel[:, jb_pad..2*jb_pad]` and `wv_panel[:, 0..jb_pad]`, zeroing padding rows/cols.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn sy2sb_apply_m_kernel<F: Float>(
    vw_panel: &mut [F],
    wv_panel: &mut [F],
    m_in: &[F],
    m_p_u32: u32,
    pm_pad_u32: u32,
    jb_u32: u32,
    jb_pad_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let row0 = (CUBE_POS_X as usize) * 32usize;
    let m_p = m_p_u32 as usize;
    let pm_pad = pm_pad_u32 as usize;
    let jb = jb_u32 as usize;
    let jb_pad = jb_pad_u32 as usize;
    let zero = F::new(0.0_f32);

    let mut s_m = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_v = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));

    let rx = tid & 31usize;
    let ty = tid >> 5usize;
    let r_g = row0 + rx;
    let r_ok = r_g < m_p;
    let c0 = ty;
    let c1 = ty + 8usize;
    let c2 = ty + 16usize;
    let c3 = ty + 24usize;

    // Load M into s_m and V_tile into s_v (coalesced along rx).
    s_m[c0 * BAND_STRIDE + rx] = m_in[c0 * TWO_STAGE_BAND + rx];
    s_m[c1 * BAND_STRIDE + rx] = m_in[c1 * TWO_STAGE_BAND + rx];
    s_m[c2 * BAND_STRIDE + rx] = m_in[c2 * TWO_STAGE_BAND + rx];
    s_m[c3 * BAND_STRIDE + rx] = m_in[c3 * TWO_STAGE_BAND + rx];

    s_v[c0 * BAND_STRIDE + rx] = if r_ok && c0 < jb {
        vw_panel[c0 * pm_pad + r_g]
    } else {
        zero
    };
    s_v[c1 * BAND_STRIDE + rx] = if r_ok && c1 < jb {
        vw_panel[c1 * pm_pad + r_g]
    } else {
        zero
    };
    s_v[c2 * BAND_STRIDE + rx] = if r_ok && c2 < jb {
        vw_panel[c2 * pm_pad + r_g]
    } else {
        zero
    };
    s_v[c3 * BAND_STRIDE + rx] = if r_ok && c3 < jb {
        vw_panel[c3 * pm_pad + r_g]
    } else {
        zero
    };
    sync_cube();

    if r_g < pm_pad {
        if c0 < jb_pad {
            let val = if r_ok && c0 < jb {
                let mut acc = vw_panel[(jb_pad + c0) * pm_pad + r_g];
                let m_base = c0 * BAND_STRIDE;
                let mut q = 0usize;
                while q < jb {
                    acc = fma(s_v[q * BAND_STRIDE + rx], s_m[m_base + q], acc);
                    q += 1usize;
                }
                acc
            } else {
                zero
            };
            vw_panel[(jb_pad + c0) * pm_pad + r_g] = val;
            wv_panel[c0 * pm_pad + r_g] = val;
        }
        if c1 < jb_pad {
            let val = if r_ok && c1 < jb {
                let mut acc = vw_panel[(jb_pad + c1) * pm_pad + r_g];
                let m_base = c1 * BAND_STRIDE;
                let mut q = 0usize;
                while q < jb {
                    acc = fma(s_v[q * BAND_STRIDE + rx], s_m[m_base + q], acc);
                    q += 1usize;
                }
                acc
            } else {
                zero
            };
            vw_panel[(jb_pad + c1) * pm_pad + r_g] = val;
            wv_panel[c1 * pm_pad + r_g] = val;
        }
        if c2 < jb_pad {
            let val = if r_ok && c2 < jb {
                let mut acc = vw_panel[(jb_pad + c2) * pm_pad + r_g];
                let m_base = c2 * BAND_STRIDE;
                let mut q = 0usize;
                while q < jb {
                    acc = fma(s_v[q * BAND_STRIDE + rx], s_m[m_base + q], acc);
                    q += 1usize;
                }
                acc
            } else {
                zero
            };
            vw_panel[(jb_pad + c2) * pm_pad + r_g] = val;
            wv_panel[c2 * pm_pad + r_g] = val;
        }
        if c3 < jb_pad {
            let val = if r_ok && c3 < jb {
                let mut acc = vw_panel[(jb_pad + c3) * pm_pad + r_g];
                let m_base = c3 * BAND_STRIDE;
                let mut q = 0usize;
                while q < jb {
                    acc = fma(s_v[q * BAND_STRIDE + rx], s_m[m_base + q], acc);
                    q += 1usize;
                }
                acc
            } else {
                zero
            };
            vw_panel[(jb_pad + c3) * pm_pad + r_g] = val;
            wv_panel[c3 * pm_pad + r_g] = val;
        }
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

    let prof = spectral_profile_on();
    let mut t_copy = 0.0f64;
    let mut t_panel_qr = 0.0f64;
    let mut t_gemm_p = 0.0f64;
    let mut t_finish_w = 0.0f64;
    let mut t_trail = 0.0f64;
    let mut t_extract = 0.0f64;

    if prof {
        let _ = crate::context::sync_device(client);
    }
    let t0 = std::time::Instant::now();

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

    let (reg_max_h, reg_plane32) = reg_panel_config::<F>(client);

    let max_pm_pad = (n - b).next_multiple_of(4);
    let max_tiles = (n - b).div_ceil(32).max(1);
    let vw_panel = DeviceVec::<F>::uninit(client, max_pm_pad * 2 * b);
    let wv_panel = DeviceVec::<F>::uninit(client, max_pm_pad * 2 * b);
    let p_panel = DeviceVec::<F>::uninit(client, max_pm_pad * b);
    let t_panel = DeviceVec::<F>::uninit(client, b * b);
    let g_partials = DeviceVec::<F>::uninit(client, max_tiles * b * b);
    let m_panel = DeviceVec::<F>::uninit(client, b * b);

    if prof {
        let _ = crate::context::sync_device(client);
        t_copy += t0.elapsed().as_secs_f64() * 1e3;
    }

    let a_buf = RawBuf::new(work.handle(), work.len());
    let vw_buf = RawBuf::new(vw_panel.handle(), vw_panel.len());
    let wv_buf = RawBuf::new(wv_panel.handle(), wv_panel.len());
    let p_buf = RawBuf::new(p_panel.handle(), p_panel.len());
    let t_buf = RawBuf::new(t_panel.handle(), t_panel.len());
    let g_buf = RawBuf::new(g_partials.handle(), g_partials.len());
    let m_buf = RawBuf::new(m_panel.handle(), m_panel.len());
    let tau_buf = RawBuf::new(tau_dev.handle(), tau_dev.len());

    let one = F::new(1.0);
    let zero = F::new(0.0);
    let neg_one = F::new(-1.0);

    let mut k = 0usize;
    let mut n_iters = 0usize;
    while k + b + 1 < n {
        n_iters += 1;
        let r0 = k + b;
        let m_p = n - r0;
        let pm_pad = m_p.next_multiple_of(4);
        let jb = b.min(m_p - 1);
        let jb_pad = jb.next_multiple_of(4);

        // 1. Panel QR + T build in 1 CTA launch.
        let tp0 = std::time::Instant::now();
        if m_p <= reg_max_h {
            let r_per_lane = reg_r_per_lane(m_p);
            unsafe {
                sy2sb_panel_qr_reg_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(32, 32),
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
                    r_per_lane,
                    reg_plane32,
                );
            }
        } else {
            let sv_cap = portable_sv_cap::<F>(m_p);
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
                    sv_cap,
                );
            }
        }
        if prof {
            let _ = crate::context::sync_device(client);
            t_panel_qr += tp0.elapsed().as_secs_f64() * 1e3;
        }

        // 2. P = A_trail * V (BLAS-3 GEMM).
        let tp1 = std::time::Instant::now();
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
        if prof {
            let _ = crate::context::sync_device(client);
            t_gemm_p += tp1.elapsed().as_secs_f64() * 1e3;
        }

        // 3. W = P*T - 0.5 * V * (T^T * V^T * P * T) via 3-pass multi-CTA kernels.
        let tp2 = std::time::Instant::now();
        let num_tiles = m_p.div_ceil(32) as u32;
        let num_pad_tiles = pm_pad.div_ceil(32) as u32;
        unsafe {
            sy2sb_xt_and_g_partial_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(num_tiles, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                vw_buf.as_arg(),
                p_buf.as_arg(),
                t_buf.as_arg(),
                g_buf.as_arg(),
                m_p as u32,
                pm_pad as u32,
                jb as u32,
                jb_pad as u32,
            );
            sy2sb_reduce_g_and_m_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                g_buf.as_arg(),
                t_buf.as_arg(),
                m_buf.as_arg(),
                num_tiles,
                jb as u32,
                jb_pad as u32,
            );
            sy2sb_apply_m_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(num_pad_tiles, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                vw_buf.as_arg(),
                wv_buf.as_arg(),
                m_buf.as_arg(),
                m_p as u32,
                pm_pad as u32,
                jb as u32,
                jb_pad as u32,
            );
        }
        if prof {
            let _ = crate::context::sync_device(client);
            t_finish_w += tp2.elapsed().as_secs_f64() * 1e3;
        }

        // 4. Symmetric rank-2k trailing update: A_trail -= [V, W] * [W, V]^T.
        let tp3 = std::time::Instant::now();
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
        if prof {
            let _ = crate::context::sync_device(client);
            t_trail += tp3.elapsed().as_secs_f64() * 1e3;
        }

        k += b;
    }

    // 5. Extract compact lower band (n x (b + 1)) for Stage 2.
    let tp4 = std::time::Instant::now();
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
    if prof {
        let _ = crate::context::sync_device(client);
        t_extract += tp4.elapsed().as_secs_f64() * 1e3;
        let tot = t_copy + t_panel_qr + t_gemm_p + t_finish_w + t_trail + t_extract;
        let prec = if size_of::<F>() == 4 { "f32" } else { "f64" };
        let max_u = client.properties().hardware.max_units_per_cube;
        println!(
            "[SPECTRAL_PROFILE] sy2sb({prec}, n={n}, iters={n_iters}, reg_max_h={reg_max_h}, plane32={reg_plane32}, max_u={max_u}): total={tot:.3}ms | copy={t_copy:.3} panel_qr={t_panel_qr:.3} gemm_p={t_gemm_p:.3} finish_w={t_finish_w:.3} trail={t_trail:.3} extract={t_extract:.3}"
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

/// Compact-WY Householder panel `(V, V^T, T)` recorded during CPU Stage-1 `sy2sb_cpu_f32`.
pub(crate) struct CpuSy2sbPanel {
    r0: usize,
    m_p: usize,
    jb: usize,
    v: Vec<f32>,
    vt: Vec<f32>,
    t: Vec<f32>,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            let va0 = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb0 = _mm256_loadu_ps(b.as_ptr().add(i));
            let va1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
            let vb1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
            acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        }
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= len {
        unsafe {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            acc0 = _mm256_fmadd_ps(va, vb, acc0);
        }
        i += 8;
    }
    let hi = _mm256_extractf128_ps(acc0, 1);
    let lo = _mm256_castps256_ps128(acc0);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let shuf2 = _mm_movehl_ps(sum2, sum2);
    let mut sum = _mm_cvtss_f32(_mm_add_ss(sum2, shuf2));
    while i < len {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(alpha: f32, x: &[f32], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = x.len();
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            let xp0 = x.as_ptr().add(i);
            let yp0 = y.as_mut_ptr().add(i);
            let vx0 = _mm256_loadu_ps(xp0);
            let vy0 = _mm256_loadu_ps(yp0);
            let vx1 = _mm256_loadu_ps(xp0.add(8));
            let vy1 = _mm256_loadu_ps(yp0.add(8));
            _mm256_storeu_ps(yp0, _mm256_fmadd_ps(va, vx0, vy0));
            _mm256_storeu_ps(yp0.add(8), _mm256_fmadd_ps(va, vx1, vy1));
        }
        i += 16;
    }
    while i + 8 <= len {
        unsafe {
            let xp = x.as_ptr().add(i);
            let yp = y.as_mut_ptr().add(i);
            _mm256_storeu_ps(
                yp,
                _mm256_fmadd_ps(va, _mm256_loadu_ps(xp), _mm256_loadu_ps(yp)),
            );
        }
        i += 8;
    }
    while i < len {
        y[i] += alpha * x[i];
        i += 1;
    }
}

#[inline]
fn dot_f32_fast(a: &[f32], b: &[f32], use_avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller verified AVX2 + FMA runtime support.
        return unsafe { dot_f32_avx2(a, b) };
    }
    let _ = use_avx2;
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

#[inline]
fn axpy_f32_fast(alpha: f32, x: &[f32], y: &mut [f32], use_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller verified AVX2 + FMA runtime support.
        unsafe { axpy_f32_avx2(alpha, x, y) };
        return;
    }
    let _ = use_avx2;
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi += alpha * xi;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn norm_sq_f32_as_f64_avx2(x: &[f32]) -> f64 {
    use std::arch::x86_64::*;
    let len = x.len();
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            let xp = x.as_ptr().add(i);
            let d0 = _mm256_cvtps_pd(_mm_loadu_ps(xp));
            let d1 = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(4)));
            acc0 = _mm256_fmadd_pd(d0, d0, acc0);
            acc1 = _mm256_fmadd_pd(d1, d1, acc1);
        }
        i += 8;
    }
    let mut sum = unsafe { hsum256_pd(_mm256_add_pd(acc0, acc1)) };
    while i < len {
        let v = x[i] as f64;
        sum += v * v;
        i += 1;
    }
    sum
}

#[inline]
fn norm_sq_f32_as_f64_fast(x: &[f32], use_avx2: bool) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller verified AVX2 + FMA runtime support.
        return unsafe { norm_sq_f32_as_f64_avx2(x) };
    }
    let _ = use_avx2;
    let mut sum = 0.0f64;
    for &v in x {
        let vf = v as f64;
        sum += vf * vf;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scale_f32_avx2(alpha: f32, x: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = x.len();
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            let xp = x.as_mut_ptr().add(i);
            _mm256_storeu_ps(xp, _mm256_mul_ps(va, _mm256_loadu_ps(xp)));
            _mm256_storeu_ps(xp.add(8), _mm256_mul_ps(va, _mm256_loadu_ps(xp.add(8))));
        }
        i += 16;
    }
    while i + 8 <= len {
        unsafe {
            let xp = x.as_mut_ptr().add(i);
            _mm256_storeu_ps(xp, _mm256_mul_ps(va, _mm256_loadu_ps(xp)));
        }
        i += 8;
    }
    while i < len {
        x[i] *= alpha;
        i += 1;
    }
}

#[inline]
fn scale_f32_fast(alpha: f32, x: &mut [f32], use_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller verified AVX2 + FMA runtime support.
        unsafe { scale_f32_avx2(alpha, x) };
        return;
    }
    let _ = use_avx2;
    for v in x {
        *v *= alpha;
    }
}

/// Apply a single Householder reflector `H = I - tau * [1; v_tail] * [1; v_tail]^T` simultaneously
/// to 4 disjoint panel columns `d0..d3` (each of length `1 + v_tail.len()`), reading `v_tail`
/// once for the 4 dot products and once for the 4 AXPY updates.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn householder_apply_4cols_f32_avx2(
    v_tail: *const f32,
    tail_len: usize,
    tau_c: f32,
    d0: *mut f32,
    d1: *mut f32,
    d2: *mut f32,
    d3: *mut f32,
) {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut b0 = _mm256_setzero_ps();
    let mut b1 = _mm256_setzero_ps();
    let mut b2 = _mm256_setzero_ps();
    let mut b3 = _mm256_setzero_ps();

    let t0 = unsafe { d0.add(1) };
    let t1 = unsafe { d1.add(1) };
    let t2 = unsafe { d2.add(1) };
    let t3 = unsafe { d3.add(1) };

    let mut i = 0usize;
    while i + 16 <= tail_len {
        unsafe {
            let v0 = _mm256_loadu_ps(v_tail.add(i));
            let v1 = _mm256_loadu_ps(v_tail.add(i + 8));
            a0 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(t0.add(i)), a0);
            b0 = _mm256_fmadd_ps(v1, _mm256_loadu_ps(t0.add(i + 8)), b0);
            a1 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(t1.add(i)), a1);
            b1 = _mm256_fmadd_ps(v1, _mm256_loadu_ps(t1.add(i + 8)), b1);
            a2 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(t2.add(i)), a2);
            b2 = _mm256_fmadd_ps(v1, _mm256_loadu_ps(t2.add(i + 8)), b2);
            a3 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(t3.add(i)), a3);
            b3 = _mm256_fmadd_ps(v1, _mm256_loadu_ps(t3.add(i + 8)), b3);
        }
        i += 16;
    }
    while i + 8 <= tail_len {
        unsafe {
            let v0 = _mm256_loadu_ps(v_tail.add(i));
            a0 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(t0.add(i)), a0);
            a1 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(t1.add(i)), a1);
            a2 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(t2.add(i)), a2);
            a3 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(t3.add(i)), a3);
        }
        i += 8;
    }
    let mut s0 = unsafe { *d0 + hsum256_ps(_mm256_add_ps(a0, b0)) };
    let mut s1 = unsafe { *d1 + hsum256_ps(_mm256_add_ps(a1, b1)) };
    let mut s2 = unsafe { *d2 + hsum256_ps(_mm256_add_ps(a2, b2)) };
    let mut s3 = unsafe { *d3 + hsum256_ps(_mm256_add_ps(a3, b3)) };
    while i < tail_len {
        unsafe {
            let vi = *v_tail.add(i);
            s0 = vi.mul_add(*t0.add(i), s0);
            s1 = vi.mul_add(*t1.add(i), s1);
            s2 = vi.mul_add(*t2.add(i), s2);
            s3 = vi.mul_add(*t3.add(i), s3);
        }
        i += 1;
    }

    let f0 = -tau_c * s0;
    let f1 = -tau_c * s1;
    let f2 = -tau_c * s2;
    let f3 = -tau_c * s3;
    unsafe {
        *d0 += f0;
        *d1 += f1;
        *d2 += f2;
        *d3 += f3;
    }

    let vf0 = _mm256_set1_ps(f0);
    let vf1 = _mm256_set1_ps(f1);
    let vf2 = _mm256_set1_ps(f2);
    let vf3 = _mm256_set1_ps(f3);
    let mut j = 0usize;
    while j + 16 <= tail_len {
        unsafe {
            let v0 = _mm256_loadu_ps(v_tail.add(j));
            let v1 = _mm256_loadu_ps(v_tail.add(j + 8));
            _mm256_storeu_ps(
                t0.add(j),
                _mm256_fmadd_ps(vf0, v0, _mm256_loadu_ps(t0.add(j))),
            );
            _mm256_storeu_ps(
                t0.add(j + 8),
                _mm256_fmadd_ps(vf0, v1, _mm256_loadu_ps(t0.add(j + 8))),
            );
            _mm256_storeu_ps(
                t1.add(j),
                _mm256_fmadd_ps(vf1, v0, _mm256_loadu_ps(t1.add(j))),
            );
            _mm256_storeu_ps(
                t1.add(j + 8),
                _mm256_fmadd_ps(vf1, v1, _mm256_loadu_ps(t1.add(j + 8))),
            );
            _mm256_storeu_ps(
                t2.add(j),
                _mm256_fmadd_ps(vf2, v0, _mm256_loadu_ps(t2.add(j))),
            );
            _mm256_storeu_ps(
                t2.add(j + 8),
                _mm256_fmadd_ps(vf2, v1, _mm256_loadu_ps(t2.add(j + 8))),
            );
            _mm256_storeu_ps(
                t3.add(j),
                _mm256_fmadd_ps(vf3, v0, _mm256_loadu_ps(t3.add(j))),
            );
            _mm256_storeu_ps(
                t3.add(j + 8),
                _mm256_fmadd_ps(vf3, v1, _mm256_loadu_ps(t3.add(j + 8))),
            );
        }
        j += 16;
    }
    while j + 8 <= tail_len {
        unsafe {
            let v0 = _mm256_loadu_ps(v_tail.add(j));
            _mm256_storeu_ps(
                t0.add(j),
                _mm256_fmadd_ps(vf0, v0, _mm256_loadu_ps(t0.add(j))),
            );
            _mm256_storeu_ps(
                t1.add(j),
                _mm256_fmadd_ps(vf1, v0, _mm256_loadu_ps(t1.add(j))),
            );
            _mm256_storeu_ps(
                t2.add(j),
                _mm256_fmadd_ps(vf2, v0, _mm256_loadu_ps(t2.add(j))),
            );
            _mm256_storeu_ps(
                t3.add(j),
                _mm256_fmadd_ps(vf3, v0, _mm256_loadu_ps(t3.add(j))),
            );
        }
        j += 8;
    }
    while j < tail_len {
        unsafe {
            let vj = *v_tail.add(j);
            *t0.add(j) = f0.mul_add(vj, *t0.add(j));
            *t1.add(j) = f1.mul_add(vj, *t1.add(j));
            *t2.add(j) = f2.mul_add(vj, *t2.add(j));
            *t3.add(j) = f3.mul_add(vj, *t3.add(j));
        }
        j += 1;
    }
}

/// Multi-core L1-packed AVX2 CPU Stage-1 symmetric-to-band reduction (`f32`, bandwidth `b = 32`)
/// operating in-place on a full symmetric column-major `n x n` workspace (`ld >= n`).
pub(crate) fn sy2sb_cpu_f32_in_place(
    work: &mut [f32],
    n: usize,
    ld: usize,
) -> (Vec<f32>, Vec<CpuSy2sbPanel>) {
    let b = TWO_STAGE_BAND;
    let pool = stedc_pool();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let max_mp = n.saturating_sub(b);
    let mut p_buf = vec![0.0f32; max_mp * b];
    let mut x_buf = vec![0.0f32; max_mp * b];
    let mut g_buf = vec![0.0f32; b * b];
    let mut m_buf = vec![0.0f32; b * b];
    let mut vw_buf = vec![0.0f32; max_mp * 2 * b];
    let mut wvt_buf = vec![0.0f32; 2 * b * max_mp];
    let mut panels: Vec<CpuSy2sbPanel> = Vec::with_capacity(n.div_ceil(b));

    let mut k = 0usize;
    while k + b + 1 < n {
        let r0 = k + b;
        let m_p = n - r0;
        let jb = b.min(m_p - 1);

        // 1. Panel Householder QR on work[r0..n, k..k+b] (f64 norms + 4-col batched AVX2 apply).
        let mut tau = [0.0f32; TWO_STAGE_BAND];
        for c in 0..jb {
            let col_base = (k + c) * ld + r0;
            let alpha = work[col_base + c] as f64;
            let xnorm2 = norm_sq_f32_as_f64_fast(&work[col_base + c + 1..col_base + m_p], use_avx2);
            if xnorm2 == 0.0 {
                tau[c] = 0.0;
                continue;
            }
            let norm = alpha.hypot(xnorm2.sqrt());
            let beta = if alpha >= 0.0 { -norm } else { norm };
            let tau_c = ((beta - alpha) / beta) as f32;
            let inv_d = (1.0 / (alpha - beta)) as f32;
            work[col_base + c] = beta as f32;
            scale_f32_fast(inv_d, &mut work[col_base + c + 1..col_base + m_p], use_avx2);
            tau[c] = tau_c;

            // Apply H_c = I - tau_c * v * v^T to remaining panel columns (c + 1 .. b).
            let mut col = c + 1;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                let tail_len = m_p - c - 1;
                let w_ptr = work.as_mut_ptr();
                while col + 4 <= b {
                    // SAFETY: column `k + c` and columns `k + col .. k + col + 3` are strictly
                    // disjoint (`col > c`) and within `work[0..ld * n]`.
                    unsafe {
                        let v_tail = w_ptr.add(col_base + c + 1) as *const f32;
                        let d0 = w_ptr.add((k + col) * ld + r0 + c);
                        let d1 = w_ptr.add((k + col + 1) * ld + r0 + c);
                        let d2 = w_ptr.add((k + col + 2) * ld + r0 + c);
                        let d3 = w_ptr.add((k + col + 3) * ld + r0 + c);
                        householder_apply_4cols_f32_avx2(v_tail, tail_len, tau_c, d0, d1, d2, d3);
                    }
                    col += 4;
                }
            }
            while col < b {
                let dst_base = (k + col) * ld + r0;
                let (left_w, right_w) = work.split_at_mut(dst_base);
                let v_tail = &left_w[col_base + c + 1..col_base + m_p];
                let (d_head, d_tail) = right_w[c..m_p].split_first_mut().unwrap();
                let dot = *d_head + dot_f32_fast(v_tail, d_tail, use_avx2);
                let factor = tau_c * dot;
                *d_head -= factor;
                axpy_f32_fast(-factor, v_tail, d_tail, use_avx2);
                col += 1;
            }
        }

        // Extract unit-lower V (m_p x jb), pre-transposed V^T (jb x m_p), and compact-WY T (jb x jb).
        let mut v_panel = vec![0.0f32; m_p * jb];
        let mut vt_panel = vec![0.0f32; jb * m_p];
        for c in 0..jb {
            let src_base = (k + c) * ld + r0;
            let dst_base = c * m_p;
            v_panel[dst_base + c] = 1.0;
            vt_panel[c + c * jb] = 1.0;
            let src = &work[src_base + c + 1..src_base + m_p];
            v_panel[dst_base + c + 1..dst_base + m_p].copy_from_slice(src);
            for (dr, &val) in src.iter().enumerate() {
                vt_panel[c + (c + 1 + dr) * jb] = val;
            }
        }

        let mut t_panel = vec![0.0f32; jb * jb];
        let mut gram_col = [0.0f32; TWO_STAGE_BAND];
        for c in 0..jb {
            let tc = tau[c];
            if tc == 0.0 {
                continue;
            }
            t_panel[c + c * jb] = tc;
            let vc = &v_panel[c * m_p + c..c * m_p + m_p];
            for (q, g_slot) in gram_col.iter_mut().enumerate().take(c) {
                let vq = &v_panel[q * m_p + c..q * m_p + m_p];
                *g_slot = dot_f32_fast(vq, vc, use_avx2);
            }
            for i in 0..c {
                let mut acc = 0.0f32;
                for (q, &gq) in gram_col.iter().enumerate().take(c).skip(i) {
                    acc += t_panel[i + q * jb] * gq;
                }
                t_panel[i + c * jb] = -tc * acc;
            }
        }

        // 2. P = A_trail * V (m_p x jb) — row-strip parallel in `gemm_cpu_f32`.
        let trail_off = r0 + r0 * ld;
        gemm_cpu_f32(
            Transpose::NoTrans,
            Transpose::NoTrans,
            m_p,
            jb,
            m_p,
            1.0,
            &work[trail_off..],
            ld,
            &v_panel,
            m_p,
            0.0,
            &mut p_buf[..m_p * jb],
            m_p,
            Some(pool),
        );

        // 3. W = P * T - 0.5 * V * (T^T * V^T * P * T) (m_p x jb, stored in x_buf).
        //    These `m_p x 32 * 32 x 32` products are ~0.5-1.0 MFLOP (~12 us serial AVX2), so
        //    running them serially avoids 30 thread-pool barrier round-trips per reduction.
        gemm_cpu_f32(
            Transpose::NoTrans,
            Transpose::NoTrans,
            m_p,
            jb,
            jb,
            1.0,
            &p_buf[..m_p * jb],
            m_p,
            &t_panel,
            jb,
            0.0,
            &mut x_buf[..m_p * jb],
            m_p,
            None,
        );
        gemm_cpu_f32(
            Transpose::NoTrans,
            Transpose::NoTrans,
            jb,
            jb,
            m_p,
            1.0,
            &vt_panel,
            jb,
            &x_buf[..m_p * jb],
            m_p,
            0.0,
            &mut g_buf[..jb * jb],
            jb,
            None,
        );
        gemm_cpu_f32(
            Transpose::Trans,
            Transpose::NoTrans,
            jb,
            jb,
            jb,
            -0.5,
            &t_panel,
            jb,
            &g_buf[..jb * jb],
            jb,
            0.0,
            &mut m_buf[..jb * jb],
            jb,
            None,
        );
        gemm_cpu_f32(
            Transpose::NoTrans,
            Transpose::NoTrans,
            m_p,
            jb,
            jb,
            1.0,
            &v_panel,
            m_p,
            &m_buf[..jb * jb],
            jb,
            1.0,
            &mut x_buf[..m_p * jb],
            m_p,
            None,
        );

        // 4. Symmetric rank-2k trailing update: A_trail -= [V, W] * [W, V]^T (lower triangle only,
        //    with pre-transposed `[W, V]^T` for 100% NoTrans AVX2 FMA, then blocked parallel mirror).
        let panel_elems = m_p * jb;
        vw_buf[..panel_elems].copy_from_slice(&v_panel);
        vw_buf[panel_elems..2 * panel_elems].copy_from_slice(&x_buf[..panel_elems]);

        let two_jb = 2 * jb;
        const BT: usize = 16;
        let mut r_blk = 0usize;
        while r_blk < m_p {
            let r_end = (r_blk + BT).min(m_p);
            for c in 0..jb {
                let w_col = &x_buf[c * m_p..];
                for r in r_blk..r_end {
                    wvt_buf[r * two_jb + c] = w_col[r];
                }
            }
            for r in r_blk..r_end {
                wvt_buf[r * two_jb + jb..(r + 1) * two_jb]
                    .copy_from_slice(&vt_panel[r * jb..(r + 1) * jb]);
            }
            r_blk = r_end;
        }

        gemm_cpu_f32_lower(
            m_p,
            two_jb,
            -1.0,
            &vw_buf[..2 * panel_elems],
            m_p,
            &wvt_buf[..two_jb * m_p],
            two_jb,
            1.0,
            &mut work[trail_off..],
            ld,
            Some(pool),
        );

        // Mirror lower -> upper for the next trailing submatrix `work[r0+b..n, r0+b..n]`.
        if m_p > b {
            let next_off = (r0 + b) + (r0 + b) * ld;
            mirror_lower_to_upper_cpu_f32(&mut work[next_off..], m_p - b, ld, Some(pool));
        }

        panels.push(CpuSy2sbPanel {
            r0,
            m_p,
            jb,
            v: v_panel,
            vt: vt_panel,
            t: t_panel,
        });
        k += b;
    }

    // 5. Extract compact lower band (n x (b + 1)) for Stage-2 `sb2st_cpu`.
    let stride_b = b + 1;
    let mut band_out = vec![0.0f32; n * stride_b];
    for c in 0..n {
        let max_d = b.min(n - 1 - c);
        for d in 0..=max_d {
            band_out[c * stride_b + d] = work[(c + d) + c * ld];
        }
    }

    (band_out, panels)
}

/// Multi-core L1-packed AVX2 CPU Stage-1 symmetric-to-band reduction (`f32`, bandwidth `b = 32`).
///
/// Used on low-CU integrated GPUs (`is_low_cu_igpu`) for small-to-medium `f32` matrices
/// (`n <= 512`), eliminating ~90 Vulkan/WGSL dispatches while preserving identical two-stage
/// math and `f64` Householder norms.
pub(crate) fn sy2sb_cpu_f32(
    a_col_major: &[f32],
    ld_a: usize,
    n: usize,
    uplo: Uplo,
) -> (Vec<f32>, Vec<CpuSy2sbPanel>) {
    let pool = stedc_pool();
    let ld = padded_ld_f32(n);
    let mut work = vec![0.0f32; ld * n];
    if uplo == Uplo::Lower {
        if pool.n_workers > 1 && n >= 128 {
            let work_ptr = work.as_mut_ptr() as usize;
            let cols_per = n.div_ceil(pool.n_workers * 2).max(8);
            let tasks = n.div_ceil(cols_per);
            pool.parallel_for(tasks, |ti| {
                let c0 = ti * cols_per;
                let c1 = (c0 + cols_per).min(n);
                for c in c0..c1 {
                    let src = &a_col_major[c + c * ld_a..n + c * ld_a];
                    // SAFETY: distinct columns `c` across tasks `ti`.
                    unsafe {
                        let dst = core::slice::from_raw_parts_mut(
                            (work_ptr as *mut f32).add(c + c * ld),
                            n - c,
                        );
                        dst.copy_from_slice(src);
                    }
                }
            });
        } else {
            for c in 0..n {
                work[c + c * ld..n + c * ld]
                    .copy_from_slice(&a_col_major[c + c * ld_a..n + c * ld_a]);
            }
        }
        mirror_lower_to_upper_cpu_f32(&mut work, n, ld, Some(pool));
    } else {
        const T: usize = 16;
        let nt = n.div_ceil(T);
        let work_ptr = work.as_mut_ptr() as usize;
        let do_upper_tile = |tc: usize, tr: usize| {
            let c0 = tc * T;
            let c1 = (c0 + T).min(n);
            let r0 = tr * T;
            let r1 = (r0 + T).min(n);
            let ptr = work_ptr as *mut f32;
            if tr == tc {
                for c in c0..c1 {
                    unsafe {
                        *ptr.add(c + c * ld) = a_col_major[c + c * ld_a];
                    }
                    for r in r0..c {
                        let v = a_col_major[r + c * ld_a];
                        unsafe {
                            *ptr.add(r + c * ld) = v;
                            *ptr.add(c + r * ld) = v;
                        }
                    }
                }
            } else {
                for c in c0..c1 {
                    for r in r0..r1 {
                        let v = a_col_major[r + c * ld_a];
                        unsafe {
                            *ptr.add(r + c * ld) = v;
                            *ptr.add(c + r * ld) = v;
                        }
                    }
                }
            }
        };
        if pool.n_workers > 1 && n >= 128 {
            let total_tiles = nt * (nt + 1) / 2;
            let tiles_per = total_tiles.div_ceil(pool.n_workers * 2).max(1);
            let tasks = total_tiles.div_ceil(tiles_per);
            pool.parallel_for(tasks, |ti| {
                let t_start = ti * tiles_per;
                let t_end = (t_start + tiles_per).min(total_tiles);
                let mut idx = t_start;
                let mut tr = 0usize;
                let mut acc = 0usize;
                while tr < nt {
                    let cnt = nt - tr;
                    if idx < acc + cnt {
                        break;
                    }
                    acc += cnt;
                    tr += 1;
                }
                let mut tc = tr + (idx - acc);
                while idx < t_end {
                    do_upper_tile(tc, tr);
                    idx += 1;
                    tc += 1;
                    if tc == nt {
                        tr += 1;
                        tc = tr;
                    }
                }
            });
        } else {
            for tr in 0..nt {
                for tc in tr..nt {
                    do_upper_tile(tc, tr);
                }
            }
        }
    }
    sy2sb_cpu_f32_in_place(&mut work, n, ld)
}

/// Apply Stage-1 compact-WY Householder panels `Q <- Q_1 * Q` in-place on host `f32` `Q (n x n,
/// ld = ldq)` using multi-core L1-packed AVX2 BLAS-3 GEMM (100% `NoTrans / NoTrans` via
/// pre-transposed `V^T`).
pub(crate) fn ormqr_cpu_f32(panels: &[CpuSy2sbPanel], q: &mut [f32], n: usize, ldq: usize) {
    if panels.is_empty() || n == 0 {
        return;
    }
    let pool = stedc_pool();
    let mut z_buf = vec![0.0f32; TWO_STAGE_BAND * n];
    let mut y_buf = vec![0.0f32; TWO_STAGE_BAND * n];
    for panel in panels.iter().rev() {
        let (r0, m_p, jb) = (panel.r0, panel.m_p, panel.jb);
        gemm_cpu_f32(
            Transpose::NoTrans,
            Transpose::NoTrans,
            jb,
            n,
            m_p,
            1.0,
            &panel.vt,
            jb,
            &q[r0..],
            ldq,
            0.0,
            &mut z_buf[..jb * n],
            jb,
            Some(pool),
        );
        gemm_cpu_f32(
            Transpose::NoTrans,
            Transpose::NoTrans,
            jb,
            n,
            jb,
            1.0,
            &panel.t,
            jb,
            &z_buf[..jb * n],
            jb,
            0.0,
            &mut y_buf[..jb * n],
            jb,
            Some(pool),
        );
        gemm_cpu_f32(
            Transpose::NoTrans,
            Transpose::NoTrans,
            m_p,
            n,
            jb,
            -1.0,
            &panel.v,
            m_p,
            &y_buf[..jb * n],
            jb,
            1.0,
            &mut q[r0..],
            ldq,
            Some(pool),
        );
    }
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
// Shared GPU Stage-2 Wave Back-Transform (`ormsb_wave_kernel` / `ormsb_single_launch_kernel`)
// ============================================================================

/// Inner SMEM-fused register-tiled Stage-2 block application `Z_sub -= V * (T * (V^T * Z_sub))`
/// shared by both [`ormsb_wave_kernel`] (multi-wave, high-SM GPUs) and
/// [`ormsb_single_launch_kernel`] (single-launch, low-CU iGPUs).
///
/// Loads `V` (`32 x 33`) and `T` (`32 x 33`) into bank-conflict-free SMEM once and reuses them
/// across `sub_tiles` consecutive `sub_col_tile`-column slabs (`col_tile = sub_tiles * sub_col_tile`),
/// cutting global `V+T` bandwidth by `sub_tiles`x while staying within `14.4 KB` `f32` SMEM.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn ormsb_apply_block<F: Float>(
    z: &mut [F],
    vt_data: &[F],
    meta: &[u32],
    s_v: &mut Shared<[F]>,
    s_t: &mut Shared<[F]>,
    s_z: &mut Shared<[F]>,
    s_w: &mut Shared<[F]>,
    c0: usize,
    bi: usize,
    ldz: usize,
    ncols: usize,
    #[comptime] sub_col_tile: usize,
    #[comptime] sub_tiles: usize,
) {
    let tid = UNIT_POS_X as usize;
    let rx = tid & 31usize;
    let ty = tid >> 5usize;
    let zero = F::new(0.0_f32);
    let z_stride = comptime!(2usize * TWO_STAGE_BAND + 1usize); // 65 (bank-conflict-free)

    let m_base = bi * 4usize;
    let r0 = meta[m_base] as usize;
    let h = meta[m_base + 1usize] as usize;
    let m = meta[m_base + 2usize] as usize;
    let blk_idx = meta[m_base + 3usize] as usize;

    let bb = comptime!(TWO_STAGE_BAND * TWO_STAGE_BAND);
    let vt_base = blk_idx * 2usize * bb;

    // 1. Load V_packed (32 x 32) and T (32 x 32) ONCE into bank-conflict-free padded SMEM (32 x 33).
    let mut i = tid;
    while i < bb {
        let j_v = i & 31usize;
        let t_v = i >> 5usize;
        let pad_idx = t_v * BAND_STRIDE + j_v;
        s_v[pad_idx] = vt_data[vt_base + i];
        s_t[pad_idx] = vt_data[vt_base + bb + i];
        i += 128usize;
    }

    let z_total = comptime!(2usize * TWO_STAGE_BAND * sub_col_tile);
    let t_split = if rx + 1usize < m { rx + 1usize } else { m };
    let r_a = rx;
    let r_b = rx + 32usize;

    let mut st = 0usize;
    while st < sub_tiles {
        let c_sub = c0 + st * sub_col_tile;

        // 2. Load Z[r0..r0+h, c_sub..c_sub+sub_col_tile] into padded s_z (coalesced along rows).
        let mut iz = tid;
        while iz < z_total {
            let r = iz & 63usize;
            let dc = iz >> 6usize;
            let col = c_sub + dc;
            s_z[dc * z_stride + r] = if r < h && col < ncols {
                z[(r0 + r) + col * ldz]
            } else {
                zero
            };
            iz += 128usize;
        }
        sync_cube();

        if comptime!(sub_col_tile == 16usize) {
            let dc0 = ty * 4usize;
            let dc1 = dc0 + 1usize;
            let dc2 = dc0 + 2usize;
            let dc3 = dc0 + 3usize;
            let z0_base = dc0 * z_stride;
            let z1_base = dc1 * z_stride;
            let z2_base = dc2 * z_stride;
            let z3_base = dc3 * z_stride;
            let w0_base = dc0 * BAND_STRIDE;
            let w1_base = dc1 * BAND_STRIDE;
            let w2_base = dc2 * BAND_STRIDE;
            let w3_base = dc3 * BAND_STRIDE;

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
                    let tv = s_t[q * BAND_STRIDE + rx];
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

            // 5. Branchless Z_tile -= V * Y split into [0..t_split) for r_a and [t_split..m) for r_b.
            let mut za0 = s_z[z0_base + r_a];
            let mut za1 = s_z[z1_base + r_a];
            let mut za2 = s_z[z2_base + r_a];
            let mut za3 = s_z[z3_base + r_a];
            let mut zb0 = s_z[z0_base + r_b];
            let mut zb1 = s_z[z1_base + r_b];
            let mut zb2 = s_z[z2_base + r_b];
            let mut zb3 = s_z[z3_base + r_b];
            let mut t = 0usize;
            while t < t_split {
                let nv = zero - s_v[t * BAND_STRIDE + (rx - t)];
                za0 = fma(nv, s_w[w0_base + t], za0);
                za1 = fma(nv, s_w[w1_base + t], za1);
                za2 = fma(nv, s_w[w2_base + t], za2);
                za3 = fma(nv, s_w[w3_base + t], za3);
                t += 1usize;
            }
            while t < m {
                let nv = zero - s_v[t * BAND_STRIDE + (r_b - t)];
                zb0 = fma(nv, s_w[w0_base + t], zb0);
                zb1 = fma(nv, s_w[w1_base + t], zb1);
                zb2 = fma(nv, s_w[w2_base + t], zb2);
                zb3 = fma(nv, s_w[w3_base + t], zb3);
                t += 1usize;
            }
            let col0 = c_sub + dc0;
            let col1 = c_sub + dc1;
            let col2 = c_sub + dc2;
            let col3 = c_sub + dc3;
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
            // f64 path (sub_col_tile = 8): 2 columns per thread.
            let dc0 = ty * 2usize;
            let dc1 = dc0 + 1usize;
            let z0_base = dc0 * z_stride;
            let z1_base = dc1 * z_stride;
            let w0_base = dc0 * BAND_STRIDE;
            let w1_base = dc1 * BAND_STRIDE;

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
                    let tv = s_t[q * BAND_STRIDE + rx];
                    y0 = fma(tv, s_w[w0_base + q], y0);
                    y1 = fma(tv, s_w[w1_base + q], y1);
                    q += 1usize;
                }
            }
            sync_cube();
            s_w[w0_base + rx] = y0;
            s_w[w1_base + rx] = y1;
            sync_cube();

            let mut za0 = s_z[z0_base + r_a];
            let mut za1 = s_z[z1_base + r_a];
            let mut zb0 = s_z[z0_base + r_b];
            let mut zb1 = s_z[z1_base + r_b];
            let mut t = 0usize;
            while t < t_split {
                let nv = zero - s_v[t * BAND_STRIDE + (rx - t)];
                za0 = fma(nv, s_w[w0_base + t], za0);
                za1 = fma(nv, s_w[w1_base + t], za1);
                t += 1usize;
            }
            while t < m {
                let nv = zero - s_v[t * BAND_STRIDE + (r_b - t)];
                zb0 = fma(nv, s_w[w0_base + t], zb0);
                zb1 = fma(nv, s_w[w1_base + t], zb1);
                t += 1usize;
            }
            let col0 = c_sub + dc0;
            let col1 = c_sub + dc1;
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

        if st + 1usize < sub_tiles {
            sync_cube();
        }
        st += 1usize;
    }
}

/// SMEM-fused register-tiled batched wavefront back-transform kernel (3 storage buffers).
///
/// Grid: `(ceil(ncols / (sub_col_tile * sub_tiles)), num_blocks_in_wave, 1)`, Workgroup: `128`.
/// Shared memory:
/// - `f32` (`sub_col_tile = 16`): `32*33 + 32*33 + 16*65 + 16*33 = 3680` floats = `14.38 KB <= 16 KB`.
/// - `f64` (`sub_col_tile = 8`):  `32*33 + 32*33 + 8*65  + 8*33  = 2896` doubles = `22.63 KB <= 32 KB`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ormsb_wave_kernel<F: Float>(
    z: &mut [F],
    vt_data: &[F],
    meta: &[u32],
    ldz_u32: u32,
    ncols_u32: u32,
    wave_meta_off_u32: u32,
    #[comptime] sub_col_tile: usize,
    #[comptime] sub_tiles: usize,
) {
    let col_tile = comptime!(sub_col_tile * sub_tiles);
    let c0 = (CUBE_POS_X as usize) * col_tile;
    let bi = (wave_meta_off_u32 as usize) + (CUBE_POS_Y as usize);
    let ldz = ldz_u32 as usize;
    let ncols = ncols_u32 as usize;

    let mut s_v = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_t = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_z =
        Shared::<[F]>::new_slice(comptime!((2usize * TWO_STAGE_BAND + 1usize) * sub_col_tile));
    let mut s_w = Shared::<[F]>::new_slice(comptime!(BAND_STRIDE * sub_col_tile));

    ormsb_apply_block::<F>(
        z,
        vt_data,
        meta,
        &mut s_v,
        &mut s_t,
        &mut s_z,
        &mut s_w,
        c0,
        bi,
        ldz,
        ncols,
        sub_col_tile,
        sub_tiles,
    );
}

/// Single-launch Stage-2 back-transform kernel for low-CU iGPUs (3 storage buffers, `14.38 KB`
/// `f32` SMEM): each CTA owns a disjoint `sub_col_tile * sub_tiles`-column slice of `Z` and loops
/// through all blocks in topological `wave_meta` order, eliminating 31+ wave barriers and cutting
/// `V+T` global memory bandwidth by `sub_tiles`x.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ormsb_single_launch_kernel<F: Float>(
    z: &mut [F],
    vt_data: &[F],
    meta: &[u32],
    ldz_u32: u32,
    ncols_u32: u32,
    total_blks_u32: u32,
    #[comptime] sub_col_tile: usize,
    #[comptime] sub_tiles: usize,
) {
    let col_tile = comptime!(sub_col_tile * sub_tiles);
    let c0 = (CUBE_POS_X as usize) * col_tile;
    let ldz = ldz_u32 as usize;
    let ncols = ncols_u32 as usize;
    let total_blks = total_blks_u32 as usize;

    let mut s_v = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_t = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_z =
        Shared::<[F]>::new_slice(comptime!((2usize * TWO_STAGE_BAND + 1usize) * sub_col_tile));
    let mut s_w = Shared::<[F]>::new_slice(comptime!(BAND_STRIDE * sub_col_tile));

    let mut bi = 0usize;
    while bi < total_blks {
        ormsb_apply_block::<F>(
            z,
            vt_data,
            meta,
            &mut s_v,
            &mut s_t,
            &mut s_z,
            &mut s_w,
            c0,
            bi,
            ldz,
            ncols,
            sub_col_tile,
            sub_tiles,
        );
        sync_cube();
        bi += 1usize;
    }
}

/// GPU-resident uploaded [`BandBackTransform`] allowing H2D upload to be issued before CPU
/// `stedc` / `bidiag_svd` so PCIe transfer overlaps with CPU eigensolver execution.
pub(crate) struct UploadedBandBackTransform {
    vt_handle: cubecl::server::Handle,
    vt_len: usize,
    meta_handle: cubecl::server::Handle,
    meta_len: usize,
    waves: Vec<(usize, usize)>,
}

/// Upload a Stage-2 [`BandBackTransform`] to GPU memory so it can be applied later via
/// [`ormsb_uploaded_gpu`].
pub(crate) fn upload_band_back_transform<F: Float>(
    client: &Client,
    bt: &BandBackTransform,
) -> UploadedBandBackTransform {
    let (vt_handle, vt_len) = match &bt.vt_data {
        BandVtData::F32(v) => {
            debug_assert!(size_of::<F>() == 4);
            (client.create_from_slice(f32::as_bytes(v)), v.len())
        }
        BandVtData::F64(v) => {
            debug_assert!(size_of::<F>() == 8);
            (client.create_from_slice(f64::as_bytes(v)), v.len())
        }
    };
    let meta_handle = client.create_from_slice(u32::as_bytes(&bt.wave_meta));
    UploadedBandBackTransform {
        vt_handle,
        vt_len,
        meta_handle,
        meta_len: bt.wave_meta.len(),
        waves: bt.waves.clone(),
    }
}

/// Apply an already-uploaded Stage-2 [`UploadedBandBackTransform`] (`Q_2`) in place to column-major
/// matrix `z` (`nrows x ncols`, leading dimension `ldz`) on GPU.
pub(crate) fn ormsb_uploaded_gpu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    bt: &UploadedBandBackTransform,
    z_buf: RawBuf<'_>,
    ldz: usize,
    ncols: usize,
) {
    if bt.waves.is_empty() || ncols == 0 {
        return;
    }
    let prof = spectral_profile_on();
    if prof {
        let _ = crate::context::sync_device(client);
    }
    let is_f32 = size_of::<F>() == 4;
    let vt_buf = RawBuf::new(&bt.vt_handle, bt.vt_len);
    let meta_buf = RawBuf::new(&bt.meta_handle, bt.meta_len);
    let total_blks = bt.meta_len / 4;

    let sub_col_tile: usize = if is_f32 { 16 } else { 8 };
    let hw = &client.properties().hardware;
    let low_cu =
        hw.plane_size_min < 32 || hw.num_streaming_multiprocessors.is_some_and(|sm| sm <= 16);
    let use_single_launch = low_cu && bt.waves.len() > 1;
    let sub_tiles: usize = 1;
    let col_tile = sub_col_tile * sub_tiles;
    let num_col_tiles = ncols.div_ceil(col_tile) as u32;

    let t1 = std::time::Instant::now();
    if use_single_launch {
        unsafe {
            ormsb_single_launch_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(num_col_tiles, 1, 1),
                CubeDim::new_1d(128),
                z_buf.as_arg(),
                vt_buf.as_arg(),
                meta_buf.as_arg(),
                ldz as u32,
                ncols as u32,
                total_blks as u32,
                sub_col_tile,
                sub_tiles,
            );
        }
    } else {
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
                    sub_col_tile,
                    sub_tiles,
                );
            }
        }
    }
    if prof {
        let _ = crate::context::sync_device(client);
        let t_waves = t1.elapsed().as_secs_f64() * 1e3;
        let prec = if is_f32 { "f32" } else { "f64" };
        let mode = if use_single_launch { "single" } else { "waves" };
        println!(
            "[SPECTRAL_PROFILE] ormsb({prec}, ncols={ncols}, mode={mode}, pmin={}, sms={:?}, waves={}, blks={total_blks}, col_tile={col_tile}): compute={t_waves:.3}ms",
            hw.plane_size_min,
            hw.num_streaming_multiprocessors,
            bt.waves.len(),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct F32x8([f32; 8]);

/// Apply a single Stage-2 compact-WY Householder block `(V, T)` to 2 interleaved 8-column strips
/// (`16` columns total) in pure 256-bit AVX2 FMA with zero horizontal reductions, using a 4-`t`
/// sliding window to cut `Z` loads/stores by 4x and share every `V`/`T` broadcast across 16 columns.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ormsb_block_2strips_f32_avx2(
    z_a: &mut [F32x8],
    z_b: &mut [F32x8],
    r0: usize,
    m: usize,
    v_ptr: *const f32,
    t_ptr: *const f32,
) {
    use core::arch::x86_64::*;
    let mut wa = [F32x8([0.0f32; 8]); TWO_STAGE_BAND];
    let mut wb = [F32x8([0.0f32; 8]); TWO_STAGE_BAND];
    let mut nya = [F32x8([0.0f32; 8]); TWO_STAGE_BAND];
    let mut nyb = [F32x8([0.0f32; 8]); TWO_STAGE_BAND];
    let neg_zero = _mm256_set1_ps(-0.0f32);

    // 1. W = V^T * Z (`m x 16`).
    let mut t0 = 0usize;
    while t0 + 4 <= m {
        unsafe {
            let vp0 = v_ptr.add(t0 * TWO_STAGE_BAND);
            let vp1 = vp0.add(TWO_STAGE_BAND);
            let vp2 = vp1.add(TWO_STAGE_BAND);
            let vp3 = vp2.add(TWO_STAGE_BAND);
            let za = z_a.as_ptr().add(r0 + t0) as *const f32;
            let zb = z_b.as_ptr().add(r0 + t0) as *const f32;

            // r_off = 0
            let za0 = _mm256_load_ps(za);
            let zb0 = _mm256_load_ps(zb);
            let v = _mm256_broadcast_ss(&*vp0);
            let mut w0a = _mm256_mul_ps(v, za0);
            let mut w0b = _mm256_mul_ps(v, zb0);

            // r_off = 1
            let za1 = _mm256_load_ps(za.add(8));
            let zb1 = _mm256_load_ps(zb.add(8));
            let v = _mm256_broadcast_ss(&*vp0.add(1));
            w0a = _mm256_fmadd_ps(v, za1, w0a);
            w0b = _mm256_fmadd_ps(v, zb1, w0b);
            let v = _mm256_broadcast_ss(&*vp1);
            let mut w1a = _mm256_mul_ps(v, za1);
            let mut w1b = _mm256_mul_ps(v, zb1);

            // r_off = 2
            let za2 = _mm256_load_ps(za.add(16));
            let zb2 = _mm256_load_ps(zb.add(16));
            let v = _mm256_broadcast_ss(&*vp0.add(2));
            w0a = _mm256_fmadd_ps(v, za2, w0a);
            w0b = _mm256_fmadd_ps(v, zb2, w0b);
            let v = _mm256_broadcast_ss(&*vp1.add(1));
            w1a = _mm256_fmadd_ps(v, za2, w1a);
            w1b = _mm256_fmadd_ps(v, zb2, w1b);
            let v = _mm256_broadcast_ss(&*vp2);
            let mut w2a = _mm256_mul_ps(v, za2);
            let mut w2b = _mm256_mul_ps(v, zb2);

            let mut w3a = _mm256_setzero_ps();
            let mut w3b = _mm256_setzero_ps();

            // Main window: r_off in 3..32
            for r_off in 3..TWO_STAGE_BAND {
                let zr_a = _mm256_load_ps(za.add(r_off * 8));
                let zr_b = _mm256_load_ps(zb.add(r_off * 8));
                let v0 = _mm256_broadcast_ss(&*vp0.add(r_off));
                w0a = _mm256_fmadd_ps(v0, zr_a, w0a);
                w0b = _mm256_fmadd_ps(v0, zr_b, w0b);
                let v1 = _mm256_broadcast_ss(&*vp1.add(r_off - 1));
                w1a = _mm256_fmadd_ps(v1, zr_a, w1a);
                w1b = _mm256_fmadd_ps(v1, zr_b, w1b);
                let v2 = _mm256_broadcast_ss(&*vp2.add(r_off - 2));
                w2a = _mm256_fmadd_ps(v2, zr_a, w2a);
                w2b = _mm256_fmadd_ps(v2, zr_b, w2b);
                let v3 = _mm256_broadcast_ss(&*vp3.add(r_off - 3));
                w3a = _mm256_fmadd_ps(v3, zr_a, w3a);
                w3b = _mm256_fmadd_ps(v3, zr_b, w3b);
            }

            // Epilogue: r_off = 32, 33, 34
            let za32 = _mm256_load_ps(za.add(TWO_STAGE_BAND * 8));
            let zb32 = _mm256_load_ps(zb.add(TWO_STAGE_BAND * 8));
            let v1 = _mm256_broadcast_ss(&*vp1.add(TWO_STAGE_BAND - 1));
            w1a = _mm256_fmadd_ps(v1, za32, w1a);
            w1b = _mm256_fmadd_ps(v1, zb32, w1b);
            let v2 = _mm256_broadcast_ss(&*vp2.add(TWO_STAGE_BAND - 2));
            w2a = _mm256_fmadd_ps(v2, za32, w2a);
            w2b = _mm256_fmadd_ps(v2, zb32, w2b);
            let v3 = _mm256_broadcast_ss(&*vp3.add(TWO_STAGE_BAND - 3));
            w3a = _mm256_fmadd_ps(v3, za32, w3a);
            w3b = _mm256_fmadd_ps(v3, zb32, w3b);

            let za33 = _mm256_load_ps(za.add((TWO_STAGE_BAND + 1) * 8));
            let zb33 = _mm256_load_ps(zb.add((TWO_STAGE_BAND + 1) * 8));
            let v2 = _mm256_broadcast_ss(&*vp2.add(TWO_STAGE_BAND - 1));
            w2a = _mm256_fmadd_ps(v2, za33, w2a);
            w2b = _mm256_fmadd_ps(v2, zb33, w2b);
            let v3 = _mm256_broadcast_ss(&*vp3.add(TWO_STAGE_BAND - 2));
            w3a = _mm256_fmadd_ps(v3, za33, w3a);
            w3b = _mm256_fmadd_ps(v3, zb33, w3b);

            let za34 = _mm256_load_ps(za.add((TWO_STAGE_BAND + 2) * 8));
            let zb34 = _mm256_load_ps(zb.add((TWO_STAGE_BAND + 2) * 8));
            let v3 = _mm256_broadcast_ss(&*vp3.add(TWO_STAGE_BAND - 1));
            w3a = _mm256_fmadd_ps(v3, za34, w3a);
            w3b = _mm256_fmadd_ps(v3, zb34, w3b);

            _mm256_store_ps(wa[t0].0.as_mut_ptr(), w0a);
            _mm256_store_ps(wb[t0].0.as_mut_ptr(), w0b);
            _mm256_store_ps(wa[t0 + 1].0.as_mut_ptr(), w1a);
            _mm256_store_ps(wb[t0 + 1].0.as_mut_ptr(), w1b);
            _mm256_store_ps(wa[t0 + 2].0.as_mut_ptr(), w2a);
            _mm256_store_ps(wb[t0 + 2].0.as_mut_ptr(), w2b);
            _mm256_store_ps(wa[t0 + 3].0.as_mut_ptr(), w3a);
            _mm256_store_ps(wb[t0 + 3].0.as_mut_ptr(), w3b);
        }
        t0 += 4;
    }
    for t in t0..m {
        unsafe {
            let vp = v_ptr.add(t * TWO_STAGE_BAND);
            let za = z_a.as_ptr().add(r0 + t) as *const f32;
            let zb = z_b.as_ptr().add(r0 + t) as *const f32;
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut b0 = _mm256_setzero_ps();
            let mut b1 = _mm256_setzero_ps();
            let mut j = 0usize;
            while j < TWO_STAGE_BAND {
                let v0 = _mm256_broadcast_ss(&*vp.add(j));
                let v1 = _mm256_broadcast_ss(&*vp.add(j + 1));
                a0 = _mm256_fmadd_ps(v0, _mm256_load_ps(za.add(j * 8)), a0);
                b0 = _mm256_fmadd_ps(v0, _mm256_load_ps(zb.add(j * 8)), b0);
                a1 = _mm256_fmadd_ps(v1, _mm256_load_ps(za.add((j + 1) * 8)), a1);
                b1 = _mm256_fmadd_ps(v1, _mm256_load_ps(zb.add((j + 1) * 8)), b1);
                j += 2;
            }
            _mm256_store_ps(wa[t].0.as_mut_ptr(), _mm256_add_ps(a0, a1));
            _mm256_store_ps(wb[t].0.as_mut_ptr(), _mm256_add_ps(b0, b1));
        }
    }

    // 2. -Y = -(T * W) (`m x 16`, upper-triangular column-major T), 2 rows in registers.
    let mut r = 0usize;
    while r + 2 <= m {
        unsafe {
            let trr = _mm256_broadcast_ss(&*t_ptr.add(r * TWO_STAGE_BAND + r));
            let mut y0a = _mm256_mul_ps(trr, _mm256_load_ps(wa[r].0.as_ptr()));
            let mut y0b = _mm256_mul_ps(trr, _mm256_load_ps(wb[r].0.as_ptr()));
            let mut y1a = _mm256_setzero_ps();
            let mut y1b = _mm256_setzero_ps();
            for q in (r + 1)..m {
                let wqa = _mm256_load_ps(wa[q].0.as_ptr());
                let wqb = _mm256_load_ps(wb[q].0.as_ptr());
                let tc = t_ptr.add(q * TWO_STAGE_BAND + r);
                let t0 = _mm256_broadcast_ss(&*tc);
                let t1 = _mm256_broadcast_ss(&*tc.add(1));
                y0a = _mm256_fmadd_ps(t0, wqa, y0a);
                y0b = _mm256_fmadd_ps(t0, wqb, y0b);
                y1a = _mm256_fmadd_ps(t1, wqa, y1a);
                y1b = _mm256_fmadd_ps(t1, wqb, y1b);
            }
            _mm256_store_ps(nya[r].0.as_mut_ptr(), _mm256_xor_ps(y0a, neg_zero));
            _mm256_store_ps(nyb[r].0.as_mut_ptr(), _mm256_xor_ps(y0b, neg_zero));
            _mm256_store_ps(nya[r + 1].0.as_mut_ptr(), _mm256_xor_ps(y1a, neg_zero));
            _mm256_store_ps(nyb[r + 1].0.as_mut_ptr(), _mm256_xor_ps(y1b, neg_zero));
        }
        r += 2;
    }
    if r < m {
        unsafe {
            let trr = _mm256_broadcast_ss(&*t_ptr.add(r * TWO_STAGE_BAND + r));
            let y0a = _mm256_mul_ps(trr, _mm256_load_ps(wa[r].0.as_ptr()));
            let y0b = _mm256_mul_ps(trr, _mm256_load_ps(wb[r].0.as_ptr()));
            _mm256_store_ps(nya[r].0.as_mut_ptr(), _mm256_xor_ps(y0a, neg_zero));
            _mm256_store_ps(nyb[r].0.as_mut_ptr(), _mm256_xor_ps(y0b, neg_zero));
        }
    }

    // 3. Z += V * (-Y) (`m x 16`), 4-`t` sliding window.
    let mut t0 = 0usize;
    while t0 + 4 <= m {
        unsafe {
            let vp0 = v_ptr.add(t0 * TWO_STAGE_BAND);
            let vp1 = vp0.add(TWO_STAGE_BAND);
            let vp2 = vp1.add(TWO_STAGE_BAND);
            let vp3 = vp2.add(TWO_STAGE_BAND);
            let za = z_a.as_mut_ptr().add(r0 + t0) as *mut f32;
            let zb = z_b.as_mut_ptr().add(r0 + t0) as *mut f32;

            let y0a = _mm256_load_ps(nya[t0].0.as_ptr());
            let y0b = _mm256_load_ps(nyb[t0].0.as_ptr());
            let y1a = _mm256_load_ps(nya[t0 + 1].0.as_ptr());
            let y1b = _mm256_load_ps(nyb[t0 + 1].0.as_ptr());
            let y2a = _mm256_load_ps(nya[t0 + 2].0.as_ptr());
            let y2b = _mm256_load_ps(nyb[t0 + 2].0.as_ptr());
            let y3a = _mm256_load_ps(nya[t0 + 3].0.as_ptr());
            let y3b = _mm256_load_ps(nyb[t0 + 3].0.as_ptr());

            // r_off = 0
            let v = _mm256_broadcast_ss(&*vp0);
            _mm256_store_ps(za, _mm256_fmadd_ps(v, y0a, _mm256_load_ps(za)));
            _mm256_store_ps(zb, _mm256_fmadd_ps(v, y0b, _mm256_load_ps(zb)));

            // r_off = 1
            let pa = za.add(8);
            let pb = zb.add(8);
            let v0 = _mm256_broadcast_ss(&*vp0.add(1));
            let v1 = _mm256_broadcast_ss(&*vp1);
            let mut ra = _mm256_fmadd_ps(v0, y0a, _mm256_load_ps(pa));
            let mut rb = _mm256_fmadd_ps(v0, y0b, _mm256_load_ps(pb));
            ra = _mm256_fmadd_ps(v1, y1a, ra);
            rb = _mm256_fmadd_ps(v1, y1b, rb);
            _mm256_store_ps(pa, ra);
            _mm256_store_ps(pb, rb);

            // r_off = 2
            let pa = za.add(16);
            let pb = zb.add(16);
            let v0 = _mm256_broadcast_ss(&*vp0.add(2));
            let v1 = _mm256_broadcast_ss(&*vp1.add(1));
            let v2 = _mm256_broadcast_ss(&*vp2);
            let mut ra = _mm256_fmadd_ps(v0, y0a, _mm256_load_ps(pa));
            let mut rb = _mm256_fmadd_ps(v0, y0b, _mm256_load_ps(pb));
            ra = _mm256_fmadd_ps(v1, y1a, ra);
            rb = _mm256_fmadd_ps(v1, y1b, rb);
            ra = _mm256_fmadd_ps(v2, y2a, ra);
            rb = _mm256_fmadd_ps(v2, y2b, rb);
            _mm256_store_ps(pa, ra);
            _mm256_store_ps(pb, rb);

            // Main window: r_off in 3..32
            for r_off in 3..TWO_STAGE_BAND {
                let pa = za.add(r_off * 8);
                let pb = zb.add(r_off * 8);
                let mut ra = _mm256_load_ps(pa);
                let mut rb = _mm256_load_ps(pb);
                let v0 = _mm256_broadcast_ss(&*vp0.add(r_off));
                ra = _mm256_fmadd_ps(v0, y0a, ra);
                rb = _mm256_fmadd_ps(v0, y0b, rb);
                let v1 = _mm256_broadcast_ss(&*vp1.add(r_off - 1));
                ra = _mm256_fmadd_ps(v1, y1a, ra);
                rb = _mm256_fmadd_ps(v1, y1b, rb);
                let v2 = _mm256_broadcast_ss(&*vp2.add(r_off - 2));
                ra = _mm256_fmadd_ps(v2, y2a, ra);
                rb = _mm256_fmadd_ps(v2, y2b, rb);
                let v3 = _mm256_broadcast_ss(&*vp3.add(r_off - 3));
                ra = _mm256_fmadd_ps(v3, y3a, ra);
                rb = _mm256_fmadd_ps(v3, y3b, rb);
                _mm256_store_ps(pa, ra);
                _mm256_store_ps(pb, rb);
            }

            // Epilogue: r_off = 32, 33, 34
            let pa = za.add(TWO_STAGE_BAND * 8);
            let pb = zb.add(TWO_STAGE_BAND * 8);
            let mut ra = _mm256_load_ps(pa);
            let mut rb = _mm256_load_ps(pb);
            let v1 = _mm256_broadcast_ss(&*vp1.add(TWO_STAGE_BAND - 1));
            ra = _mm256_fmadd_ps(v1, y1a, ra);
            rb = _mm256_fmadd_ps(v1, y1b, rb);
            let v2 = _mm256_broadcast_ss(&*vp2.add(TWO_STAGE_BAND - 2));
            ra = _mm256_fmadd_ps(v2, y2a, ra);
            rb = _mm256_fmadd_ps(v2, y2b, rb);
            let v3 = _mm256_broadcast_ss(&*vp3.add(TWO_STAGE_BAND - 3));
            ra = _mm256_fmadd_ps(v3, y3a, ra);
            rb = _mm256_fmadd_ps(v3, y3b, rb);
            _mm256_store_ps(pa, ra);
            _mm256_store_ps(pb, rb);

            let pa = za.add((TWO_STAGE_BAND + 1) * 8);
            let pb = zb.add((TWO_STAGE_BAND + 1) * 8);
            let mut ra = _mm256_load_ps(pa);
            let mut rb = _mm256_load_ps(pb);
            let v2 = _mm256_broadcast_ss(&*vp2.add(TWO_STAGE_BAND - 1));
            ra = _mm256_fmadd_ps(v2, y2a, ra);
            rb = _mm256_fmadd_ps(v2, y2b, rb);
            let v3 = _mm256_broadcast_ss(&*vp3.add(TWO_STAGE_BAND - 2));
            ra = _mm256_fmadd_ps(v3, y3a, ra);
            rb = _mm256_fmadd_ps(v3, y3b, rb);
            _mm256_store_ps(pa, ra);
            _mm256_store_ps(pb, rb);

            let pa = za.add((TWO_STAGE_BAND + 2) * 8);
            let pb = zb.add((TWO_STAGE_BAND + 2) * 8);
            let v3 = _mm256_broadcast_ss(&*vp3.add(TWO_STAGE_BAND - 1));
            _mm256_store_ps(pa, _mm256_fmadd_ps(v3, y3a, _mm256_load_ps(pa)));
            _mm256_store_ps(pb, _mm256_fmadd_ps(v3, y3b, _mm256_load_ps(pb)));
        }
        t0 += 4;
    }
    for t in t0..m {
        unsafe {
            let vp = v_ptr.add(t * TWO_STAGE_BAND);
            let za = z_a.as_mut_ptr().add(r0 + t) as *mut f32;
            let zb = z_b.as_mut_ptr().add(r0 + t) as *mut f32;
            let ya = _mm256_load_ps(nya[t].0.as_ptr());
            let yb = _mm256_load_ps(nyb[t].0.as_ptr());
            for j in 0..TWO_STAGE_BAND {
                let v = _mm256_broadcast_ss(&*vp.add(j));
                let pa = za.add(j * 8);
                let pb = zb.add(j * 8);
                _mm256_store_ps(pa, _mm256_fmadd_ps(v, ya, _mm256_load_ps(pa)));
                _mm256_store_ps(pb, _mm256_fmadd_ps(v, yb, _mm256_load_ps(pb)));
            }
        }
    }
}

/// Apply a single Stage-2 compact-WY Householder block `(V, T)` to 1 interleaved 8-column strip
/// in pure 256-bit AVX2 FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ormsb_block_1strip_f32_avx2(
    z_a: &mut [F32x8],
    r0: usize,
    m: usize,
    v_ptr: *const f32,
    t_ptr: *const f32,
) {
    use core::arch::x86_64::*;
    let mut wa = [F32x8([0.0f32; 8]); TWO_STAGE_BAND];
    let mut nya = [F32x8([0.0f32; 8]); TWO_STAGE_BAND];
    let neg_zero = _mm256_set1_ps(-0.0f32);

    let mut t0 = 0usize;
    while t0 + 4 <= m {
        unsafe {
            let vp0 = v_ptr.add(t0 * TWO_STAGE_BAND);
            let vp1 = vp0.add(TWO_STAGE_BAND);
            let vp2 = vp1.add(TWO_STAGE_BAND);
            let vp3 = vp2.add(TWO_STAGE_BAND);
            let za = z_a.as_ptr().add(r0 + t0) as *const f32;

            let za0 = _mm256_load_ps(za);
            let mut w0 = _mm256_mul_ps(_mm256_broadcast_ss(&*vp0), za0);

            let za1 = _mm256_load_ps(za.add(8));
            w0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp0.add(1)), za1, w0);
            let mut w1 = _mm256_mul_ps(_mm256_broadcast_ss(&*vp1), za1);

            let za2 = _mm256_load_ps(za.add(16));
            w0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp0.add(2)), za2, w0);
            w1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp1.add(1)), za2, w1);
            let mut w2 = _mm256_mul_ps(_mm256_broadcast_ss(&*vp2), za2);
            let mut w3 = _mm256_setzero_ps();

            for r_off in 3..TWO_STAGE_BAND {
                let zr = _mm256_load_ps(za.add(r_off * 8));
                w0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp0.add(r_off)), zr, w0);
                w1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp1.add(r_off - 1)), zr, w1);
                w2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp2.add(r_off - 2)), zr, w2);
                w3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp3.add(r_off - 3)), zr, w3);
            }

            let za32 = _mm256_load_ps(za.add(TWO_STAGE_BAND * 8));
            w1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp1.add(TWO_STAGE_BAND - 1)), za32, w1);
            w2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp2.add(TWO_STAGE_BAND - 2)), za32, w2);
            w3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp3.add(TWO_STAGE_BAND - 3)), za32, w3);

            let za33 = _mm256_load_ps(za.add((TWO_STAGE_BAND + 1) * 8));
            w2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp2.add(TWO_STAGE_BAND - 1)), za33, w2);
            w3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp3.add(TWO_STAGE_BAND - 2)), za33, w3);

            let za34 = _mm256_load_ps(za.add((TWO_STAGE_BAND + 2) * 8));
            w3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp3.add(TWO_STAGE_BAND - 1)), za34, w3);

            _mm256_store_ps(wa[t0].0.as_mut_ptr(), w0);
            _mm256_store_ps(wa[t0 + 1].0.as_mut_ptr(), w1);
            _mm256_store_ps(wa[t0 + 2].0.as_mut_ptr(), w2);
            _mm256_store_ps(wa[t0 + 3].0.as_mut_ptr(), w3);
        }
        t0 += 4;
    }
    for t in t0..m {
        unsafe {
            let vp = v_ptr.add(t * TWO_STAGE_BAND);
            let za = z_a.as_ptr().add(r0 + t) as *const f32;
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut j = 0usize;
            while j < TWO_STAGE_BAND {
                a0 = _mm256_fmadd_ps(
                    _mm256_broadcast_ss(&*vp.add(j)),
                    _mm256_load_ps(za.add(j * 8)),
                    a0,
                );
                a1 = _mm256_fmadd_ps(
                    _mm256_broadcast_ss(&*vp.add(j + 1)),
                    _mm256_load_ps(za.add((j + 1) * 8)),
                    a1,
                );
                j += 2;
            }
            _mm256_store_ps(wa[t].0.as_mut_ptr(), _mm256_add_ps(a0, a1));
        }
    }

    let mut r = 0usize;
    while r + 2 <= m {
        unsafe {
            let trr = _mm256_broadcast_ss(&*t_ptr.add(r * TWO_STAGE_BAND + r));
            let mut y0 = _mm256_mul_ps(trr, _mm256_load_ps(wa[r].0.as_ptr()));
            let mut y1 = _mm256_setzero_ps();
            for q in (r + 1)..m {
                let wq = _mm256_load_ps(wa[q].0.as_ptr());
                let tc = t_ptr.add(q * TWO_STAGE_BAND + r);
                y0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*tc), wq, y0);
                y1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*tc.add(1)), wq, y1);
            }
            _mm256_store_ps(nya[r].0.as_mut_ptr(), _mm256_xor_ps(y0, neg_zero));
            _mm256_store_ps(nya[r + 1].0.as_mut_ptr(), _mm256_xor_ps(y1, neg_zero));
        }
        r += 2;
    }
    if r < m {
        unsafe {
            let trr = _mm256_broadcast_ss(&*t_ptr.add(r * TWO_STAGE_BAND + r));
            let y0 = _mm256_mul_ps(trr, _mm256_load_ps(wa[r].0.as_ptr()));
            _mm256_store_ps(nya[r].0.as_mut_ptr(), _mm256_xor_ps(y0, neg_zero));
        }
    }

    let mut t0 = 0usize;
    while t0 + 4 <= m {
        unsafe {
            let vp0 = v_ptr.add(t0 * TWO_STAGE_BAND);
            let vp1 = vp0.add(TWO_STAGE_BAND);
            let vp2 = vp1.add(TWO_STAGE_BAND);
            let vp3 = vp2.add(TWO_STAGE_BAND);
            let za = z_a.as_mut_ptr().add(r0 + t0) as *mut f32;

            let y0 = _mm256_load_ps(nya[t0].0.as_ptr());
            let y1 = _mm256_load_ps(nya[t0 + 1].0.as_ptr());
            let y2 = _mm256_load_ps(nya[t0 + 2].0.as_ptr());
            let y3 = _mm256_load_ps(nya[t0 + 3].0.as_ptr());

            _mm256_store_ps(
                za,
                _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp0), y0, _mm256_load_ps(za)),
            );

            let pa = za.add(8);
            let mut ra = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp0.add(1)), y0, _mm256_load_ps(pa));
            ra = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp1), y1, ra);
            _mm256_store_ps(pa, ra);

            let pa = za.add(16);
            let mut ra = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp0.add(2)), y0, _mm256_load_ps(pa));
            ra = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp1.add(1)), y1, ra);
            ra = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp2), y2, ra);
            _mm256_store_ps(pa, ra);

            for r_off in 3..TWO_STAGE_BAND {
                let pa = za.add(r_off * 8);
                let mut ra = _mm256_load_ps(pa);
                ra = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp0.add(r_off)), y0, ra);
                ra = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp1.add(r_off - 1)), y1, ra);
                ra = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp2.add(r_off - 2)), y2, ra);
                ra = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp3.add(r_off - 3)), y3, ra);
                _mm256_store_ps(pa, ra);
            }

            let pa = za.add(TWO_STAGE_BAND * 8);
            let mut ra = _mm256_load_ps(pa);
            ra = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp1.add(TWO_STAGE_BAND - 1)), y1, ra);
            ra = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp2.add(TWO_STAGE_BAND - 2)), y2, ra);
            ra = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp3.add(TWO_STAGE_BAND - 3)), y3, ra);
            _mm256_store_ps(pa, ra);

            let pa = za.add((TWO_STAGE_BAND + 1) * 8);
            let mut ra = _mm256_load_ps(pa);
            ra = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp2.add(TWO_STAGE_BAND - 1)), y2, ra);
            ra = _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp3.add(TWO_STAGE_BAND - 2)), y3, ra);
            _mm256_store_ps(pa, ra);

            let pa = za.add((TWO_STAGE_BAND + 2) * 8);
            _mm256_store_ps(
                pa,
                _mm256_fmadd_ps(
                    _mm256_broadcast_ss(&*vp3.add(TWO_STAGE_BAND - 1)),
                    y3,
                    _mm256_load_ps(pa),
                ),
            );
        }
        t0 += 4;
    }
    for t in t0..m {
        unsafe {
            let vp = v_ptr.add(t * TWO_STAGE_BAND);
            let za = z_a.as_mut_ptr().add(r0 + t) as *mut f32;
            let ya = _mm256_load_ps(nya[t].0.as_ptr());
            for j in 0..TWO_STAGE_BAND {
                let pa = za.add(j * 8);
                _mm256_store_ps(
                    pa,
                    _mm256_fmadd_ps(_mm256_broadcast_ss(&*vp.add(j)), ya, _mm256_load_ps(pa)),
                );
            }
        }
    }
}

/// Block-outer sweep over all Stage-2 blocks (`0..total_blks`) across `n_strips` L2-resident
/// 8-column interleaved strips (`pad_len` rows per strip), streaming each `(V, T)` block once
/// from L3 into L1D across all strips owned by a worker.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ormsb_apply_strips_f32_avx2(
    z8: &mut [F32x8],
    pad_len: usize,
    n_strips: usize,
    vt_data: &[f32],
    meta: &[u32],
    total_blks: usize,
) {
    const BB: usize = TWO_STAGE_BAND * TWO_STAGE_BAND;
    for bi in 0..total_blks {
        let m_base = bi * 4;
        let r0 = meta[m_base] as usize;
        let m = meta[m_base + 2] as usize;
        let blk_idx = meta[m_base + 3] as usize;
        if m == 0 {
            continue;
        }
        let vt_base = blk_idx * 2 * BB;
        let v_ptr = unsafe { vt_data.as_ptr().add(vt_base) };
        let t_ptr = unsafe { vt_data.as_ptr().add(vt_base + BB) };

        let mut s = 0usize;
        while s + 2 <= n_strips {
            let (left, right) = z8[s * pad_len..(s + 2) * pad_len].split_at_mut(pad_len);
            // SAFETY: caller verified AVX2 + FMA; `left` and `right` are disjoint `pad_len` strips.
            unsafe {
                ormsb_block_2strips_f32_avx2(left, right, r0, m, v_ptr, t_ptr);
            }
            s += 2;
        }
        if s < n_strips {
            let strip = &mut z8[s * pad_len..(s + 1) * pad_len];
            // SAFETY: caller verified AVX2 + FMA.
            unsafe {
                ormsb_block_1strip_f32_avx2(strip, r0, m, v_ptr, t_ptr);
            }
        }
    }
}

/// Apply all Stage-2 Householder blocks (`0..total_blks`) in-place to 4 zero-padded `f64` columns
/// (`z0..z3`, each length `ldz + 32`) using AVX2 + FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ormsb_apply_4cols_f64_avx2(
    z0: &mut [f64],
    z1: &mut [f64],
    z2: &mut [f64],
    z3: &mut [f64],
    vt_data: &[f64],
    meta: &[u32],
    total_blks: usize,
) {
    use core::arch::x86_64::*;
    const BB: usize = TWO_STAGE_BAND * TWO_STAGE_BAND;
    let mut w = [[0.0f64; 4]; TWO_STAGE_BAND];
    let mut y = [[0.0f64; 4]; TWO_STAGE_BAND];

    for bi in 0..total_blks {
        let m_base = bi * 4;
        let r0 = meta[m_base] as usize;
        let m = meta[m_base + 2] as usize;
        let blk_idx = meta[m_base + 3] as usize;
        if m == 0 {
            continue;
        }
        let vt_base = blk_idx * 2 * BB;
        let v_ptr = unsafe { vt_data.as_ptr().add(vt_base) };
        let t_ptr = unsafe { vt_data.as_ptr().add(vt_base + BB) };

        // 1. W = V^T * Z (`m x 4`).
        for (t, w_t) in w.iter_mut().enumerate().take(m) {
            unsafe {
                let vp = v_ptr.add(t * TWO_STAGE_BAND);
                let v0 = _mm256_loadu_pd(vp);
                let v1 = _mm256_loadu_pd(vp.add(4));
                let v2 = _mm256_loadu_pd(vp.add(8));
                let v3 = _mm256_loadu_pd(vp.add(12));
                let v4 = _mm256_loadu_pd(vp.add(16));
                let v5 = _mm256_loadu_pd(vp.add(20));
                let v6 = _mm256_loadu_pd(vp.add(24));
                let v7 = _mm256_loadu_pd(vp.add(28));
                let off = r0 + t;

                let ptrs = [
                    z0.as_ptr().add(off),
                    z1.as_ptr().add(off),
                    z2.as_ptr().add(off),
                    z3.as_ptr().add(off),
                ];
                for c in 0..4 {
                    let p = ptrs[c];
                    let mut a = _mm256_mul_pd(v0, _mm256_loadu_pd(p));
                    let mut b = _mm256_mul_pd(v1, _mm256_loadu_pd(p.add(4)));
                    a = _mm256_fmadd_pd(v2, _mm256_loadu_pd(p.add(8)), a);
                    b = _mm256_fmadd_pd(v3, _mm256_loadu_pd(p.add(12)), b);
                    a = _mm256_fmadd_pd(v4, _mm256_loadu_pd(p.add(16)), a);
                    b = _mm256_fmadd_pd(v5, _mm256_loadu_pd(p.add(20)), b);
                    a = _mm256_fmadd_pd(v6, _mm256_loadu_pd(p.add(24)), a);
                    b = _mm256_fmadd_pd(v7, _mm256_loadu_pd(p.add(28)), b);
                    w_t[c] = hsum256_pd(_mm256_add_pd(a, b));
                }
            }
        }

        // 2. Y = T * W (`m x 4`, upper-triangular column-major T).
        for y_r in y.iter_mut().take(m) {
            *y_r = [0.0f64; 4];
        }
        for (q, w_q) in w.iter().enumerate().take(m) {
            unsafe {
                let wq = _mm256_loadu_pd(w_q.as_ptr());
                let tc = t_ptr.add(q * TWO_STAGE_BAND);
                for (r, y_r) in y.iter_mut().enumerate().take(q + 1) {
                    let trq = _mm256_set1_pd(*tc.add(r));
                    let cur = _mm256_loadu_pd(y_r.as_ptr());
                    _mm256_storeu_pd(y_r.as_mut_ptr(), _mm256_fmadd_pd(trq, wq, cur));
                }
            }
        }

        // 3. Z -= V * Y.
        for (t, y_t) in y.iter().enumerate().take(m) {
            unsafe {
                let vp = v_ptr.add(t * TWO_STAGE_BAND);
                let v0 = _mm256_loadu_pd(vp);
                let v1 = _mm256_loadu_pd(vp.add(4));
                let v2 = _mm256_loadu_pd(vp.add(8));
                let v3 = _mm256_loadu_pd(vp.add(12));
                let v4 = _mm256_loadu_pd(vp.add(16));
                let v5 = _mm256_loadu_pd(vp.add(20));
                let v6 = _mm256_loadu_pd(vp.add(24));
                let v7 = _mm256_loadu_pd(vp.add(28));
                let off = r0 + t;

                let ptrs = [
                    z0.as_mut_ptr().add(off),
                    z1.as_mut_ptr().add(off),
                    z2.as_mut_ptr().add(off),
                    z3.as_mut_ptr().add(off),
                ];
                for c in 0..4 {
                    let ny = _mm256_set1_pd(-y_t[c]);
                    let p = ptrs[c];
                    _mm256_storeu_pd(p, _mm256_fmadd_pd(v0, ny, _mm256_loadu_pd(p)));
                    _mm256_storeu_pd(p.add(4), _mm256_fmadd_pd(v1, ny, _mm256_loadu_pd(p.add(4))));
                    _mm256_storeu_pd(p.add(8), _mm256_fmadd_pd(v2, ny, _mm256_loadu_pd(p.add(8))));
                    _mm256_storeu_pd(
                        p.add(12),
                        _mm256_fmadd_pd(v3, ny, _mm256_loadu_pd(p.add(12))),
                    );
                    _mm256_storeu_pd(
                        p.add(16),
                        _mm256_fmadd_pd(v4, ny, _mm256_loadu_pd(p.add(16))),
                    );
                    _mm256_storeu_pd(
                        p.add(20),
                        _mm256_fmadd_pd(v5, ny, _mm256_loadu_pd(p.add(20))),
                    );
                    _mm256_storeu_pd(
                        p.add(24),
                        _mm256_fmadd_pd(v6, ny, _mm256_loadu_pd(p.add(24))),
                    );
                    _mm256_storeu_pd(
                        p.add(28),
                        _mm256_fmadd_pd(v7, ny, _mm256_loadu_pd(p.add(28))),
                    );
                }
            }
        }
    }
}

/// Scalar fallback: apply all Stage-2 blocks in-place to a single zero-padded `f32` column.
fn ormsb_apply_1col_f32_scalar(
    z_col: &mut [f32],
    vt_data: &[f32],
    meta: &[u32],
    total_blks: usize,
) {
    const BB: usize = TWO_STAGE_BAND * TWO_STAGE_BAND;
    let mut w = [0.0f32; TWO_STAGE_BAND];
    let mut y = [0.0f32; TWO_STAGE_BAND];
    for bi in 0..total_blks {
        let m_base = bi * 4;
        let r0 = meta[m_base] as usize;
        let m = meta[m_base + 2] as usize;
        let blk_idx = meta[m_base + 3] as usize;
        if m == 0 {
            continue;
        }
        let vt_base = blk_idx * 2 * BB;
        let v_blk = &vt_data[vt_base..vt_base + BB];
        let t_blk = &vt_data[vt_base + BB..vt_base + 2 * BB];
        for t in 0..m {
            let v_row = &v_blk[t * TWO_STAGE_BAND..(t + 1) * TWO_STAGE_BAND];
            let z_sl = &z_col[r0 + t..r0 + t + TWO_STAGE_BAND];
            let mut acc = 0.0f32;
            for j in 0..TWO_STAGE_BAND {
                acc = v_row[j].mul_add(z_sl[j], acc);
            }
            w[t] = acc;
        }
        for r in 0..m {
            let mut acc = 0.0f32;
            for q in r..m {
                acc = t_blk[q * TWO_STAGE_BAND + r].mul_add(w[q], acc);
            }
            y[r] = acc;
        }
        for t in 0..m {
            let ny = -y[t];
            let v_row = &v_blk[t * TWO_STAGE_BAND..(t + 1) * TWO_STAGE_BAND];
            let z_sl = &mut z_col[r0 + t..r0 + t + TWO_STAGE_BAND];
            for j in 0..TWO_STAGE_BAND {
                z_sl[j] = v_row[j].mul_add(ny, z_sl[j]);
            }
        }
    }
}

/// Scalar fallback: apply all Stage-2 blocks in-place to a single zero-padded `f64` column.
fn ormsb_apply_1col_f64_scalar(
    z_col: &mut [f64],
    vt_data: &[f64],
    meta: &[u32],
    total_blks: usize,
) {
    const BB: usize = TWO_STAGE_BAND * TWO_STAGE_BAND;
    let mut w = [0.0f64; TWO_STAGE_BAND];
    let mut y = [0.0f64; TWO_STAGE_BAND];
    for bi in 0..total_blks {
        let m_base = bi * 4;
        let r0 = meta[m_base] as usize;
        let m = meta[m_base + 2] as usize;
        let blk_idx = meta[m_base + 3] as usize;
        if m == 0 {
            continue;
        }
        let vt_base = blk_idx * 2 * BB;
        let v_blk = &vt_data[vt_base..vt_base + BB];
        let t_blk = &vt_data[vt_base + BB..vt_base + 2 * BB];
        for t in 0..m {
            let v_row = &v_blk[t * TWO_STAGE_BAND..(t + 1) * TWO_STAGE_BAND];
            let z_sl = &z_col[r0 + t..r0 + t + TWO_STAGE_BAND];
            let mut acc = 0.0f64;
            for j in 0..TWO_STAGE_BAND {
                acc = v_row[j].mul_add(z_sl[j], acc);
            }
            w[t] = acc;
        }
        for r in 0..m {
            let mut acc = 0.0f64;
            for q in r..m {
                acc = t_blk[q * TWO_STAGE_BAND + r].mul_add(w[q], acc);
            }
            y[r] = acc;
        }
        for t in 0..m {
            let ny = -y[t];
            let v_row = &v_blk[t * TWO_STAGE_BAND..(t + 1) * TWO_STAGE_BAND];
            let z_sl = &mut z_col[r0 + t..r0 + t + TWO_STAGE_BAND];
            for j in 0..TWO_STAGE_BAND {
                z_sl[j] = v_row[j].mul_add(ny, z_sl[j]);
            }
        }
    }
}

/// Shared implementation for CPU Stage-2 back-transformation `Z_out <- Q_2 * Z_in` (`nrows x ncols`,
/// column-major `ld_in` -> `ld_out`). `z_in_ptr` and `z_out_ptr` may alias identically when
/// `ld_in == ld_out`, because each worker packs its disjoint column slab into a private L2-resident
/// 8-column-interleaved buffer before writing back to `z_out`.
#[allow(clippy::too_many_arguments)]
unsafe fn ormsb_cpu_f32_raw(
    bt: &BandBackTransform,
    z_in_ptr: usize,
    ld_in: usize,
    z_out_ptr: usize,
    ld_out: usize,
    nrows: usize,
    ncols: usize,
) {
    let total_blks = bt.wave_meta.len() / 4;
    if ncols == 0 || nrows == 0 {
        return;
    }
    if total_blks == 0 {
        if z_in_ptr != z_out_ptr || ld_in != ld_out {
            let in_p = z_in_ptr as *const f32;
            let out_p = z_out_ptr as *mut f32;
            for c in 0..ncols {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        in_p.add(c * ld_in),
                        out_p.add(c * ld_out),
                        nrows,
                    );
                }
            }
        }
        return;
    }
    let BandVtData::F32(ref vt_data) = bt.vt_data else {
        unreachable!("ormsb_cpu_f32 requires BandVtData::F32");
    };
    let prof = spectral_profile_on();
    let t0 = std::time::Instant::now();
    let pool = stedc_pool();
    let meta = &bt.wave_meta;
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

    // Uniform column partitioning across workers (multiple of 16 for 2-strip AVX2 pairing) so
    // each worker streams `vt_data` once from L3 while keeping its `z8` strips resident in L2.
    let n_tasks = pool.n_workers.min(ncols.div_ceil(16)).max(1);
    let cols_per = ncols.div_ceil(n_tasks).next_multiple_of(16).max(16);
    let tasks = ncols.div_ceil(cols_per);
    let pad_len = nrows + TWO_STAGE_BAND;

    pool.parallel_for(tasks, |ti| {
        let col_start = ti * cols_per;
        let col_end = (col_start + cols_per).min(ncols);
        let col_count = col_end - col_start;
        let in_p = z_in_ptr as *const f32;
        let out_p = z_out_ptr as *mut f32;

        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            let n_strips = col_count.div_ceil(8);
            let mut z8 = vec![F32x8([0.0f32; 8]); n_strips * pad_len];

            // Pack worker's columns into 8-col interleaved strips (16-row blocked to avoid
            // power-of-2 L1D aliasing when `ld_in == 512`).
            const RB: usize = 16;
            for s in 0..n_strips {
                let c_base = col_start + s * 8;
                let lanes = (col_end - c_base).min(8);
                let strip = &mut z8[s * pad_len..s * pad_len + nrows];
                let mut r0 = 0usize;
                while r0 < nrows {
                    let r1 = (r0 + RB).min(nrows);
                    for lane in 0..lanes {
                        let col_ptr = unsafe { in_p.add((c_base + lane) * ld_in) };
                        for (r, dst) in strip[r0..r1].iter_mut().enumerate() {
                            dst.0[lane] = unsafe { *col_ptr.add(r0 + r) };
                        }
                    }
                    r0 = r1;
                }
            }

            // SAFETY: runtime check verified AVX2 + FMA.
            unsafe {
                ormsb_apply_strips_f32_avx2(&mut z8, pad_len, n_strips, vt_data, meta, total_blks);
            }

            // Unpack back to column-major `z_out` (`ld_out`).
            for s in 0..n_strips {
                let c_base = col_start + s * 8;
                let lanes = (col_end - c_base).min(8);
                let strip = &z8[s * pad_len..s * pad_len + nrows];
                let mut r0 = 0usize;
                while r0 < nrows {
                    let r1 = (r0 + RB).min(nrows);
                    for lane in 0..lanes {
                        let col_ptr = unsafe { out_p.add((c_base + lane) * ld_out) };
                        for (r, src) in strip[r0..r1].iter().enumerate() {
                            unsafe {
                                *col_ptr.add(r0 + r) = src.0[lane];
                            }
                        }
                    }
                    r0 = r1;
                }
            }
            return;
        }
        let _ = use_avx2;

        let mut c0 = vec![0.0f32; pad_len];
        for c in col_start..col_end {
            unsafe {
                core::ptr::copy_nonoverlapping(in_p.add(c * ld_in), c0.as_mut_ptr(), nrows);
            }
            c0[nrows..].fill(0.0);
            ormsb_apply_1col_f32_scalar(&mut c0, vt_data, meta, total_blks);
            unsafe {
                core::ptr::copy_nonoverlapping(c0.as_ptr(), out_p.add(c * ld_out), nrows);
            }
        }
    });

    if prof {
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "[SPECTRAL_PROFILE] ormsb(f32, ncols={ncols}, mode=cpu_avx2, blks={total_blks}): compute={ms:.3}ms"
        );
    }
}

/// Apply a Stage-2 [`BandBackTransform`] (`Q_2`) in-place to column-major host `f32` matrix
/// `z` (`ldz x ncols`) in parallel across CPU AVX2 cores, avoiding GPU upload of `V+T` and
/// eliminating low-CU iGPU barrier overhead when `Q` is already host-resident after CPU `stedc`.
pub(crate) fn ormsb_cpu_f32(bt: &BandBackTransform, z: &mut [f32], ldz: usize, ncols: usize) {
    let ptr = z.as_mut_ptr() as usize;
    // SAFETY: `z` has length `>= ldz * ncols`, and workers own disjoint column slabs.
    unsafe {
        ormsb_cpu_f32_raw(bt, ptr, ldz, ptr, ldz, ldz, ncols);
    }
}

/// Apply a Stage-2 [`BandBackTransform`] (`Q_2`) from compact column-major `z_in` (`nrows x ncols`,
/// `ld = nrows`) directly into padded column-major `z_out` (`ld_out x ncols`, `ld_out >= nrows`).
pub(crate) fn ormsb_cpu_f32_to_padded(
    bt: &BandBackTransform,
    z_in: &[f32],
    nrows: usize,
    z_out: &mut [f32],
    ld_out: usize,
    ncols: usize,
) {
    debug_assert!(z_in.len() >= nrows * ncols);
    debug_assert!(z_out.len() >= ld_out * ncols);
    // SAFETY: `z_in` and `z_out` are disjoint buffers of sufficient length.
    unsafe {
        ormsb_cpu_f32_raw(
            bt,
            z_in.as_ptr() as usize,
            nrows,
            z_out.as_mut_ptr() as usize,
            ld_out,
            nrows,
            ncols,
        );
    }
}

/// Apply a Stage-2 [`BandBackTransform`] (`Q_2`) in-place to column-major host `f64` matrix
/// `z` (`ldz x ncols`) in parallel across CPU AVX2 cores.
pub(crate) fn ormsb_cpu_f64(bt: &BandBackTransform, z: &mut [f64], ldz: usize, ncols: usize) {
    let total_blks = bt.wave_meta.len() / 4;
    if total_blks == 0 || ncols == 0 {
        return;
    }
    let BandVtData::F64(ref vt_data) = bt.vt_data else {
        unreachable!("ormsb_cpu_f64 requires BandVtData::F64");
    };
    let prof = spectral_profile_on();
    let t0 = std::time::Instant::now();
    let pool = stedc_pool();
    let meta = &bt.wave_meta;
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

    let n_chunks = (pool.n_workers * 2).min(ncols.div_ceil(4)).max(1);
    let cols_per = (ncols.div_ceil(n_chunks)).next_multiple_of(4).max(4);
    let pad_len = ldz + TWO_STAGE_BAND;

    pool.parallel_chunks_mut(z, cols_per * ldz, |_elem_start, chunk| {
        let col_count = chunk.len() / ldz;
        let mut c0 = vec![0.0f64; pad_len];
        let mut c1 = vec![0.0f64; pad_len];
        let mut c2 = vec![0.0f64; pad_len];
        let mut c3 = vec![0.0f64; pad_len];

        let mut lc = 0usize;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            while lc + 4 <= col_count {
                c0[..ldz].copy_from_slice(&chunk[lc * ldz..(lc + 1) * ldz]);
                c1[..ldz].copy_from_slice(&chunk[(lc + 1) * ldz..(lc + 2) * ldz]);
                c2[..ldz].copy_from_slice(&chunk[(lc + 2) * ldz..(lc + 3) * ldz]);
                c3[..ldz].copy_from_slice(&chunk[(lc + 3) * ldz..(lc + 4) * ldz]);
                c0[ldz..].fill(0.0);
                c1[ldz..].fill(0.0);
                c2[ldz..].fill(0.0);
                c3[ldz..].fill(0.0);
                // SAFETY: runtime check verified AVX2 + FMA.
                unsafe {
                    ormsb_apply_4cols_f64_avx2(
                        &mut c0, &mut c1, &mut c2, &mut c3, vt_data, meta, total_blks,
                    );
                }
                chunk[lc * ldz..(lc + 1) * ldz].copy_from_slice(&c0[..ldz]);
                chunk[(lc + 1) * ldz..(lc + 2) * ldz].copy_from_slice(&c1[..ldz]);
                chunk[(lc + 2) * ldz..(lc + 3) * ldz].copy_from_slice(&c2[..ldz]);
                chunk[(lc + 3) * ldz..(lc + 4) * ldz].copy_from_slice(&c3[..ldz]);
                lc += 4;
            }
        }
        let _ = use_avx2;
        while lc < col_count {
            c0[..ldz].copy_from_slice(&chunk[lc * ldz..(lc + 1) * ldz]);
            c0[ldz..].fill(0.0);
            ormsb_apply_1col_f64_scalar(&mut c0, vt_data, meta, total_blks);
            chunk[lc * ldz..(lc + 1) * ldz].copy_from_slice(&c0[..ldz]);
            lc += 1;
        }
    });

    if prof {
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "[SPECTRAL_PROFILE] ormsb(f64, ncols={ncols}, mode=cpu_avx2, blks={total_blks}): compute={ms:.3}ms"
        );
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

/// Register-resident 1-warp-per-column left panel Householder QR + fused Gram + compact-WY `T`
/// builder for `ge2gb` (4 storage buffers, `CubeDim::new_2d(32, 32)` = 1024 threads):
/// - `use_plane32 == true`: 1 barrier/col via warp-32 plane ops.
/// - `use_plane32 == false`: 3 barriers/col via SMEM reduction (0 plane ops, 0 global bounce).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn ge2gb_panel_qr_reg_kernel<F: Float>(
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
    #[comptime] r_per_lane: usize,
    #[comptime] use_plane32: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32usize + lane;
    let max_h = comptime!(r_per_lane * 32usize);

    let m_p = m_p_u32 as usize;
    let pm_pad = pm_pad_u32 as usize;
    let lda = lda_u32 as usize;
    let k0 = k_u32 as usize;
    let jb = jb_u32 as usize;
    let jb_pad = jb_pad_u32 as usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let sv_len = comptime!(if use_plane32 { 2usize * max_h } else { max_h });
    let mut sv = Shared::<[F]>::new_slice(sv_len);
    let mut s_tau = Shared::<[F]>::new_slice(TWO_STAGE_BAND);
    let mut s_g = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_t = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));

    // 1. Coalesced load of A[k0..k0+m_p, k0..k0+jb] into 1-warp-per-column registers.
    let col_base = (k0 + warp) * lda;
    let mut reg = Sequence::<RuntimeCell<F>>::new();
    #[unroll]
    for i in 0..r_per_lane {
        let r = lane + i * 32usize;
        let val = if warp < jb && r < m_p {
            a[(k0 + r) + col_base]
        } else {
            zero
        };
        reg.push(RuntimeCell::new(val));
    }

    // 2. Register-resident Householder QR + fused Gram G = V^T V.
    if comptime!(use_plane32) {
        two_stage_reg_qr_and_gram::<F>(
            &reg, &mut sv, &mut s_tau, &mut s_g, m_p, jb, jb, r_per_lane,
        );
        sync_cube();
    } else {
        two_stage_reg_qr_and_gram_portable::<F>(
            &reg, &mut sv, &mut s_tau, &mut s_g, &mut s_t, m_p, jb, jb, r_per_lane,
        );
    }

    // 3. Store tau, A, and unit-lower V_L (including padded rows/cols).
    if tid < jb {
        tau_out[k0 + tid] = s_tau[tid];
    }
    if warp < jb {
        let v_col = warp * pm_pad;
        #[unroll]
        for i in 0..r_per_lane {
            let r = lane + i * 32usize;
            if r < m_p {
                let val = reg.index(i).read();
                a[(k0 + r) + col_base] = val;
                let vv = if comptime!(i == 0) {
                    select(lane < warp, zero, select(lane == warp, one, val))
                } else {
                    val
                };
                v_out[v_col + r] = vv;
            } else if r < pm_pad {
                v_out[v_col + r] = zero;
            }
        }
    } else if warp < jb_pad {
        let v_col = warp * pm_pad;
        #[unroll]
        for i in 0..r_per_lane {
            let r = lane + i * 32usize;
            if r < pm_pad {
                v_out[v_col + r] = zero;
            }
        }
    }

    // 4. Warp 0 builds upper-triangular T_L from s_g & s_tau and stores t_out.
    two_stage_reg_build_t::<F>(&s_tau, &s_g, &mut s_t, t_out, jb, jb_pad);
}

/// Portable 1-CTA 256-thread (`32 x 8`) left panel Householder QR + compact-WY `T` builder for
/// `ge2gb` (4 storage buffers, `<= 9.5 KB` `f32` SMEM, **5 `sync_cube()` barriers per column**).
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
    #[comptime] sv_cap: usize,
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
    let mut s_scalar = Shared::<[F]>::new_slice(8usize);
    let mut s_red = Shared::<[F]>::new_slice(256usize);
    let mut s_v = Shared::<[F]>::new_slice(sv_cap);

    // Zero s_t and prefetch column 0's (max_abs, raw_sq) in col_grp == 0.
    let mut iz = tid;
    while iz < comptime!(TWO_STAGE_BAND * BAND_STRIDE) {
        s_t[iz] = zero;
        iz += 256usize;
    }
    if jb > 0usize && col_grp == 0usize {
        let col0_base = k0 * lda;
        let mut n_max = zero;
        let mut n_sq = zero;
        let mut r = sub_lane;
        while r < m_p {
            let val = a[(k0 + r) + col0_base];
            let av = F::abs(val);
            if av > n_max {
                n_max = av;
            }
            if r > 0usize {
                n_sq = fma(val, val, n_sq);
            }
            r += 8usize;
        }
        s_red[sub_lane] = n_max;
        s_red[8usize + sub_lane] = n_sq;
    }
    sync_cube();

    let mut c = 0usize;
    while c < jb {
        let col_base = (k0 + c) * lda;

        // 1. Reduce prefetched 8-way (max_abs, raw_sq) in tid == 0 -> Householder parameters.
        if tid == 0usize {
            let mut max_val = zero;
            let mut raw_sq = zero;
            let mut i = 0usize;
            while i < 8usize {
                let mv = s_red[i];
                if mv > max_val {
                    max_val = mv;
                }
                raw_sq += s_red[8usize + i];
                i += 1usize;
            }
            let alpha = a[(k0 + c) + col_base];
            s_scalar[4] = zero;
            if max_val == zero {
                tau_out[k0 + c] = zero;
                s_scalar[1] = zero;
                s_scalar[2] = zero;
            } else if max_val >= F::new(1e-12_f32) && max_val <= F::new(1e12_f32) {
                if raw_sq == zero {
                    tau_out[k0 + c] = zero;
                    s_scalar[1] = zero;
                    s_scalar[2] = zero;
                } else {
                    let norm = F::sqrt(alpha * alpha + raw_sq);
                    let beta = if alpha >= zero { zero - norm } else { norm };
                    let tau = (beta - alpha) / beta;
                    let inv_denom = one / (alpha - beta);
                    a[(k0 + c) + col_base] = beta;
                    tau_out[k0 + c] = tau;
                    s_scalar[1] = inv_denom;
                    s_scalar[2] = tau;
                }
            } else {
                s_scalar[0] = max_val;
                s_scalar[4] = one;
            }
        }
        sync_cube();

        // Workgroup-uniform scaled norm fallback for extreme-scale columns.
        if s_scalar[4] != zero {
            let max_val = s_scalar[0];
            let inv_max = one / max_val;
            if col_grp == 0usize {
                let mut lsq = zero;
                let mut r2 = c + 1usize + sub_lane;
                while r2 < m_p {
                    let s = a[(k0 + r2) + col_base] * inv_max;
                    lsq = fma(s, s, lsq);
                    r2 += 8usize;
                }
                s_red[8usize + sub_lane] = lsq;
            }
            sync_cube();
            if tid == 0usize {
                let mut tail_sq = zero;
                let mut i = 0usize;
                while i < 8usize {
                    tail_sq += s_red[8usize + i];
                    i += 1usize;
                }
                let alpha = a[(k0 + c) + col_base];
                if tail_sq == zero {
                    tau_out[k0 + c] = zero;
                    s_scalar[1] = zero;
                    s_scalar[2] = zero;
                } else {
                    let alpha_s = alpha * inv_max;
                    let norm = max_val * F::sqrt(alpha_s * alpha_s + tail_sq);
                    let beta = if alpha >= zero { zero - norm } else { norm };
                    let tau = (beta - alpha) / beta;
                    let inv_denom = one / (alpha - beta);
                    a[(k0 + c) + col_base] = beta;
                    tau_out[k0 + c] = tau;
                    s_scalar[1] = inv_denom;
                    s_scalar[2] = tau;
                }
            }
            sync_cube();
        }

        let inv_denom = s_scalar[1];
        let tau_c = s_scalar[2];

        // 2. Pack V[:, c] into v_out[:, c], store reflector tail into A, and cache into SMEM s_v.
        let v_col = c * pm_pad;
        let mut rr = tid;
        while rr < pm_pad {
            let val = if rr < c || rr >= m_p {
                zero
            } else if rr == c {
                one
            } else if inv_denom != zero {
                let vr = a[(k0 + rr) + col_base] * inv_denom;
                a[(k0 + rr) + col_base] = vr;
                vr
            } else {
                zero
            };
            v_out[v_col + rr] = val;
            if comptime!(sv_cap > 1usize) {
                if rr < m_p {
                    s_v[rr] = val;
                }
            }
            rr += 256usize;
        }
        sync_cube();

        // 3. Fused single-pass 32 x 8 dot products for BOTH V[:, 0..c]^T v_c AND v_c^T A[:, c+1..jb]
        //    with 1-barrier serial 8-sum in sub_lane == 0.
        let mut acc = zero;
        if tau_c != zero && col_grp < jb && col_grp != c {
            if col_grp < c {
                let q_col = col_grp * pm_pad;
                let mut r3 = c + sub_lane;
                while r3 < m_p {
                    let vc = if comptime!(sv_cap > 1usize) {
                        s_v[r3]
                    } else {
                        v_out[v_col + r3]
                    };
                    acc = fma(v_out[q_col + r3], vc, acc);
                    r3 += 8usize;
                }
            } else {
                let j_base = (k0 + col_grp) * lda;
                let mut r3 = c + sub_lane;
                while r3 < m_p {
                    let vc = if comptime!(sv_cap > 1usize) {
                        s_v[r3]
                    } else {
                        v_out[v_col + r3]
                    };
                    acc = fma(vc, a[(k0 + r3) + j_base], acc);
                    r3 += 8usize;
                }
            }
        }
        s_red[tid] = acc;
        sync_cube();

        if sub_lane == 0usize && col_grp < jb {
            let base = col_grp * 8usize;
            let d = (s_red[base] + s_red[base + 1usize])
                + (s_red[base + 2usize] + s_red[base + 3usize])
                + (s_red[base + 4usize] + s_red[base + 5usize])
                + (s_red[base + 6usize] + s_red[base + 7usize]);
            s_dots[col_grp] = if col_grp > c { tau_c * d } else { d };
        }
        sync_cube();

        // 4. Simultaneously apply H_c to A[:, k0+c+1..k0+jb], prefetch column c+1's (max, raw_sq)
        //    into s_red[0..16], and update column c of compact-WY T in s_t.
        let next_c = c + 1usize;
        if col_grp > c && col_grp < jb {
            let dot_dc = s_dots[col_grp];
            let j_base = (k0 + col_grp) * lda;
            if col_grp == next_c {
                let mut n_max = zero;
                let mut n_sq = zero;
                let mut r_loc = c + sub_lane;
                while r_loc < m_p {
                    let idx = (k0 + r_loc) + j_base;
                    let cur = a[idx];
                    let new_val = if tau_c != zero {
                        let vr = if comptime!(sv_cap > 1usize) {
                            s_v[r_loc]
                        } else {
                            v_out[v_col + r_loc]
                        };
                        let nv = fma(zero - dot_dc, vr, cur);
                        a[idx] = nv;
                        nv
                    } else {
                        cur
                    };
                    if r_loc >= next_c {
                        let av = F::abs(new_val);
                        if av > n_max {
                            n_max = av;
                        }
                    }
                    if r_loc > next_c {
                        n_sq = fma(new_val, new_val, n_sq);
                    }
                    r_loc += 8usize;
                }
                s_red[sub_lane] = n_max;
                s_red[8usize + sub_lane] = n_sq;
            } else if tau_c != zero {
                let mut r_loc = c + sub_lane;
                while r_loc < m_p {
                    let vr = if comptime!(sv_cap > 1usize) {
                        s_v[r_loc]
                    } else {
                        v_out[v_col + r_loc]
                    };
                    let idx = (k0 + r_loc) + j_base;
                    a[idx] = fma(zero - dot_dc, vr, a[idx]);
                    r_loc += 8usize;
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
            s_t[c * BAND_STRIDE + tid] = (zero - tau_c) * t_acc;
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
        t_out[it] = if r <= col && col < jb {
            s_t[col * BAND_STRIDE + r]
        } else {
            zero
        };
        it += 256usize;
    }
}

/// Register-resident 1-warp-per-column right panel Householder LQ + fused Gram + compact-WY `T_R`
/// builder for `ge2gb` (5 storage buffers, `CubeDim::new_2d(32, 32)` = 1024 threads):
/// - `use_plane32 == true`: 1 barrier/col via warp-32 plane ops.
/// - `use_plane32 == false`: 3 barriers/col via SMEM reduction (0 plane ops, 0 global bounce).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn ge2gb_panel_lq_reg_kernel<F: Float>(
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
    #[comptime] r_per_lane: usize,
    #[comptime] use_plane32: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32usize + lane;
    let max_h = comptime!(r_per_lane * 32usize);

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

    let sv_len = comptime!(if use_plane32 { 2usize * max_h } else { max_h });
    let mut sv = Shared::<[F]>::new_slice(sv_len);
    let mut s_tau = Shared::<[F]>::new_slice(TWO_STAGE_BAND);
    let mut s_g = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));
    let mut s_t = Shared::<[F]>::new_slice(comptime!(TWO_STAGE_BAND * BAND_STRIDE));

    // 1. Load M = A[k0..k0+jr, c0..c0+n_p]^T (n_p x jr) directly into 1-warp-per-column registers.
    let mut reg = Sequence::<RuntimeCell<F>>::new();
    #[unroll]
    for i in 0..r_per_lane {
        let r = lane + i * 32usize;
        let val = if warp < jr && r < n_p {
            a[(k0 + warp) + (c0 + r) * lda]
        } else {
            zero
        };
        reg.push(RuntimeCell::new(val));
    }

    // 2. Register-resident Householder QR on M + fused Gram G = V_R^T V_R.
    if comptime!(use_plane32) {
        two_stage_reg_qr_and_gram::<F>(
            &reg, &mut sv, &mut s_tau, &mut s_g, n_p, jr, jr, r_per_lane,
        );
        sync_cube();
    } else {
        two_stage_reg_qr_and_gram_portable::<F>(
            &reg, &mut sv, &mut s_tau, &mut s_g, &mut s_t, n_p, jr, jr, r_per_lane,
        );
    }

    // 3. Write tau_p, lower-triangular L_R into A, reflector tails into p_work, and V_R into v_out.
    if tid < jr {
        tau_p[k0 + tid] = s_tau[tid];
    }
    if warp < jr {
        let v_col = warp * pn_pad;
        let p_col_base = (k0 + warp) * ld_p;
        #[unroll]
        for i in 0..r_per_lane {
            let r = lane + i * 32usize;
            if r < n_p {
                let val = reg.index(i).read();
                if comptime!(i == 0) {
                    if lane < warp {
                        a[(k0 + warp) + (c0 + r) * lda] = val;
                        v_out[v_col + r] = zero;
                    } else if lane == warp {
                        a[(k0 + warp) + (c0 + r) * lda] = val;
                        v_out[v_col + r] = one;
                    } else {
                        a[(k0 + warp) + (c0 + r) * lda] = zero;
                        p_work[(k0 + r) + p_col_base] = val;
                        v_out[v_col + r] = val;
                    }
                } else {
                    a[(k0 + warp) + (c0 + r) * lda] = zero;
                    p_work[(k0 + r) + p_col_base] = val;
                    v_out[v_col + r] = val;
                }
            } else if r < pn_pad {
                v_out[v_col + r] = zero;
            }
        }
    } else if warp < jr_pad {
        let v_col = warp * pn_pad;
        #[unroll]
        for i in 0..r_per_lane {
            let r = lane + i * 32usize;
            if r < pn_pad {
                v_out[v_col + r] = zero;
            }
        }
    }

    // 4. Warp 0 builds upper-triangular T_R from s_g & s_tau and stores t_out.
    two_stage_reg_build_t::<F>(&s_tau, &s_g, &mut s_t, t_out, jr, jr_pad);
}

/// Portable 1-CTA 256-thread (`32 x 8`) right panel Householder LQ + compact-WY `T_R` builder for
/// `ge2gb` (5 storage buffers, `<= 9.5 KB` `f32` SMEM, **5 `sync_cube()` barriers per column**).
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
    #[comptime] sv_cap: usize,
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
    let mut s_scalar = Shared::<[F]>::new_slice(8usize);
    let mut s_red = Shared::<[F]>::new_slice(256usize);
    let mut s_v = Shared::<[F]>::new_slice(sv_cap);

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

    // Prefetch column 0's (max_abs, raw_sq) directly from A[k0, c0..c0+n_p] in col_grp == 0.
    if jr > 0usize && col_grp == 0usize {
        let mut n_max = zero;
        let mut n_sq = zero;
        let mut r = sub_lane;
        while r < n_p {
            let val = a[k0 + (c0 + r) * lda];
            let av = F::abs(val);
            if av > n_max {
                n_max = av;
            }
            if r > 0usize {
                n_sq = fma(val, val, n_sq);
            }
            r += 8usize;
        }
        s_red[sub_lane] = n_max;
        s_red[8usize + sub_lane] = n_sq;
    }
    sync_cube();

    let mut c = 0usize;
    while c < jr {
        let col_off = c * pn_pad;

        // 1. Reduce prefetched 8-way (max_abs, raw_sq) in tid == 0 -> Householder parameters.
        if tid == 0usize {
            let mut max_val = zero;
            let mut raw_sq = zero;
            let mut i = 0usize;
            while i < 8usize {
                let mv = s_red[i];
                if mv > max_val {
                    max_val = mv;
                }
                raw_sq += s_red[8usize + i];
                i += 1usize;
            }
            let alpha = v_out[col_off + c];
            s_scalar[4] = zero;
            if max_val == zero {
                tau_p[k0 + c] = zero;
                s_scalar[1] = zero;
                s_scalar[2] = zero;
                s_scalar[3] = alpha;
            } else if max_val >= F::new(1e-12_f32) && max_val <= F::new(1e12_f32) {
                if raw_sq == zero {
                    tau_p[k0 + c] = zero;
                    s_scalar[1] = zero;
                    s_scalar[2] = zero;
                    s_scalar[3] = alpha;
                } else {
                    let norm = F::sqrt(alpha * alpha + raw_sq);
                    let beta = if alpha >= zero { zero - norm } else { norm };
                    let tau = (beta - alpha) / beta;
                    let inv_denom = one / (alpha - beta);
                    tau_p[k0 + c] = tau;
                    s_scalar[1] = inv_denom;
                    s_scalar[2] = tau;
                    s_scalar[3] = beta;
                }
            } else {
                s_scalar[0] = max_val;
                s_scalar[4] = one;
            }
        }
        sync_cube();

        // Workgroup-uniform scaled norm fallback for extreme-scale columns.
        if s_scalar[4] != zero {
            let max_val = s_scalar[0];
            let inv_max = one / max_val;
            if col_grp == 0usize {
                let mut lsq = zero;
                let mut r2 = c + 1usize + sub_lane;
                while r2 < n_p {
                    let s = v_out[col_off + r2] * inv_max;
                    lsq = fma(s, s, lsq);
                    r2 += 8usize;
                }
                s_red[8usize + sub_lane] = lsq;
            }
            sync_cube();
            if tid == 0usize {
                let mut tail_sq = zero;
                let mut i = 0usize;
                while i < 8usize {
                    tail_sq += s_red[8usize + i];
                    i += 1usize;
                }
                let alpha = v_out[col_off + c];
                if tail_sq == zero {
                    tau_p[k0 + c] = zero;
                    s_scalar[1] = zero;
                    s_scalar[2] = zero;
                    s_scalar[3] = alpha;
                } else {
                    let alpha_s = alpha * inv_max;
                    let norm = max_val * F::sqrt(alpha_s * alpha_s + tail_sq);
                    let beta = if alpha >= zero { zero - norm } else { norm };
                    let tau = (beta - alpha) / beta;
                    let inv_denom = one / (alpha - beta);
                    tau_p[k0 + c] = tau;
                    s_scalar[1] = inv_denom;
                    s_scalar[2] = tau;
                    s_scalar[3] = beta;
                }
            }
            sync_cube();
        }

        let inv_denom = s_scalar[1];
        let tau_c = s_scalar[2];
        let diag_r = s_scalar[3];

        // 2. Write row (k0 + c) of lower-triangular L_R back into A[k0 + c, c0..c0+n_p],
        //    store reflector tail into p_work, normalize V_R[:, c] in v_out, and cache in s_v.
        let p_col_base = (k0 + c) * ld_p;
        let mut rr = tid;
        while rr < n_p {
            let m_val = v_out[col_off + rr];
            let v_val = if rr < c {
                a[(k0 + c) + (c0 + rr) * lda] = m_val;
                zero
            } else if rr == c {
                a[(k0 + c) + (c0 + rr) * lda] = diag_r;
                one
            } else {
                let vr = if inv_denom != zero {
                    m_val * inv_denom
                } else {
                    zero
                };
                a[(k0 + c) + (c0 + rr) * lda] = zero;
                p_work[(k0 + rr) + p_col_base] = vr;
                vr
            };
            v_out[col_off + rr] = v_val;
            if comptime!(sv_cap > 1usize) {
                s_v[rr] = v_val;
            }
            rr += 256usize;
        }
        sync_cube();

        // 3. Fused single-pass 32 x 8 dot products for BOTH V_R[:, 0..c]^T v_c AND v_c^T M[:, c+1..jr]
        //    with 1-barrier serial 8-sum in sub_lane == 0.
        let mut acc = zero;
        if tau_c != zero && col_grp < jr && col_grp != c {
            let g_off = col_grp * pn_pad;
            let mut r3 = c + sub_lane;
            while r3 < n_p {
                let vc = if comptime!(sv_cap > 1usize) {
                    s_v[r3]
                } else {
                    v_out[col_off + r3]
                };
                acc = fma(v_out[g_off + r3], vc, acc);
                r3 += 8usize;
            }
        }
        s_red[tid] = acc;
        sync_cube();

        if sub_lane == 0usize && col_grp < jr {
            let base = col_grp * 8usize;
            let d = (s_red[base] + s_red[base + 1usize])
                + (s_red[base + 2usize] + s_red[base + 3usize])
                + (s_red[base + 4usize] + s_red[base + 5usize])
                + (s_red[base + 6usize] + s_red[base + 7usize]);
            s_dots[col_grp] = if col_grp > c { tau_c * d } else { d };
        }
        sync_cube();

        // 4. Simultaneously apply H_c to M[:, c+1..jr] in v_out, prefetch column c+1's (max, raw_sq)
        //    into s_red[0..16], and update column c of T_R in s_t.
        let next_c = c + 1usize;
        if col_grp > c && col_grp < jr {
            let dot_dc = s_dots[col_grp];
            let j_off = col_grp * pn_pad;
            if col_grp == next_c {
                let mut n_max = zero;
                let mut n_sq = zero;
                let mut r_loc = c + sub_lane;
                while r_loc < n_p {
                    let cur = v_out[j_off + r_loc];
                    let new_val = if tau_c != zero {
                        let vr = if comptime!(sv_cap > 1usize) {
                            s_v[r_loc]
                        } else {
                            v_out[col_off + r_loc]
                        };
                        let nv = fma(zero - dot_dc, vr, cur);
                        v_out[j_off + r_loc] = nv;
                        nv
                    } else {
                        cur
                    };
                    if r_loc >= next_c {
                        let av = F::abs(new_val);
                        if av > n_max {
                            n_max = av;
                        }
                    }
                    if r_loc > next_c {
                        n_sq = fma(new_val, new_val, n_sq);
                    }
                    r_loc += 8usize;
                }
                s_red[sub_lane] = n_max;
                s_red[8usize + sub_lane] = n_sq;
            } else if tau_c != zero {
                let mut r_loc = c + sub_lane;
                while r_loc < n_p {
                    let vr = if comptime!(sv_cap > 1usize) {
                        s_v[r_loc]
                    } else {
                        v_out[col_off + r_loc]
                    };
                    v_out[j_off + r_loc] = fma(zero - dot_dc, vr, v_out[j_off + r_loc]);
                    r_loc += 8usize;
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
            s_t[c * BAND_STRIDE + tid] = (zero - tau_c) * t_acc;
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
        t_out[it] = if r <= col && col < jr {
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
    let prof = spectral_profile_on();
    let mut t_copy = 0.0f64;
    let mut t_panel_qr = 0.0f64;
    let mut t_trail_l = 0.0f64;
    let mut t_panel_lq = 0.0f64;
    let mut t_trail_r = 0.0f64;
    let mut t_extract = 0.0f64;
    if prof {
        let _ = crate::context::sync_device(client);
    }
    let t0 = std::time::Instant::now();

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

    let (reg_max_h, reg_plane32) = reg_panel_config::<F>(client);

    let max_m_pad = m.next_multiple_of(4);
    let v_panel = DeviceVec::<F>::uninit(client, max_m_pad * b);
    let w1_panel = DeviceVec::<F>::uninit(client, max_m_pad * b);
    let w2_panel = DeviceVec::<F>::uninit(client, max_m_pad * b);
    let t_panel = DeviceVec::<F>::uninit(client, b * b);

    if prof {
        let _ = crate::context::sync_device(client);
        t_copy += t0.elapsed().as_secs_f64() * 1e3;
    }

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
    let mut n_iters = 0usize;
    while k < n {
        n_iters += 1;
        let jb = b.min(n - k);
        let jb_pad = jb.next_multiple_of(4);
        let m_p = m - k;
        let pm_pad = m_p.next_multiple_of(4);

        // 1. Left panel QR on A[k..m, k..k+jb].
        let tp0 = std::time::Instant::now();
        if m_p <= reg_max_h {
            let r_per_lane = reg_r_per_lane(m_p);
            unsafe {
                ge2gb_panel_qr_reg_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(32, 32),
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
                    r_per_lane,
                    reg_plane32,
                );
            }
        } else {
            let sv_cap = portable_sv_cap::<F>(m_p);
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
                    sv_cap,
                );
            }
        }
        if prof {
            let _ = crate::context::sync_device(client);
            t_panel_qr += tp0.elapsed().as_secs_f64() * 1e3;
        }

        // 2. Left trailing update: A[k..m, k+jb..n] <- (I - V_L * T_L^T * V_L^T) * A[k..m, k+jb..n].
        let c0 = k + jb;
        let n_rem = n - c0;
        let tp1 = std::time::Instant::now();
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
        if prof {
            let _ = crate::context::sync_device(client);
            t_trail_l += tp1.elapsed().as_secs_f64() * 1e3;
        }

        // 3. Right panel LQ on A[k..k+jr, c0..n] when n_rem > 1.
        if n_rem > 1 {
            let jr = jb.min(n_rem - 1);
            let jr_pad = jr.next_multiple_of(4);
            let pn_pad = n_rem.next_multiple_of(4);
            let tp2 = std::time::Instant::now();
            if n_rem <= reg_max_h {
                let r_per_lane = reg_r_per_lane(n_rem);
                unsafe {
                    ge2gb_panel_lq_reg_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_2d(32, 32),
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
                        r_per_lane,
                        reg_plane32,
                    );
                }
            } else {
                let sv_cap = portable_sv_cap::<F>(n_rem);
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
                        sv_cap,
                    );
                }
            }
            if prof {
                let _ = crate::context::sync_device(client);
                t_panel_lq += tp2.elapsed().as_secs_f64() * 1e3;
            }

            // 4. Right trailing update: A[k+jr..m, c0..n] <- A[k+jr..m, c0..n] * (I - V_R * T_R * V_R^T).
            let r_start = k + jr;
            let m_rem = m - r_start;
            let tp3 = std::time::Instant::now();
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
            if prof {
                let _ = crate::context::sync_device(client);
                t_trail_r += tp3.elapsed().as_secs_f64() * 1e3;
            }
        }

        k += jb;
    }

    // 5. Extract compact upper band (n x (b + 1), row-major) for Stage 2.
    let tp4 = std::time::Instant::now();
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
    if prof {
        let _ = crate::context::sync_device(client);
        t_extract += tp4.elapsed().as_secs_f64() * 1e3;
        let tot = t_copy + t_panel_qr + t_trail_l + t_panel_lq + t_trail_r + t_extract;
        let prec = if size_of::<F>() == 4 { "f32" } else { "f64" };
        println!(
            "[SPECTRAL_PROFILE] ge2gb({prec}, {m}x{n}, iters={n_iters}, reg_max_h={reg_max_h}, plane32={reg_plane32}): total={tot:.3}ms | copy={t_copy:.3} panel_qr={t_panel_qr:.3} trail_l={t_trail_l:.3} panel_lq={t_panel_lq:.3} trail_r={t_trail_r:.3} extract={t_extract:.3}"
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
