//! Blocked Householder QR factorization (`geqrf`), orthogonal application (`ormqr`, `ormqr_vec`),
//! and least-squares direct solvers (`qr_solve`, `qr_solve_mat`) using the compact WY block
//! representation ($Q_{\text{panel}} = I - Y T Y^T$).
//!
//! Conventions match LAPACK (`dgeqrf`/`dormqr`) and cuSOLVER (`cusolverDn*geqrf`/`ormqr`):
//! - Upper triangle (`row <= col`) of the factored matrix holds $R$.
//! - Strictly lower triangle (`row > col`, `col < min(m, n)`) holds the essential Householder
//!   reflector vectors $v_j$ (with implicit unit diagonal $v_j[j] = 1$).
//! - `tau` (length $k = \min(m, n)$) holds the Householder scalars $\tau_j$ such that
//!   $H_j = I - \tau_j v_j v_j^T$ and $Q = H_0 H_1 \cdots H_{k-1}$.

use cubecl::prelude::*;

use crate::blas1::{REDUCE_BLOCK_SIZE, block_reduce_max, block_reduce_sum, plane_reduce_params};
use crate::blas2::trsv_submatrix;
use crate::blas3::{gemm_submatrix, trsm_submatrix};
use crate::dense::{DenseMatrix, Diag, RawBuf, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::types::{DeviceVec, launch_config_1d};

/// Panel width for blocked Householder QR (`geqrf`) and compact WY updates (`ormqr`/`ormqr_vec`).
const QR_BLOCK_SIZE: usize = 32;
const QR_SMEM_STRIDE: usize = QR_BLOCK_SIZE + 1;
/// Maximum panel height `pm = m - j0` for caching active reflector `v` in shared memory
/// (`4 KB` for `f32`, `8 KB` for `f64`).
const QR_SV_CAP: usize = 1024;

#[cube]
fn reduce_32<F: Float>(
    val: F,
    lane: usize,
    warp: usize,
    sred: &mut SharedMemory<F>,
    #[comptime] use_plane: bool,
) -> F {
    if comptime!(use_plane) {
        plane_sum(val)
    } else {
        let base = warp * 32;
        sred[base + lane] = val;
        sync_cube();
        if lane < 16 {
            sred[base + lane] = sred[base + lane] + sred[base + lane + 16];
        }
        sync_cube();
        if lane < 8 {
            sred[base + lane] = sred[base + lane] + sred[base + lane + 8];
        }
        sync_cube();
        if lane < 4 {
            sred[base + lane] = sred[base + lane] + sred[base + lane + 4];
        }
        sync_cube();
        if lane < 2 {
            sred[base + lane] = sred[base + lane] + sred[base + lane + 2];
        }
        sync_cube();
        if lane == 0 {
            sred[base] = sred[base] + sred[base + 1];
        }
        sync_cube();
        sred[base]
    }
}

/// Lean Householder QR panel factorization kernel.
///
/// Focuses the single-SM panel kernel purely on the critical path:
/// - Caches the active reflector `v` in shared memory `sv` when `pm <= QR_SV_CAP` (eliminating up
///   to 62 global reads of `v` per column).
/// - On plane-capable backends, fuses column `c + 1`'s `max_abs` and `raw_sq` norm computation
///   into Warp 0's trailing update of column `c + 1`, eliminating 31/32 global norm read passes,
///   31/32 block reductions, and 31/32 workgroup barriers per panel.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, unused_assignments, clippy::collapsible_if)]
fn geqrf_panel_kernel<F: Float>(
    a: &mut Array<F>,
    tau: &mut Array<F>,
    m_u32: u32,
    lda_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
    #[comptime] sv_cap: usize,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] single_pass: bool,
) {
    let tid = UNIT_POS_X as usize;
    let m = m_u32 as usize;
    let lda = lda_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;

    // s_scalar[0] = scale, [1] = tau_c, [2] = v_scale, [3] = flag/factor,
    // [4] = prefetched_max (c+1), [5] = prefetched_raw_sq (c+1).
    let mut s_scalar = SharedMemory::<F>::new(6usize);
    let mut s_wmax = SharedMemory::<F>::new(num_warps);
    let mut s_wsum = SharedMemory::<F>::new(num_warps);
    let mut sv = SharedMemory::<F>::new(sv_cap);

    let mut have_prefetch = false;
    let mut c = 0usize;
    while c < jb {
        let col = j0 + c;
        let r0 = j0 + c;
        let col_base = col * lda;

        if r0 + 1 >= m {
            if tid == 0 {
                tau[col] = F::new(0.0);
                s_scalar[1] = F::new(0.0);
                s_scalar[2] = F::new(0.0);
            }
            have_prefetch = false;
            sync_cube();
        } else {
            if comptime!(single_pass) {
                let mut blk_max = F::new(0.0);
                let mut blk_raw_sq = F::new(0.0);

                if comptime!(use_plane) && have_prefetch {
                    // Reuse max_abs and sub-diagonal sum-of-squares prefetched during column c-1's
                    // update of column c (zero global reads, zero reduction barriers).
                    if tid == 0 {
                        blk_max = s_scalar[4];
                        blk_raw_sq = s_scalar[5];
                    }
                } else {
                    // Single pass over A[r0..m, col] computing max_abs and unscaled sub-diagonal sum_sq.
                    let mut max_v = F::new(0.0);
                    let mut raw_sq = F::new(0.0);
                    let mut r = r0 + tid;
                    while r < m {
                        let val = a[col_base + r];
                        let av = F::abs(val);
                        max_v = F::max(max_v, av);
                        if r > r0 {
                            raw_sq += val * val;
                        }
                        r += block_size;
                    }

                    if comptime!(use_plane) {
                        let lane = UNIT_POS_PLANE as usize;
                        let warp_id = (UNIT_POS_X / PLANE_DIM) as usize;
                        let wmax = plane_max(max_v);
                        let wsum = plane_sum(raw_sq);
                        if lane == 0 {
                            s_wmax[warp_id] = wmax;
                            s_wsum[warp_id] = wsum;
                        }
                        sync_cube();
                        let mut rmax = F::new(0.0);
                        let mut rsum = F::new(0.0);
                        if warp_id == 0 {
                            let vm = if lane < num_warps {
                                s_wmax[lane]
                            } else {
                                F::new(0.0)
                            };
                            let vs = if lane < num_warps {
                                s_wsum[lane]
                            } else {
                                F::new(0.0)
                            };
                            rmax = plane_max(vm);
                            rsum = plane_sum(vs);
                        }
                        blk_max = rmax;
                        blk_raw_sq = rsum;
                    } else {
                        blk_max = block_reduce_max::<F>(max_v, block_size, use_plane, num_warps);
                        blk_raw_sq =
                            block_reduce_sum::<F>(raw_sq, block_size, use_plane, num_warps);
                    }
                }

                if tid == 0 {
                    s_scalar[0] = blk_max;
                    if blk_max == F::new(0.0) {
                        tau[col] = F::new(0.0);
                        s_scalar[1] = F::new(0.0);
                        s_scalar[2] = F::new(0.0);
                        s_scalar[3] = F::new(0.0);
                    } else if blk_max >= F::new(1e-12) && blk_max <= F::new(1e12) {
                        s_scalar[3] = F::new(0.0);
                        let alpha = a[col_base + r0];
                        if blk_raw_sq == F::new(0.0) {
                            tau[col] = F::new(0.0);
                            s_scalar[1] = F::new(0.0);
                            s_scalar[2] = F::new(0.0);
                        } else {
                            let norm = F::sqrt(alpha * alpha + blk_raw_sq);
                            let beta = if alpha >= F::new(0.0) {
                                F::new(0.0) - norm
                            } else {
                                norm
                            };
                            let tau_c = (beta - alpha) / beta;
                            let v_scale = F::new(1.0) / (alpha - beta);
                            a[col_base + r0] = beta;
                            tau[col] = tau_c;
                            s_scalar[1] = tau_c;
                            s_scalar[2] = v_scale;
                        }
                    } else {
                        s_scalar[3] = F::new(1.0);
                    }
                }
                sync_cube();
            } else {
                // Classic 2-pass overflow-safe norm (leaner for f64 where FP64 pipes and registers
                // are scarce).
                let mut max_v = F::new(0.0);
                let mut r = r0 + tid;
                while r < m {
                    let v = F::abs(a[col_base + r]);
                    max_v = F::max(max_v, v);
                    r += block_size;
                }
                let blk_max = block_reduce_max::<F>(max_v, block_size, use_plane, num_warps);
                if tid == 0 {
                    s_scalar[0] = blk_max;
                    if blk_max == F::new(0.0) {
                        tau[col] = F::new(0.0);
                        s_scalar[1] = F::new(0.0);
                        s_scalar[2] = F::new(0.0);
                        s_scalar[3] = F::new(0.0);
                    } else {
                        s_scalar[3] = F::new(1.0);
                    }
                }
                sync_cube();
            }

            let need_scaled = s_scalar[3] != F::new(0.0);
            if need_scaled {
                let scale = s_scalar[0];
                let inv_scale = F::new(1.0) / scale;
                let mut sum_sq = F::new(0.0);
                let mut r2 = r0 + 1 + tid;
                while r2 < m {
                    let v = a[col_base + r2] * inv_scale;
                    sum_sq += v * v;
                    r2 += block_size;
                }
                let blk_sq = block_reduce_sum::<F>(sum_sq, block_size, use_plane, num_warps);
                if tid == 0 {
                    let alpha = a[col_base + r0];
                    if blk_sq == F::new(0.0) {
                        tau[col] = F::new(0.0);
                        s_scalar[1] = F::new(0.0);
                        s_scalar[2] = F::new(0.0);
                    } else {
                        let alpha_s = alpha * inv_scale;
                        let norm = scale * F::sqrt(alpha_s * alpha_s + blk_sq);
                        let beta = if alpha >= F::new(0.0) {
                            F::new(0.0) - norm
                        } else {
                            norm
                        };
                        let tau_c = (beta - alpha) / beta;
                        let v_scale = F::new(1.0) / (alpha - beta);
                        a[col_base + r0] = beta;
                        tau[col] = tau_c;
                        s_scalar[1] = tau_c;
                        s_scalar[2] = v_scale;
                    }
                }
                sync_cube();
            }

            let tau_c = s_scalar[1];
            let v_scale = s_scalar[2];

            if tau_c != F::new(0.0) {
                // Scale essential reflector v[r0+1..m] and cache into SMEM `sv` if enabled.
                let mut r3 = r0 + 1 + tid;
                while r3 < m {
                    let scaled = a[col_base + r3] * v_scale;
                    a[col_base + r3] = scaled;
                    if comptime!(sv_cap > 1) {
                        sv[r3 - j0] = scaled;
                    }
                    r3 += block_size;
                }
                sync_cube();

                // Apply H_c to remaining panel columns c2 = c+1 .. jb.
                if comptime!(use_plane) {
                    let plane_dim = PLANE_DIM as usize;
                    let lane = UNIT_POS_PLANE as usize;
                    let warp_id = (UNIT_POS_X / PLANE_DIM) as usize;

                    let mut c2 = c + 1 + warp_id;
                    while c2 < jb {
                        let col2_base = (j0 + c2) * lda;
                        let top = a[col2_base + r0];
                        let mut acc = F::new(0.0);
                        let mut r4 = r0 + 1 + lane;
                        while r4 < m {
                            let vr = if comptime!(sv_cap > 1) {
                                sv[r4 - j0]
                            } else {
                                a[col_base + r4]
                            };
                            acc += vr * a[col2_base + r4];
                            r4 += plane_dim;
                        }
                        let sub_dot = plane_sum(acc);
                        let factor = tau_c * (top + sub_dot);
                        if lane == 0 {
                            a[col2_base + r0] = top - factor;
                        }
                        if comptime!(single_pass) && c2 == c + 1 {
                            // Fused update + norm prefetch for next column (c + 1).
                            let mut nmax = F::new(0.0);
                            let mut nsq = F::new(0.0);
                            let mut r5 = r0 + 1 + lane;
                            while r5 < m {
                                let vr = if comptime!(sv_cap > 1) {
                                    sv[r5 - j0]
                                } else {
                                    a[col_base + r5]
                                };
                                let dst_idx = col2_base + r5;
                                let new_val = a[dst_idx] - factor * vr;
                                a[dst_idx] = new_val;
                                let av = F::abs(new_val);
                                nmax = F::max(nmax, av);
                                if r5 > r0 + 1 {
                                    nsq += new_val * new_val;
                                }
                                r5 += plane_dim;
                            }
                            let pmax = plane_max(nmax);
                            let psq = plane_sum(nsq);
                            if lane == 0 {
                                s_scalar[4] = pmax;
                                s_scalar[5] = psq;
                            }
                        } else {
                            let mut r5 = r0 + 1 + lane;
                            while r5 < m {
                                let vr = if comptime!(sv_cap > 1) {
                                    sv[r5 - j0]
                                } else {
                                    a[col_base + r5]
                                };
                                let dst_idx = col2_base + r5;
                                a[dst_idx] -= factor * vr;
                                r5 += plane_dim;
                            }
                        }
                        c2 += num_warps;
                    }
                    have_prefetch = comptime!(single_pass) && c + 1 < jb;
                    sync_cube();
                } else {
                    let mut c2 = c + 1;
                    while c2 < jb {
                        let col2_base = (j0 + c2) * lda;
                        let mut acc = F::new(0.0);
                        let mut r4 = r0 + 1 + tid;
                        while r4 < m {
                            let vr = if comptime!(sv_cap > 1) {
                                sv[r4 - j0]
                            } else {
                                a[col_base + r4]
                            };
                            acc += vr * a[col2_base + r4];
                            r4 += block_size;
                        }
                        let sub_dot =
                            block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
                        if tid == 0 {
                            let dot = a[col2_base + r0] + sub_dot;
                            let factor = tau_c * dot;
                            s_scalar[3] = factor;
                            a[col2_base + r0] -= factor;
                        }
                        sync_cube();

                        let factor = s_scalar[3];
                        let mut r5 = r0 + 1 + tid;
                        while r5 < m {
                            let vr = if comptime!(sv_cap > 1) {
                                sv[r5 - j0]
                            } else {
                                a[col_base + r5]
                            };
                            let dst_idx = col2_base + r5;
                            a[dst_idx] -= factor * vr;
                            r5 += block_size;
                        }
                        sync_cube();

                        c2 += 1;
                    }
                    have_prefetch = false;
                }
            } else {
                have_prefetch = false;
            }
        }

        c += 1;
    }
}

/// Multi-SM fused `Y` extraction and strictly-upper Gram computation
/// `G[0..c, c] = Y[:, 0..c]^T * Y[:, c]` (`c = 0..jb`) reading `qr` directly with zero dynamic
/// allocations. Launches `jb` CTAs of `32 x 8` threads (eliminating `extract_y_kernel` launch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::manual_div_ceil)]
fn extract_y_and_gram_kernel<F: Float>(
    qr: &Array<F>,
    y_out: &mut Array<F>,
    gram_out: &mut Array<F>,
    qr_offset_u32: u32,
    pm_u32: u32,
    jb_u32: u32,
    j0_u32: u32,
    lda_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] sred_len: usize,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32 + lane;
    let qr_off = qr_offset_u32 as usize;
    let pm = pm_u32 as usize;
    let jb = jb_u32 as usize;
    let j0 = j0_u32 as usize;
    let lda = lda_u32 as usize;
    let c = CUBE_POS_X as usize;
    let col_c_base = qr_off + (j0 + c) * lda;
    let yc_out_base = c * pm;

    let mut sred = SharedMemory::<F>::new(sred_len);

    // 1. Materialize column `c` of unit-lower-trapezoidal Y (pm x jb, ld = pm).
    let mut r_y = tid;
    while r_y < pm {
        let val = if r_y < c {
            F::new(0.0)
        } else if r_y == c {
            F::new(1.0)
        } else {
            qr[col_c_base + j0 + r_y]
        };
        y_out[yc_out_base + r_y] = val;
        r_y += 256;
    }

    // 2. Compute strictly-upper Gram column G[0..c, c] reading directly from `qr` (no cross-CTA
    //    dependency on y_out). Uniform iteration count across all warps keeps WGSL syncs aligned.
    if c > 0 {
        let iters = (c + 7) / 8;
        let mut step = 0usize;
        while step < iters {
            let q = warp + step * 8;
            let mut acc = F::new(0.0);
            if q < c {
                let col_q_base = qr_off + (j0 + q) * lda;
                let mut r = c + 1 + lane;
                while r < pm {
                    acc += qr[col_q_base + j0 + r] * qr[col_c_base + j0 + r];
                    r += 32;
                }
            }
            let sub_dot = reduce_32::<F>(acc, lane, warp, &mut sred, use_plane);
            if q < c && lane == 0 {
                gram_out[q + c * jb] = qr[qr_off + (j0 + q) * lda + j0 + c] + sub_dot;
            }
            step += 1;
        }
    }
}

/// Build the `jb x jb` upper-triangular compact WY matrix `T` from the strictly-upper Gram matrix
/// `G = Y^T * Y` (`jb x jb`, column-major `ld = jb`) and `tau[j0..j0+jb]` in a single 32-thread
/// workgroup.
#[cube(launch_unchecked)]
fn larft_from_gram_kernel<F: Float>(
    gram: &Array<F>,
    tau: &Array<F>,
    t_out: &mut Array<F>,
    j0_u32: u32,
    jb_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;

    let mut st = SharedMemory::<F>::new(QR_BLOCK_SIZE * QR_SMEM_STRIDE);
    let mut sg = SharedMemory::<F>::new(QR_BLOCK_SIZE * QR_SMEM_STRIDE);

    if tid < jb {
        let mut col = 0usize;
        while col < jb {
            st[col * QR_SMEM_STRIDE + tid] = F::new(0.0);
            sg[col * QR_SMEM_STRIDE + tid] = if tid < col {
                gram[tid + col * jb]
            } else {
                F::new(0.0)
            };
            col += 1;
        }
    }
    sync_cube();

    let mut c = 0usize;
    while c < jb {
        let tc = tau[j0 + c];
        if tc != F::new(0.0) {
            if tid < c {
                let mut acc = F::new(0.0);
                let mut q = tid;
                while q < c {
                    acc += st[q * QR_SMEM_STRIDE + tid] * sg[c * QR_SMEM_STRIDE + q];
                    q += 1;
                }
                st[c * QR_SMEM_STRIDE + tid] = (F::new(0.0) - tc) * acc;
            } else if tid == c {
                st[c * QR_SMEM_STRIDE + c] = tc;
            }
        }
        sync_cube();
        c += 1;
    }

    if tid < jb {
        let mut col = 0usize;
        while col < jb {
            t_out[tid + col * jb] = st[col * QR_SMEM_STRIDE + tid];
            col += 1;
        }
    }
}

/// Multi-SM fused `C <- C - Y * (op(T) * (Y^T * C))` in a single kernel launch (0 GPU allocs).
/// Each CTA (`32 x 8` threads) updates `cols_per_cta` columns (`1` or `2`) of `C` (`pm x cn`)
/// completely in shared memory without materializing global `W` or `Z`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn larfb_zt_kernel<F: Float>(
    y: &Array<F>,
    c: &mut Array<F>,
    t: &Array<F>,
    pm_u32: u32,
    jb_u32: u32,
    cn_u32: u32,
    c_offset: u32,
    ldc_u32: u32,
    #[comptime] max_jb: usize,
    #[comptime] cols_per_cta: usize,
    #[comptime] t_trans: bool,
    #[comptime] use_plane: bool,
    #[comptime] sred_len: usize,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32 + lane;
    let pm = pm_u32 as usize;
    let jb = jb_u32 as usize;
    let cn = cn_u32 as usize;
    let c_off = c_offset as usize;
    let ldc = ldc_u32 as usize;
    let c0 = (CUBE_POS_X as usize) * cols_per_cta;
    let st_stride = comptime!(max_jb + 1);

    let mut st = SharedMemory::<F>::new(comptime!(max_jb * (max_jb + 1)));
    let mut sw = SharedMemory::<F>::new(comptime!(cols_per_cta * max_jb));
    let mut sz = SharedMemory::<F>::new(comptime!(cols_per_cta * max_jb));
    let mut sred = SharedMemory::<F>::new(sred_len);

    // Row indices of Y owned by this warp (up to 4 when max_jb == 32, up to 2 when max_jb == 16).
    let i0 = warp;
    let i1 = warp + 8;
    let i2 = warp + 16;
    let i3 = warp + 24;
    let has_i0 = i0 < jb;
    let has_i1 = i1 < jb;
    let has_i2 = comptime!(max_jb > 16) && i2 < jb;
    let has_i3 = comptime!(max_jb > 16) && i3 < jb;

    let y0_base = i0 * pm;
    let y1_base = i1 * pm;
    let y2_base = i2 * pm;
    let y3_base = i3 * pm;

    // 1. Compute W = Y^T * C[:, c0..c0+cols_per_cta] with register blocking & coalesced r-stride.
    if comptime!(cols_per_cta == 1) {
        let valid0 = c0 < cn;
        let c0_base = c_off + c0 * ldc;
        let mut a0 = F::new(0.0);
        let mut a1 = F::new(0.0);
        let mut a2 = F::new(0.0);
        let mut a3 = F::new(0.0);

        if valid0 {
            let mut r = lane;
            while r < pm {
                let cv0 = c[c0_base + r];
                if has_i0 {
                    a0 += y[y0_base + r] * cv0;
                }
                if has_i1 {
                    a1 += y[y1_base + r] * cv0;
                }
                if comptime!(max_jb > 16) {
                    if has_i2 {
                        a2 += y[y2_base + r] * cv0;
                    }
                    if has_i3 {
                        a3 += y[y3_base + r] * cv0;
                    }
                }
                r += 32;
            }
        }

        let s0 = reduce_32::<F>(a0, lane, warp, &mut sred, use_plane);
        let s1 = reduce_32::<F>(a1, lane, warp, &mut sred, use_plane);
        if lane == 0 {
            if has_i0 {
                sw[i0] = s0;
            }
            if has_i1 {
                sw[i1] = s1;
            }
        }
        if comptime!(max_jb > 16) {
            let s2 = reduce_32::<F>(a2, lane, warp, &mut sred, use_plane);
            let s3 = reduce_32::<F>(a3, lane, warp, &mut sred, use_plane);
            if lane == 0 {
                if has_i2 {
                    sw[i2] = s2;
                }
                if has_i3 {
                    sw[i3] = s3;
                }
            }
        }
    } else if comptime!(cols_per_cta == 2) {
        let valid0 = c0 < cn;
        let valid1 = c0 + 1 < cn;
        let c0_base = c_off + c0 * ldc;
        let c1_base = c_off + (c0 + 1) * ldc;

        let mut a00 = F::new(0.0);
        let mut a01 = F::new(0.0);
        let mut a10 = F::new(0.0);
        let mut a11 = F::new(0.0);
        let mut a20 = F::new(0.0);
        let mut a21 = F::new(0.0);
        let mut a30 = F::new(0.0);
        let mut a31 = F::new(0.0);

        let mut r = lane;
        while r < pm {
            let cv0 = if valid0 { c[c0_base + r] } else { F::new(0.0) };
            let cv1 = if valid1 { c[c1_base + r] } else { F::new(0.0) };
            if has_i0 {
                let yv = y[y0_base + r];
                a00 += yv * cv0;
                a01 += yv * cv1;
            }
            if has_i1 {
                let yv = y[y1_base + r];
                a10 += yv * cv0;
                a11 += yv * cv1;
            }
            if comptime!(max_jb > 16) {
                if has_i2 {
                    let yv = y[y2_base + r];
                    a20 += yv * cv0;
                    a21 += yv * cv1;
                }
                if has_i3 {
                    let yv = y[y3_base + r];
                    a30 += yv * cv0;
                    a31 += yv * cv1;
                }
            }
            r += 32;
        }

        let s00 = reduce_32::<F>(a00, lane, warp, &mut sred, use_plane);
        let s01 = reduce_32::<F>(a01, lane, warp, &mut sred, use_plane);
        let s10 = reduce_32::<F>(a10, lane, warp, &mut sred, use_plane);
        let s11 = reduce_32::<F>(a11, lane, warp, &mut sred, use_plane);
        if lane == 0 {
            if has_i0 {
                sw[i0] = s00;
                sw[max_jb + i0] = s01;
            }
            if has_i1 {
                sw[i1] = s10;
                sw[max_jb + i1] = s11;
            }
        }
        if comptime!(max_jb > 16) {
            let s20 = reduce_32::<F>(a20, lane, warp, &mut sred, use_plane);
            let s21 = reduce_32::<F>(a21, lane, warp, &mut sred, use_plane);
            let s30 = reduce_32::<F>(a30, lane, warp, &mut sred, use_plane);
            let s31 = reduce_32::<F>(a31, lane, warp, &mut sred, use_plane);
            if lane == 0 {
                if has_i2 {
                    sw[i2] = s20;
                    sw[max_jb + i2] = s21;
                }
                if has_i3 {
                    sw[i3] = s30;
                    sw[max_jb + i3] = s31;
                }
            }
        }
    }

    // 2. Cooperatively load T (jb x jb, upper triangular) into padded SMEM tile `st`.
    let mut idx = tid;
    let t_total = jb * jb;
    while idx < t_total {
        let r = idx % jb;
        let col_t = idx / jb;
        st[col_t * st_stride + r] = t[r + col_t * jb];
        idx += 256;
    }
    sync_cube();

    // 3. Compute Z = op(T) * W in shared memory.
    if tid < cols_per_cta * jb {
        let row = tid % jb;
        let j = tid / jb;
        let col = c0 + j;
        if col < cn {
            let sw_base = j * max_jb;
            let mut sum = F::new(0.0);
            if comptime!(t_trans) {
                let mut q = 0usize;
                while q <= row {
                    sum += st[row * st_stride + q] * sw[sw_base + q];
                    q += 1;
                }
            } else {
                let mut q = row;
                while q < jb {
                    sum += st[q * st_stride + row] * sw[sw_base + q];
                    q += 1;
                }
            }
            sz[sw_base + row] = sum;
        }
    }
    sync_cube();

    // 4. Fused C <- C - Y * Z directly in-place.
    if comptime!(cols_per_cta == 1) {
        if c0 < cn {
            let c0_base = c_off + c0 * ldc;
            let mut r = tid;
            while r < pm {
                let mut acc0 = c[c0_base + r];
                let mut k = 0usize;
                while k < jb {
                    acc0 -= y[r + k * pm] * sz[k];
                    k += 1;
                }
                c[c0_base + r] = acc0;
                r += 256;
            }
        }
    } else {
        let v0 = c0 < cn;
        let v1 = c0 + 1 < cn;
        let c0_base = c_off + c0 * ldc;
        let c1_base = c_off + (c0 + 1) * ldc;
        let mut r = tid;
        while r < pm {
            let mut acc0 = if v0 { c[c0_base + r] } else { F::new(0.0) };
            let mut acc1 = if v1 { c[c1_base + r] } else { F::new(0.0) };
            let mut k = 0usize;
            while k < jb {
                let yv = y[r + k * pm];
                acc0 -= yv * sz[k];
                acc1 -= yv * sz[max_jb + k];
                k += 1;
            }
            if v0 {
                c[c0_base + r] = acc0;
            }
            if v1 {
                c[c1_base + r] = acc1;
            }
            r += 256;
        }
    }
}

/// Fast in-place `Z <- op(T) * W` (`jb x cn`, `ld = jb`) using shared memory for the small
/// `jb x jb` upper-triangular block `T` and `8` columns of `W` per 256-thread CTA (0 GPU allocs).
#[cube(launch_unchecked)]
fn larfb_t_mul_inplace_kernel<F: Float>(
    t: &Array<F>,
    wz: &mut Array<F>,
    jb_u32: u32,
    cn_u32: u32,
    #[comptime] max_jb: usize,
    #[comptime] t_trans: bool,
) {
    let tid = UNIT_POS_X as usize;
    let jb = jb_u32 as usize;
    let cn = cn_u32 as usize;
    let c0 = (CUBE_POS_X as usize) * 8;
    let st_stride = comptime!(max_jb + 1);

    let mut st = SharedMemory::<F>::new(comptime!(max_jb * (max_jb + 1)));
    let mut sw = SharedMemory::<F>::new(comptime!(8usize * max_jb));

    // Cooperatively load T (jb x jb) into padded SMEM tile `st`.
    let mut idx = tid;
    let t_total = jb * jb;
    while idx < t_total {
        let r = idx % jb;
        let col_t = idx / jb;
        st[col_t * st_stride + r] = t[r + col_t * jb];
        idx += 256;
    }

    // Cooperatively load 8 columns of W (jb x 8) into SMEM `sw`.
    let row = tid % max_jb;
    let j = tid / max_jb;
    let col = c0 + j;
    if row < jb && col < cn {
        sw[j * max_jb + row] = wz[row + col * jb];
    }
    sync_cube();

    // Compute Z[row, col] = (op(T) * W)[row, col] and overwrite `wz` in-place.
    if row < jb && col < cn {
        let sw_base = j * max_jb;
        let mut sum = F::new(0.0);
        if comptime!(t_trans) {
            let mut q = 0usize;
            while q <= row {
                sum += st[row * st_stride + q] * sw[sw_base + q];
                q += 1;
            }
        } else {
            let mut q = row;
            while q < jb {
                sum += st[q * st_stride + row] * sw[sw_base + q];
                q += 1;
            }
        }
        wz[row + col * jb] = sum;
    }
}

#[cube(launch_unchecked)]
fn copy_prefix_vec_kernel<F: Float>(src: &Array<F>, dst: &mut Array<F>, n: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    while i < limit {
        dst[i] = src[i];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn copy_top_rows_mat_kernel<F: Float>(
    src: &Array<F>,
    dst: &mut Array<F>,
    nrows: u32,
    ncols: u32,
    src_ld: u32,
    dst_ld: u32,
) {
    let m = nrows as usize;
    let total = m * (ncols as usize);
    let sld = src_ld as usize;
    let dld = dst_ld as usize;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let row = idx % m;
        let col = idx / m;
        dst[row + col * dld] = src[row + col * sld];
        idx += stride;
    }
}

/// Apply prebuilt compact WY block reflector $I - Y \operatorname{op}(T) Y^T$ from the left to
/// a `pm x cn` submatrix `C` starting at `(c_offset, ldc)`.
#[allow(clippy::too_many_arguments)]
fn apply_larfb_from_yt<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    t_trans: Transpose,
    pm: usize,
    jb: usize,
    cn: usize,
    max_jb: usize,
    use_plane: bool,
    y_buf: RawBuf<'_>,
    t_buf: RawBuf<'_>,
    c_buf: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
    z_buf: RawBuf<'_>,
) {
    if pm == 0 || jb == 0 || cn == 0 {
        return;
    }

    let apply_inplace = if core::mem::size_of::<F>() == 8 {
        cn <= 96
    } else {
        cn <= 128
    };

    if apply_inplace {
        // Single-launch fused C <- C - Y * (op(T) * (Y^T * C)) (0 GPU allocs).
        let cols_per_cta = if cn == 1 || core::mem::size_of::<F>() == 8 {
            1usize
        } else {
            2usize
        };
        let zt_blocks = cn.div_ceil(cols_per_cta) as u32;
        let sred_len = if use_plane { 1usize } else { 256usize };
        unsafe {
            larfb_zt_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(zt_blocks, 1, 1),
                CubeDim::new_2d(32, 8),
                y_buf.as_arg(),
                c_buf.as_arg(),
                t_buf.as_arg(),
                pm as u32,
                jb as u32,
                cn as u32,
                c_offset as u32,
                ldc as u32,
                max_jb,
                cols_per_cta,
                t_trans == Transpose::Trans,
                use_plane,
                sred_len,
            );
        }
    } else {
        // Wide trailing updates: SMEM-tiled BLAS-3 gemm for W = Y^T * C, lightweight in-place
        // SMEM kernel for Z <- op(T) * W, and SMEM-tiled BLAS-3 gemm for C <- C - Y * Z.
        let one = F::new(1.0);
        let zero = F::new(0.0);
        let neg_one = F::new(-1.0);
        gemm_submatrix(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            jb,
            cn,
            pm,
            one,
            y_buf,
            0,
            pm,
            c_buf,
            c_offset,
            ldc,
            zero,
            z_buf,
            0,
            jb,
        );
        let t_blocks = cn.div_ceil(8) as u32;
        unsafe {
            larfb_t_mul_inplace_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(t_blocks, 1, 1),
                CubeDim::new_1d(256),
                t_buf.as_arg(),
                z_buf.as_arg(),
                jb as u32,
                cn as u32,
                max_jb,
                t_trans == Transpose::Trans,
            );
        }
        gemm_submatrix(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            pm,
            cn,
            jb,
            neg_one,
            y_buf,
            0,
            pm,
            z_buf,
            0,
            jb,
            one,
            c_buf,
            c_offset,
            ldc,
        );
    }
}

/// Apply compact WY block reflector $I - Y \operatorname{op}(T) Y^T$ from the left to a
/// `pm x cn` submatrix `C` starting at `(c_off, ldc)` in 3 launches for `cn <= 256` (4 for wide
/// trailing updates), with zero dynamic GPU allocations.
#[allow(clippy::too_many_arguments)]
fn apply_larfb<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    t_trans: Transpose,
    m: usize,
    lda: usize,
    j0: usize,
    jb: usize,
    cn: usize,
    use_plane: bool,
    qr_buf: RawBuf<'_>,
    tau_buf: RawBuf<'_>,
    c_buf: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
    t_scratch: RawBuf<'_>,
    g_scratch: RawBuf<'_>,
    y_scratch: RawBuf<'_>,
    z_scratch: RawBuf<'_>,
) {
    apply_larfb_offset::<R, F>(
        client,
        t_trans,
        m,
        lda,
        0,
        j0,
        jb,
        cn,
        use_plane,
        qr_buf,
        tau_buf,
        c_buf,
        c_offset,
        ldc,
        t_scratch,
        g_scratch,
        y_scratch,
        z_scratch,
    );
}

#[allow(clippy::too_many_arguments)]
fn apply_larfb_offset<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    t_trans: Transpose,
    m: usize,
    lda: usize,
    qr_offset: usize,
    j0: usize,
    jb: usize,
    cn: usize,
    use_plane: bool,
    qr_buf: RawBuf<'_>,
    tau_buf: RawBuf<'_>,
    c_buf: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
    t_scratch: RawBuf<'_>,
    g_scratch: RawBuf<'_>,
    y_scratch: RawBuf<'_>,
    z_scratch: RawBuf<'_>,
) {
    let pm = m - j0;
    if pm == 0 || jb == 0 || cn == 0 {
        return;
    }

    // 1. Fused Y extraction + strictly-upper Gram matrix G[0..c, c] = Y[:, 0..c]^T * Y[:, c].
    let sred_len = if use_plane { 1usize } else { 256usize };
    unsafe {
        extract_y_and_gram_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(jb as u32, 1, 1),
            CubeDim::new_2d(32, 8),
            qr_buf.as_arg(),
            y_scratch.as_arg(),
            g_scratch.as_arg(),
            qr_offset as u32,
            pm as u32,
            jb as u32,
            j0 as u32,
            lda as u32,
            use_plane,
            sred_len,
        );
    }

    // 2. Build jb x jb compact WY upper-triangular matrix T from G and tau.
    unsafe {
        larft_from_gram_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(QR_BLOCK_SIZE as u32),
            g_scratch.as_arg(),
            tau_buf.as_arg(),
            t_scratch.as_arg(),
            j0 as u32,
            jb as u32,
        );
    }

    // 3. Apply C <- C - Y * (op(T) * (Y^T * C)).
    apply_larfb_from_yt::<R, F>(
        client,
        t_trans,
        pm,
        jb,
        cn,
        QR_BLOCK_SIZE,
        use_plane,
        y_scratch,
        t_scratch,
        c_buf,
        c_offset,
        ldc,
        z_scratch,
    );
}

/// Apply `k` Householder reflectors stored in column-major submatrix `qr` starting at linear offset
/// `qr_offset` (`m_sub x k`, leading dimension `lda`, implicit unit diagonal) with scalars
/// `tau[0..k]` from the left to the `m_sub x cn` submatrix of `c` starting at `c_base_offset`
/// (`ldc`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ormqr_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans: Transpose,
    m_sub: usize,
    k: usize,
    cn: usize,
    qr_buf: RawBuf<'_>,
    qr_offset: usize,
    lda: usize,
    tau_buf: RawBuf<'_>,
    c_buf: RawBuf<'_>,
    c_base_offset: usize,
    ldc: usize,
) {
    if m_sub == 0 || k == 0 || cn == 0 {
        return;
    }
    let (use_plane, _) = plane_reduce_params(client);
    let t_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let g_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let y_scratch = DeviceVec::<R, F>::uninit(client, m_sub * QR_BLOCK_SIZE);
    let z_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * cn);

    let t_buf = RawBuf::new(t_scratch.handle(), t_scratch.len());
    let g_buf = RawBuf::new(g_scratch.handle(), g_scratch.len());
    let y_buf = RawBuf::new(y_scratch.handle(), y_scratch.len());
    let z_buf = RawBuf::new(z_scratch.handle(), z_scratch.len());

    let num_panels = k.div_ceil(QR_BLOCK_SIZE);
    match trans {
        Transpose::Trans => {
            for p in 0..num_panels {
                let j0 = p * QR_BLOCK_SIZE;
                let jb = QR_BLOCK_SIZE.min(k - j0);
                apply_larfb_offset::<R, F>(
                    client,
                    Transpose::Trans,
                    m_sub,
                    lda,
                    qr_offset,
                    j0,
                    jb,
                    cn,
                    use_plane,
                    qr_buf,
                    tau_buf,
                    c_buf,
                    c_base_offset + j0,
                    ldc,
                    t_buf,
                    g_buf,
                    y_buf,
                    z_buf,
                );
            }
        }
        Transpose::NoTrans => {
            for p in (0..num_panels).rev() {
                let j0 = p * QR_BLOCK_SIZE;
                let jb = QR_BLOCK_SIZE.min(k - j0);
                apply_larfb_offset::<R, F>(
                    client,
                    Transpose::NoTrans,
                    m_sub,
                    lda,
                    qr_offset,
                    j0,
                    jb,
                    cn,
                    use_plane,
                    qr_buf,
                    tau_buf,
                    c_buf,
                    c_base_offset + j0,
                    ldc,
                    t_buf,
                    g_buf,
                    y_buf,
                    z_buf,
                );
            }
        }
    }
}

/// Blocked in-place Householder QR factorization ($A = Q R$) with zero host synchronization.
///
/// Overwrites `a` (`m x n`) with $R$ in the upper triangle and the essential Householder vectors
/// in the strictly lower triangle, and returns the device vector `tau` of length $\min(m, n)$.
pub fn geqrf<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut DenseMatrix<R, F>,
) -> Result<DeviceVec<R, F>> {
    let m = a.nrows();
    let n = a.ncols();
    let k = m.min(n);
    let tau = DeviceVec::zeros(client, k);
    if k == 0 {
        return Ok(tau);
    }

    let lda = a.ld();
    let a_buf = a.raw_buf();
    let tau_buf = RawBuf::new(tau.handle(), tau.len());
    let (use_plane, num_warps) = plane_reduce_params(client);
    let (panel_threads, panel_warps) =
        if core::mem::size_of::<F>() == 4 && use_plane && num_warps == 8 && m >= 512 {
            (512u32, 16usize)
        } else {
            (REDUCE_BLOCK_SIZE, num_warps)
        };

    // Pre-allocate reusable compact WY scratch buffers (no W scratch needed).
    let trailing_max = n.saturating_sub(QR_BLOCK_SIZE);
    let t_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let g_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let y_scratch = DeviceVec::<R, F>::uninit(client, m * QR_BLOCK_SIZE);
    let z_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * trailing_max.max(1));

    let t_buf = RawBuf::new(t_scratch.handle(), t_scratch.len());
    let g_buf = RawBuf::new(g_scratch.handle(), g_scratch.len());
    let y_buf = RawBuf::new(y_scratch.handle(), y_scratch.len());
    let z_buf = RawBuf::new(z_scratch.handle(), z_scratch.len());

    let single_pass = core::mem::size_of::<F>() == 4;
    let mut j0 = 0usize;
    while j0 < k {
        let jb = QR_BLOCK_SIZE.min(k - j0);
        let pm = m - j0;
        let sv_cap = if single_pass && pm <= QR_SV_CAP {
            QR_SV_CAP
        } else {
            1usize
        };

        // 1. Lean panel QR factorization of A[j0..m, j0..j0+jb] (SMEM v-cache + c+1 norm prefetch for f32).
        unsafe {
            geqrf_panel_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(panel_threads),
                a_buf.as_arg(),
                tau_buf.as_arg(),
                m as u32,
                lda as u32,
                j0 as u32,
                jb as u32,
                sv_cap,
                panel_threads as usize,
                use_plane,
                panel_warps,
                single_pass,
            );
        }

        // 2. Trailing update A[j0..m, j0+jb..n] <- Q_panel^T * A[j0..m, j0+jb..n] (0 GPU allocs).
        let trailing_cols = n - (j0 + jb);
        if trailing_cols > 0 {
            apply_larfb::<R, F>(
                client,
                Transpose::Trans,
                m,
                lda,
                j0,
                jb,
                trailing_cols,
                use_plane,
                a_buf,
                tau_buf,
                a_buf,
                j0 + (j0 + jb) * lda,
                lda,
                t_buf,
                g_buf,
                y_buf,
                z_buf,
            );
        }

        j0 += jb;
    }

    Ok(tau)
}

/// Apply the orthogonal matrix $Q$ (`Transpose::NoTrans`) or $Q^T$ (`Transpose::Trans`) from the
/// left to a matrix `c` ($C \leftarrow \operatorname{op}(Q)\, C$), where `qr` (`m x n`) and `tau`
/// (length $\min(m, n)$) were produced by [`geqrf`].
pub fn ormqr<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans: Transpose,
    qr: &DenseMatrix<R, F>,
    tau: &DeviceVec<R, F>,
    c: &mut DenseMatrix<R, F>,
) -> Result<()> {
    let m = qr.nrows();
    let k = m.min(qr.ncols());
    if tau.len() != k {
        return Err(LibreSparseError::DimensionMismatch {
            context: "ormqr (tau length)",
            expected: k,
            actual: tau.len(),
        });
    }
    if c.nrows() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "ormqr (C nrows)",
            expected: m,
            actual: c.nrows(),
        });
    }
    let cn = c.ncols();
    if k == 0 || cn == 0 {
        return Ok(());
    }

    let lda = qr.ld();
    let ldc = c.ld();
    let qr_buf = qr.raw_buf();
    let tau_buf = RawBuf::new(tau.handle(), tau.len());
    let c_buf = c.raw_buf();
    let (use_plane, _) = plane_reduce_params(client);

    let t_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let g_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let y_scratch = DeviceVec::<R, F>::uninit(client, m * QR_BLOCK_SIZE);
    let z_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * cn);

    let t_buf = RawBuf::new(t_scratch.handle(), t_scratch.len());
    let g_buf = RawBuf::new(g_scratch.handle(), g_scratch.len());
    let y_buf = RawBuf::new(y_scratch.handle(), y_scratch.len());
    let z_buf = RawBuf::new(z_scratch.handle(), z_scratch.len());

    let num_panels = k.div_ceil(QR_BLOCK_SIZE);
    match trans {
        Transpose::Trans => {
            // Q^T = Q_{p-1}^T ... Q_0^T -> apply Q_0^T, Q_1^T, ..., Q_{p-1}^T (forward).
            for p in 0..num_panels {
                let j0 = p * QR_BLOCK_SIZE;
                let jb = QR_BLOCK_SIZE.min(k - j0);
                apply_larfb::<R, F>(
                    client,
                    Transpose::Trans,
                    m,
                    lda,
                    j0,
                    jb,
                    cn,
                    use_plane,
                    qr_buf,
                    tau_buf,
                    c_buf,
                    j0,
                    ldc,
                    t_buf,
                    g_buf,
                    y_buf,
                    z_buf,
                );
            }
        }
        Transpose::NoTrans => {
            // Q = Q_0 Q_1 ... Q_{p-1} -> apply Q_{p-1}, ..., Q_1, Q_0 (backward).
            for p in (0..num_panels).rev() {
                let j0 = p * QR_BLOCK_SIZE;
                let jb = QR_BLOCK_SIZE.min(k - j0);
                apply_larfb::<R, F>(
                    client,
                    Transpose::NoTrans,
                    m,
                    lda,
                    j0,
                    jb,
                    cn,
                    use_plane,
                    qr_buf,
                    tau_buf,
                    c_buf,
                    j0,
                    ldc,
                    t_buf,
                    g_buf,
                    y_buf,
                    z_buf,
                );
            }
        }
    }

    Ok(())
}

/// Apply $Q$ (`Transpose::NoTrans`) or $Q^T$ (`Transpose::Trans`) to a single device vector `x`
/// of length `m` ($x \leftarrow \operatorname{op}(Q)\, x$), where `qr` and `tau` were produced by
/// [`geqrf`].
pub fn ormqr_vec<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans: Transpose,
    qr: &DenseMatrix<R, F>,
    tau: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
) -> Result<()> {
    let m = qr.nrows();
    let k = m.min(qr.ncols());
    if tau.len() != k {
        return Err(LibreSparseError::DimensionMismatch {
            context: "ormqr_vec (tau length)",
            expected: k,
            actual: tau.len(),
        });
    }
    if x.len() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "ormqr_vec (x length)",
            expected: m,
            actual: x.len(),
        });
    }
    if k == 0 {
        return Ok(());
    }

    let lda = qr.ld();
    let qr_buf = qr.raw_buf();
    let tau_buf = RawBuf::new(tau.handle(), tau.len());
    let x_buf = RawBuf::new(x.handle(), x.len());
    let (use_plane, _) = plane_reduce_params(client);

    let t_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let g_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let y_scratch = DeviceVec::<R, F>::uninit(client, m * QR_BLOCK_SIZE);
    let z_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE);

    let t_buf = RawBuf::new(t_scratch.handle(), t_scratch.len());
    let g_buf = RawBuf::new(g_scratch.handle(), g_scratch.len());
    let y_buf = RawBuf::new(y_scratch.handle(), y_scratch.len());
    let z_buf = RawBuf::new(z_scratch.handle(), z_scratch.len());

    let num_panels = k.div_ceil(QR_BLOCK_SIZE);
    match trans {
        Transpose::Trans => {
            for p in 0..num_panels {
                let j0 = p * QR_BLOCK_SIZE;
                let jb = QR_BLOCK_SIZE.min(k - j0);
                apply_larfb::<R, F>(
                    client,
                    Transpose::Trans,
                    m,
                    lda,
                    j0,
                    jb,
                    1,
                    use_plane,
                    qr_buf,
                    tau_buf,
                    x_buf,
                    j0,
                    m,
                    t_buf,
                    g_buf,
                    y_buf,
                    z_buf,
                );
            }
        }
        Transpose::NoTrans => {
            for p in (0..num_panels).rev() {
                let j0 = p * QR_BLOCK_SIZE;
                let jb = QR_BLOCK_SIZE.min(k - j0);
                apply_larfb::<R, F>(
                    client,
                    Transpose::NoTrans,
                    m,
                    lda,
                    j0,
                    jb,
                    1,
                    use_plane,
                    qr_buf,
                    tau_buf,
                    x_buf,
                    j0,
                    m,
                    t_buf,
                    g_buf,
                    y_buf,
                    z_buf,
                );
            }
        }
    }

    Ok(())
}

/// Solve the full-column-rank linear / least-squares problem $\min_x \|A x - b\|_2$ via Householder
/// QR factorization ($m \ge n$), without mutating `a` or `b`.
///
/// Returns the length-$n$ solution vector on device.
pub fn qr_solve<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    b: &DeviceVec<R, F>,
) -> Result<DeviceVec<R, F>> {
    let m = a.nrows();
    let n = a.ncols();
    if m < n {
        return Err(LibreSparseError::InvalidConfig(format!(
            "qr_solve requires nrows ({m}) >= ncols ({n})"
        )));
    }
    if b.len() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "qr_solve (b length)",
            expected: m,
            actual: b.len(),
        });
    }
    if n == 0 {
        return Ok(DeviceVec::zeros(client, 0));
    }

    let mut qr = a.clone_device(client);
    let tau = geqrf(client, &mut qr)?;

    let mut rhs = b.clone_device(client);
    ormqr_vec(client, Transpose::Trans, &qr, &tau, &mut rhs)?;

    // Solve R[0..n, 0..n] * x = rhs[0..n].
    trsv_submatrix::<R, F>(
        client,
        Uplo::Upper,
        Transpose::NoTrans,
        Diag::NonUnit,
        n,
        qr.raw_buf(),
        0,
        qr.ld(),
        RawBuf::new(rhs.handle(), rhs.len()),
        0,
    );

    if m == n {
        Ok(rhs)
    } else {
        let out = DeviceVec::uninit(client, n);
        let (grid, dim) = launch_config_1d(n);
        unsafe {
            copy_prefix_vec_kernel::launch_unchecked::<F, R>(
                client,
                grid,
                dim,
                rhs.as_array_arg(),
                out.as_array_arg(),
                n as u32,
            );
        }
        Ok(out)
    }
}

/// Solve the multi-RHS full-column-rank least-squares problem $\min_X \|A X - B\|_F$ via
/// Householder QR factorization ($m \ge n$), without mutating `a` or `b`.
///
/// Returns the $n \times p$ solution matrix on device.
pub fn qr_solve_mat<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    b: &DenseMatrix<R, F>,
) -> Result<DenseMatrix<R, F>> {
    let m = a.nrows();
    let n = a.ncols();
    let nrhs = b.ncols();
    if m < n {
        return Err(LibreSparseError::InvalidConfig(format!(
            "qr_solve_mat requires nrows ({m}) >= ncols ({n})"
        )));
    }
    if b.nrows() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "qr_solve_mat (B nrows)",
            expected: m,
            actual: b.nrows(),
        });
    }
    if n == 0 || nrhs == 0 {
        return Ok(DenseMatrix::zeros(client, n, nrhs));
    }

    let mut qr = a.clone_device(client);
    let tau = geqrf(client, &mut qr)?;

    let mut rhs = b.clone_device(client);
    ormqr(client, Transpose::Trans, &qr, &tau, &mut rhs)?;

    // Solve R[0..n, 0..n] * X = rhs[0..n, 0..nrhs].
    trsm_submatrix(
        client,
        Side::Left,
        Uplo::Upper,
        Transpose::NoTrans,
        Diag::NonUnit,
        n,
        nrhs,
        F::new(1.0),
        qr.raw_buf(),
        0,
        qr.ld(),
        rhs.raw_buf(),
        0,
        rhs.ld(),
    );

    if m == n {
        Ok(rhs)
    } else {
        let out = DenseMatrix::uninit(client, n, nrhs);
        let (grid, dim) = launch_config_1d(n * nrhs);
        unsafe {
            copy_top_rows_mat_kernel::launch_unchecked::<F, R>(
                client,
                grid,
                dim,
                rhs.as_array_arg(),
                out.as_array_arg(),
                n as u32,
                nrhs as u32,
                rhs.ld() as u32,
                out.ld() as u32,
            );
        }
        Ok(out)
    }
}
