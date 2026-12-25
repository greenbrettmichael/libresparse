//! Blocked Householder QR factorization ([`geqrf`]), orthogonal matrix application
//! ([`ormqr`], [`ormqr_vec`]), and full-column-rank least-squares direct solvers
//! ([`qr_solve`], [`qr_solve_mat`]).
//!
//! # Mathematical Formulation & Storage Conventions
//!
//! Given a dense column-major `m × n` matrix `A`, Householder QR computes `A = Q R`, where
//! `Q` is an `m × m` orthogonal matrix and `R` is an `m × n` upper-trapezoidal matrix.
//! Storage conventions match LAPACK (`xGEQRF` / `xORMQR`) and cuSOLVER (`cusolverDnXgeqrf`):
//! - The upper triangle (`row <= col`) of the factored matrix holds `R`.
//! - The strictly lower triangle (`row > col`, `col < min(m, n)`) holds the essential
//!   Householder reflector vectors `v_j` with implicit unit diagonal `v_j[j] = 1`.
//! - The vector `tau` of length `k = min(m, n)` holds the Householder scalars `τ_j` such
//!   that `H_j = I - τ_j v_j v_jᵀ` and `Q = H_0 H_1 ⋯ H_{k-1}`.
//!
//! Trailing matrix updates aggregate panels into the compact WY block representation
//! `Q_panel = I - Y T Yᵀ` (Schreiber & Van Loan, 1989) to cast updates as BLAS-3 matrix
//! multiplications, and tall panels use Multi-CTA Tall-Skinny QR with Householder
//! Reconstruction (Ballard et al., 2014).
//!
//! # References
//!
//! - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), Section 5.2.
//!   Johns Hopkins University Press.
//! - Schreiber, R., & Van Loan, C. (1989). A storage-efficient WY representation for
//!   products of Householder transformations. *SIAM J. Sci. Stat. Comput.*, 10(1), 53–57.
//! - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), routines `xGEQRF`,
//!   `xORMQR`, and `xGELS`. SIAM.
//! - Ballard, G., Demmel, J., Grigori, L., Jacquelin, M., Nguyen, H. D., & Solomonik, E.
//!   (2014). Reconstructing Householder vectors from Tall-Skinny QR. *Proc. IEEE IPDPS / SC*.

use cubecl::prelude::*;

use crate::blas1::{REDUCE_BLOCK_SIZE, block_reduce_max, block_reduce_sum, plane_reduce_params};
use crate::blas2::trsv_submatrix;
use crate::blas3::{gemm_submatrix, syrk_submatrix, trsm_submatrix};
use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::{Diag, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::types::{DeviceVec, launch_config_1d};

/// Micro-panel width for blocked Householder QR (`geqrf`) and compact WY updates (`ormqr`/`ormqr_vec`).
const QR_BLOCK_SIZE: usize = 32;
const QR_SMEM_STRIDE: usize = QR_BLOCK_SIZE + 1;
/// Outer macro-panel widths for two-level blocked WY trailing updates (`geqrf`, `ormqr`, `ormtr`).
const QR_MACRO_NB_F64: usize = 64;
const QR_MACRO_NB_F32: usize = 64;
/// Maximum panel height `pm = m - j0` for caching active reflector `v` in shared memory
/// (`4 KB` for `f32`, `8 KB` for `f64`).
const QR_SV_CAP: usize = 1024;
/// Multi-CTA TSQR + Householder Reconstruction parameters (Ballard et al., SC'14).
const TSQR_MIN_M_F64: usize = 1024;
const TSQR_MIN_M_F32: usize = 1536;
const TSQR_MAX_BLOCKS: usize = 16;
const TSQR_SV_CAP: usize = 512;
const TSQR_REDUCE_SV_CAP: usize = TSQR_MAX_BLOCKS * QR_BLOCK_SIZE; // 512
const TSQR_THREADS: usize = 256;

#[cube]
fn reduce_32<F: Float>(
    val: F,
    lane: usize,
    warp: usize,
    sred: &mut Shared<[F]>,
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
        let out = sred[base];
        sync_cube();
        out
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
    a: &mut [F],
    tau: &mut [F],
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
    let mut s_scalar = Shared::<[F]>::new_slice(6usize);
    let mut s_wmax = Shared::<[F]>::new_slice(num_warps);
    let mut s_wsum = Shared::<[F]>::new_slice(num_warps);
    let mut sv = Shared::<[F]>::new_slice(sv_cap);

    let mut have_prefetch = false;
    let mut c = 0usize;
    while c < jb {
        let col = j0 + c;
        let r0 = j0 + c;
        let col_base = col * lda;

        if r0 + 1 >= m {
            if tid == 0 {
                tau[col] = F::new(0.0_f32);
                s_scalar[1] = F::new(0.0_f32);
                s_scalar[2] = F::new(0.0_f32);
            }
            have_prefetch = false;
            sync_cube();
        } else {
            if comptime!(single_pass) {
                let mut blk_max = F::new(0.0_f32);
                let mut blk_raw_sq = F::new(0.0_f32);

                if comptime!(use_plane) && have_prefetch {
                    // Reuse max_abs and sub-diagonal sum-of-squares prefetched during column c-1's
                    // update of column c (zero global reads, zero reduction barriers).
                    if tid == 0 {
                        blk_max = s_scalar[4];
                        blk_raw_sq = s_scalar[5];
                    }
                } else {
                    // Single pass over A[r0..m, col] computing max_abs and unscaled sub-diagonal sum_sq.
                    let mut max_v = F::new(0.0_f32);
                    let mut raw_sq = F::new(0.0_f32);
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
                        let mut rmax = F::new(0.0_f32);
                        let mut rsum = F::new(0.0_f32);
                        if warp_id == 0 {
                            let vm = if lane < num_warps {
                                s_wmax[lane]
                            } else {
                                F::new(0.0_f32)
                            };
                            let vs = if lane < num_warps {
                                s_wsum[lane]
                            } else {
                                F::new(0.0_f32)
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
                    if blk_max == F::new(0.0_f32) {
                        tau[col] = F::new(0.0_f32);
                        s_scalar[1] = F::new(0.0_f32);
                        s_scalar[2] = F::new(0.0_f32);
                        s_scalar[3] = F::new(0.0_f32);
                    } else if blk_max >= F::new(1e-12_f32) && blk_max <= F::new(1e12_f32) {
                        s_scalar[3] = F::new(0.0_f32);
                        let alpha = a[col_base + r0];
                        if blk_raw_sq == F::new(0.0_f32) {
                            tau[col] = F::new(0.0_f32);
                            s_scalar[1] = F::new(0.0_f32);
                            s_scalar[2] = F::new(0.0_f32);
                        } else {
                            let norm = F::sqrt(alpha * alpha + blk_raw_sq);
                            let beta = if alpha >= F::new(0.0_f32) {
                                F::new(0.0_f32) - norm
                            } else {
                                norm
                            };
                            let tau_c = (beta - alpha) / beta;
                            let v_scale = F::new(1.0_f32) / (alpha - beta);
                            a[col_base + r0] = beta;
                            tau[col] = tau_c;
                            s_scalar[1] = tau_c;
                            s_scalar[2] = v_scale;
                        }
                    } else {
                        s_scalar[3] = F::new(1.0_f32);
                    }
                }
                sync_cube();
            } else {
                // Classic 2-pass overflow-safe norm (leaner for f64 where FP64 pipes and registers
                // are scarce).
                let mut max_v = F::new(0.0_f32);
                let mut r = r0 + tid;
                while r < m {
                    let v = F::abs(a[col_base + r]);
                    max_v = F::max(max_v, v);
                    r += block_size;
                }
                let blk_max = block_reduce_max::<F>(max_v, block_size, use_plane, num_warps);
                if tid == 0 {
                    s_scalar[0] = blk_max;
                    if blk_max == F::new(0.0_f32) {
                        tau[col] = F::new(0.0_f32);
                        s_scalar[1] = F::new(0.0_f32);
                        s_scalar[2] = F::new(0.0_f32);
                        s_scalar[3] = F::new(0.0_f32);
                    } else {
                        s_scalar[3] = F::new(1.0_f32);
                    }
                }
                sync_cube();
            }

            let need_scaled = s_scalar[3] != F::new(0.0_f32);
            if need_scaled {
                let scale = s_scalar[0];
                let inv_scale = F::new(1.0_f32) / scale;
                let mut sum_sq = F::new(0.0_f32);
                let mut r2 = r0 + 1 + tid;
                while r2 < m {
                    let v = a[col_base + r2] * inv_scale;
                    sum_sq += v * v;
                    r2 += block_size;
                }
                let blk_sq = block_reduce_sum::<F>(sum_sq, block_size, use_plane, num_warps);
                if tid == 0 {
                    let alpha = a[col_base + r0];
                    if blk_sq == F::new(0.0_f32) {
                        tau[col] = F::new(0.0_f32);
                        s_scalar[1] = F::new(0.0_f32);
                        s_scalar[2] = F::new(0.0_f32);
                    } else {
                        let alpha_s = alpha * inv_scale;
                        let norm = scale * F::sqrt(alpha_s * alpha_s + blk_sq);
                        let beta = if alpha >= F::new(0.0_f32) {
                            F::new(0.0_f32) - norm
                        } else {
                            norm
                        };
                        let tau_c = (beta - alpha) / beta;
                        let v_scale = F::new(1.0_f32) / (alpha - beta);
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

            if tau_c != F::new(0.0_f32) {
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
                        let mut acc = F::new(0.0_f32);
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
                            let mut nmax = F::new(0.0_f32);
                            let mut nsq = F::new(0.0_f32);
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
                        let mut acc = F::new(0.0_f32);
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
                        let sub_dot = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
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

/// Stage 1 of Multi-CTA TSQR + Householder Reconstruction: partitions the `pm x jb` panel
/// (`pm >= 512, jb <= 32`) across `num_blocks <= 32` CTAs running across all SMs. Each CTA copies
/// its contiguous slice into odd-strided L2-resident `q_work` (eliminating power-of-2 L1 set
/// aliasing), runs L1/SMEM-resident Householder QR on its `h x jb` slice (`h >= 128`), and writes
/// its upper-triangular `R_b` into `r_stack[b*jb..(b+1)*jb, 0..jb]` and `tau_b` into `tau_local`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, unused_assignments, clippy::collapsible_if)]
fn tsqr_local_qr_kernel<F: Float>(
    a: &[F],
    q_work: &mut [F],
    r_stack: &mut [F],
    tau_local: &mut [F],
    pm_u32: u32,
    lda_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
    num_blocks_u32: u32,
    q_ld_u32: u32,
    r_ld_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let pm = pm_u32 as usize;
    let lda = lda_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;
    let num_blocks = num_blocks_u32 as usize;
    let q_ld = q_ld_u32 as usize;
    let r_ld = r_ld_u32 as usize;

    let r_begin = (b * pm) / num_blocks;
    let r_end = ((b + 1) * pm) / num_blocks;
    let h = r_end - r_begin;
    let use_sv = h <= TSQR_SV_CAP;

    let mut s_scalar = Shared::<[F]>::new_slice(6usize);
    let mut s_wmax = Shared::<[F]>::new_slice(num_warps);
    let mut s_wsum = Shared::<[F]>::new_slice(num_warps);
    let mut sv = Shared::<[F]>::new_slice(TSQR_SV_CAP);

    // 1. Coalesced copy of A[j0+r_begin..j0+r_end, j0..j0+jb] into contiguous odd-strided q_work.
    let total_copy = h * jb;
    let mut idx = tid;
    while idx < total_copy {
        let lr = idx % h;
        let c = idx / h;
        q_work[(r_begin + lr) + c * q_ld] = a[(j0 + r_begin + lr) + (j0 + c) * lda];
        idx += TSQR_THREADS;
    }
    sync_cube();

    // 2. Local Householder QR on q_work[r_begin..r_end, 0..jb].
    let mut have_prefetch = false;
    let mut c = 0usize;
    while c < jb {
        let col_base = c * q_ld + r_begin;
        let mut blk_max = F::new(0.0_f32);
        let mut blk_raw_sq = F::new(0.0_f32);

        if comptime!(use_plane) && have_prefetch {
            if tid == 0 {
                blk_max = s_scalar[4];
                blk_raw_sq = s_scalar[5];
            }
        } else {
            let mut max_v = F::new(0.0_f32);
            let mut raw_sq = F::new(0.0_f32);
            let mut lr = c + tid;
            while lr < h {
                let val = q_work[col_base + lr];
                let av = F::abs(val);
                max_v = F::max(max_v, av);
                if lr > c {
                    raw_sq += val * val;
                }
                lr += TSQR_THREADS;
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
                let mut rmax = F::new(0.0_f32);
                let mut rsum = F::new(0.0_f32);
                if warp_id == 0 {
                    let vm = if lane < num_warps {
                        s_wmax[lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let vs = if lane < num_warps {
                        s_wsum[lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    rmax = plane_max(vm);
                    rsum = plane_sum(vs);
                }
                blk_max = rmax;
                blk_raw_sq = rsum;
            } else {
                blk_max = block_reduce_max::<F>(max_v, TSQR_THREADS, use_plane, num_warps);
                blk_raw_sq = block_reduce_sum::<F>(raw_sq, TSQR_THREADS, use_plane, num_warps);
            }
        }

        if tid == 0 {
            s_scalar[0] = blk_max;
            if blk_max == F::new(0.0_f32) {
                tau_local[b * jb + c] = F::new(0.0_f32);
                s_scalar[1] = F::new(0.0_f32);
                s_scalar[2] = F::new(0.0_f32);
                s_scalar[3] = F::new(0.0_f32);
            } else if blk_max >= F::new(1e-12_f32) && blk_max <= F::new(1e12_f32) {
                s_scalar[3] = F::new(0.0_f32);
                let alpha = q_work[col_base + c];
                if blk_raw_sq == F::new(0.0_f32) {
                    tau_local[b * jb + c] = F::new(0.0_f32);
                    s_scalar[1] = F::new(0.0_f32);
                    s_scalar[2] = F::new(0.0_f32);
                } else {
                    let norm = F::sqrt(alpha * alpha + blk_raw_sq);
                    let beta = if alpha >= F::new(0.0_f32) {
                        F::new(0.0_f32) - norm
                    } else {
                        norm
                    };
                    let tau_c = (beta - alpha) / beta;
                    let v_scale = F::new(1.0_f32) / (alpha - beta);
                    q_work[col_base + c] = beta;
                    tau_local[b * jb + c] = tau_c;
                    s_scalar[1] = tau_c;
                    s_scalar[2] = v_scale;
                }
            } else {
                s_scalar[3] = F::new(1.0_f32);
            }
        }
        sync_cube();

        if s_scalar[3] != F::new(0.0_f32) {
            let scale = s_scalar[0];
            let inv_scale = F::new(1.0_f32) / scale;
            let mut sum_sq = F::new(0.0_f32);
            let mut r2 = c + 1 + tid;
            while r2 < h {
                let v = q_work[col_base + r2] * inv_scale;
                sum_sq += v * v;
                r2 += TSQR_THREADS;
            }
            let blk_sq = block_reduce_sum::<F>(sum_sq, TSQR_THREADS, use_plane, num_warps);
            if tid == 0 {
                let alpha = q_work[col_base + c];
                if blk_sq == F::new(0.0_f32) {
                    tau_local[b * jb + c] = F::new(0.0_f32);
                    s_scalar[1] = F::new(0.0_f32);
                    s_scalar[2] = F::new(0.0_f32);
                } else {
                    let alpha_s = alpha * inv_scale;
                    let norm = scale * F::sqrt(alpha_s * alpha_s + blk_sq);
                    let beta = if alpha >= F::new(0.0_f32) {
                        F::new(0.0_f32) - norm
                    } else {
                        norm
                    };
                    let tau_c = (beta - alpha) / beta;
                    let v_scale = F::new(1.0_f32) / (alpha - beta);
                    q_work[col_base + c] = beta;
                    tau_local[b * jb + c] = tau_c;
                    s_scalar[1] = tau_c;
                    s_scalar[2] = v_scale;
                }
            }
            sync_cube();
        }

        let tau_c = s_scalar[1];
        let v_scale = s_scalar[2];
        if tau_c != F::new(0.0_f32) {
            let mut r3 = c + 1 + tid;
            while r3 < h {
                let scaled = q_work[col_base + r3] * v_scale;
                q_work[col_base + r3] = scaled;
                if use_sv {
                    sv[r3] = scaled;
                }
                r3 += TSQR_THREADS;
            }
            sync_cube();

            if comptime!(use_plane) {
                let plane_dim = PLANE_DIM as usize;
                let lane = UNIT_POS_PLANE as usize;
                let warp_id = (UNIT_POS_X / PLANE_DIM) as usize;
                let mut c2 = c + 1 + warp_id;
                while c2 < jb {
                    let col2_base = c2 * q_ld + r_begin;
                    let top = q_work[col2_base + c];
                    let mut acc = F::new(0.0_f32);
                    let mut r4 = c + 1 + lane;
                    while r4 < h {
                        let vr = if use_sv {
                            sv[r4]
                        } else {
                            q_work[col_base + r4]
                        };
                        acc += vr * q_work[col2_base + r4];
                        r4 += plane_dim;
                    }
                    let factor = tau_c * (top + plane_sum(acc));
                    if lane == 0 {
                        q_work[col2_base + c] = top - factor;
                    }
                    if c2 == c + 1 {
                        let mut nmax = F::new(0.0_f32);
                        let mut nsq = F::new(0.0_f32);
                        let mut r5 = c + 1 + lane;
                        while r5 < h {
                            let vr = if use_sv {
                                sv[r5]
                            } else {
                                q_work[col_base + r5]
                            };
                            let nv = q_work[col2_base + r5] - factor * vr;
                            q_work[col2_base + r5] = nv;
                            nmax = F::max(nmax, F::abs(nv));
                            if r5 > c + 1 {
                                nsq += nv * nv;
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
                        let mut r5 = c + 1 + lane;
                        while r5 < h {
                            let vr = if use_sv {
                                sv[r5]
                            } else {
                                q_work[col_base + r5]
                            };
                            q_work[col2_base + r5] -= factor * vr;
                            r5 += plane_dim;
                        }
                    }
                    c2 += num_warps;
                }
                have_prefetch = c + 1 < jb;
                sync_cube();
            } else {
                let mut c2 = c + 1;
                while c2 < jb {
                    let col2_base = c2 * q_ld + r_begin;
                    let mut acc = F::new(0.0_f32);
                    let mut r4 = c + 1 + tid;
                    while r4 < h {
                        let vr = if use_sv {
                            sv[r4]
                        } else {
                            q_work[col_base + r4]
                        };
                        acc += vr * q_work[col2_base + r4];
                        r4 += TSQR_THREADS;
                    }
                    let sub_dot = block_reduce_sum::<F>(acc, TSQR_THREADS, use_plane, num_warps);
                    if tid == 0 {
                        let factor = tau_c * (q_work[col2_base + c] + sub_dot);
                        s_scalar[3] = factor;
                        q_work[col2_base + c] -= factor;
                    }
                    sync_cube();
                    let factor = s_scalar[3];
                    let mut r5 = c + 1 + tid;
                    while r5 < h {
                        let vr = if use_sv {
                            sv[r5]
                        } else {
                            q_work[col_base + r5]
                        };
                        q_work[col2_base + r5] -= factor * vr;
                        r5 += TSQR_THREADS;
                    }
                    sync_cube();
                    c2 += 1;
                }
                have_prefetch = false;
            }
        } else {
            have_prefetch = false;
        }
        c += 1;
    }

    // 3. Emit upper-triangular R_b into r_stack[b*jb..(b+1)*jb, 0..jb].
    let total_r = jb * jb;
    let mut ri = tid;
    while ri < total_r {
        let r = ri % jb;
        let col = ri / jb;
        r_stack[(b * jb + r) + col * r_ld] = if r <= col {
            q_work[(r_begin + r) + col * q_ld]
        } else {
            F::new(0.0_f32)
        };
        ri += TSQR_THREADS;
    }
}

/// Stage 2 of Multi-CTA TSQR: single 256-thread CTA runs Householder QR on the tiny stacked
/// `n_r x jb` (`n_r <= 1024`) matrix `r_stack` (caching reflectors in SMEM `sv`), writes final
/// upper-triangular `R` into `r_final`, and accumulates the explicit orthonormal `n_r x jb` tree
/// factor `Q_tree` into `q_tree`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, unused_assignments, clippy::collapsible_if)]
fn tsqr_reduce_qr_kernel<F: Float>(
    r_stack: &mut [F],
    q_tree: &mut [F],
    r_final: &mut [F],
    n_r_u32: u32,
    r_ld_u32: u32,
    jb_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let n_r = n_r_u32 as usize;
    let r_ld = r_ld_u32 as usize;
    let jb = jb_u32 as usize;

    let mut s_scalar = Shared::<[F]>::new_slice(6usize);
    let mut s_wmax = Shared::<[F]>::new_slice(num_warps);
    let mut s_wsum = Shared::<[F]>::new_slice(num_warps);
    let mut s_tau = Shared::<[F]>::new_slice(QR_BLOCK_SIZE);
    let mut sv = Shared::<[F]>::new_slice(TSQR_REDUCE_SV_CAP);

    // 1. Householder QR on r_stack[0..n_r, 0..jb].
    let mut have_prefetch = false;
    let mut c = 0usize;
    while c < jb {
        let col_base = c * r_ld;
        let mut blk_max = F::new(0.0_f32);
        let mut blk_raw_sq = F::new(0.0_f32);

        if comptime!(use_plane) && have_prefetch {
            if tid == 0 {
                blk_max = s_scalar[4];
                blk_raw_sq = s_scalar[5];
            }
        } else {
            let mut max_v = F::new(0.0_f32);
            let mut raw_sq = F::new(0.0_f32);
            let mut r = c + tid;
            while r < n_r {
                let val = r_stack[col_base + r];
                let av = F::abs(val);
                max_v = F::max(max_v, av);
                if r > c {
                    raw_sq += val * val;
                }
                r += TSQR_THREADS;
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
                let mut rmax = F::new(0.0_f32);
                let mut rsum = F::new(0.0_f32);
                if warp_id == 0 {
                    let vm = if lane < num_warps {
                        s_wmax[lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let vs = if lane < num_warps {
                        s_wsum[lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    rmax = plane_max(vm);
                    rsum = plane_sum(vs);
                }
                blk_max = rmax;
                blk_raw_sq = rsum;
            } else {
                blk_max = block_reduce_max::<F>(max_v, TSQR_THREADS, use_plane, num_warps);
                blk_raw_sq = block_reduce_sum::<F>(raw_sq, TSQR_THREADS, use_plane, num_warps);
            }
        }

        if tid == 0 {
            s_scalar[0] = blk_max;
            if blk_max == F::new(0.0_f32) {
                s_tau[c] = F::new(0.0_f32);
                s_scalar[1] = F::new(0.0_f32);
                s_scalar[2] = F::new(0.0_f32);
                s_scalar[3] = F::new(0.0_f32);
            } else if blk_max >= F::new(1e-12_f32) && blk_max <= F::new(1e12_f32) {
                s_scalar[3] = F::new(0.0_f32);
                let alpha = r_stack[col_base + c];
                if blk_raw_sq == F::new(0.0_f32) {
                    s_tau[c] = F::new(0.0_f32);
                    s_scalar[1] = F::new(0.0_f32);
                    s_scalar[2] = F::new(0.0_f32);
                } else {
                    let norm = F::sqrt(alpha * alpha + blk_raw_sq);
                    let beta = if alpha >= F::new(0.0_f32) {
                        F::new(0.0_f32) - norm
                    } else {
                        norm
                    };
                    let tau_c = (beta - alpha) / beta;
                    let v_scale = F::new(1.0_f32) / (alpha - beta);
                    r_stack[col_base + c] = beta;
                    s_tau[c] = tau_c;
                    s_scalar[1] = tau_c;
                    s_scalar[2] = v_scale;
                }
            } else {
                s_scalar[3] = F::new(1.0_f32);
            }
        }
        sync_cube();

        if s_scalar[3] != F::new(0.0_f32) {
            let scale = s_scalar[0];
            let inv_scale = F::new(1.0_f32) / scale;
            let mut sum_sq = F::new(0.0_f32);
            let mut r2 = c + 1 + tid;
            while r2 < n_r {
                let v = r_stack[col_base + r2] * inv_scale;
                sum_sq += v * v;
                r2 += TSQR_THREADS;
            }
            let blk_sq = block_reduce_sum::<F>(sum_sq, TSQR_THREADS, use_plane, num_warps);
            if tid == 0 {
                let alpha = r_stack[col_base + c];
                if blk_sq == F::new(0.0_f32) {
                    s_tau[c] = F::new(0.0_f32);
                    s_scalar[1] = F::new(0.0_f32);
                    s_scalar[2] = F::new(0.0_f32);
                } else {
                    let alpha_s = alpha * inv_scale;
                    let norm = scale * F::sqrt(alpha_s * alpha_s + blk_sq);
                    let beta = if alpha >= F::new(0.0_f32) {
                        F::new(0.0_f32) - norm
                    } else {
                        norm
                    };
                    let tau_c = (beta - alpha) / beta;
                    let v_scale = F::new(1.0_f32) / (alpha - beta);
                    r_stack[col_base + c] = beta;
                    s_tau[c] = tau_c;
                    s_scalar[1] = tau_c;
                    s_scalar[2] = v_scale;
                }
            }
            sync_cube();
        }

        let tau_c = s_scalar[1];
        let v_scale = s_scalar[2];
        if tau_c != F::new(0.0_f32) {
            let mut r3 = c + 1 + tid;
            while r3 < n_r {
                let scaled = r_stack[col_base + r3] * v_scale;
                r_stack[col_base + r3] = scaled;
                sv[r3] = scaled;
                r3 += TSQR_THREADS;
            }
            sync_cube();

            if comptime!(use_plane) {
                let plane_dim = PLANE_DIM as usize;
                let lane = UNIT_POS_PLANE as usize;
                let warp_id = (UNIT_POS_X / PLANE_DIM) as usize;
                let mut c2 = c + 1 + warp_id;
                while c2 < jb {
                    let col2_base = c2 * r_ld;
                    let top = r_stack[col2_base + c];
                    let mut acc = F::new(0.0_f32);
                    let mut r4 = c + 1 + lane;
                    while r4 < n_r {
                        acc += sv[r4] * r_stack[col2_base + r4];
                        r4 += plane_dim;
                    }
                    let factor = tau_c * (top + plane_sum(acc));
                    if lane == 0 {
                        r_stack[col2_base + c] = top - factor;
                    }
                    if c2 == c + 1 {
                        let mut nmax = F::new(0.0_f32);
                        let mut nsq = F::new(0.0_f32);
                        let mut r5 = c + 1 + lane;
                        while r5 < n_r {
                            let nv = r_stack[col2_base + r5] - factor * sv[r5];
                            r_stack[col2_base + r5] = nv;
                            nmax = F::max(nmax, F::abs(nv));
                            if r5 > c + 1 {
                                nsq += nv * nv;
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
                        let mut r5 = c + 1 + lane;
                        while r5 < n_r {
                            r_stack[col2_base + r5] -= factor * sv[r5];
                            r5 += plane_dim;
                        }
                    }
                    c2 += num_warps;
                }
                have_prefetch = c + 1 < jb;
                sync_cube();
            } else {
                let mut c2 = c + 1;
                while c2 < jb {
                    let col2_base = c2 * r_ld;
                    let mut acc = F::new(0.0_f32);
                    let mut r4 = c + 1 + tid;
                    while r4 < n_r {
                        acc += sv[r4] * r_stack[col2_base + r4];
                        r4 += TSQR_THREADS;
                    }
                    let sub_dot = block_reduce_sum::<F>(acc, TSQR_THREADS, use_plane, num_warps);
                    if tid == 0 {
                        let factor = tau_c * (r_stack[col2_base + c] + sub_dot);
                        s_scalar[3] = factor;
                        r_stack[col2_base + c] -= factor;
                    }
                    sync_cube();
                    let factor = s_scalar[3];
                    let mut r5 = c + 1 + tid;
                    while r5 < n_r {
                        r_stack[col2_base + r5] -= factor * sv[r5];
                        r5 += TSQR_THREADS;
                    }
                    sync_cube();
                    c2 += 1;
                }
                have_prefetch = false;
            }
        } else {
            have_prefetch = false;
        }
        c += 1;
    }

    // 2. Save final upper-triangular R (jb x jb) into r_final.
    let total_r = jb * jb;
    let mut ri = tid;
    while ri < total_r {
        let r = ri % jb;
        let col = ri / jb;
        r_final[r + col * jb] = if r <= col {
            r_stack[r + col * r_ld]
        } else {
            F::new(0.0_f32)
        };
        ri += TSQR_THREADS;
    }

    // 3. Initialize q_tree = [I_jb; 0] and apply H_{jb-1} .. H_0 backward to form explicit Q_tree.
    let total_q = n_r * jb;
    let mut qi = tid;
    while qi < total_q {
        let r = qi % n_r;
        let col = qi / n_r;
        q_tree[r + col * r_ld] = if r == col {
            F::new(1.0_f32)
        } else {
            F::new(0.0_f32)
        };
        qi += TSQR_THREADS;
    }
    sync_cube();

    let mut back = jb;
    while back > 0 {
        back -= 1;
        let tau_c = s_tau[back];
        if tau_c != F::new(0.0_f32) {
            let col_base = back * r_ld;
            let mut r3 = back + 1 + tid;
            while r3 < n_r {
                sv[r3] = r_stack[col_base + r3];
                r3 += TSQR_THREADS;
            }
            sync_cube();

            if comptime!(use_plane) {
                let plane_dim = PLANE_DIM as usize;
                let lane = UNIT_POS_PLANE as usize;
                let warp_id = (UNIT_POS_X / PLANE_DIM) as usize;
                let mut c2 = back + warp_id;
                while c2 < jb {
                    let q_col = c2 * r_ld;
                    let top = q_tree[q_col + back];
                    let mut acc = F::new(0.0_f32);
                    let mut r4 = back + 1 + lane;
                    while r4 < n_r {
                        acc += sv[r4] * q_tree[q_col + r4];
                        r4 += plane_dim;
                    }
                    let factor = tau_c * (top + plane_sum(acc));
                    if lane == 0 {
                        q_tree[q_col + back] = top - factor;
                    }
                    let mut r5 = back + 1 + lane;
                    while r5 < n_r {
                        q_tree[q_col + r5] -= factor * sv[r5];
                        r5 += plane_dim;
                    }
                    c2 += num_warps;
                }
                sync_cube();
            } else {
                let mut c2 = back;
                while c2 < jb {
                    let q_col = c2 * r_ld;
                    let mut acc = F::new(0.0_f32);
                    let mut r4 = back + 1 + tid;
                    while r4 < n_r {
                        acc += sv[r4] * q_tree[q_col + r4];
                        r4 += TSQR_THREADS;
                    }
                    let sub_dot = block_reduce_sum::<F>(acc, TSQR_THREADS, use_plane, num_warps);
                    if tid == 0 {
                        let factor = tau_c * (q_tree[q_col + back] + sub_dot);
                        s_scalar[3] = factor;
                        q_tree[q_col + back] -= factor;
                    }
                    sync_cube();
                    let factor = s_scalar[3];
                    let mut r5 = back + 1 + tid;
                    while r5 < n_r {
                        q_tree[q_col + r5] -= factor * sv[r5];
                        r5 += TSQR_THREADS;
                    }
                    sync_cube();
                    c2 += 1;
                }
            }
        }
    }
}

/// Stage 3 of Multi-CTA TSQR: applies each block's local reflectors `Q_b = H_{b,0}..H_{b,jb-1}`
/// backward to `[Q_{tree, b}; 0]` in parallel across all `num_blocks` SMs, writing explicit
/// orthonormal `Q` (`pm x jb`) directly into `y_out` starting at `(y_row_off, y_col_off)` with
/// leading dimension `y_ld` (and zeroing `y_out[0..y_row_off, y_col_off..y_col_off+jb]` in block 0).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::manual_div_ceil)]
fn tsqr_apply_q_kernel<F: Float>(
    q_work: &[F],
    tau_local: &[F],
    q_tree: &[F],
    y_out: &mut [F],
    pm_u32: u32,
    jb_u32: u32,
    num_blocks_u32: u32,
    q_ld_u32: u32,
    r_ld_u32: u32,
    y_row_off_u32: u32,
    y_ld_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] sred_len: usize,
) {
    let b = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32 + lane;
    let pm = pm_u32 as usize;
    let jb = jb_u32 as usize;
    let num_blocks = num_blocks_u32 as usize;
    let q_ld = q_ld_u32 as usize;
    let r_ld = r_ld_u32 as usize;
    let y_row_off = y_row_off_u32 as usize;
    let y_ld = y_ld_u32 as usize;

    let r_begin = (b * pm) / num_blocks;
    let r_end = ((b + 1) * pm) / num_blocks;
    let h = r_end - r_begin;
    let use_sv = h <= TSQR_SV_CAP;
    let y_base = y_row_off + y_row_off * y_ld;

    let mut sv = Shared::<[F]>::new_slice(TSQR_SV_CAP);
    let mut sred = Shared::<[F]>::new_slice(sred_len);

    // Block 0 zeroes top rows 0..y_row_off for macro-panel columns y_row_off..y_row_off+jb.
    if b == 0 && y_row_off > 0 {
        let total_z = y_row_off * jb;
        let mut zi = tid;
        while zi < total_z {
            let r = zi % y_row_off;
            let col = zi / y_row_off;
            y_out[r + (y_row_off + col) * y_ld] = F::new(0.0_f32);
            zi += 256;
        }
    }

    // 1. Initialize y_out[r_begin..r_end, 0..jb] = [Q_{tree, b}; 0].
    let total_init = h * jb;
    let mut idx = tid;
    while idx < total_init {
        let lr = idx % h;
        let col = idx / h;
        y_out[y_base + (r_begin + lr) + col * y_ld] = if lr < jb {
            q_tree[(b * jb + lr) + col * r_ld]
        } else {
            F::new(0.0_f32)
        };
        idx += 256;
    }
    sync_cube();

    // 2. Apply local reflectors H_{b, jb-1} .. H_{b, 0} backward across all jb columns.
    let iters = (jb + 7) / 8;
    let mut back = jb;
    while back > 0 {
        back -= 1;
        let tau_raw = b * jb + back;
        let tau_idx = if tau_raw < tau_local.len() {
            tau_raw
        } else {
            0usize
        };
        let tau_c = tau_local[tau_idx];
        if tau_c != F::new(0.0_f32) {
            let v_col = back * q_ld + r_begin;
            if use_sv {
                let mut r3 = back + 1 + tid;
                while r3 < h {
                    sv[r3] = q_work[v_col + r3];
                    r3 += 256;
                }
                sync_cube();
            }

            let mut step = 0usize;
            while step < iters {
                let c2 = warp + step * 8;
                let mut acc = F::new(0.0_f32);
                let mut top = F::new(0.0_f32);
                if c2 < jb {
                    let y_col = y_base + c2 * y_ld + r_begin;
                    top = y_out[y_col + back];
                    let mut r4 = back + 1 + lane;
                    while r4 < h {
                        let vr = if use_sv { sv[r4] } else { q_work[v_col + r4] };
                        acc += vr * y_out[y_col + r4];
                        r4 += 32;
                    }
                }
                let sub_dot = reduce_32::<F>(acc, lane, warp, &mut sred, use_plane);
                if c2 < jb {
                    let y_col = y_base + c2 * y_ld + r_begin;
                    let factor = tau_c * (top + sub_dot);
                    if lane == 0 {
                        y_out[y_col + back] = top - factor;
                    }
                    let mut r5 = back + 1 + lane;
                    while r5 < h {
                        let vr = if use_sv { sv[r5] } else { q_work[v_col + r5] };
                        y_out[y_col + r5] -= factor * vr;
                        r5 += 32;
                    }
                }
                step += 1;
            }
            sync_cube();
        }
    }
}

/// Stage 4 of Multi-CTA TSQR (Householder Reconstruction, Ballard et al. SC'14):
/// Single 32-thread CTA computes sign-chosen unpivoted LU `Q_1 - S = Y_1 U` in SMEM (`|U_jj| >= 1`
/// guaranteed unconditionally), writes `R_final = S * R` and strictly-lower `Y_1` into `A`,
/// overwrites top `jb x jb` of `y_out` with unit-lower `Y_1`, writes `tau_j = -s_j * U_jj`, writes
/// `U` into `u_out`, and computes the exact compact WY matrix `T = -U S Y_1^{-T}` directly in one
/// pass (eliminating `extract_y_and_gram` + `larft`). Uses `<= 8.7 KB` SMEM in `f64`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn tsqr_reconstruct_top_kernel<F: Float>(
    a: &mut [F],
    y_out: &mut [F],
    r_final: &[F],
    tau_out: &mut [F],
    t_out: &mut [F],
    u_out: &mut [F],
    lda_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
    y_row_off_u32: u32,
    y_ld_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let lda = lda_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;
    let y_row_off = y_row_off_u32 as usize;
    let y_ld = y_ld_u32 as usize;
    let y_base = y_row_off + y_row_off * y_ld;

    let mut s_q = Shared::<[F]>::new_slice(QR_BLOCK_SIZE * QR_SMEM_STRIDE);
    let mut s_sign = Shared::<[F]>::new_slice(QR_BLOCK_SIZE);

    // 1. Load Q_1 (jb x jb) from y_out into padded SMEM.
    if tid < jb {
        let mut c = 0usize;
        while c < jb {
            s_q[c * QR_SMEM_STRIDE + tid] = y_out[y_base + tid + c * y_ld];
            c += 1;
        }
    }
    sync_cube();

    // 2. Unpivoted sign-chosen LU: Q_1 - S = Y_1 * U (|U[j, j]| = 1 + |w_jj| >= 1 always).
    let mut j = 0usize;
    while j < jb {
        if tid == 0 {
            let w = s_q[j * QR_SMEM_STRIDE + j];
            let s_j = if w >= F::new(0.0_f32) {
                F::new(-1.0_f32)
            } else {
                F::new(1.0_f32)
            };
            let u_jj = w - s_j;
            s_sign[j] = s_j;
            s_q[j * QR_SMEM_STRIDE + j] = u_jj;
            tau_out[j0 + j] = (F::new(0.0_f32) - s_j) * u_jj;
        }
        sync_cube();

        let inv_u = F::new(1.0_f32) / s_q[j * QR_SMEM_STRIDE + j];
        if tid > j && tid < jb {
            let pos = j * QR_SMEM_STRIDE + tid;
            s_q[pos] = s_q[pos] * inv_u;
        }
        sync_cube();

        if tid > j && tid < jb {
            let y_rj = s_q[j * QR_SMEM_STRIDE + tid];
            let mut c = j + 1;
            while c < jb {
                let u_jc = s_q[c * QR_SMEM_STRIDE + j];
                let pos = c * QR_SMEM_STRIDE + tid;
                s_q[pos] -= y_rj * u_jc;
                c += 1;
            }
        }
        sync_cube();
        j += 1;
    }

    // 3. Emit R_final = S * R, Y_1, U, and exact upper-triangular T solving T * Y_1^T = -U * S.
    if tid < jb {
        let sr = s_sign[tid];
        let mut c = 0usize;
        while c < jb {
            if tid <= c {
                let u_rc = s_q[c * QR_SMEM_STRIDE + tid];
                u_out[tid + c * jb] = u_rc;
                a[(j0 + tid) + (j0 + c) * lda] = sr * r_final[tid + c * jb];
                y_out[y_base + tid + c * y_ld] = if tid == c {
                    F::new(1.0_f32)
                } else {
                    F::new(0.0_f32)
                };
            } else {
                let y_rc = s_q[c * QR_SMEM_STRIDE + tid];
                u_out[tid + c * jb] = F::new(0.0_f32);
                a[(j0 + tid) + (j0 + c) * lda] = y_rc;
                y_out[y_base + tid + c * y_ld] = y_rc;
                t_out[tid + c * jb] = F::new(0.0_f32);
            }
            c += 1;
        }

        // Row `tid` of upper-triangular T solves T[tid, :] * Y_1^T = (-U * S)[tid, :] independently.
        let mut ct = tid;
        while ct < jb {
            let mut acc = (F::new(0.0_f32) - s_sign[ct]) * s_q[ct * QR_SMEM_STRIDE + tid];
            let mut q = tid;
            while q < ct {
                acc -= t_out[tid + q * jb] * s_q[q * QR_SMEM_STRIDE + ct];
                q += 1;
            }
            t_out[tid + ct * jb] = acc;
            ct += 1;
        }
    }
}

/// Stage 5 of Multi-CTA TSQR: solves `Y_2 = Q_2 * U^{-1}` across all SMs (`chunk_h` rows per CTA,
/// `<= 8.7 KB` SMEM in `f64`), overwriting `y_out` in-place with `Y_2` and writing the essential
/// Householder vectors directly into `A[j0+jb..m, j0..j0+jb]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn tsqr_trsm_y2_kernel<F: Float>(
    a: &mut [F],
    y_out: &mut [F],
    u_in: &[F],
    pm_u32: u32,
    lda_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
    y_row_off_u32: u32,
    y_ld_u32: u32,
    #[comptime] chunk_h: usize,
) {
    let tid = UNIT_POS_X as usize;
    let pm = pm_u32 as usize;
    let lda = lda_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;
    let y_row_off = y_row_off_u32 as usize;
    let y_ld = y_ld_u32 as usize;
    let y_base = y_row_off + y_row_off * y_ld;
    let row_stride = comptime!(chunk_h + 1);

    let mut s_inv_u = Shared::<[F]>::new_slice(QR_BLOCK_SIZE);
    let mut s_row = Shared::<[F]>::new_slice(comptime!(QR_BLOCK_SIZE * (chunk_h + 1)));

    if tid < jb {
        s_inv_u[tid] = F::new(1.0_f32) / u_in[tid + tid * jb];
    }
    sync_cube();

    let lr = jb + (CUBE_POS_X as usize) * chunk_h + tid;
    if lr < pm {
        let mut c = 0usize;
        while c < jb {
            let mut val = y_out[y_base + lr + c * y_ld];
            let mut p = 0usize;
            while p < c {
                val -= s_row[p * row_stride + tid] * u_in[p + c * jb];
                p += 1;
            }
            let y_val = val * s_inv_u[c];
            s_row[c * row_stride + tid] = y_val;
            y_out[y_base + lr + c * y_ld] = y_val;
            a[(j0 + lr) + (j0 + c) * lda] = y_val;
            c += 1;
        }
    }
}

/// Copy a `cb x cb` upper-triangular sub-block `t_sub` into `t_macro[c0..c0+cb, c0..c0+cb]`
/// (leading dimension `t_ld`) and zero the strictly-lower strip `t_macro[c0..c0+cb, 0..c0]`.
#[cube(launch_unchecked)]
fn copy_t_sub_to_macro_kernel<F: Float>(
    t_sub: &[F],
    t_macro: &mut [F],
    c0_u32: u32,
    cb_u32: u32,
    t_ld_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let c0 = c0_u32 as usize;
    let cb = cb_u32 as usize;
    let t_ld = t_ld_u32 as usize;

    let total_diag = cb * cb;
    let mut i = tid;
    while i < total_diag {
        let r = i % cb;
        let c = i / cb;
        t_macro[(c0 + r) + (c0 + c) * t_ld] = t_sub[r + c * cb];
        i += 256;
    }

    if c0 > 0 {
        let total_low = cb * c0;
        let mut j = tid;
        while j < total_low {
            let r = j % cb;
            let c = j / cb;
            t_macro[(c0 + r) + c * t_ld] = F::new(0.0_f32);
            j += 256;
        }
    }
}

/// Multi-SM coalesced extraction of a wide unit-lower-trapezoidal `Y` (`pm x jb`, `ld = pm`) from
/// `qr[qr_offset + j0..j0+pm, j0..j0+jb]`. Launches `jb` CTAs of 256 threads.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn extract_y_wide_kernel<F: Float>(
    qr: &[F],
    y_out: &mut [F],
    qr_offset_u32: u32,
    pm_u32: u32,
    j0_u32: u32,
    lda_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let c = CUBE_POS_X as usize;
    let qr_off = qr_offset_u32 as usize;
    let pm = pm_u32 as usize;
    let j0 = j0_u32 as usize;
    let lda = lda_u32 as usize;
    let col_base = qr_off + (j0 + c) * lda;
    let y_col_base = c * pm;

    let mut r = tid;
    while r < pm {
        let val = if r < c {
            F::new(0.0_f32)
        } else if r == c {
            F::new(1.0_f32)
        } else {
            qr[col_base + j0 + r]
        };
        y_out[y_col_base + r] = val;
        r += 256;
    }
}

/// Multi-CTA diagonal-block `larft` kernel: builds each `32 x 32` diagonal block of `t_out`
/// (`jb x jb`, `ld = jb`) in parallel from the full Gram matrix `gram = Y^T * Y` (`jb x jb`) and
/// `tau[j0..j0+jb]`, and zeros strictly-lower off-diagonal blocks of `t_out`.
#[cube(launch_unchecked)]
fn larft_diag_blocks_kernel<F: Float>(
    gram: &[F],
    tau: &[F],
    t_out: &mut [F],
    j0_u32: u32,
    jb_u32: u32,
) {
    let blk = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;
    let b0 = blk * QR_BLOCK_SIZE;
    let mut b_len = jb - b0;
    if b_len > QR_BLOCK_SIZE {
        b_len = QR_BLOCK_SIZE;
    }

    let mut st = Shared::<[F]>::new_slice(QR_BLOCK_SIZE * QR_SMEM_STRIDE);
    let mut sg = Shared::<[F]>::new_slice(QR_BLOCK_SIZE * QR_SMEM_STRIDE);

    if tid < b_len {
        let mut col = 0usize;
        while col < b_len {
            st[col * QR_SMEM_STRIDE + tid] = F::new(0.0_f32);
            sg[col * QR_SMEM_STRIDE + tid] = if tid < col {
                gram[(b0 + tid) + (b0 + col) * jb]
            } else {
                F::new(0.0_f32)
            };
            col += 1;
        }
    }
    sync_cube();

    let mut c = 0usize;
    while c < b_len {
        let tc = tau[j0 + b0 + c];
        if tc != F::new(0.0_f32) {
            if tid < c {
                let mut acc = F::new(0.0_f32);
                let mut q = tid;
                while q < c {
                    acc += st[q * QR_SMEM_STRIDE + tid] * sg[c * QR_SMEM_STRIDE + q];
                    q += 1;
                }
                st[c * QR_SMEM_STRIDE + tid] = (F::new(0.0_f32) - tc) * acc;
            } else if tid == c {
                st[c * QR_SMEM_STRIDE + c] = tc;
            }
        }
        sync_cube();
        c += 1;
    }

    if tid < b_len {
        // Zero strictly-lower columns 0..b0 for rows b0..b0+b_len.
        let mut cz = 0usize;
        while cz < b0 {
            t_out[(b0 + tid) + cz * jb] = F::new(0.0_f32);
            cz += 1;
        }
        let mut col = 0usize;
        while col < b_len {
            t_out[(b0 + tid) + (b0 + col) * jb] = st[col * QR_SMEM_STRIDE + tid];
            col += 1;
        }
    }
}

/// Multi-SM fused `Y` extraction and strictly-upper Gram computation
/// `G[0..c, c] = Y[:, 0..c]^T * Y[:, c]` (`c = 0..jb`) reading `qr` directly with zero dynamic
/// allocations. Launches `jb` CTAs of `32 x 8` threads (eliminating `extract_y_kernel` launch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::manual_div_ceil)]
fn extract_y_and_gram_kernel<F: Float>(
    qr: &[F],
    y_out: &mut [F],
    gram_out: &mut [F],
    qr_offset_u32: u32,
    pm_u32: u32,
    jb_u32: u32,
    j0_u32: u32,
    lda_u32: u32,
    y_row_off_u32: u32,
    y_ld_u32: u32,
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
    let y_row_off = y_row_off_u32 as usize;
    let y_ld = y_ld_u32 as usize;
    let c = CUBE_POS_X as usize;
    let col_c_base = qr_off + (j0 + c) * lda;
    let yc_out_base = (y_row_off + c) * y_ld;

    let mut sred = Shared::<[F]>::new_slice(sred_len);

    // 1. Materialize column `y_row_off + c` of unit-lower-trapezoidal Y (zeros in 0..y_row_off+c).
    let mut r_z = tid;
    while r_z < y_row_off {
        y_out[yc_out_base + r_z] = F::new(0.0_f32);
        r_z += 256;
    }
    let mut r_y = tid;
    while r_y < pm {
        let val = if r_y < c {
            F::new(0.0_f32)
        } else if r_y == c {
            F::new(1.0_f32)
        } else {
            qr[col_c_base + j0 + r_y]
        };
        y_out[yc_out_base + y_row_off + r_y] = val;
        r_y += 256;
    }

    // 2. Compute strictly-upper Gram column G[0..c, c] reading directly from `qr` (no cross-CTA
    //    dependency on y_out). Uniform iteration count across all warps keeps WGSL syncs aligned.
    if c > 0 {
        let iters = (c + 7) / 8;
        let mut step = 0usize;
        while step < iters {
            let q = warp + step * 8;
            let mut acc = F::new(0.0_f32);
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
    gram: &[F],
    tau: &[F],
    t_out: &mut [F],
    j0_u32: u32,
    jb_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;

    let mut st = Shared::<[F]>::new_slice(QR_BLOCK_SIZE * QR_SMEM_STRIDE);
    let mut sg = Shared::<[F]>::new_slice(QR_BLOCK_SIZE * QR_SMEM_STRIDE);

    if tid < jb {
        let mut col = 0usize;
        while col < jb {
            st[col * QR_SMEM_STRIDE + tid] = F::new(0.0_f32);
            sg[col * QR_SMEM_STRIDE + tid] = if tid < col {
                gram[tid + col * jb]
            } else {
                F::new(0.0_f32)
            };
            col += 1;
        }
    }
    sync_cube();

    let mut c = 0usize;
    while c < jb {
        let tc = tau[j0 + c];
        if tc != F::new(0.0_f32) {
            if tid < c {
                let mut acc = F::new(0.0_f32);
                let mut q = tid;
                while q < c {
                    acc += st[q * QR_SMEM_STRIDE + tid] * sg[c * QR_SMEM_STRIDE + q];
                    q += 1;
                }
                st[c * QR_SMEM_STRIDE + tid] = (F::new(0.0_f32) - tc) * acc;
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
    y: &[F],
    c: &mut [F],
    t: &[F],
    pm_u32: u32,
    jb_u32: u32,
    cn_u32: u32,
    y_offset_u32: u32,
    y_ld_u32: u32,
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
    let y_off = y_offset_u32 as usize;
    let y_ld = y_ld_u32 as usize;
    let c_off = c_offset as usize;
    let ldc = ldc_u32 as usize;
    let c0 = (CUBE_POS_X as usize) * cols_per_cta;
    let st_stride = comptime!(max_jb + 1);

    let mut st = Shared::<[F]>::new_slice(comptime!(max_jb * (max_jb + 1)));
    let mut sw = Shared::<[F]>::new_slice(comptime!(cols_per_cta * max_jb));
    let mut sz = Shared::<[F]>::new_slice(comptime!(cols_per_cta * max_jb));
    let mut sred = Shared::<[F]>::new_slice(sred_len);

    // Row indices of Y owned by this warp (up to 4 when max_jb == 32, up to 2 when max_jb == 16).
    let i0 = warp;
    let i1 = warp + 8;
    let i2 = warp + 16;
    let i3 = warp + 24;
    let has_i0 = i0 < jb;
    let has_i1 = i1 < jb;
    let has_i2 = comptime!(max_jb > 16) && i2 < jb;
    let has_i3 = comptime!(max_jb > 16) && i3 < jb;

    let y0_base = y_off + i0 * y_ld;
    let y1_base = y_off + i1 * y_ld;
    let y2_base = y_off + i2 * y_ld;
    let y3_base = y_off + i3 * y_ld;

    // 1. Compute W = Y^T * C[:, c0..c0+cols_per_cta] with register blocking & coalesced r-stride.
    if comptime!(cols_per_cta == 1) {
        let valid0 = c0 < cn;
        let c0_base = c_off + c0 * ldc;
        let mut a0 = F::new(0.0_f32);
        let mut a1 = F::new(0.0_f32);
        let mut a2 = F::new(0.0_f32);
        let mut a3 = F::new(0.0_f32);

        if valid0 {
            let mut r = lane;
            while r < pm {
                let cv0 = c[c0_base + r];
                if has_i0 {
                    a0 = fma(y[y0_base + r], cv0, a0);
                }
                if has_i1 {
                    a1 = fma(y[y1_base + r], cv0, a1);
                }
                if comptime!(max_jb > 16) {
                    if has_i2 {
                        a2 = fma(y[y2_base + r], cv0, a2);
                    }
                    if has_i3 {
                        a3 = fma(y[y3_base + r], cv0, a3);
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

        let mut a00 = F::new(0.0_f32);
        let mut a01 = F::new(0.0_f32);
        let mut a10 = F::new(0.0_f32);
        let mut a11 = F::new(0.0_f32);
        let mut a20 = F::new(0.0_f32);
        let mut a21 = F::new(0.0_f32);
        let mut a30 = F::new(0.0_f32);
        let mut a31 = F::new(0.0_f32);

        let mut r = lane;
        while r < pm {
            let cv0 = if valid0 {
                c[c0_base + r]
            } else {
                F::new(0.0_f32)
            };
            let cv1 = if valid1 {
                c[c1_base + r]
            } else {
                F::new(0.0_f32)
            };
            if has_i0 {
                let yv = y[y0_base + r];
                a00 = fma(yv, cv0, a00);
                a01 = fma(yv, cv1, a01);
            }
            if has_i1 {
                let yv = y[y1_base + r];
                a10 = fma(yv, cv0, a10);
                a11 = fma(yv, cv1, a11);
            }
            if comptime!(max_jb > 16) {
                if has_i2 {
                    let yv = y[y2_base + r];
                    a20 = fma(yv, cv0, a20);
                    a21 = fma(yv, cv1, a21);
                }
                if has_i3 {
                    let yv = y[y3_base + r];
                    a30 = fma(yv, cv0, a30);
                    a31 = fma(yv, cv1, a31);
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
            let mut sum = F::new(0.0_f32);
            if comptime!(t_trans) {
                let mut q = 0usize;
                while q <= row {
                    sum = fma(st[row * st_stride + q], sw[sw_base + q], sum);
                    q += 1;
                }
            } else {
                let mut q = row;
                while q < jb {
                    sum = fma(st[q * st_stride + row], sw[sw_base + q], sum);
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
                    acc0 = fma(-y[y_off + r + k * y_ld], sz[k], acc0);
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
            let mut acc0 = if v0 { c[c0_base + r] } else { F::new(0.0_f32) };
            let mut acc1 = if v1 { c[c1_base + r] } else { F::new(0.0_f32) };
            let mut k = 0usize;
            while k < jb {
                let neg_yv = -y[y_off + r + k * y_ld];
                acc0 = fma(neg_yv, sz[k], acc0);
                acc1 = fma(neg_yv, sz[max_jb + k], acc1);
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
    t: &[F],
    wz: &mut [F],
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

    let mut st = Shared::<[F]>::new_slice(comptime!(max_jb * (max_jb + 1)));
    let mut sw = Shared::<[F]>::new_slice(comptime!(8usize * max_jb));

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
        let mut sum = F::new(0.0_f32);
        if comptime!(t_trans) {
            let mut q = 0usize;
            while q <= row {
                sum = fma(st[row * st_stride + q], sw[sw_base + q], sum);
                q += 1;
            }
        } else {
            let mut q = row;
            while q < jb {
                sum = fma(st[q * st_stride + row], sw[sw_base + q], sum);
                q += 1;
            }
        }
        wz[row + col * jb] = sum;
    }
}

#[cube(launch_unchecked)]
fn copy_prefix_vec_kernel<F: Float>(src: &[F], dst: &mut [F], n: u32) {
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
    src: &[F],
    dst: &mut [F],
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
fn apply_larfb_from_yt<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    t_trans: Transpose,
    pm: usize,
    jb: usize,
    cn: usize,
    max_jb: usize,
    use_plane: bool,
    y_buf: RawBuf<'_>,
    y_offset: usize,
    y_ld: usize,
    t_buf: RawBuf<'_>,
    c_buf: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
    z_buf: RawBuf<'_>,
) {
    if pm == 0 || jb == 0 || cn == 0 {
        return;
    }

    let apply_inplace = jb <= QR_BLOCK_SIZE
        && if core::mem::size_of::<F>() == 8 {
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
            larfb_zt_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(zt_blocks, 1, 1),
                CubeDim::new_2d(32, 8),
                y_buf.as_arg(),
                c_buf.as_arg(),
                t_buf.as_arg(),
                pm as u32,
                jb as u32,
                cn as u32,
                y_offset as u32,
                y_ld as u32,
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
            y_offset,
            y_ld,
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
            larfb_t_mul_inplace_kernel::launch_unchecked::<F>(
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
            y_offset,
            y_ld,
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

/// Apply prebuilt wide (`jb <= 128`) compact WY reflector $I - Y \operatorname{op}(T) Y^T$ to
/// `C` (`pm x cn`) via three BLAS-3 `gemm_submatrix` calls across all SMs.
#[allow(clippy::too_many_arguments)]
fn apply_larfb_wide_from_yt<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    t_trans: Transpose,
    pm: usize,
    jb: usize,
    cn: usize,
    y_buf: RawBuf<'_>,
    t_buf: RawBuf<'_>,
    c_buf: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
    w_buf: RawBuf<'_>,
    z_buf: RawBuf<'_>,
) {
    if pm == 0 || jb == 0 || cn == 0 {
        return;
    }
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
        w_buf,
        0,
        jb,
    );
    gemm_submatrix(
        client,
        t_trans,
        Transpose::NoTrans,
        jb,
        cn,
        jb,
        one,
        t_buf,
        0,
        jb,
        w_buf,
        0,
        jb,
        zero,
        z_buf,
        0,
        jb,
    );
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

/// Apply compact WY block reflector $I - Y \operatorname{op}(T) Y^T$ from the left to a
/// `pm x cn` submatrix `C` starting at `(c_off, ldc)` in 3 launches for narrow `cn` (4 for wide
/// trailing updates), with zero dynamic GPU allocations.
#[allow(clippy::too_many_arguments)]
fn apply_larfb<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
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
    apply_larfb_offset::<F>(
        client, t_trans, m, lda, 0, j0, jb, cn, use_plane, qr_buf, tau_buf, c_buf, c_offset, ldc,
        t_scratch, g_scratch, y_scratch, z_scratch,
    );
}

#[allow(clippy::too_many_arguments)]
fn apply_larfb_offset<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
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
        extract_y_and_gram_kernel::launch_unchecked::<F>(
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
            0u32,
            pm as u32,
            use_plane,
            sred_len,
        );
    }

    // 2. Build jb x jb compact WY upper-triangular matrix T from G and tau.
    unsafe {
        larft_from_gram_kernel::launch_unchecked::<F>(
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
    apply_larfb_from_yt::<F>(
        client,
        t_trans,
        pm,
        jb,
        cn,
        QR_BLOCK_SIZE,
        use_plane,
        y_scratch,
        0,
        pm,
        t_scratch,
        c_buf,
        c_offset,
        ldc,
        z_scratch,
    );
}

/// Merge two adjacent upper-triangular compact WY blocks `T[a0..a0+a_len]` and `T[b0..b0+b_len]`
/// inside `t_buf` (`jb x jb`, `ld = jb`) via `T_ab = -T_aa * G_ab * T_bb`.
#[allow(clippy::too_many_arguments)]
fn merge_wy_t_blocks<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    g_buf: RawBuf<'_>,
    t_buf: RawBuf<'_>,
    tmp_buf: RawBuf<'_>,
    jb: usize,
    a0: usize,
    a_len: usize,
    b0: usize,
    b_len: usize,
) {
    let one = F::new(1.0);
    let zero = F::new(0.0);
    let neg_one = F::new(-1.0);
    gemm_submatrix(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        a_len,
        b_len,
        b_len,
        one,
        g_buf,
        a0 + b0 * jb,
        jb,
        t_buf,
        b0 + b0 * jb,
        jb,
        zero,
        tmp_buf,
        0,
        a_len,
    );
    gemm_submatrix(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        a_len,
        b_len,
        a_len,
        neg_one,
        t_buf,
        a0 + a0 * jb,
        jb,
        tmp_buf,
        0,
        a_len,
        zero,
        t_buf,
        a0 + b0 * jb,
        jb,
    );
}

/// Wide (`jb <= 128`) compact WY application for `ormqr` / `ormqr_submatrix` (`cn > 128`):
/// extracts `Y`, computes `G = Y^T Y` via BLAS-3 GEMM, builds all `32 x 32` diagonal blocks of `T`
/// in parallel, merges off-diagonal blocks, and applies `C -= Y (op(T) (Y^T C))` in 3 wide GEMMs.
#[allow(clippy::too_many_arguments)]
fn apply_larfb_wide_offset<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    t_trans: Transpose,
    m: usize,
    lda: usize,
    qr_offset: usize,
    j0: usize,
    jb: usize,
    cn: usize,
    qr_buf: RawBuf<'_>,
    tau_buf: RawBuf<'_>,
    c_buf: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
    t_buf: RawBuf<'_>,
    g_buf: RawBuf<'_>,
    tmp_buf: RawBuf<'_>,
    y_buf: RawBuf<'_>,
    w_buf: RawBuf<'_>,
    z_buf: RawBuf<'_>,
) {
    let pm = m - j0;
    if pm == 0 || jb == 0 || cn == 0 {
        return;
    }

    // 1. Coalesced multi-CTA extraction of Y (pm x jb, ld = pm).
    unsafe {
        extract_y_wide_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(jb as u32, 1, 1),
            CubeDim::new_1d(256),
            qr_buf.as_arg(),
            y_buf.as_arg(),
            qr_offset as u32,
            pm as u32,
            j0 as u32,
            lda as u32,
        );
    }

    // 2. Gram matrix G = Y^T * Y (jb x jb) across all SMs:
    //    - f32 uses upper-triangular Split-K vec4 SYRK (2x fewer FLOPs).
    //    - f64 uses Split-K GEMM (since f64 SYRK does not Split-K small jb x jb outputs).
    if core::mem::size_of::<F>() == 4 {
        syrk_submatrix(
            client,
            Uplo::Upper,
            Transpose::Trans,
            jb,
            pm,
            F::new(1.0),
            y_buf,
            0,
            pm,
            F::new(0.0),
            g_buf,
            0,
            jb,
        );
    } else {
        gemm_submatrix(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            jb,
            jb,
            pm,
            F::new(1.0),
            y_buf,
            0,
            pm,
            y_buf,
            0,
            pm,
            F::new(0.0),
            g_buf,
            0,
            jb,
        );
    }

    // 3. Build all 32x32 diagonal blocks of T in parallel + zero strictly lower blocks.
    let num_diag = jb.div_ceil(QR_BLOCK_SIZE) as u32;
    unsafe {
        larft_diag_blocks_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(num_diag, 1, 1),
            CubeDim::new_1d(QR_BLOCK_SIZE as u32),
            g_buf.as_arg(),
            tau_buf.as_arg(),
            t_buf.as_arg(),
            j0 as u32,
            jb as u32,
        );
    }

    // 4. Hierarchical block-WY merge into full jb x jb upper-triangular T.
    if jb > QR_BLOCK_SIZE {
        let b1_len = (jb - QR_BLOCK_SIZE).min(QR_BLOCK_SIZE);
        merge_wy_t_blocks::<F>(
            client,
            g_buf,
            t_buf,
            tmp_buf,
            jb,
            0,
            QR_BLOCK_SIZE,
            QR_BLOCK_SIZE,
            b1_len,
        );
    }
    if jb > 3 * QR_BLOCK_SIZE {
        let b3_len = jb - 3 * QR_BLOCK_SIZE;
        merge_wy_t_blocks::<F>(
            client,
            g_buf,
            t_buf,
            tmp_buf,
            jb,
            2 * QR_BLOCK_SIZE,
            QR_BLOCK_SIZE,
            3 * QR_BLOCK_SIZE,
            b3_len,
        );
    }
    if jb > 2 * QR_BLOCK_SIZE {
        let right_len = jb - 2 * QR_BLOCK_SIZE;
        merge_wy_t_blocks::<F>(
            client,
            g_buf,
            t_buf,
            tmp_buf,
            jb,
            0,
            2 * QR_BLOCK_SIZE,
            2 * QR_BLOCK_SIZE,
            right_len,
        );
    }

    // 5. Apply C <- C - Y * (op(T) * (Y^T * C)) via 3 wide BLAS-3 GEMMs.
    apply_larfb_wide_from_yt::<F>(
        client, t_trans, pm, jb, cn, y_buf, t_buf, c_buf, c_offset, ldc, w_buf, z_buf,
    );
}

/// Apply `k` Householder reflectors stored in column-major submatrix `qr` starting at linear offset
/// `qr_offset` (`m_sub x k`, leading dimension `lda`, implicit unit diagonal) with scalars
/// `tau[0..k]` from the left to the `m_sub x cn` submatrix of `c` starting at `c_base_offset`
/// (`ldc`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ormqr_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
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

    let wide_nb = if core::mem::size_of::<F>() == 4 {
        if cn >= 64 && k >= 256 {
            128
        } else {
            QR_MACRO_NB_F32
        }
    } else {
        QR_MACRO_NB_F64
    };

    let wide_cn_min = if core::mem::size_of::<F>() == 4 {
        32
    } else {
        64
    };

    if cn >= wide_cn_min && k > QR_BLOCK_SIZE {
        let t_scratch = DeviceVec::<F>::uninit(client, wide_nb * wide_nb);
        let g_scratch = DeviceVec::<F>::uninit(client, wide_nb * wide_nb);
        let tmp_scratch = DeviceVec::<F>::uninit(client, wide_nb * wide_nb);
        let y_scratch = DeviceVec::<F>::uninit(client, m_sub * wide_nb);
        let w_scratch = DeviceVec::<F>::uninit(client, wide_nb * cn);
        let z_scratch = DeviceVec::<F>::uninit(client, wide_nb * cn);

        let t_buf = RawBuf::new(t_scratch.handle(), t_scratch.len());
        let g_buf = RawBuf::new(g_scratch.handle(), g_scratch.len());
        let tmp_buf = RawBuf::new(tmp_scratch.handle(), tmp_scratch.len());
        let y_buf = RawBuf::new(y_scratch.handle(), y_scratch.len());
        let w_buf = RawBuf::new(w_scratch.handle(), w_scratch.len());
        let z_buf = RawBuf::new(z_scratch.handle(), z_scratch.len());

        let num_panels = k.div_ceil(wide_nb);
        match trans {
            Transpose::Trans => {
                for p in 0..num_panels {
                    let j0 = p * wide_nb;
                    let jb = wide_nb.min(k - j0);
                    apply_larfb_wide_offset::<F>(
                        client,
                        Transpose::Trans,
                        m_sub,
                        lda,
                        qr_offset,
                        j0,
                        jb,
                        cn,
                        qr_buf,
                        tau_buf,
                        c_buf,
                        c_base_offset + j0,
                        ldc,
                        t_buf,
                        g_buf,
                        tmp_buf,
                        y_buf,
                        w_buf,
                        z_buf,
                    );
                }
            }
            Transpose::NoTrans => {
                for p in (0..num_panels).rev() {
                    let j0 = p * wide_nb;
                    let jb = wide_nb.min(k - j0);
                    apply_larfb_wide_offset::<F>(
                        client,
                        Transpose::NoTrans,
                        m_sub,
                        lda,
                        qr_offset,
                        j0,
                        jb,
                        cn,
                        qr_buf,
                        tau_buf,
                        c_buf,
                        c_base_offset + j0,
                        ldc,
                        t_buf,
                        g_buf,
                        tmp_buf,
                        y_buf,
                        w_buf,
                        z_buf,
                    );
                }
            }
        }
        return;
    }

    let (use_plane_raw, num_warps) = plane_reduce_params(client);
    let use_plane = use_plane_raw && num_warps == 8;
    let t_scratch = DeviceVec::<F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let g_scratch = DeviceVec::<F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let y_scratch = DeviceVec::<F>::uninit(client, m_sub * QR_BLOCK_SIZE);
    let z_scratch = DeviceVec::<F>::uninit(client, QR_BLOCK_SIZE * cn);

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
                apply_larfb_offset::<F>(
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
                apply_larfb_offset::<F>(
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

/// Computes an in-place blocked Householder QR factorization `A = Q R` with zero host
/// synchronization.
///
/// Uses a two-level blocked schedule (outer macro-panel `NB = 64`, micro-panel `ib = 32`)
/// aggregating reflectors into compact WY blocks `Q_panel = I - Y T Yᵀ` for BLAS-3 trailing
/// updates, and automatically switches to Multi-CTA Tall-Skinny QR with Householder
/// Reconstruction (Ballard et al., 2014) for tall panels (`m - j0 >= 1024` in `f64`,
/// `m - j0 >= 1536` in `f32`) to saturate GPU multiprocessors during panel factorization.
///
/// On return, `a` (`m × n`) is overwritten in place:
/// - The upper triangle (`row <= col`) holds the `m × n` upper-trapezoidal factor `R`.
/// - The strictly lower triangle (`row > col`, `col < min(m, n)`) holds the essential
///   Householder reflector vectors `v_j` (implicit unit diagonal `v_j[j] = 1`).
/// - The returned vector `tau` of length `k = min(m, n)` holds the scalars `τ_j` defining
///   `H_j = I - τ_j v_j v_jᵀ` with `Q = H_0 H_1 ⋯ H_{k-1}`.
///
/// The resulting `(a, tau)` pair is directly compatible with [`ormqr`] and [`ormqr_vec`].
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to allocate scratch buffers and launch kernels.
/// - `a`: Dense `m × n` column-major matrix on device; overwritten in place with `R` and the
///   essential Householder reflectors.
///
/// # Returns
///
/// A [`DeviceVec`] `tau` of length `min(m, n)` holding the Householder reflector scalars.
/// If `min(m, n) == 0`, returns an empty vector without modifying `a`.
///
/// # Errors
///
/// Returns `Ok(tau)` for any valid `m × n` [`DenseMatrix`] (including rectangular and empty
/// matrices); this routine currently does not return an error variant.
///
/// # References
///
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), Section 5.2.
///   Johns Hopkins University Press.
/// - Schreiber, R., & Van Loan, C. (1989). A storage-efficient WY representation for
///   products of Householder transformations. *SIAM J. Sci. Stat. Comput.*, 10(1), 53–57.
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), routine `xGEQRF`. SIAM.
/// - Ballard, G., Demmel, J., Grigori, L., Jacquelin, M., Nguyen, H. D., & Solomonik, E.
///   (2014). Reconstructing Householder vectors from Tall-Skinny QR. *Proc. IEEE IPDPS / SC*.
pub fn geqrf<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &mut DenseMatrix<F>,
) -> Result<DeviceVec<F>> {
    crate::context::require_float_support::<F>(client, "geqrf")?;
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
    let use_plane32 = use_plane && num_warps == 8;
    let (panel_threads, panel_warps) = if core::mem::size_of::<F>() == 4 && use_plane32 && m >= 512
    {
        (512u32, 16usize)
    } else {
        (REDUCE_BLOCK_SIZE, num_warps)
    };
    let sred_len = if use_plane32 { 1usize } else { 256usize };

    let macro_nb = if core::mem::size_of::<F>() == 4 {
        QR_MACRO_NB_F32
    } else {
        QR_MACRO_NB_F64
    };
    let tsqr_min_m = if core::mem::size_of::<F>() == 4 {
        TSQR_MIN_M_F32
    } else {
        TSQR_MIN_M_F64
    };
    let use_two_level = k > QR_BLOCK_SIZE && n > QR_BLOCK_SIZE;
    let nb = if use_two_level {
        macro_nb
    } else {
        QR_BLOCK_SIZE
    };

    // Pre-allocate reusable compact WY scratch buffers.
    let trailing_max = n.saturating_sub(QR_BLOCK_SIZE).max(1);
    let t_macro_scratch = DeviceVec::<F>::uninit(client, nb * nb);
    let t_sub_scratch = DeviceVec::<F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let g_sub_scratch = DeviceVec::<F>::uninit(client, nb * QR_BLOCK_SIZE);
    let tmp_sub_scratch = DeviceVec::<F>::uninit(client, nb * QR_BLOCK_SIZE);
    let y_macro_scratch = DeviceVec::<F>::uninit(client, m * nb);
    let w_scratch = DeviceVec::<F>::uninit(client, nb * trailing_max);
    let z_scratch = DeviceVec::<F>::uninit(client, nb * trailing_max);

    let t_macro_buf = RawBuf::new(t_macro_scratch.handle(), t_macro_scratch.len());
    let t_sub_buf = RawBuf::new(t_sub_scratch.handle(), t_sub_scratch.len());
    let g_sub_buf = RawBuf::new(g_sub_scratch.handle(), g_sub_scratch.len());
    let tmp_sub_buf = RawBuf::new(tmp_sub_scratch.handle(), tmp_sub_scratch.len());
    let y_macro_buf = RawBuf::new(y_macro_scratch.handle(), y_macro_scratch.len());
    let w_buf = RawBuf::new(w_scratch.handle(), w_scratch.len());
    let z_buf = RawBuf::new(z_scratch.handle(), z_scratch.len());

    // Pre-allocate reusable L2-resident scratch for Multi-CTA TSQR + Householder Reconstruction.
    let tsqr_scratch = if m >= tsqr_min_m {
        let q_work_len = (m | 1) * QR_BLOCK_SIZE;
        let max_nr = TSQR_MAX_BLOCKS * QR_BLOCK_SIZE;
        let max_r_ld = max_nr | 1;
        let q_work = DeviceVec::<F>::uninit(client, q_work_len);
        let r_stack = DeviceVec::<F>::uninit(client, max_r_ld * QR_BLOCK_SIZE);
        let q_tree = DeviceVec::<F>::uninit(client, max_r_ld * QR_BLOCK_SIZE);
        let r_final = DeviceVec::<F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
        let u_buf = DeviceVec::<F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
        let tau_local = DeviceVec::<F>::uninit(client, max_nr);
        Some((q_work, r_stack, q_tree, r_final, u_buf, tau_local))
    } else {
        None
    };

    let y2_chunk_h = if core::mem::size_of::<F>() == 4 {
        64usize
    } else {
        32usize
    };
    let one = F::new(1.0);
    let zero = F::new(0.0);
    let neg_one = F::new(-1.0);

    let mut j0 = 0usize;
    while j0 < k {
        let jb_macro = nb.min(k - j0);
        let pm_macro = m - j0;
        let trailing_cols = n - (j0 + jb_macro);
        let need_macro_t = trailing_cols > 0 && jb_macro > QR_BLOCK_SIZE;

        // 1. Factor macro-panel A[j0..m, j0..j0+jb_macro] in ib=32 micro-panels.
        let mut c0 = 0usize;
        while c0 < jb_macro {
            let cb = QR_BLOCK_SIZE.min(jb_macro - c0);
            let col_q = j0 + c0;
            let pm = m - col_q;
            let rem_p = jb_macro - (c0 + cb);
            let need_yt = rem_p > 0 || trailing_cols > 0;

            if let Some((
                ref q_work,
                ref r_stack,
                ref q_tree,
                ref r_final,
                ref u_buf,
                ref tau_local,
            )) = tsqr_scratch
                && pm >= tsqr_min_m
            {
                // Multi-CTA TSQR + Householder Reconstruction across SMs.
                // Minimizing total sequential work (pm / P + P * cb) gives P* = sqrt(pm / cb).
                let num_blocks = ((pm as f64 / QR_BLOCK_SIZE as f64).sqrt().round() as usize)
                    .clamp(2, TSQR_MAX_BLOCKS);
                let q_ld = pm | 1;
                let n_r = num_blocks * cb;
                let r_ld = n_r | 1;
                let q_work_buf = RawBuf::new(q_work.handle(), q_work.len());
                let r_stack_buf = RawBuf::new(r_stack.handle(), r_stack.len());
                let q_tree_buf = RawBuf::new(q_tree.handle(), q_tree.len());
                let r_final_buf = RawBuf::new(r_final.handle(), r_final.len());
                let u_raw = RawBuf::new(u_buf.handle(), u_buf.len());
                let tau_local_buf = RawBuf::new(tau_local.handle(), tau_local.len());

                unsafe {
                    tsqr_local_qr_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(num_blocks as u32, 1, 1),
                        CubeDim::new_1d(TSQR_THREADS as u32),
                        a_buf.as_arg(),
                        q_work_buf.as_arg(),
                        r_stack_buf.as_arg(),
                        tau_local_buf.as_arg(),
                        pm as u32,
                        lda as u32,
                        col_q as u32,
                        cb as u32,
                        num_blocks as u32,
                        q_ld as u32,
                        r_ld as u32,
                        use_plane,
                        num_warps,
                    );
                    tsqr_reduce_qr_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(TSQR_THREADS as u32),
                        r_stack_buf.as_arg(),
                        q_tree_buf.as_arg(),
                        r_final_buf.as_arg(),
                        n_r as u32,
                        r_ld as u32,
                        cb as u32,
                        use_plane,
                        num_warps,
                    );
                    tsqr_apply_q_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(num_blocks as u32, 1, 1),
                        CubeDim::new_2d(32, 8),
                        q_work_buf.as_arg(),
                        tau_local_buf.as_arg(),
                        q_tree_buf.as_arg(),
                        y_macro_buf.as_arg(),
                        pm as u32,
                        cb as u32,
                        num_blocks as u32,
                        q_ld as u32,
                        r_ld as u32,
                        c0 as u32,
                        pm_macro as u32,
                        use_plane32,
                        sred_len,
                    );
                    tsqr_reconstruct_top_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(QR_BLOCK_SIZE as u32),
                        a_buf.as_arg(),
                        y_macro_buf.as_arg(),
                        r_final_buf.as_arg(),
                        tau_buf.as_arg(),
                        t_sub_buf.as_arg(),
                        u_raw.as_arg(),
                        lda as u32,
                        col_q as u32,
                        cb as u32,
                        c0 as u32,
                        pm_macro as u32,
                    );
                }
                let y2_rows = pm - cb;
                if y2_rows > 0 {
                    let y2_blocks = y2_rows.div_ceil(y2_chunk_h) as u32;
                    unsafe {
                        tsqr_trsm_y2_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(y2_blocks, 1, 1),
                            CubeDim::new_1d(y2_chunk_h as u32),
                            a_buf.as_arg(),
                            y_macro_buf.as_arg(),
                            u_raw.as_arg(),
                            pm as u32,
                            lda as u32,
                            col_q as u32,
                            cb as u32,
                            c0 as u32,
                            pm_macro as u32,
                            y2_chunk_h,
                        );
                    }
                }
            } else {
                // Single-CTA L1/SMEM panel QR for shorter bottom-right panels (`pm < 512`).
                let sv_cap = if pm <= QR_SV_CAP { QR_SV_CAP } else { 1usize };
                unsafe {
                    geqrf_panel_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(panel_threads),
                        a_buf.as_arg(),
                        tau_buf.as_arg(),
                        m as u32,
                        lda as u32,
                        col_q as u32,
                        cb as u32,
                        sv_cap,
                        panel_threads as usize,
                        use_plane,
                        panel_warps,
                        true,
                    );
                }
                if need_yt {
                    unsafe {
                        extract_y_and_gram_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(cb as u32, 1, 1),
                            CubeDim::new_2d(32, 8),
                            a_buf.as_arg(),
                            y_macro_buf.as_arg(),
                            g_sub_buf.as_arg(),
                            0u32,
                            pm as u32,
                            cb as u32,
                            col_q as u32,
                            lda as u32,
                            c0 as u32,
                            pm_macro as u32,
                            use_plane32,
                            sred_len,
                        );
                        larft_from_gram_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(1, 1, 1),
                            CubeDim::new_1d(QR_BLOCK_SIZE as u32),
                            g_sub_buf.as_arg(),
                            tau_buf.as_arg(),
                            t_sub_buf.as_arg(),
                            col_q as u32,
                            cb as u32,
                        );
                    }
                }
            }

            // 1b. Update remaining intra-macro-panel columns with fused single-launch larfb_zt.
            if rem_p > 0 {
                apply_larfb_from_yt::<F>(
                    client,
                    Transpose::Trans,
                    pm,
                    cb,
                    rem_p,
                    QR_BLOCK_SIZE,
                    use_plane32,
                    y_macro_buf,
                    c0 + c0 * pm_macro,
                    pm_macro,
                    t_sub_buf,
                    a_buf,
                    col_q + (col_q + cb) * lda,
                    lda,
                    z_buf,
                );
            }

            // 1c. Aggregate T_sub (cb x cb) into macro-panel T_macro (jb_macro x jb_macro).
            if need_macro_t {
                unsafe {
                    copy_t_sub_to_macro_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(256),
                        t_sub_buf.as_arg(),
                        t_macro_buf.as_arg(),
                        c0 as u32,
                        cb as u32,
                        jb_macro as u32,
                    );
                }
                if c0 > 0 {
                    // G_01 = Y_macro[c0..pm_macro, 0..c0]^T * Y_macro[c0..pm_macro, c0..c0+cb]
                    gemm_submatrix(
                        client,
                        Transpose::Trans,
                        Transpose::NoTrans,
                        c0,
                        cb,
                        pm,
                        one,
                        y_macro_buf,
                        c0,
                        pm_macro,
                        y_macro_buf,
                        c0 + c0 * pm_macro,
                        pm_macro,
                        zero,
                        g_sub_buf,
                        0,
                        c0,
                    );
                    // tmp = G_01 * T_sub
                    gemm_submatrix(
                        client,
                        Transpose::NoTrans,
                        Transpose::NoTrans,
                        c0,
                        cb,
                        cb,
                        one,
                        g_sub_buf,
                        0,
                        c0,
                        t_sub_buf,
                        0,
                        cb,
                        zero,
                        tmp_sub_buf,
                        0,
                        c0,
                    );
                    // T_macro[0..c0, c0..c0+cb] = -T_macro[0..c0, 0..c0] * tmp
                    gemm_submatrix(
                        client,
                        Transpose::NoTrans,
                        Transpose::NoTrans,
                        c0,
                        cb,
                        c0,
                        neg_one,
                        t_macro_buf,
                        0,
                        jb_macro,
                        tmp_sub_buf,
                        0,
                        c0,
                        zero,
                        t_macro_buf,
                        c0 * jb_macro,
                        jb_macro,
                    );
                }
            }

            c0 += cb;
        }

        // 2. Wide trailing update A[j0..m, j0+jb_macro..n] <- Q_macro^T * A[j0..m, j0+jb_macro..n].
        if trailing_cols > 0 {
            if need_macro_t {
                apply_larfb_wide_from_yt::<F>(
                    client,
                    Transpose::Trans,
                    pm_macro,
                    jb_macro,
                    trailing_cols,
                    y_macro_buf,
                    t_macro_buf,
                    a_buf,
                    j0 + (j0 + jb_macro) * lda,
                    lda,
                    w_buf,
                    z_buf,
                );
            } else {
                apply_larfb_from_yt::<F>(
                    client,
                    Transpose::Trans,
                    pm_macro,
                    jb_macro,
                    trailing_cols,
                    QR_BLOCK_SIZE,
                    use_plane32,
                    y_macro_buf,
                    0,
                    pm_macro,
                    t_sub_buf,
                    a_buf,
                    j0 + (j0 + jb_macro) * lda,
                    lda,
                    z_buf,
                );
            }
        }

        j0 += jb_macro;
    }

    Ok(tau)
}

/// Applies the orthogonal matrix `Q` or its transpose `Qᵀ` from the left to a dense
/// matrix `C`: `C ← op(Q) C`.
///
/// Reconstructs and applies the product of Householder reflectors `Q = H_0 H_1 ⋯ H_{k-1}`
/// (or `Qᵀ = H_{k-1} ⋯ H_1 H_0`) stored in compact form by [`geqrf`] or [`crate::geqp3`],
/// using blocked compact WY transformations (`I - Y T Yᵀ`) and BLAS-3 updates without
/// explicitly forming `Q`.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to allocate scratch buffers and launch kernels.
/// - `trans`: Operation to apply: [`Transpose::NoTrans`] applies `Q`, while
///   [`Transpose::Trans`] applies `Qᵀ`.
/// - `qr`: Dense `m × n` column-major matrix whose strictly lower triangle holds the
///   essential Householder reflector vectors produced by [`geqrf`] (or [`crate::geqp3`]).
/// - `tau`: Device vector of length `k = min(m, n)` containing the Householder reflector
///   scalars corresponding to `qr`.
/// - `c`: Dense `m × p` column-major target matrix on device; overwritten in place with
///   `op(Q) C`.
///
/// # Returns
///
/// `Ok(())` on success. If `min(m, n) == 0` or `c.ncols() == 0`, returns immediately without
/// modifying `c`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `tau.len() != min(qr.nrows(), qr.ncols())`
///   or `c.nrows() != qr.nrows()`.
///
/// # References
///
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), Section 5.1.6.
///   Johns Hopkins University Press.
/// - Schreiber, R., & Van Loan, C. (1989). A storage-efficient WY representation for
///   products of Householder transformations. *SIAM J. Sci. Stat. Comput.*, 10(1), 53–57.
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), routine `xORMQR`. SIAM.
pub fn ormqr<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans: Transpose,
    qr: &DenseMatrix<F>,
    tau: &DeviceVec<F>,
    c: &mut DenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "ormqr")?;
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

    ormqr_submatrix::<F>(
        client,
        trans,
        m,
        k,
        cn,
        qr.raw_buf(),
        0,
        qr.ld(),
        RawBuf::new(tau.handle(), tau.len()),
        c.raw_buf(),
        0,
        c.ld(),
    );

    Ok(())
}

/// Applies the orthogonal matrix `Q` or its transpose `Qᵀ` to a single device vector `x`:
/// `x ← op(Q) x`.
///
/// Reconstructs and applies panels of Householder reflectors stored in compact form by
/// [`geqrf`] or [`crate::geqp3`] using the compact WY block representation (`I - Y T Yᵀ`)
/// specialized for a single column vector without explicitly forming `Q`.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to allocate scratch buffers and launch kernels.
/// - `trans`: Operation to apply: [`Transpose::NoTrans`] applies `Q`, while
///   [`Transpose::Trans`] applies `Qᵀ`.
/// - `qr`: Dense `m × n` column-major matrix whose strictly lower triangle holds the
///   essential Householder reflector vectors produced by [`geqrf`] (or [`crate::geqp3`]).
/// - `tau`: Device vector of length `k = min(m, n)` containing the Householder reflector
///   scalars corresponding to `qr`.
/// - `x`: Device vector of length `m`; overwritten in place with `op(Q) x`.
///
/// # Returns
///
/// `Ok(())` on success. If `min(m, n) == 0`, returns immediately without modifying `x`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `tau.len() != min(qr.nrows(), qr.ncols())`
///   or `x.len() != qr.nrows()`.
///
/// # References
///
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), Section 5.1.6.
///   Johns Hopkins University Press.
/// - Schreiber, R., & Van Loan, C. (1989). A storage-efficient WY representation for
///   products of Householder transformations. *SIAM J. Sci. Stat. Comput.*, 10(1), 53–57.
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), routine `xORMQR`. SIAM.
pub fn ormqr_vec<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans: Transpose,
    qr: &DenseMatrix<F>,
    tau: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "ormqr_vec")?;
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
    let (use_plane_raw, num_warps) = plane_reduce_params(client);
    let use_plane = use_plane_raw && num_warps == 8;

    let t_scratch = DeviceVec::<F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let g_scratch = DeviceVec::<F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let y_scratch = DeviceVec::<F>::uninit(client, m * QR_BLOCK_SIZE);
    let z_scratch = DeviceVec::<F>::uninit(client, QR_BLOCK_SIZE);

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
                apply_larfb::<F>(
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
                apply_larfb::<F>(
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

/// Solves the full-column-rank linear or overdetermined least-squares problem
/// `min_x ||A x - b||_2` via Householder QR factorization, without mutating `a` or `b`.
///
/// Requires `m >= n` (where `A` is `m × n`). Internally clones `a` and `b` on device,
/// computes `A = Q R` via [`geqrf`], forms `c = Qᵀ b` via [`ormqr_vec`], and solves the
/// `n × n` upper-triangular system `R[0..n, 0..n] x = c[0..n]` by back-substitution.
/// For rank-deficient or underdetermined (`m < n`) problems, use [`crate::qr_pivoted_solve`].
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to allocate workspace and launch kernels.
/// - `a`: Dense `m × n` column-major coefficient matrix on device (`m >= n`, not modified).
/// - `b`: Device right-hand-side vector of length `m` (not modified).
///
/// # Returns
///
/// A [`DeviceVec`] of length `n` containing the least-squares solution `x`. If `n == 0`,
/// returns an empty vector.
///
/// # Errors
///
/// - [`LibreSparseError::InvalidConfig`] if `a.nrows() < a.ncols()` (`m < n`).
/// - [`LibreSparseError::DimensionMismatch`] if `b.len() != a.nrows()`.
///
/// # References
///
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), Section 5.3.3.
///   Johns Hopkins University Press.
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), routine `xGELS`. SIAM.
pub fn qr_solve<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DeviceVec<F>,
) -> Result<DeviceVec<F>> {
    crate::context::require_float_support::<F>(client, "qr_solve")?;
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
    trsv_submatrix::<F>(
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
            copy_prefix_vec_kernel::launch_unchecked::<F>(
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

/// Solves the multi-right-hand-side full-column-rank linear or overdetermined least-squares
/// problem `min_X ||A X - B||_F` via Householder QR factorization, without mutating `a` or `b`.
///
/// Requires `m >= n` (where `A` is `m × n`). Internally clones `a` and `b` on device,
/// computes `A = Q R` via [`geqrf`], forms `C = Qᵀ B` via [`ormqr`], and solves the
/// `n × n` upper-triangular system `R[0..n, 0..n] X = C[0..n, 0..nrhs]` via BLAS-3 `TRSM`.
/// For rank-deficient or underdetermined (`m < n`) problems, use [`crate::qr_pivoted_solve_mat`].
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to allocate workspace and launch kernels.
/// - `a`: Dense `m × n` column-major coefficient matrix on device (`m >= n`, not modified).
/// - `b`: Dense `m × nrhs` column-major right-hand-side matrix on device (not modified).
///
/// # Returns
///
/// A [`DenseMatrix`] of shape `n × nrhs` containing the least-squares solution matrix `X`.
/// If `n == 0` or `nrhs == 0`, returns an `n × nrhs` zero matrix.
///
/// # Errors
///
/// - [`LibreSparseError::InvalidConfig`] if `a.nrows() < a.ncols()` (`m < n`).
/// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != a.nrows()`.
///
/// # References
///
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), Section 5.3.3.
///   Johns Hopkins University Press.
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), routine `xGELS`. SIAM.
pub fn qr_solve_mat<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DenseMatrix<F>,
) -> Result<DenseMatrix<F>> {
    crate::context::require_float_support::<F>(client, "qr_solve_mat")?;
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
            copy_top_rows_mat_kernel::launch_unchecked::<F>(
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
