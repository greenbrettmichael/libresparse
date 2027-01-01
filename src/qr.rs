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
const TSQR_MIN_M_F64: usize = 1025;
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

/// One-warp-per-column register-resident Householder QR factorization for an `h x jb` panel
/// (`jb <= 32`, `h <= r_per_lane * 32`, `CubeDim::new_2d(32, 32)` = 1024 threads).
///
/// Warp `w` owns column `w` directly in `reg[0..r_per_lane]` (zero column gather/scatter, zero
/// extra `col_v` registers), and lane `l` owns rows `r = l + i * 32`. Double-buffering `sv`
/// cuts synchronization to **1 `sync_cube()` per column** with all remaining columns updated in a
/// single parallel pass per step.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn qr_panel_reg_factor<F: Float>(
    reg: &Sequence<RuntimeCell<F>>,
    sv: &mut Shared<[F]>,
    s_tau: &mut Shared<[F]>,
    h: usize,
    jb: usize,
    #[comptime] r_per_lane: usize,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let max_h = comptime!(r_per_lane * 32usize);

    let mut c = 0usize;
    while c < jb {
        let buf_off = (c & 1) * max_h;

        if warp == c {
            let v0 = reg.index(0usize).read();
            let alpha = plane_shuffle(v0, c as u32);
            let mut max_v = select(lane >= c && lane < h, F::abs(v0), F::new(0.0_f32));
            let mut raw_sq = select(lane > c && lane < h, v0 * v0, F::new(0.0_f32));
            #[unroll]
            for i in 1..r_per_lane {
                let r = lane + i * 32;
                let val = reg.index(i).read();
                let valid = r < h;
                max_v = F::max(max_v, select(valid, F::abs(val), F::new(0.0_f32)));
                raw_sq += select(valid, val * val, F::new(0.0_f32));
            }

            let blk_max = plane_max(max_v);
            let blk_raw_sq = plane_sum(raw_sq);

            let mut tau_c = F::new(0.0_f32);
            let mut v_scale = F::new(0.0_f32);
            let mut beta = alpha;

            if blk_max != F::new(0.0_f32) {
                if blk_max >= F::new(1e-12_f32) && blk_max <= F::new(1e12_f32) {
                    if blk_raw_sq != F::new(0.0_f32) {
                        let norm = F::sqrt(alpha * alpha + blk_raw_sq);
                        beta = select(alpha >= F::new(0.0_f32), F::new(0.0_f32) - norm, norm);
                        tau_c = (beta - alpha) / beta;
                        v_scale = F::new(1.0_f32) / (alpha - beta);
                    }
                } else {
                    let inv_scale = F::new(1.0_f32) / blk_max;
                    let s0 = v0 * inv_scale;
                    let mut scaled_sq = select(lane > c && lane < h, s0 * s0, F::new(0.0_f32));
                    #[unroll]
                    for i in 1..r_per_lane {
                        let r = lane + i * 32;
                        let s = reg.index(i).read() * inv_scale;
                        scaled_sq += select(r < h, s * s, F::new(0.0_f32));
                    }
                    let blk_sq = plane_sum(scaled_sq);
                    if blk_sq != F::new(0.0_f32) {
                        let alpha_s = alpha * inv_scale;
                        let norm = blk_max * F::sqrt(alpha_s * alpha_s + blk_sq);
                        beta = select(alpha >= F::new(0.0_f32), F::new(0.0_f32) - norm, norm);
                        tau_c = (beta - alpha) / beta;
                        v_scale = F::new(1.0_f32) / (alpha - beta);
                    }
                }
            }

            if lane == 0 {
                s_tau[c] = tau_c;
            }

            if tau_c != F::new(0.0_f32) {
                let scaled0 = v0 * v_scale;
                let nv0 = select(lane == c, beta, select(lane > c && lane < h, scaled0, v0));
                reg.index(0usize).store(nv0);
                if lane > c && lane < h {
                    sv[buf_off + lane] = scaled0;
                }
                #[unroll]
                for i in 1..r_per_lane {
                    let r = lane + i * 32;
                    let scaled = reg.index(i).read() * v_scale;
                    reg.index(i).store(scaled);
                    if r < h {
                        sv[buf_off + r] = scaled;
                    }
                }
            }
        }

        sync_cube();

        let tau_c = s_tau[c];
        if tau_c != F::new(0.0_f32) && warp > c && warp < jb {
            let v0 = reg.index(0usize).read();
            let top = plane_shuffle(v0, c as u32);
            let mut acc = select(
                lane > c && lane < h,
                sv[buf_off + lane] * v0,
                F::new(0.0_f32),
            );
            #[unroll]
            for i in 1..r_per_lane {
                let r = lane + i * 32;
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
                    fma(F::new(0.0_f32) - factor, sv[buf_off + lane], v0),
                    v0,
                ),
            );
            reg.index(0usize).store(new_v0);
            #[unroll]
            for i in 1..r_per_lane {
                let r = lane + i * 32;
                if r < h {
                    let cur = reg.index(i).read();
                    reg.index(i)
                        .store(fma(F::new(0.0_f32) - factor, sv[buf_off + r], cur));
                }
            }
        }

        c += 1;
    }
}

/// Fused single-CTA 1-warp-per-column register-resident Householder panel factorization +
/// `Y_macro` extraction + `T_sub` compact-WY factor computation for `pm <= r_per_lane * 32`
/// (`<= 1024` in `f32`, `<= 512` in `f64`) and `jb <= 32`. Launches `CubeDim::new_2d(32, 32)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn geqrf_panel_fused_reg_kernel<F: Float>(
    a: &mut [F],
    tau: &mut [F],
    y_out: &mut [F],
    t_sub_out: &mut [F],
    m_u32: u32,
    lda_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
    y_row_off_u32: u32,
    y_ld_u32: u32,
    need_yt_u32: u32,
    #[comptime] r_per_lane: usize,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32 + lane;
    let max_h = comptime!(r_per_lane * 32usize);

    let m = m_u32 as usize;
    let lda = lda_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;
    let pm = m - j0;
    let y_row_off = y_row_off_u32 as usize;
    let y_ld = y_ld_u32 as usize;
    let need_yt = need_yt_u32 != 0u32;

    let mut sv = Shared::<[F]>::new_slice(comptime!(2usize * max_h));
    let mut s_tau = Shared::<[F]>::new_slice(QR_BLOCK_SIZE);
    let mut s_g = Shared::<[F]>::new_slice(QR_BLOCK_SIZE * QR_SMEM_STRIDE);
    let mut s_t = Shared::<[F]>::new_slice(QR_BLOCK_SIZE * QR_SMEM_STRIDE);

    // 1. Coalesced load of A[j0..m, j0..j0+jb] into 1-warp-per-column registers.
    let col_base = (j0 + warp) * lda;
    let mut reg = Sequence::<RuntimeCell<F>>::new();
    #[unroll]
    for i in 0..r_per_lane {
        let r = lane + i * 32;
        let val = if warp < jb && r < pm {
            a[col_base + j0 + r]
        } else {
            F::new(0.0_f32)
        };
        reg.push(RuntimeCell::new(val));
    }

    // 2. Register-resident 1-barrier/column Householder QR.
    qr_panel_reg_factor::<F>(&reg, &mut sv, &mut s_tau, pm, jb, r_per_lane);

    // 3. Coalesced store of A and tau, plus Y_macro if requested.
    if tid < jb {
        tau[j0 + tid] = s_tau[tid];
    }
    if need_yt && y_row_off > 0 {
        let total_z = y_row_off * jb;
        let mut zi = tid;
        while zi < total_z {
            let r = zi % y_row_off;
            let c = zi / y_row_off;
            y_out[(y_row_off + c) * y_ld + r] = F::new(0.0_f32);
            zi += 1024;
        }
    }

    if warp < jb {
        let y_col_base = (y_row_off + warp) * y_ld + y_row_off;
        #[unroll]
        for i in 0..r_per_lane {
            let r = lane + i * 32;
            if r < pm {
                let val = reg.index(i).read();
                a[col_base + j0 + r] = val;
                if need_yt {
                    let yv = if comptime!(i == 0) {
                        select(
                            lane < warp,
                            F::new(0.0_f32),
                            select(lane == warp, F::new(1.0_f32), val),
                        )
                    } else {
                        val
                    };
                    y_out[y_col_base + r] = yv;
                    reg.index(i).store(yv);
                }
            }
        }
    }

    // 4. Inline strictly-upper Gram G = Y^T Y and compact WY factor T_sub (zero global reads).
    if need_yt {
        sync_cube();

        let mut c = 1usize;
        while c < jb {
            let buf_off = (c & 1) * max_h;
            if warp == c {
                #[unroll]
                for i in 0..r_per_lane {
                    let r = lane + i * 32;
                    if r < pm {
                        sv[buf_off + r] = reg.index(i).read();
                    }
                }
            }
            sync_cube();

            if warp < c {
                let v0 = reg.index(0usize).read();
                let mut acc = select(
                    lane >= c && lane < pm,
                    v0 * sv[buf_off + lane],
                    F::new(0.0_f32),
                );
                #[unroll]
                for i in 1..r_per_lane {
                    let r = lane + i * 32;
                    if r < pm {
                        acc = fma(reg.index(i).read(), sv[buf_off + r], acc);
                    }
                }
                let dot = plane_sum(acc);
                if lane == 0 {
                    s_g[c * QR_SMEM_STRIDE + warp] = dot;
                }
            }
            c += 1;
        }
        sync_cube();

        // Warp 0 builds upper-triangular T_sub: lane `tid` owns row `tid` independently (0 syncs).
        if warp == 0 && lane < jb {
            let mut cz = 0usize;
            while cz < lane {
                t_sub_out[lane + cz * jb] = F::new(0.0_f32);
                cz += 1;
            }
            let mut ct = lane;
            while ct < jb {
                let tc = s_tau[ct];
                let val = if tc == F::new(0.0_f32) {
                    F::new(0.0_f32)
                } else if ct == lane {
                    tc
                } else {
                    let mut acc = F::new(0.0_f32);
                    let mut q = lane;
                    while q < ct {
                        acc = fma(
                            s_t[q * QR_SMEM_STRIDE + lane],
                            s_g[ct * QR_SMEM_STRIDE + q],
                            acc,
                        );
                        q += 1;
                    }
                    (F::new(0.0_f32) - tc) * acc
                };
                s_t[ct * QR_SMEM_STRIDE + lane] = val;
                t_sub_out[lane + ct * jb] = val;
                ct += 1;
            }
        }
    }
}

/// Stage 1 (1-warp-per-column register-resident fast path) of Multi-CTA TSQR for
/// `h <= r_per_lane * 32` (`<= 256`). Launches `CubeDim::new_2d(32, 32)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn tsqr_local_qr_reg_kernel<F: Float>(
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
    #[comptime] r_per_lane: usize,
) {
    let b = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32 + lane;
    let max_h = comptime!(r_per_lane * 32usize);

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

    let mut sv = Shared::<[F]>::new_slice(comptime!(2usize * max_h));
    let mut s_tau = Shared::<[F]>::new_slice(QR_BLOCK_SIZE);

    let col_base = (j0 + warp) * lda + j0 + r_begin;
    let mut reg = Sequence::<RuntimeCell<F>>::new();
    #[unroll]
    for i in 0..r_per_lane {
        let r = lane + i * 32;
        let val = if warp < jb && r < h {
            a[col_base + r]
        } else {
            F::new(0.0_f32)
        };
        reg.push(RuntimeCell::new(val));
    }

    qr_panel_reg_factor::<F>(&reg, &mut sv, &mut s_tau, h, jb, r_per_lane);

    if tid < jb {
        tau_local[b * jb + tid] = s_tau[tid];
    }

    if warp < jb {
        let q_col_base = warp * q_ld + r_begin;
        let r_col_base = warp * r_ld + b * jb;
        let v0 = reg.index(0usize).read();
        if lane < jb {
            r_stack[r_col_base + lane] = select(lane <= warp, v0, F::new(0.0_f32));
        }
        if lane < h {
            q_work[q_col_base + lane] = v0;
        }
        #[unroll]
        for i in 1..r_per_lane {
            let r = lane + i * 32;
            if r < h {
                q_work[q_col_base + r] = reg.index(i).read();
            }
        }
    }
}

/// Stage 2 (1-warp-per-column register-resident fast path) of Multi-CTA TSQR for
/// `n_r <= r_per_lane * 32` (`<= 512`): both forward QR of `r_stack` and backward `Q_tree`
/// formation execute 100% in 1-warp-per-column registers (`CubeDim::new_2d(32, 32)`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn tsqr_reduce_qr_reg_kernel<F: Float>(
    r_stack: &mut [F],
    q_tree: &mut [F],
    r_final: &mut [F],
    n_r_u32: u32,
    r_ld_u32: u32,
    jb_u32: u32,
    #[comptime] r_per_lane: usize,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32 + lane;
    let max_h = comptime!(r_per_lane * 32usize);

    let n_r = n_r_u32 as usize;
    let r_ld = r_ld_u32 as usize;
    let jb = jb_u32 as usize;

    let mut sv = Shared::<[F]>::new_slice(comptime!(2usize * max_h));
    let mut s_tau = Shared::<[F]>::new_slice(QR_BLOCK_SIZE);

    // 1. Load r_stack[0..n_r, 0..jb] into 1-warp-per-column registers and run forward QR.
    let col_base = warp * r_ld;
    let mut reg = Sequence::<RuntimeCell<F>>::new();
    #[unroll]
    for i in 0..r_per_lane {
        let r = lane + i * 32;
        let val = if warp < jb && r < n_r {
            r_stack[col_base + r]
        } else {
            F::new(0.0_f32)
        };
        reg.push(RuntimeCell::new(val));
    }

    qr_panel_reg_factor::<F>(&reg, &mut sv, &mut s_tau, n_r, jb, r_per_lane);

    // 2. Emit upper-triangular R into r_final, write reflectors to L1-cached r_stack, and reset
    //    `reg` to [I_jb; 0] in the same pass.
    if warp < jb {
        let v0 = reg.index(0usize).read();
        if lane < jb {
            r_final[lane + warp * jb] = select(lane <= warp, v0, F::new(0.0_f32));
        }
        if lane > warp && lane < n_r {
            r_stack[col_base + lane] = v0;
        }
        reg.index(0usize)
            .store(select(lane == warp, F::new(1.0_f32), F::new(0.0_f32)));
        #[unroll]
        for i in 1..r_per_lane {
            let r = lane + i * 32;
            if r < n_r {
                r_stack[col_base + r] = reg.index(i).read();
            }
            reg.index(i).store(F::new(0.0_f32));
        }
    }
    sync_cube();

    // 3. Backward Q_tree formation: apply H_{jb-1} .. H_0 in registers (1 sync_cube / column).
    let mut buf_flip = 0usize;
    let mut back = jb;
    while back > 0 {
        back -= 1;
        let tau_c = s_tau[back];
        if tau_c != F::new(0.0_f32) {
            let buf_off = buf_flip * max_h;
            buf_flip = 1usize - buf_flip;
            let v_col = back * r_ld;
            let r3 = back + 1 + tid;
            if r3 < n_r {
                sv[buf_off + r3] = r_stack[v_col + r3];
            }
            sync_cube();

            if warp >= back && warp < jb {
                let v0 = reg.index(0usize).read();
                let top = plane_shuffle(v0, back as u32);
                let mut acc = select(
                    lane > back && lane < n_r,
                    sv[buf_off + lane] * v0,
                    F::new(0.0_f32),
                );
                #[unroll]
                for i in 1..r_per_lane {
                    let r = lane + i * 32;
                    if r < n_r {
                        acc = fma(sv[buf_off + r], reg.index(i).read(), acc);
                    }
                }
                let factor = tau_c * (top + plane_sum(acc));
                let new_v0 = select(
                    lane == back,
                    top - factor,
                    select(
                        lane > back && lane < n_r,
                        fma(F::new(0.0_f32) - factor, sv[buf_off + lane], v0),
                        v0,
                    ),
                );
                reg.index(0usize).store(new_v0);
                #[unroll]
                for i in 1..r_per_lane {
                    let r = lane + i * 32;
                    if r < n_r {
                        let cur = reg.index(i).read();
                        reg.index(i)
                            .store(fma(F::new(0.0_f32) - factor, sv[buf_off + r], cur));
                    }
                }
            }
        }
    }

    // 4. Coalesced store of Q_tree.
    if warp < jb {
        #[unroll]
        for i in 0..r_per_lane {
            let r = lane + i * 32;
            if r < n_r {
                q_tree[col_base + r] = reg.index(i).read();
            }
        }
    }
}

/// Stage 3 (1-warp-per-column register-resident fast path) of Multi-CTA TSQR for
/// `h <= r_per_lane * 32` (`<= 256`). Launches `CubeDim::new_2d(32, 32)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn tsqr_apply_q_reg_kernel<F: Float>(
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
    #[comptime] r_per_lane: usize,
) {
    let b = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32 + lane;
    let max_h = comptime!(r_per_lane * 32usize);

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
    let y_base = y_row_off + y_row_off * y_ld;

    let mut sv = Shared::<[F]>::new_slice(comptime!(2usize * max_h));

    if b == 0 && y_row_off > 0 {
        let total_z = y_row_off * jb;
        let mut zi = tid;
        while zi < total_z {
            let r = zi % y_row_off;
            let col = zi / y_row_off;
            y_out[r + (y_row_off + col) * y_ld] = F::new(0.0_f32);
            zi += 1024;
        }
    }

    // 1. Initialize registers to [Q_{tree, b}; 0].
    let mut reg = Sequence::<RuntimeCell<F>>::new();
    let v0_init = if warp < jb && lane < jb {
        q_tree[(b * jb + lane) + warp * r_ld]
    } else {
        F::new(0.0_f32)
    };
    reg.push(RuntimeCell::new(v0_init));
    #[unroll]
    for _ in 1..r_per_lane {
        reg.push(RuntimeCell::new(F::new(0.0_f32)));
    }

    // 2. Apply local reflectors H_{b, jb-1} .. H_{b, 0} backward in registers.
    let mut buf_flip = 0usize;
    let mut back = jb;
    while back > 0 {
        back -= 1;
        let tau_c = tau_local[b * jb + back];
        if tau_c != F::new(0.0_f32) {
            let buf_off = buf_flip * max_h;
            buf_flip = 1usize - buf_flip;
            let v_col = back * q_ld + r_begin;
            let r3 = back + 1 + tid;
            if r3 < h {
                sv[buf_off + r3] = q_work[v_col + r3];
            }
            sync_cube();

            if warp < jb {
                let v0 = reg.index(0usize).read();
                let top = plane_shuffle(v0, back as u32);
                let mut acc = select(
                    lane > back && lane < h,
                    sv[buf_off + lane] * v0,
                    F::new(0.0_f32),
                );
                #[unroll]
                for i in 1..r_per_lane {
                    let r = lane + i * 32;
                    if r < h {
                        acc = fma(sv[buf_off + r], reg.index(i).read(), acc);
                    }
                }
                let factor = tau_c * (top + plane_sum(acc));
                let new_v0 = select(
                    lane == back,
                    top - factor,
                    select(
                        lane > back && lane < h,
                        fma(F::new(0.0_f32) - factor, sv[buf_off + lane], v0),
                        v0,
                    ),
                );
                reg.index(0usize).store(new_v0);
                #[unroll]
                for i in 1..r_per_lane {
                    let r = lane + i * 32;
                    if r < h {
                        let cur = reg.index(i).read();
                        reg.index(i)
                            .store(fma(F::new(0.0_f32) - factor, sv[buf_off + r], cur));
                    }
                }
            }
        }
    }

    // 3. Coalesced store into y_out.
    if warp < jb {
        let y_col = y_base + warp * y_ld + r_begin;
        #[unroll]
        for i in 0..r_per_lane {
            let r = lane + i * 32;
            if r < h {
                y_out[y_col + r] = reg.index(i).read();
            }
        }
    }
}

/// Stage 4 (warp-register fast path) of Multi-CTA TSQR: performs sign-chosen LU `Q_1 - S = Y_1 U`
/// in 32 warp-shuffled registers (zero `sync_cube()` barriers during LU) and solves `T Y_1^T = -U S`
/// in SMEM without global read-after-write loops.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn tsqr_reconstruct_top_reg_kernel<F: Float>(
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
    let lane = UNIT_POS_X as usize;
    let lda = lda_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;
    let y_row_off = y_row_off_u32 as usize;
    let y_ld = y_ld_u32 as usize;
    let y_base = y_row_off + y_row_off * y_ld;

    let mut s_q = Shared::<[F]>::new_slice(QR_BLOCK_SIZE * QR_SMEM_STRIDE);
    let mut s_t = Shared::<[F]>::new_slice(QR_BLOCK_SIZE * QR_SMEM_STRIDE);
    let mut s_sign = Shared::<[F]>::new_slice(QR_BLOCK_SIZE);

    let mut q_reg = Sequence::<RuntimeCell<F>>::new();
    #[unroll]
    for c in 0..32usize {
        let val = if lane < jb && c < jb {
            y_out[y_base + lane + c * y_ld]
        } else {
            F::new(0.0_f32)
        };
        q_reg.push(RuntimeCell::new(val));
    }

    #[unroll]
    for j in 0..32usize {
        let col_j = q_reg.index(j).read();
        let w = plane_shuffle(col_j, j as u32);
        let s_j = select(w >= F::new(0.0_f32), F::new(-1.0_f32), F::new(1.0_f32));
        let u_jj = select(j < jb, w - s_j, F::new(1.0_f32));
        if lane == j && j < jb {
            s_sign[j] = s_j;
            tau_out[j0 + j] = (F::new(0.0_f32) - s_j) * u_jj;
        }
        let inv_u = F::new(1.0_f32) / u_jj;
        let is_sub = lane > j && lane < jb;
        let y_rj = select(is_sub, col_j * inv_u, F::new(0.0_f32));
        let new_j = select(lane == j && j < jb, u_jj, select(is_sub, y_rj, col_j));
        q_reg.index(j).store(new_j);

        #[unroll]
        for c in (j + 1)..32usize {
            let cur = q_reg.index(c).read();
            let u_jc = plane_shuffle(cur, j as u32);
            let upd = select(
                is_sub && c < jb,
                fma(F::new(0.0_f32) - y_rj, u_jc, cur),
                cur,
            );
            q_reg.index(c).store(upd);
        }
    }

    if lane < jb {
        #[unroll]
        for c in 0..32usize {
            if c < jb {
                s_q[c * QR_SMEM_STRIDE + lane] = q_reg.index(c).read();
            }
        }
    }
    sync_cube();

    if lane < jb {
        let sr = s_sign[lane];
        let mut c = 0usize;
        while c < jb {
            if lane <= c {
                let u_rc = s_q[c * QR_SMEM_STRIDE + lane];
                u_out[lane + c * jb] = u_rc;
                a[(j0 + lane) + (j0 + c) * lda] = sr * r_final[lane + c * jb];
                y_out[y_base + lane + c * y_ld] =
                    select(lane == c, F::new(1.0_f32), F::new(0.0_f32));
            } else {
                let y_rc = s_q[c * QR_SMEM_STRIDE + lane];
                u_out[lane + c * jb] = F::new(0.0_f32);
                a[(j0 + lane) + (j0 + c) * lda] = y_rc;
                y_out[y_base + lane + c * y_ld] = y_rc;
                t_out[lane + c * jb] = F::new(0.0_f32);
            }
            c += 1;
        }

        let mut ct = lane;
        while ct < jb {
            let mut acc = (F::new(0.0_f32) - s_sign[ct]) * s_q[ct * QR_SMEM_STRIDE + lane];
            let mut q = lane;
            while q < ct {
                acc = fma(
                    F::new(0.0_f32) - s_t[q * QR_SMEM_STRIDE + lane],
                    s_q[q * QR_SMEM_STRIDE + ct],
                    acc,
                );
                q += 1;
            }
            s_t[ct * QR_SMEM_STRIDE + lane] = acc;
            t_out[lane + ct * jb] = acc;
            ct += 1;
        }
    }
}

/// Fused 1-CTA compact-WY macro-block merge for `geqrf`: copies `t_sub` (`cb x cb`) into
/// `t_macro[c0..c0+cb, c0..c0+cb]`, zeroes `t_macro[c0..c0+cb, 0..c0]`, and computes
/// `t_macro[0..c0, c0..c0+cb] = -t_macro[0..c0, 0..c0] * (g_01 * t_sub)` in 1 launch (replacing
/// `copy_t_sub_to_macro_kernel` + 2 tiny GEMMs). Uses `<= 8.4 KB` SMEM for `max_c0 = 32` in `f64`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn larft_merge_block_kernel<F: Float>(
    g_01: &[F],
    t_sub: &[F],
    t_macro: &mut [F],
    c0_u32: u32,
    cb_u32: u32,
    t_ld_u32: u32,
    #[comptime] max_c0: usize,
) {
    let tid = UNIT_POS_X as usize;
    let c0 = c0_u32 as usize;
    let cb = cb_u32 as usize;
    let t_ld = t_ld_u32 as usize;
    let tmp_stride = comptime!(max_c0 + 1usize);

    let mut s_tmp = Shared::<[F]>::new_slice(comptime!(QR_BLOCK_SIZE * (max_c0 + 1usize)));

    // 1. Copy t_sub into diagonal block t_macro[c0..c0+cb, c0..c0+cb].
    let total_diag = cb * cb;
    let mut i = tid;
    while i < total_diag {
        let r = i % cb;
        let c = i / cb;
        t_macro[(c0 + r) + (c0 + c) * t_ld] = t_sub[r + c * cb];
        i += 256;
    }

    // 2. Zero strictly-lower strip t_macro[c0..c0+cb, 0..c0] and compute tmp = G_01 * T_sub.
    let total_off = c0 * cb;
    let mut j = tid;
    while j < total_off {
        let r = j % cb;
        let c = j / cb;
        t_macro[(c0 + r) + c * t_ld] = F::new(0.0_f32);
        j += 256;
    }

    let mut k_idx = tid;
    while k_idx < total_off {
        let r = k_idx % c0;
        let col = k_idx / c0;
        let mut acc = F::new(0.0_f32);
        let mut q = 0usize;
        while q <= col {
            acc = fma(g_01[r + q * c0], t_sub[q + col * cb], acc);
            q += 1;
        }
        s_tmp[col * tmp_stride + r] = acc;
        k_idx += 256;
    }
    sync_cube();

    // 3. Compute upper-right block T_macro[0..c0, c0..c0+cb] = -T_0 * tmp (T_0 is upper-triangular).
    let mut m_idx = tid;
    while m_idx < total_off {
        let r = m_idx % c0;
        let col = m_idx / c0;
        let mut acc = F::new(0.0_f32);
        let mut q = r;
        while q < c0 {
            acc = fma(t_macro[r + q * t_ld], s_tmp[col * tmp_stride + q], acc);
            q += 1;
        }
        t_macro[r + (c0 + col) * t_ld] = F::new(0.0_f32) - acc;
        m_idx += 256;
    }
}

/// SMEM-resident `64 x 64` diagonal-block `larft` kernel (`jb <= 128`): each CTA handles one
/// `<= 64 x 64` diagonal block (`b0 = CUBE_POS_X * 64`) in 100% shared memory (`<= 12.9 KB` in
/// `f32`, `<= 25.8 KB` in `f64`).
///
/// Phase 1 loads packed upper-triangular `G_00` and `G_11` into `s_work[0..1056]` and zeros the
/// strictly-lower triangle of `t_out`. Phase 2 builds the two `32 x 32` diagonal sub-blocks
/// `T_00` and `T_11` concurrently on Warp 0 and Warp 1 with zero barriers inside the loop.
/// Phase 3 merges `T_01 = -T_00 * G_01 * T_11` across all 256 threads in SMEM.
#[cube(launch_unchecked)]
fn larft_64_blocks_kernel<F: Float>(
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
    let b0 = blk * 64usize;
    let mut b_len = jb - b0;
    if b_len > 64usize {
        b_len = 64usize;
    }
    let b0_len = if b_len > 32usize { 32usize } else { b_len };
    let mut b1_len = 0usize;
    if b_len > 32usize {
        b1_len = b_len - 32usize;
    }

    let mut s_t00 = Shared::<[F]>::new_slice(32usize * 33usize);
    let mut s_t11 = Shared::<[F]>::new_slice(32usize * 33usize);
    let mut s_work = Shared::<[F]>::new_slice(32usize * 33usize);
    let mut s_tau = Shared::<[F]>::new_slice(64usize);

    if tid < b_len {
        s_tau[tid] = tau[j0 + b0 + tid];
    }

    // Zero strictly-lower columns [0..b0) for rows [b0..b0+b_len).
    if b0 > 0usize {
        let lower_n = b_len * b0;
        let mut idx = tid;
        while idx < lower_n {
            let r = idx % b_len;
            let c = idx / b_len;
            t_out[(b0 + r) + c * jb] = F::new(0.0_f32);
            idx += 256usize;
        }
    }

    // Load packed upper-triangular G_00 into s_work[0..528] and G_11 into s_work[528..1056].
    let mut idx = tid;
    while idx < 528usize {
        s_work[idx] = F::new(0.0_f32);
        s_work[528usize + idx] = F::new(0.0_f32);
        idx += 256usize;
    }
    sync_cube();
    let mut i0 = tid;
    while i0 < 1024usize {
        let r = i0 & 31usize;
        let c = i0 >> 5usize;
        s_t00[c * 33usize + r] = F::new(0.0_f32);
        s_t11[c * 33usize + r] = F::new(0.0_f32);
        if r < c && c < b0_len {
            s_work[c * (c + 1usize) / 2usize + r] = gram[(b0 + r) + (b0 + c) * jb];
        }
        if r < c && c < b1_len {
            s_work[528usize + c * (c + 1usize) / 2usize + r] =
                gram[(b0 + 32usize + r) + (b0 + 32usize + c) * jb];
        }
        i0 += 256usize;
    }
    // Zero strictly-lower elements inside this 64x64 diagonal block of t_out.
    let diag_n = b_len * b_len;
    let mut iz = tid;
    while iz < diag_n {
        let r = iz % b_len;
        let c = iz / b_len;
        if r > c {
            t_out[(b0 + r) + (b0 + c) * jb] = F::new(0.0_f32);
        }
        iz += 256usize;
    }
    sync_cube();

    // Phase 2: Warp 0 builds T_00 (<= 32x32) and Warp 1 builds T_11 (<= 32x32) concurrently.
    if tid < b0_len {
        let r = tid;
        let mut c = r;
        while c < b0_len {
            let tc = s_tau[c];
            let val = if tc == F::new(0.0_f32) {
                F::new(0.0_f32)
            } else if c == r {
                tc
            } else {
                let g_base = c * (c + 1usize) / 2usize;
                let mut acc = F::new(0.0_f32);
                let mut q = r;
                while q < c {
                    acc = fma(s_t00[q * 33usize + r], s_work[g_base + q], acc);
                    q += 1usize;
                }
                (F::new(0.0_f32) - tc) * acc
            };
            s_t00[c * 33usize + r] = val;
            t_out[(b0 + r) + (b0 + c) * jb] = val;
            c += 1usize;
        }
    } else if tid >= 32usize && tid < 32usize + b1_len {
        let r = tid - 32usize;
        let mut c = r;
        while c < b1_len {
            let tc = s_tau[32usize + c];
            let val = if tc == F::new(0.0_f32) {
                F::new(0.0_f32)
            } else if c == r {
                tc
            } else {
                let g_base = 528usize + c * (c + 1usize) / 2usize;
                let mut acc = F::new(0.0_f32);
                let mut q = r;
                while q < c {
                    acc = fma(s_t11[q * 33usize + r], s_work[g_base + q], acc);
                    q += 1usize;
                }
                (F::new(0.0_f32) - tc) * acc
            };
            s_t11[c * 33usize + r] = val;
            t_out[(b0 + 32usize + r) + (b0 + 32usize + c) * jb] = val;
            c += 1usize;
        }
    }
    sync_cube();

    // Phase 3: Merge T_01 = -T_00 * (G_01 * T_11) across all 256 threads in SMEM.
    if b1_len > 0usize {
        let n01 = 32usize * b1_len;
        let mut k_idx = tid;
        while k_idx < n01 {
            let r = k_idx & 31usize;
            let col = k_idx >> 5usize;
            let mut acc = F::new(0.0_f32);
            let mut q = 0usize;
            while q <= col {
                acc = fma(
                    gram[(b0 + r) + (b0 + 32usize + q) * jb],
                    s_t11[col * 33usize + q],
                    acc,
                );
                q += 1usize;
            }
            s_work[col * 33usize + r] = acc;
            k_idx += 256usize;
        }
        sync_cube();

        let mut m_idx = tid;
        while m_idx < n01 {
            let r = m_idx & 31usize;
            let col = m_idx >> 5usize;
            let mut acc = F::new(0.0_f32);
            let mut q = r;
            while q < 32usize {
                acc = fma(s_t00[q * 33usize + r], s_work[col * 33usize + q], acc);
                q += 1usize;
            }
            t_out[(b0 + r) + (b0 + 32usize + col) * jb] = F::new(0.0_f32) - acc;
            m_idx += 256usize;
        }
    }
}

/// 2-CTA upper-right merge `T[0..64, 64..jb] = -T[0..64, 0..64] * (G[0..64, 64..jb] * T[64..jb, 64..jb])`
/// for `64 < jb <= 128`. Each CTA owns up to 32 output columns using `65 * 32 * sizeof(F)` SMEM
/// (`8.3 KB` in `f32`, `16.6 KB` in `f64`).
#[cube(launch_unchecked)]
fn larft_merge_64_kernel<F: Float>(gram: &[F], t_mat: &mut [F], jb_u32: u32) {
    let tid = UNIT_POS_X as usize;
    let jb = jb_u32 as usize;
    let b1_len = jb - 64usize;
    let c_tile = (CUBE_POS_X as usize) * 32usize;
    if c_tile >= b1_len {
        terminate!();
    }
    let mut c_len = b1_len - c_tile;
    if c_len > 32usize {
        c_len = 32usize;
    }

    let mut s_tmp = Shared::<[F]>::new_slice(32usize * 65usize);
    let total = 64usize * c_len;

    // Step 1: s_tmp[0..64, 0..c_len] = G[0..64, 64..64+b1_len] * T[64..64+b1_len, 64+c_tile..].
    let mut idx = tid;
    while idx < total {
        let r = idx & 63usize;
        let c_rel = idx >> 6usize;
        let col = c_tile + c_rel;
        let t_col_base = (64usize + col) * jb + 64usize;
        let mut acc = F::new(0.0_f32);
        let mut q = 0usize;
        while q <= col {
            acc = fma(gram[r + (64usize + q) * jb], t_mat[t_col_base + q], acc);
            q += 1usize;
        }
        s_tmp[c_rel * 65usize + r] = acc;
        idx += 256usize;
    }
    sync_cube();

    // Step 2: T[0..64, 64+c_tile..] = -T[0..64, 0..64] * s_tmp.
    let mut idx2 = tid;
    while idx2 < total {
        let r = idx2 & 63usize;
        let c_rel = idx2 >> 6usize;
        let col = c_tile + c_rel;
        let s_base = c_rel * 65usize;
        let mut acc = F::new(0.0_f32);
        let mut q = r;
        while q < 64usize {
            acc = fma(t_mat[r + q * jb], s_tmp[s_base + q], acc);
            q += 1usize;
        }
        t_mat[r + (64usize + col) * jb] = F::new(0.0_f32) - acc;
        idx2 += 256usize;
    }
}

/// Coalesced copy of the top `jb x jb` block of `Q_1` (`pm x jb`, stride `pm`) into the second
/// half of the contiguous host-transfer buffer `xfer[jb*jb .. 2*jb*jb]`.
#[cube(launch_unchecked)]
fn cholqr_pack_q1_top_kernel<F: Float>(q1_in: &[F], xfer_out: &mut [F], pm_u32: u32, jb_u32: u32) {
    let r = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let c = (CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y) as usize;
    let pm = pm_u32 as usize;
    let jb = jb_u32 as usize;
    if r < jb && c < jb {
        xfer_out[jb * jb + r + c * jb] = q1_in[r + c * pm];
    }
}

/// Scatter packed host-reconstructed CholeskyQR2 top block `[A_top, T, M, tau]` into
/// `A[j0..j0+jb, j0..j0+jb]`, `y_out[0..jb, 0..jb]`, `t_out[0..jb, 0..jb]`, and `tau[j0..j0+jb]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn cholqr_scatter_top_kernel<F: Float>(
    packed_in: &[F],
    a: &mut [F],
    y_out: &mut [F],
    t_out: &mut [F],
    tau_out: &mut [F],
    lda_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
    y_ld_u32: u32,
) {
    let r = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let c = (CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y) as usize;
    let lda = lda_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;
    let y_ld = y_ld_u32 as usize;
    let blk = jb * jb;
    if r < jb && c < jb {
        let a_val = packed_in[r + c * jb];
        a[(j0 + r) + (j0 + c) * lda] = a_val;
        y_out[r + c * y_ld] = select(
            r > c,
            a_val,
            select(r == c, F::new(1.0_f32), F::new(0.0_f32)),
        );
        t_out[r + c * jb] = packed_in[blk + r + c * jb];
        if c == 0 {
            tau_out[j0 + r] = packed_in[3usize * blk + r];
        }
    }
}

/// Reusable host scratch buffers for hybrid GPU BLAS-3 + CPU `jb x jb` CholeskyQR2 (`jb <= 128`).
struct CholQrHostWork<F> {
    r1: Vec<f64>,
    r1_inv64: Vec<f64>,
    r2: Vec<f64>,
    r2_inv: Vec<f64>,
    r_final: Vec<f64>,
    q1: Vec<f64>,
    q2: Vec<f64>,
    t_mat: Vec<f64>,
    m_mat: Vec<f64>,
    r1_inv_f: Vec<F>,
    packed_f: Vec<F>,
}

impl<F> CholQrHostWork<F> {
    fn new(nb: usize) -> Self {
        let n2 = nb * nb;
        Self {
            r1: vec![0.0; n2],
            r1_inv64: vec![0.0; n2],
            r2: vec![0.0; n2],
            r2_inv: vec![0.0; n2],
            r_final: vec![0.0; n2],
            q1: vec![0.0; n2],
            q2: vec![0.0; n2],
            t_mat: vec![0.0; n2],
            m_mat: vec![0.0; n2],
            r1_inv_f: Vec::with_capacity(n2),
            packed_f: Vec::with_capacity(3 * n2 + nb),
        }
    }
}

#[inline(always)]
fn chol_upper_inplace(r: &mut [f64], jb: usize, check_pass1: Option<(&[f64], f64, f64)>) -> bool {
    let n2 = jb * jb;
    let mut min_r = f64::INFINITY;
    let mut max_r = 0.0f64;
    let mut row_j = [0.0f64; 128];
    for j in 0..jb {
        let s = r[j + j * jb];
        if let Some((orig_diag, rel_thresh, min_diag)) = check_pass1 {
            if !s.is_finite() || s <= orig_diag[j] * rel_thresh || s <= min_diag {
                return false;
            }
        } else if !s.is_finite() || !(0.04..=25.0).contains(&s) {
            return false;
        }
        let rjj = s.sqrt();
        r[j + j * jb] = rjj;
        if rjj < min_r {
            min_r = rjj;
        }
        if rjj > max_r {
            max_r = rjj;
        }
        let inv_rjj = 1.0 / rjj;
        let rem = jb - j - 1;
        if rem > 0 {
            let right = &mut r[(j + 1) * jb..n2];
            for c_rel in 0..rem {
                let val = right[c_rel * jb + j] * inv_rjj;
                right[c_rel * jb + j] = val;
                row_j[c_rel] = val;
            }
            for c_rel in 0..rem {
                let neg_rjc = -row_j[c_rel];
                let len = c_rel + 1;
                let base = c_rel * jb + j + 1;
                let col_c = &mut right[base..base + len];
                let rj = &row_j[..len];
                for (d, &v) in col_c.iter_mut().zip(rj.iter()) {
                    *d = neg_rjc.mul_add(v, *d);
                }
            }
        }
    }
    if let Some((_, rel_thresh, _)) = check_pass1
        && !(min_r > 0.0 && max_r.is_finite() && (min_r / max_r) >= rel_thresh.sqrt())
    {
        return false;
    }
    true
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn axpy4_slice(
    dst: &mut [f64],
    s0: &[f64],
    a0: f64,
    s1: &[f64],
    a1: f64,
    s2: &[f64],
    a2: f64,
    s3: &[f64],
    a3: f64,
) {
    let n = dst.len();
    for i in 0..n {
        let v = a0.mul_add(s0[i], dst[i]);
        let v = a1.mul_add(s1[i], v);
        let v = a2.mul_add(s2[i], v);
        dst[i] = a3.mul_add(s3[i], v);
    }
}

#[inline(always)]
fn trtri_upper_colmajor(r: &[f64], inv: &mut [f64], jb: usize) {
    let n2 = jb * jb;
    for c in 0..jb {
        let ccol = c * jb;
        let inv_rcc = 1.0 / r[c + ccol];
        let (left, right) = inv[..n2].split_at_mut(ccol);
        let dst = &mut right[..jb];
        for d in &mut dst[..c] {
            *d = 0.0;
        }
        dst[c] = inv_rcc;
        let mut q = 0usize;
        while q + 4 <= c {
            let a0 = -r[q + ccol];
            let a1 = -r[q + 1 + ccol];
            let a2 = -r[q + 2 + ccol];
            let a3 = -r[q + 3 + ccol];
            let q0 = q * jb;
            let q1 = (q + 1) * jb;
            let q2 = (q + 2) * jb;
            let q3 = (q + 3) * jb;
            let len = q + 1;
            axpy4_slice(
                &mut dst[..len],
                &left[q0..q0 + len],
                a0,
                &left[q1..q1 + len],
                a1,
                &left[q2..q2 + len],
                a2,
                &left[q3..q3 + len],
                a3,
            );
            dst[q + 1] = a3.mul_add(
                left[q3 + q + 1],
                a2.mul_add(left[q2 + q + 1], a1.mul_add(left[q1 + q + 1], dst[q + 1])),
            );
            dst[q + 2] = a3.mul_add(left[q3 + q + 2], a2.mul_add(left[q2 + q + 2], dst[q + 2]));
            dst[q + 3] = a3.mul_add(left[q3 + q + 3], dst[q + 3]);
            q += 4;
        }
        while q < c {
            let neg_r_qc = -r[q + ccol];
            let len = q + 1;
            let src = &left[q * jb..q * jb + len];
            for (d, &s) in dst[..len].iter_mut().zip(src.iter()) {
                *d = neg_r_qc.mul_add(s, *d);
            }
            q += 1;
        }
        for d in &mut dst[..c] {
            *d *= inv_rcc;
        }
        for d in &mut dst[c + 1..jb] {
            *d = 0.0;
        }
    }
}

#[inline(always)]
fn cholqr_pass1_core(
    r1: &mut [f64],
    r1_inv64: &mut [f64],
    orig_diag: &[f64],
    jb: usize,
    min_diag: f64,
    rel_thresh: f64,
) -> bool {
    if !chol_upper_inplace(r1, jb, Some((orig_diag, rel_thresh, min_diag))) {
        return false;
    }
    trtri_upper_colmajor(r1, r1_inv64, jb);
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn cholqr_pass1_core_avx2(
    r1: &mut [f64],
    r1_inv64: &mut [f64],
    orig_diag: &[f64],
    jb: usize,
    min_diag: f64,
    rel_thresh: f64,
) -> bool {
    cholqr_pass1_core(r1, r1_inv64, orig_diag, jb, min_diag, rel_thresh)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cholqr_pass2_core(
    r1: &[f64],
    r2: &mut [f64],
    r2_inv: &mut [f64],
    r_final: &mut [f64],
    q1: &[f64],
    q2: &mut [f64],
    t_mat: &mut [f64],
    m_mat: &mut [f64],
    sign: &mut [f64; 128],
    tau: &mut [f64; 128],
    jb: usize,
    max_m_abs: f64,
) -> bool {
    let n2 = jb * jb;

    // 1. Checked Cholesky R_2 = chol(G_2).
    if !chol_upper_inplace(r2, jb, None) {
        return false;
    }

    // 2. R_2^{-1} (upper triangular) and R_final = R_2 * R_1 (upper triangular).
    trtri_upper_colmajor(r2, r2_inv, jb);

    for c in 0..jb {
        let ccol = c * jb;
        let dst = &mut r_final[ccol..ccol + jb];
        let clen = c + 1;
        for d in &mut dst[..clen] {
            *d = 0.0;
        }
        let mut q = 0usize;
        while q + 4 <= clen {
            let a0 = r1[q + ccol];
            let a1 = r1[q + 1 + ccol];
            let a2 = r1[q + 2 + ccol];
            let a3 = r1[q + 3 + ccol];
            let q0 = q * jb;
            let q1b = (q + 1) * jb;
            let q2b = (q + 2) * jb;
            let q3b = (q + 3) * jb;
            let len = q + 1;
            axpy4_slice(
                &mut dst[..len],
                &r2[q0..q0 + len],
                a0,
                &r2[q1b..q1b + len],
                a1,
                &r2[q2b..q2b + len],
                a2,
                &r2[q3b..q3b + len],
                a3,
            );
            dst[q + 1] = a3.mul_add(
                r2[q3b + q + 1],
                a2.mul_add(r2[q2b + q + 1], a1.mul_add(r2[q1b + q + 1], dst[q + 1])),
            );
            dst[q + 2] = a3.mul_add(r2[q3b + q + 2], a2.mul_add(r2[q2b + q + 2], dst[q + 2]));
            dst[q + 3] = a3.mul_add(r2[q3b + q + 3], dst[q + 3]);
            q += 4;
        }
        while q < clen {
            let r1_qc = r1[q + ccol];
            let len = q + 1;
            let src = &r2[q * jb..q * jb + len];
            for (d, &s) in dst[..len].iter_mut().zip(src.iter()) {
                *d = r1_qc.mul_add(s, *d);
            }
            q += 1;
        }
    }

    // 3. Q_{2,top} = Q_{1,top} * R_2^{-1}.
    for c in 0..jb {
        let ccol = c * jb;
        let dst = &mut q2[ccol..ccol + jb];
        let clen = c + 1;
        let alpha0 = r2_inv[ccol];
        let src0 = &q1[..jb];
        for (d, &s) in dst.iter_mut().zip(src0.iter()) {
            *d = alpha0 * s;
        }
        let mut q = 1usize;
        while q + 4 <= clen {
            let a0 = r2_inv[q + ccol];
            let a1 = r2_inv[q + 1 + ccol];
            let a2 = r2_inv[q + 2 + ccol];
            let a3 = r2_inv[q + 3 + ccol];
            let q0 = q * jb;
            let q1b = (q + 1) * jb;
            let q2b = (q + 2) * jb;
            let q3b = (q + 3) * jb;
            axpy4_slice(
                dst,
                &q1[q0..q0 + jb],
                a0,
                &q1[q1b..q1b + jb],
                a1,
                &q1[q2b..q2b + jb],
                a2,
                &q1[q3b..q3b + jb],
                a3,
            );
            q += 4;
        }
        while q < clen {
            let alpha = r2_inv[q + ccol];
            let src = &q1[q * jb..q * jb + jb];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = alpha.mul_add(s, *d);
            }
            q += 1;
        }
    }

    // 4. Ballard signed LU in-place: Q_{2,top} - S = Y_1 * U (Y_1 unit lower, U upper).
    for j in 0..jb {
        let jcol = j * jb;
        let w = q2[j + jcol];
        let s_j = if w >= 0.0 { -1.0 } else { 1.0 };
        let u_jj = w - s_j;
        if !u_jj.is_finite() || u_jj.abs() < 0.5 {
            return false;
        }
        sign[j] = s_j;
        tau[j] = -s_j * u_jj;
        q2[j + jcol] = u_jj;
        let inv_u = 1.0 / u_jj;
        for d in &mut q2[jcol + j + 1..jcol + jb] {
            *d *= inv_u;
        }
        let rem = jb - j - 1;
        if rem > 0 {
            let (left, right) = q2[..n2].split_at_mut((j + 1) * jb);
            let y_col = &left[jcol + j + 1..jcol + jb];
            for c_rel in 0..rem {
                let col_c = &mut right[c_rel * jb..(c_rel + 1) * jb];
                let neg_u_jc = -col_c[j];
                for (d, &y) in col_c[j + 1..jb].iter_mut().zip(y_col.iter()) {
                    *d = neg_u_jc.mul_add(y, *d);
                }
            }
        }
    }

    // 5. Upper-triangular T satisfying T * Y_1^T = -U * S directly.
    for c in 0..jb {
        let ccol = c * jb;
        let neg_sc = -sign[c];
        let (left, right) = t_mat[..n2].split_at_mut(ccol);
        let dst = &mut right[..jb];
        let clen = c + 1;
        let u_col = &q2[ccol..ccol + clen];
        for (d, &u) in dst[..clen].iter_mut().zip(u_col.iter()) {
            *d = u * neg_sc;
        }
        for d in &mut dst[clen..jb] {
            *d = 0.0;
        }
        let mut q = 0usize;
        while q + 4 <= c {
            let a0 = -q2[c + q * jb];
            let a1 = -q2[c + (q + 1) * jb];
            let a2 = -q2[c + (q + 2) * jb];
            let a3 = -q2[c + (q + 3) * jb];
            let q0 = q * jb;
            let q1b = (q + 1) * jb;
            let q2b = (q + 2) * jb;
            let q3b = (q + 3) * jb;
            let len = q + 1;
            axpy4_slice(
                &mut dst[..len],
                &left[q0..q0 + len],
                a0,
                &left[q1b..q1b + len],
                a1,
                &left[q2b..q2b + len],
                a2,
                &left[q3b..q3b + len],
                a3,
            );
            dst[q + 1] = a3.mul_add(
                left[q3b + q + 1],
                a2.mul_add(left[q2b + q + 1], a1.mul_add(left[q1b + q + 1], dst[q + 1])),
            );
            dst[q + 2] = a3.mul_add(left[q3b + q + 2], a2.mul_add(left[q2b + q + 2], dst[q + 2]));
            dst[q + 3] = a3.mul_add(left[q3b + q + 3], dst[q + 3]);
            q += 4;
        }
        while q < c {
            let neg_y_cq = -q2[c + q * jb];
            let len = q + 1;
            let src = &left[q * jb..q * jb + len];
            for (d, &s) in dst[..len].iter_mut().zip(src.iter()) {
                *d = neg_y_cq.mul_add(s, *d);
            }
            q += 1;
        }
    }

    // 6. Fused upper-triangular M = R_2^{-1} * U^{-1} via M * U = R_2^{-1}.
    let mut m_max = 0.0f64;
    for c in 0..jb {
        let ccol = c * jb;
        let (left, right) = m_mat[..n2].split_at_mut(ccol);
        let dst = &mut right[..jb];
        let clen = c + 1;
        let src_r2 = &r2_inv[ccol..ccol + clen];
        for (d, &s) in dst[..clen].iter_mut().zip(src_r2.iter()) {
            *d = s;
        }
        for d in &mut dst[clen..jb] {
            *d = 0.0;
        }
        let mut q = 0usize;
        while q + 4 <= c {
            let a0 = -q2[q + ccol];
            let a1 = -q2[q + 1 + ccol];
            let a2 = -q2[q + 2 + ccol];
            let a3 = -q2[q + 3 + ccol];
            let q0 = q * jb;
            let q1b = (q + 1) * jb;
            let q2b = (q + 2) * jb;
            let q3b = (q + 3) * jb;
            let len = q + 1;
            axpy4_slice(
                &mut dst[..len],
                &left[q0..q0 + len],
                a0,
                &left[q1b..q1b + len],
                a1,
                &left[q2b..q2b + len],
                a2,
                &left[q3b..q3b + len],
                a3,
            );
            dst[q + 1] = a3.mul_add(
                left[q3b + q + 1],
                a2.mul_add(left[q2b + q + 1], a1.mul_add(left[q1b + q + 1], dst[q + 1])),
            );
            dst[q + 2] = a3.mul_add(left[q3b + q + 2], a2.mul_add(left[q2b + q + 2], dst[q + 2]));
            dst[q + 3] = a3.mul_add(left[q3b + q + 3], dst[q + 3]);
            q += 4;
        }
        while q < c {
            let neg_u_qc = -q2[q + ccol];
            let len = q + 1;
            let src = &left[q * jb..q * jb + len];
            for (d, &s) in dst[..len].iter_mut().zip(src.iter()) {
                *d = neg_u_qc.mul_add(s, *d);
            }
            q += 1;
        }
        let inv_ucc = 1.0 / q2[c + ccol];
        for d in &mut dst[..clen] {
            let val = *d * inv_ucc;
            let av = val.abs();
            if av > m_max {
                m_max = av;
            }
            *d = val;
        }
    }
    m_max.is_finite() && m_max <= max_m_abs
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn cholqr_pass2_core_avx2(
    r1: &[f64],
    r2: &mut [f64],
    r2_inv: &mut [f64],
    r_final: &mut [f64],
    q1: &[f64],
    q2: &mut [f64],
    t_mat: &mut [f64],
    m_mat: &mut [f64],
    sign: &mut [f64; 128],
    tau: &mut [f64; 128],
    jb: usize,
    max_m_abs: f64,
) -> bool {
    cholqr_pass2_core(
        r1, r2, r2_inv, r_final, q1, q2, t_mat, m_mat, sign, tau, jb, max_m_abs,
    )
}

#[inline(always)]
#[allow(clippy::eq_op)]
fn convert_f64_to_f_slice<F: Float + CubeElement + num_traits::Float>(
    src: &[f64],
    dst: &mut [F],
) -> bool {
    let mut finite_acc = 0.0f64;
    if core::mem::size_of::<F>() == 4 {
        let mut tmp = [0.0f32; 256];
        let mut off = 0usize;
        while off < src.len() {
            let chunk = (src.len() - off).min(256);
            for i in 0..chunk {
                let v = src[off + i];
                finite_acc += v - v;
                tmp[i] = v as f32;
            }
            let src_f = F::from_bytes(f32::as_bytes(&tmp[..chunk]));
            dst[off..off + chunk].copy_from_slice(src_f);
            off += chunk;
        }
    } else if core::mem::size_of::<F>() == 8 {
        for &v in src {
            finite_acc += v - v;
        }
        let src_f = F::from_bytes(f64::as_bytes(src));
        dst.copy_from_slice(src_f);
    } else {
        let zero_f = F::new(0.0_f32);
        for (d, &v) in dst.iter_mut().zip(src.iter()) {
            finite_acc += v - v;
            *d = <F as num_traits::NumCast>::from(v).unwrap_or(zero_f);
        }
    }
    finite_acc == 0.0
}

#[inline(always)]
#[allow(clippy::eq_op)]
fn unpack_upper_to_f64<F: Float + CubeElement + num_traits::Float>(
    src: &[F],
    dst: &mut [f64],
    jb: usize,
) -> bool {
    let mut finite_acc = 0.0f64;
    if core::mem::size_of::<F>() == 4 {
        let s32 = f32::from_bytes(F::as_bytes(&src[..jb * jb]));
        for c in 0..jb {
            let col = c * jb;
            let len = c + 1;
            for (d, &s) in dst[col..col + len]
                .iter_mut()
                .zip(s32[col..col + len].iter())
            {
                let v = s as f64;
                finite_acc += v - v;
                *d = v;
            }
        }
    } else if core::mem::size_of::<F>() == 8 {
        let s64 = f64::from_bytes(F::as_bytes(&src[..jb * jb]));
        for c in 0..jb {
            let col = c * jb;
            let len = c + 1;
            for (d, &v) in dst[col..col + len]
                .iter_mut()
                .zip(s64[col..col + len].iter())
            {
                finite_acc += v - v;
                *d = v;
            }
        }
    } else {
        for c in 0..jb {
            let col = c * jb;
            for r in 0..c + 1 {
                let v = num_traits::ToPrimitive::to_f64(&src[r + col]).unwrap_or(f64::NAN);
                finite_acc += v - v;
                dst[r + col] = v;
            }
        }
    }
    finite_acc == 0.0
}

#[inline(always)]
#[allow(clippy::eq_op)]
fn unpack_full_to_f64<F: Float + CubeElement + num_traits::Float>(
    src: &[F],
    dst: &mut [f64],
) -> bool {
    let mut finite_acc = 0.0f64;
    if core::mem::size_of::<F>() == 4 {
        let s32 = f32::from_bytes(F::as_bytes(src));
        for (d, &s) in dst.iter_mut().zip(s32.iter()) {
            let v = s as f64;
            finite_acc += v - v;
            *d = v;
        }
    } else if core::mem::size_of::<F>() == 8 {
        let s64 = f64::from_bytes(F::as_bytes(src));
        for (d, &v) in dst.iter_mut().zip(s64.iter()) {
            finite_acc += v - v;
            *d = v;
        }
    } else {
        for (d, s) in dst.iter_mut().zip(src.iter()) {
            let v = num_traits::ToPrimitive::to_f64(s).unwrap_or(f64::NAN);
            finite_acc += v - v;
            *d = v;
        }
    }
    finite_acc == 0.0
}

/// CPU `f64` Pass-1 checked Cholesky `R_1` and upper-triangular inverse `R_1^{-1}` for a
/// small `jb x jb` Gram matrix `G_1 = A_p^T A_p`.
fn cholqr_host_pass1<F: Float + CubeElement + num_traits::Float>(
    g1_slice: &[F],
    jb: usize,
    min_diag: f64,
    max_diag: f64,
    rel_thresh: f64,
    work: &mut CholQrHostWork<F>,
) -> bool {
    let n2 = jb * jb;
    if g1_slice.len() < n2 || jb > 128 {
        return false;
    }
    if !unpack_upper_to_f64(g1_slice, &mut work.r1[..n2], jb) {
        return false;
    }

    let mut orig_diag = [0.0f64; 128];
    for c in 0..jb {
        let d = work.r1[c + c * jb];
        if d <= min_diag || d >= max_diag {
            return false;
        }
        orig_diag[c] = d;
    }

    let ok = {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                unsafe {
                    cholqr_pass1_core_avx2(
                        &mut work.r1,
                        &mut work.r1_inv64,
                        &orig_diag,
                        jb,
                        min_diag,
                        rel_thresh,
                    )
                }
            } else {
                cholqr_pass1_core(
                    &mut work.r1,
                    &mut work.r1_inv64,
                    &orig_diag,
                    jb,
                    min_diag,
                    rel_thresh,
                )
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            cholqr_pass1_core(
                &mut work.r1,
                &mut work.r1_inv64,
                &orig_diag,
                jb,
                min_diag,
                rel_thresh,
            )
        }
    };
    if !ok {
        return false;
    }

    work.r1_inv_f.resize(n2, F::new(0.0_f32));
    convert_f64_to_f_slice(&work.r1_inv64[..n2], &mut work.r1_inv_f[..n2])
}

/// CPU `f64` Pass-2 checked Cholesky `R_2`, `R_final = R_2 * R_1`, `Q_{2,top} = Q_{1,top} * R_2^{-1}`,
/// Ballard signed-LU Householder reconstruction (`A_top`, `Y_1`, `tau`, `T`), and fused lower
/// reflector transform `M = R_2^{-1} * U^{-1}`, packed into `[A_top, T, M, tau]`.
fn cholqr_host_pass2_and_reconstruct<F: Float + CubeElement + num_traits::Float>(
    g2_q1_slice: &[F],
    jb: usize,
    max_m_abs: f64,
    work: &mut CholQrHostWork<F>,
) -> bool {
    let n2 = jb * jb;
    if g2_q1_slice.len() < 2 * n2 || jb > 128 {
        return false;
    }

    if !unpack_upper_to_f64(&g2_q1_slice[..n2], &mut work.r2[..n2], jb) {
        return false;
    }
    if !unpack_full_to_f64(&g2_q1_slice[n2..2 * n2], &mut work.q1[..n2]) {
        return false;
    }

    let mut sign = [0.0f64; 128];
    let mut tau = [0.0f64; 128];
    let ok = {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                unsafe {
                    cholqr_pass2_core_avx2(
                        &work.r1,
                        &mut work.r2,
                        &mut work.r2_inv,
                        &mut work.r_final,
                        &work.q1,
                        &mut work.q2,
                        &mut work.t_mat,
                        &mut work.m_mat,
                        &mut sign,
                        &mut tau,
                        jb,
                        max_m_abs,
                    )
                }
            } else {
                cholqr_pass2_core(
                    &work.r1,
                    &mut work.r2,
                    &mut work.r2_inv,
                    &mut work.r_final,
                    &work.q1,
                    &mut work.q2,
                    &mut work.t_mat,
                    &mut work.m_mat,
                    &mut sign,
                    &mut tau,
                    jb,
                    max_m_abs,
                )
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            cholqr_pass2_core(
                &work.r1,
                &mut work.r2,
                &mut work.r2_inv,
                &mut work.r_final,
                &work.q1,
                &mut work.q2,
                &mut work.t_mat,
                &mut work.m_mat,
                &mut sign,
                &mut tau,
                jb,
                max_m_abs,
            )
        }
    };
    if !ok {
        return false;
    }

    // Merge A_top in-place into work.q2: upper triangle <- S * R_final, strictly lower already Y_1.
    for c in 0..jb {
        let col = c * jb;
        let len = c + 1;
        for r in 0..len {
            work.q2[col + r] = sign[r] * work.r_final[col + r];
        }
    }

    work.packed_f.resize(3 * n2 + jb, F::new(0.0_f32));
    convert_f64_to_f_slice(&work.q2[..n2], &mut work.packed_f[..n2])
        && convert_f64_to_f_slice(&work.t_mat[..n2], &mut work.packed_f[n2..2 * n2])
        && convert_f64_to_f_slice(&work.m_mat[..n2], &mut work.packed_f[2 * n2..3 * n2])
        && convert_f64_to_f_slice(&tau[..jb], &mut work.packed_f[3 * n2..3 * n2 + jb])
}

/// Coalesced 2D copy of lower panel reflectors `Y_2` (`y_in[jb..pm, 0..jb]`) into `A[j0+jb..m, j0..j0+jb]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn copy_panel_to_a_kernel<F: Float>(
    y_in: &[F],
    a: &mut [F],
    y2_rows_u32: u32,
    jb_u32: u32,
    pm_u32: u32,
    lda_u32: u32,
    j0_u32: u32,
) {
    let r = (CUBE_POS_X as usize) * 32usize + (UNIT_POS_X as usize);
    let c = (CUBE_POS_Y as usize) * 8usize + (UNIT_POS_Y as usize);
    let y2_rows = y2_rows_u32 as usize;
    let jb = jb_u32 as usize;
    if r < y2_rows && c < jb {
        let pm = pm_u32 as usize;
        let lda = lda_u32 as usize;
        let j0 = j0_u32 as usize;
        a[(j0 + jb + r) + (j0 + c) * lda] = y_in[(jb + r) + c * pm];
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

/// Multi-SM coalesced extraction of unit-lower-trapezoidal `Y` (`pm x jb`) followed immediately by
/// `C_sub` (`pm x cn`) into contiguous `yc_out` (`pm x (jb + cn)`, `ld = pm`), enabling a single
/// `Y^T * [Y | C_sub]` BLAS-3 GEMM to produce both `G = Y^T Y` and `W = Y^T C_sub`.
/// Launches `jb + cn` CTAs of 256 threads (3 storage buffers).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn extract_yc_wide_kernel<F: Float>(
    qr: &[F],
    c_in: &[F],
    yc_out: &mut [F],
    qr_offset_u32: u32,
    c_offset_u32: u32,
    pm_u32: u32,
    jb_u32: u32,
    j0_u32: u32,
    lda_u32: u32,
    ldc_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let blk = CUBE_POS_X as usize;
    let pm = pm_u32 as usize;
    let jb = jb_u32 as usize;
    let dst_base = blk * pm;

    if blk < jb {
        let qr_off = qr_offset_u32 as usize;
        let j0 = j0_u32 as usize;
        let lda = lda_u32 as usize;
        let col_base = qr_off + (j0 + blk) * lda;
        let mut r = tid;
        while r < pm {
            let val = if r < blk {
                F::new(0.0_f32)
            } else if r == blk {
                F::new(1.0_f32)
            } else {
                qr[col_base + j0 + r]
            };
            yc_out[dst_base + r] = val;
            r += 256;
        }
    } else {
        let c_col = blk - jb;
        let c_off = c_offset_u32 as usize;
        let ldc = ldc_u32 as usize;
        let src_base = c_off + c_col * ldc;
        let mut r = tid;
        while r < pm {
            yc_out[dst_base + r] = c_in[src_base + r];
            r += 256;
        }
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

    let fuse_gw = cn <= 256;
    if fuse_gw {
        // 1-2 (fused): Extract [Y | C_sub] (`pm x (jb + cn)`) and compute [G | W] = Y^T * [Y | C_sub]
        // in one GEMM (cuts 1-2 launches, halves Y read bandwidth, and improves Split-K occupancy).
        unsafe {
            extract_yc_wide_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static((jb + cn) as u32, 1, 1),
                CubeDim::new_1d(256),
                qr_buf.as_arg(),
                c_buf.as_arg(),
                y_buf.as_arg(),
                qr_offset as u32,
                c_offset as u32,
                pm as u32,
                jb as u32,
                j0 as u32,
                lda as u32,
                ldc as u32,
            );
        }
        gemm_submatrix(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            jb,
            jb + cn,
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
    } else {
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

        // 2. Gram matrix G = Y^T * Y (jb x jb) across all SMs.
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
    }

    // 3-4. Build full jb x jb upper-triangular compact-WY factor T in 1-2 launches when SMEM fits
    //      (<= 12.9 KB in f32 -> works on CUDA, SPIR-V, and WGSL; <= 25.8 KB in f64 -> CUDA/SPIR-V).
    let (use_plane, num_warps) = plane_reduce_params(client);
    let use_plane32 = use_plane && num_warps == 8;
    let is_f32 = core::mem::size_of::<F>() == 4;
    let use_fused_larft = jb <= 128 && (is_f32 || use_plane32);

    if use_fused_larft {
        let num_blks = jb.div_ceil(64) as u32;
        unsafe {
            larft_64_blocks_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(num_blks, 1, 1),
                CubeDim::new_1d(256),
                g_buf.as_arg(),
                tau_buf.as_arg(),
                t_buf.as_arg(),
                j0 as u32,
                jb as u32,
            );
        }
        if jb > 64 {
            let num_tiles = (jb - 64).div_ceil(32) as u32;
            unsafe {
                larft_merge_64_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(num_tiles, 1, 1),
                    CubeDim::new_1d(256),
                    g_buf.as_arg(),
                    t_buf.as_arg(),
                    jb as u32,
                );
            }
        }
    } else {
        // Portable fallback for WebGPU 16 KB SMEM limits when f64 lacks plane-32 / >16 KB SMEM.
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
    }

    // 5. Apply C <- C - Y * (op(T) * W) (when fused, W is already in g_buf[jb*jb..]).
    if fuse_gw {
        let one = F::new(1.0);
        let zero = F::new(0.0);
        let neg_one = F::new(-1.0);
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
            g_buf,
            jb * jb,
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
    } else {
        apply_larfb_wide_from_yt::<F>(
            client, t_trans, pm, jb, cn, y_buf, t_buf, c_buf, c_offset, ldc, w_buf, z_buf,
        );
    }
}

struct PreparedOrmqrPanel<F: Float> {
    j0: usize,
    jb: usize,
    pm: usize,
    y_dev: DeviceVec<F>,
    t_dev: DeviceVec<F>,
}

/// Pre-built wide compact-WY panels `(Y_p, T_p)` for [`ormqr_submatrix`], allowing callers such as
/// two-stage `syevd` and `gesvd` to submit Stage-1 `extract_y + syrk + larft` work to the GPU
/// asynchronously (via `client.flush()`) while the CPU executes Stage-2 bulge-chasing and `stedc`.
pub(crate) struct PreparedOrmqrPanels<F: Float> {
    wide_nb: usize,
    panels: Vec<PreparedOrmqrPanel<F>>,
}

impl<F: Float + CubeElement + num_traits::Float> PreparedOrmqrPanels<F> {
    /// Apply the pre-built wide compact-WY panels (`Q` or `Q^T`) to `c_buf` starting at
    /// `c_base_offset` (`ldc x cn`) via 3 BLAS-3 GEMMs per panel.
    pub(crate) fn apply(
        &self,
        client: &Client,
        trans: Transpose,
        c_buf: RawBuf<'_>,
        c_base_offset: usize,
        ldc: usize,
        cn: usize,
    ) {
        if self.panels.is_empty() || cn == 0 {
            return;
        }
        let w_scratch = DeviceVec::<F>::uninit(client, self.wide_nb * cn);
        let z_scratch = DeviceVec::<F>::uninit(client, self.wide_nb * cn);
        let w_buf = RawBuf::new(w_scratch.handle(), w_scratch.len());
        let z_buf = RawBuf::new(z_scratch.handle(), z_scratch.len());

        let run_panel = |p: &PreparedOrmqrPanel<F>| {
            let y_buf = RawBuf::new(p.y_dev.handle(), p.y_dev.len());
            let t_buf = RawBuf::new(p.t_dev.handle(), p.t_dev.len());
            apply_larfb_wide_from_yt::<F>(
                client,
                trans,
                p.pm,
                p.jb,
                cn,
                y_buf,
                t_buf,
                c_buf,
                c_base_offset + p.j0,
                ldc,
                w_buf,
                z_buf,
            );
        };

        match trans {
            Transpose::Trans => {
                for p in &self.panels {
                    run_panel(p);
                }
            }
            Transpose::NoTrans => {
                for p in self.panels.iter().rev() {
                    run_panel(p);
                }
            }
        }
    }
}

/// Pre-compute all wide (`jb <= 128`) compact-WY panels `(Y_p, T_p)` for a subsequent
/// [`ormqr_submatrix`] call. Returns `None` when the problem does not use the wide non-fused path
/// (`cn <= 256` or `k <= QR_BLOCK_SIZE`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_ormqr_wide_panels<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    m_sub: usize,
    k: usize,
    cn: usize,
    qr_buf: RawBuf<'_>,
    qr_offset: usize,
    lda: usize,
    tau_buf: RawBuf<'_>,
) -> Option<PreparedOrmqrPanels<F>> {
    if m_sub == 0 || k == 0 || cn <= 256 || k <= QR_BLOCK_SIZE {
        return None;
    }
    let is_f32 = core::mem::size_of::<F>() == 4;
    let wide_nb = if is_f32 {
        if cn >= 64 && k >= 256 {
            128
        } else {
            QR_MACRO_NB_F32
        }
    } else {
        QR_MACRO_NB_F64
    };

    let (use_plane, num_warps) = plane_reduce_params(client);
    let use_plane32 = use_plane && num_warps == 8;
    let g_scratch = DeviceVec::<F>::uninit(client, wide_nb * wide_nb);
    let tmp_scratch = DeviceVec::<F>::uninit(client, wide_nb * wide_nb);
    let g_buf = RawBuf::new(g_scratch.handle(), g_scratch.len());
    let tmp_buf = RawBuf::new(tmp_scratch.handle(), tmp_scratch.len());

    let num_panels = k.div_ceil(wide_nb);
    let mut panels = Vec::with_capacity(num_panels);

    for p in 0..num_panels {
        let j0 = p * wide_nb;
        let jb = wide_nb.min(k - j0);
        let pm = m_sub - j0;
        if pm == 0 || jb == 0 {
            continue;
        }
        let y_dev = DeviceVec::<F>::uninit(client, (pm * jb).next_multiple_of(4));
        let t_dev = DeviceVec::<F>::uninit(client, (jb * jb).next_multiple_of(4));
        let y_buf = RawBuf::new(y_dev.handle(), y_dev.len());
        let t_buf = RawBuf::new(t_dev.handle(), t_dev.len());

        // 1. Extract unit-lower Y_p (pm x jb).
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

        // 2. Gram matrix G = Y_p^T * Y_p (jb x jb).
        if is_f32 {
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

        // 3. Build upper-triangular compact-WY factor T_p (jb x jb).
        let use_fused_larft = jb <= 128 && (is_f32 || use_plane32);
        if use_fused_larft {
            let num_blks = jb.div_ceil(64) as u32;
            unsafe {
                larft_64_blocks_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(num_blks, 1, 1),
                    CubeDim::new_1d(256),
                    g_buf.as_arg(),
                    tau_buf.as_arg(),
                    t_buf.as_arg(),
                    j0 as u32,
                    jb as u32,
                );
            }
            if jb > 64 {
                let num_tiles = (jb - 64).div_ceil(32) as u32;
                unsafe {
                    larft_merge_64_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(num_tiles, 1, 1),
                        CubeDim::new_1d(256),
                        g_buf.as_arg(),
                        t_buf.as_arg(),
                        jb as u32,
                    );
                }
            }
        } else {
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
        }

        panels.push(PreparedOrmqrPanel {
            j0,
            jb,
            pm,
            y_dev,
            t_dev,
        });
    }

    Some(PreparedOrmqrPanels { wide_nb, panels })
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
        let fuse_gw = cn <= 256;
        let t_scratch = DeviceVec::<F>::uninit(client, wide_nb * wide_nb);
        let g_scratch = DeviceVec::<F>::uninit(
            client,
            if fuse_gw {
                wide_nb * (wide_nb + cn)
            } else {
                wide_nb * wide_nb
            },
        );
        let tmp_scratch = DeviceVec::<F>::uninit(client, wide_nb * wide_nb);
        let y_scratch = DeviceVec::<F>::uninit(
            client,
            if fuse_gw {
                m_sub * (wide_nb + cn)
            } else {
                m_sub * wide_nb
            },
        );
        let w_scratch = DeviceVec::<F>::uninit(client, if fuse_gw { 1 } else { wide_nb * cn });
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

/// Computes an in-place blocked Householder QR factorization `A = Q R`.
///
/// Uses a two-level blocked schedule (outer macro-panel `NB = 64`, micro-panel `ib = 32`)
/// aggregating reflectors into compact WY blocks `Q_panel = I - Y T Yᵀ` for BLAS-3 trailing
/// updates. For tall panels (`m - j0 >= 384`), it first attempts an adaptive BLAS-3
/// CholeskyQR2 + Householder Reconstruction pass (Fukaya et al., 2020; Ballard et al., 2014)
/// to saturate GPU multiprocessors across all SMs, falling back seamlessly to exact
/// Householder micro-panels (Multi-CTA TSQR + Householder Reconstruction for very tall
/// panels, or single-CTA register-resident / SMEM panel QR) whenever a panel is
/// rank-deficient, ill-conditioned, or risks Gram-matrix overflow/underflow.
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
/// - Fukaya, T., Kannan, R., Nakatsukasa, Y., Yamamoto, Y., & Yanagisawa, Y. (2020).
///   Shifted Cholesky QR for computing the QR factorization of ill-conditioned matrices.
///   *SIAM J. Sci. Comput.*, 42(1), A477–A503.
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

    const CHOLQR_MIN_M: usize = 384;
    let cholqr_scratch = if m >= CHOLQR_MIN_M && k >= 16 && nb <= 128 {
        let g1 = DeviceVec::<F>::uninit(client, nb * nb);
        let g2_q1 = DeviceVec::<F>::uninit(client, 2 * nb * nb);
        let q1 = DeviceVec::<F>::uninit(client, m * nb);
        Some((g1, g2_q1, q1))
    } else {
        None
    };

    let (chol_min_diag, chol_max_diag, chol_rel_thresh, chol_max_m_abs) =
        if core::mem::size_of::<F>() == 4 {
            (1e-24_f64, 1e24_f64, 1e-6_f64, 1e4_f64)
        } else {
            (1e-180_f64, 1e180_f64, 1e-12_f64, 1e8_f64)
        };
    let mut chol_host_work = CholQrHostWork::<F>::new(nb);
    let mut chol_consecutive_fb = 0usize;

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

        // 1. Factor macro-panel A[j0..m, j0..j0+jb_macro].
        // Fast path: adaptive BLAS-3 CholeskyQR2 + Householder Reconstruction across all SMs
        // (Fukaya et al., ACM TOMS 2020; Ballard et al., SC 2014). On any rank-deficiency,
        // ill-conditioning, or overflow/underflow, `A` is untouched and execution seamlessly
        // falls through to exact Householder micro-panels below.
        let mut panel_done = false;
        if let Some((ref chol_g1, ref chol_g2_q1, ref chol_q1)) = cholqr_scratch
            && chol_consecutive_fb < 2
            && pm_macro >= CHOLQR_MIN_M
            && (16..=128).contains(&jb_macro)
        {
            let chol_g1_buf = RawBuf::new(chol_g1.handle(), chol_g1.len());
            let chol_g2_q1_buf = RawBuf::new(chol_g2_q1.handle(), chol_g2_q1.len());
            let chol_q1_buf = RawBuf::new(chol_q1.handle(), chol_q1.len());
            let a_panel_off = j0 + j0 * lda;
            let is_f32 = core::mem::size_of::<F>() == 4;

            // Pass 1a: G_1 = A_p^T * A_p (upper triangle).
            if is_f32
                && (jb_macro & 3) == 0
                && (pm_macro & 3) == 0
                && (a_panel_off & 3) == 0
                && (lda & 3) == 0
                && (a_buf.len & 3) == 0
            {
                syrk_submatrix(
                    client,
                    Uplo::Upper,
                    Transpose::Trans,
                    jb_macro,
                    pm_macro,
                    one,
                    a_buf,
                    a_panel_off,
                    lda,
                    zero,
                    chol_g1_buf,
                    0,
                    jb_macro,
                );
            } else {
                gemm_submatrix(
                    client,
                    Transpose::Trans,
                    Transpose::NoTrans,
                    jb_macro,
                    jb_macro,
                    pm_macro,
                    one,
                    a_buf,
                    a_panel_off,
                    lda,
                    a_buf,
                    a_panel_off,
                    lda,
                    zero,
                    chol_g1_buf,
                    0,
                    jb_macro,
                );
            }

            // Pass 1b (CPU f64): checked Cholesky R_1 and R_1^{-1} (fail-fast before Pass 1c!).
            let pass1_ok = client
                .read_one(chol_g1.handle().clone())
                .ok()
                .is_some_and(|bytes| {
                    cholqr_host_pass1(
                        F::from_bytes(&bytes),
                        jb_macro,
                        chol_min_diag,
                        chol_max_diag,
                        chol_rel_thresh,
                        &mut chol_host_work,
                    )
                });

            if pass1_ok {
                let r1_inv_handle = client.create_from_slice(F::as_bytes(&chol_host_work.r1_inv_f));
                let r1_inv_buf = RawBuf::new(&r1_inv_handle, chol_host_work.r1_inv_f.len());

                // Pass 1c: Q_1 = A_p * R_1^{-1} into chol_q1_buf via BLAS-3 GEMM.
                gemm_submatrix(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    pm_macro,
                    jb_macro,
                    jb_macro,
                    one,
                    a_buf,
                    a_panel_off,
                    lda,
                    r1_inv_buf,
                    0,
                    jb_macro,
                    zero,
                    chol_q1_buf,
                    0,
                    pm_macro,
                );

                // Pass 2a: G_2 = Q_1^T * Q_1 into chol_g2_q1[0..jb^2], and pack Q_{1,top} into
                // chol_g2_q1[jb^2..2*jb^2] for a single combined D2H readback.
                if is_f32
                    && (jb_macro & 3) == 0
                    && (pm_macro & 3) == 0
                    && (chol_q1_buf.len & 3) == 0
                {
                    syrk_submatrix(
                        client,
                        Uplo::Upper,
                        Transpose::Trans,
                        jb_macro,
                        pm_macro,
                        one,
                        chol_q1_buf,
                        0,
                        pm_macro,
                        zero,
                        chol_g2_q1_buf,
                        0,
                        jb_macro,
                    );
                } else {
                    gemm_submatrix(
                        client,
                        Transpose::Trans,
                        Transpose::NoTrans,
                        jb_macro,
                        jb_macro,
                        pm_macro,
                        one,
                        chol_q1_buf,
                        0,
                        pm_macro,
                        chol_q1_buf,
                        0,
                        pm_macro,
                        zero,
                        chol_g2_q1_buf,
                        0,
                        jb_macro,
                    );
                }
                unsafe {
                    cholqr_pack_q1_top_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(
                            jb_macro.div_ceil(32) as u32,
                            jb_macro.div_ceil(8) as u32,
                            1,
                        ),
                        CubeDim::new_2d(32, 8),
                        chol_q1_buf.as_arg(),
                        chol_g2_q1_buf.as_arg(),
                        pm_macro as u32,
                        jb_macro as u32,
                    );
                }

                // Pass 2b + Householder Reconstruction (CPU f64): compute R_2, R_final = R_2 * R_1,
                // Q_{2,top} = Q_{1,top} * R_2^{-1}, signed LU -> (A_top, Y_1, tau, T), and fused
                // lower reflector transform M = R_2^{-1} * U^{-1}.
                let pass2_ok = client
                    .read_one(chol_g2_q1.handle().clone())
                    .ok()
                    .is_some_and(|bytes| {
                        cholqr_host_pass2_and_reconstruct(
                            F::from_bytes(&bytes),
                            jb_macro,
                            chol_max_m_abs,
                            &mut chol_host_work,
                        )
                    });

                if pass2_ok {
                    let packed_handle =
                        client.create_from_slice(F::as_bytes(&chol_host_work.packed_f));
                    let packed_buf = RawBuf::new(&packed_handle, chol_host_work.packed_f.len());
                    // cholqr_scatter_top_kernel always writes jb_macro * jb_macro entries into
                    // t_target_buf, even when trailing_cols == 0 (need_macro_t == false). Route
                    // any jb_macro > QR_BLOCK_SIZE into t_macro_buf (nb * nb) so we never
                    // overflow the 32x32 t_sub_buf.
                    let t_target_buf = if jb_macro > QR_BLOCK_SIZE {
                        t_macro_buf
                    } else {
                        t_sub_buf
                    };

                    // Scatter A_top, Y_1, T, and tau onto device in a single coalesced launch.
                    unsafe {
                        cholqr_scatter_top_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(
                                jb_macro.div_ceil(32) as u32,
                                jb_macro.div_ceil(8) as u32,
                                1,
                            ),
                            CubeDim::new_2d(32, 8),
                            packed_buf.as_arg(),
                            a_buf.as_arg(),
                            y_macro_buf.as_arg(),
                            t_target_buf.as_arg(),
                            tau_buf.as_arg(),
                            lda as u32,
                            j0 as u32,
                            jb_macro as u32,
                            pm_macro as u32,
                        );
                    }

                    // Fused Pass 2c + lower reflector reconstruction:
                    // Y_2 = Q_2[jb..pm] * U^{-1} = Q_1[jb..pm] * (R_2^{-1} * U^{-1}) = Q_1[jb..pm] * M.
                    let y2_rows = pm_macro - jb_macro;
                    if y2_rows > 0 {
                        gemm_submatrix(
                            client,
                            Transpose::NoTrans,
                            Transpose::NoTrans,
                            y2_rows,
                            jb_macro,
                            jb_macro,
                            one,
                            chol_q1_buf,
                            jb_macro,
                            pm_macro,
                            packed_buf,
                            2 * jb_macro * jb_macro,
                            jb_macro,
                            zero,
                            y_macro_buf,
                            jb_macro,
                            pm_macro,
                        );
                        unsafe {
                            copy_panel_to_a_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(
                                    y2_rows.div_ceil(32) as u32,
                                    jb_macro.div_ceil(8) as u32,
                                    1,
                                ),
                                CubeDim::new_2d(32, 8),
                                y_macro_buf.as_arg(),
                                a_buf.as_arg(),
                                y2_rows as u32,
                                jb_macro as u32,
                                pm_macro as u32,
                                lda as u32,
                                j0 as u32,
                            );
                        }
                    }
                    panel_done = true;
                    chol_consecutive_fb = 0;
                } else {
                    chol_consecutive_fb += 1;
                }
            } else {
                chol_consecutive_fb += 1;
            }
        }

        // Exact Householder micro-panel path (ib=32).
        let mut c0 = 0usize;
        while !panel_done && c0 < jb_macro {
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
                // When plane-32 register-resident kernels are available, choose `num_blocks` so
                // every block fits in <= 128 or <= 256 rows (and `n_r <= 256` for `pm <= 2048`,
                // `<= 512` for `pm <= 4096`).
                let num_blocks = if use_plane32 {
                    if pm <= 1024 {
                        pm.div_ceil(128).clamp(2, 8)
                    } else {
                        pm.div_ceil(256).clamp(4, TSQR_MAX_BLOCKS)
                    }
                } else {
                    ((pm as f64 / QR_BLOCK_SIZE as f64).sqrt().round() as usize)
                        .clamp(2, TSQR_MAX_BLOCKS)
                };
                let max_blk_h = pm.div_ceil(num_blocks);
                let q_ld = pm | 1;
                let n_r = num_blocks * cb;
                let r_ld = n_r | 1;
                let q_work_buf = RawBuf::new(q_work.handle(), q_work.len());
                let r_stack_buf = RawBuf::new(r_stack.handle(), r_stack.len());
                let q_tree_buf = RawBuf::new(q_tree.handle(), q_tree.len());
                let r_final_buf = RawBuf::new(r_final.handle(), r_final.len());
                let u_raw = RawBuf::new(u_buf.handle(), u_buf.len());
                let tau_local_buf = RawBuf::new(tau_local.handle(), tau_local.len());

                if use_plane32 && max_blk_h <= 256 {
                    let r_per_lane = if max_blk_h <= 128 { 4usize } else { 8usize };
                    unsafe {
                        tsqr_local_qr_reg_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(num_blocks as u32, 1, 1),
                            CubeDim::new_2d(32, 32),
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
                            r_per_lane,
                        );
                    }
                } else {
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
                    }
                }
                if use_plane32 && n_r <= 512 {
                    let r_per_lane = if n_r <= 128 {
                        4usize
                    } else if n_r <= 256 {
                        8usize
                    } else {
                        16usize
                    };
                    unsafe {
                        tsqr_reduce_qr_reg_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(1, 1, 1),
                            CubeDim::new_2d(32, 32),
                            r_stack_buf.as_arg(),
                            q_tree_buf.as_arg(),
                            r_final_buf.as_arg(),
                            n_r as u32,
                            r_ld as u32,
                            cb as u32,
                            r_per_lane,
                        );
                    }
                } else {
                    unsafe {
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
                    }
                }
                if use_plane32 && max_blk_h <= 256 {
                    let r_per_lane = if max_blk_h <= 128 { 4usize } else { 8usize };
                    unsafe {
                        tsqr_apply_q_reg_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(num_blocks as u32, 1, 1),
                            CubeDim::new_2d(32, 32),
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
                            r_per_lane,
                        );
                    }
                } else {
                    unsafe {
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
                    }
                }
                if use_plane32 {
                    unsafe {
                        tsqr_reconstruct_top_reg_kernel::launch_unchecked::<F>(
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
                } else {
                    unsafe {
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
            } else if use_plane32 && (pm <= 512 || (core::mem::size_of::<F>() == 4 && pm <= 1024)) {
                // Single-launch fused register-resident panel QR + Y_macro + T_sub (3 launches -> 1).
                let r_per_lane = if pm <= 128 {
                    4usize
                } else if pm <= 256 {
                    8usize
                } else if pm <= 512 {
                    16usize
                } else {
                    32usize
                };
                unsafe {
                    geqrf_panel_fused_reg_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_2d(32, 32),
                        a_buf.as_arg(),
                        tau_buf.as_arg(),
                        y_macro_buf.as_arg(),
                        t_sub_buf.as_arg(),
                        m as u32,
                        lda as u32,
                        col_q as u32,
                        cb as u32,
                        c0 as u32,
                        pm_macro as u32,
                        u32::from(need_yt),
                        r_per_lane,
                    );
                }
            } else {
                // Portable single-CTA L1/SMEM panel QR fallback.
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
                    }
                    unsafe {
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
                if c0 == 0 {
                    unsafe {
                        copy_t_sub_to_macro_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(1, 1, 1),
                            CubeDim::new_1d(256),
                            t_sub_buf.as_arg(),
                            t_macro_buf.as_arg(),
                            0u32,
                            cb as u32,
                            jb_macro as u32,
                        );
                    }
                } else {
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
                    if c0 <= 96 && (c0 <= 32 || (use_plane32 && core::mem::size_of::<F>() == 4)) {
                        let max_c0 = if c0 <= 32 { 32usize } else { 96usize };
                        unsafe {
                            larft_merge_block_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(1, 1, 1),
                                CubeDim::new_1d(256),
                                g_sub_buf.as_arg(),
                                t_sub_buf.as_arg(),
                                t_macro_buf.as_arg(),
                                c0 as u32,
                                cb as u32,
                                jb_macro as u32,
                                max_c0,
                            );
                        }
                    } else {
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
