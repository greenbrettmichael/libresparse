//! Dense Singular Value Decomposition (`gesvd`) and SVD-based minimum-norm linear least squares
//! (`gelsd` and `gelsd_mat`) on GPU.
//!
//! # Solvers
//! - [`gesvd`]: Economy (thin) SVD `A = U Σ Vᵀ` via Chan's R-SVD QR pre-reduction for tall/wide
//!   matrices, GPU blocked Golub–Kahan Householder bidiagonalization (`gebrd` / `labrd`),
//!   Jordan–Wielandt symmetric tridiagonal Divide-and-Conquer with GPU GEMM merging (or implicit
//!   QL for singular-values-only / small dimensions), and GPU blocked compact-WY
//!   back-transformation (`ormbr`).
//! - [`gelsd`] / [`gelsd_mat`]: Minimum-2-norm linear least-squares solvers for general
//!   overdetermined, underdetermined, or rank-deficient dense systems via the Moore–Penrose
//!   pseudoinverse `A⁺ = V Σ⁺ Uᵀ`.
//!
//! # Conventions
//! Conventions match LAPACK (`dgesvd`/`sgesvd`, `dgelsd`/`sgelsd`) and NVIDIA cuSOLVER
//! (`cusolverDn*gesvd`):
//! - Computes `A = U diag(σ) Vᵀ` where `A` is `m × n` and `k = min(m, n)`.
//! - Singular values are non-negative and sorted in descending order
//!   (`σ₀ ≥ σ₁ ≥ … ≥ σₖ₋₁ ≥ 0`).
//! - When [`SvdJob::Thin`] is requested, `u` is `m × k` with orthonormal columns (`Uᵀ U = Iₖ`)
//!   and `vt` is `k × n` with orthonormal rows (`Vᵀ V = Iₖ`).
//!
//! # References
//! - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins
//!   University Press.
//! - Chan, T. F. (1982). An improved algorithm for computing the singular value decomposition.
//!   *ACM Transactions on Mathematical Software*, 8(1), 72–83.
//! - Gu, M., & Eisenstat, S. C. (1995). A divide-and-conquer algorithm for the bidiagonal SVD.
//!   *SIAM Journal on Matrix Analysis and Applications*, 16(1), 79–92.
//! - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.). SIAM.

use core::mem::size_of;

use cubecl::prelude::*;

use crate::blas1::{REDUCE_BLOCK_SIZE, block_reduce_max, block_reduce_sum, plane_reduce_params};
use crate::blas2::{gemv, gemv_submatrix};
use crate::blas3::{gemm, gemm_submatrix};
use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::Transpose;
use crate::eigen::{
    StedcTopKResult, stedc_gpu_gemm_threshold, stedc_pool, tridiag_ql, tridiag_stedc,
    tridiag_stedc_top_k_gpu,
};
use crate::error::{LibreSparseError, Result};
use crate::qr::{geqrf, ormqr, ormqr_submatrix, prepare_ormqr_wide_panels};
use crate::two_stage::{
    GE2GB_MIN_N, TWO_STAGE_BAND, gb2bd_cpu, ge2gb_gpu, ormsb_cpu_f32, ormsb_cpu_f64,
    ormsb_uploaded_gpu, upload_band_back_transform,
};
use crate::types::{DeviceVec, launch_config_1d};

/// Panel width for blocked Golub–Kahan bidiagonalization (`gebrd` / `labrd`).
const GEBRD_BLOCK_SIZE: usize = 32;
/// Aspect ratio threshold above which Chan's R-SVD (QR pre-reduction) is used.
const CHAN_RSVD_NUM: usize = 8;
const CHAN_RSVD_DEN: usize = 5; // 1.6

/// Singular vector computation mode for [`gesvd`] (matching LAPACK `JOBU` / `JOBVT`).
///
/// Choosing [`SvdJob::ValuesOnly`] omits singular vector accumulation and Householder
/// back-transformation, which is substantially faster when only the singular spectrum is needed
/// (e.g., 2-norm, condition number, nuclear norm, or numerical rank estimation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SvdJob {
    /// Compute singular values only (`JOBU = 'N'`, `JOBVT = 'N'`).
    ValuesOnly,
    /// Compute economy (thin) singular vectors: `U` is `m × k` and `Vᵀ` is `k × n` where
    /// `k = min(m, n)` (`JOBU = 'S'`, `JOBVT = 'S'`).
    Thin,
}

/// Output of [`gesvd`]: descending singular values and optional economy (thin) singular vectors
/// satisfying `A = U diag(σ) Vᵀ`.
///
/// Used for low-rank approximation, pseudoinverse computation, orthogonal Procrustes problems,
/// total least squares, principal component analysis (PCA), and numerical rank determination.
pub struct SvdResult<F: Float> {
    /// Singular values on device in descending non-negative order (`σ₀ ≥ … ≥ σₖ₋₁ ≥ 0`),
    /// length `k = min(m, n)`.
    pub singular_values: DeviceVec<F>,
    /// Left singular vectors `U` (`m × k`, orthonormal columns `Uᵀ U = Iₖ`) when [`SvdJob::Thin`]
    /// is requested, or `None` for [`SvdJob::ValuesOnly`].
    pub u: Option<DenseMatrix<F>>,
    /// Transposed right singular vectors `Vᵀ` (`k × n`, orthonormal rows `Vᵀ V = Iₖ`) when
    /// [`SvdJob::Thin`] is requested, or `None` for [`SvdJob::ValuesOnly`].
    pub vt: Option<DenseMatrix<F>>,
}

/// Transpose column-major `src` (`m x n`, `ld_src`) into tightly-packed `dst` (`n x m`, `ld = n`).
#[cube(launch_unchecked)]
fn dense_transpose_kernel<F: Float>(
    src: &[F],
    dst: &mut [F],
    m_u32: u32,
    n_u32: u32,
    ld_src_u32: u32,
) {
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let ld_src = ld_src_u32 as usize;
    let total = m * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % m;
        let c = idx / m;
        dst[c + r * n] = src[r + c * ld_src];
        idx += stride;
    }
}

/// Extract upper-triangular `R` (`n x n`, tightly packed) from a `geqrf` matrix (`m x n`, `ld_qr`).
#[cube(launch_unchecked)]
fn extract_upper_r_kernel<F: Float>(qr: &[F], r_out: &mut [F], n_u32: u32, ld_qr_u32: u32) {
    let n = n_u32 as usize;
    let ld_qr = ld_qr_u32 as usize;
    let total = n * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % n;
        let c = idx / n;
        r_out[r + c * n] = if r <= c {
            qr[r + c * ld_qr]
        } else {
            F::new(0.0_f32)
        };
        idx += stride;
    }
}

/// Copy `src` (`n x k`, tightly packed) into the top `n` rows of `dst` (`m x k`, tightly packed),
/// zeroing rows `n..m`.
#[cube(launch_unchecked)]
fn pad_top_rows_kernel<F: Float>(src: &[F], dst: &mut [F], m_u32: u32, n_u32: u32, k_u32: u32) {
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let total = m * k;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % m;
        let c = idx / m;
        dst[r + c * m] = if r < n {
            src[r + c * n]
        } else {
            F::new(0.0_f32)
        };
        idx += stride;
    }
}

/// Extract right Householder reflectors stored in rows `0..n-1` of `a` (`m x n`, strictly above
/// the first superdiagonal, `a[j, j+2..n]`) transposed into column-major `p_ref` (`(n-1) x (n-1)`)
/// so `ormqr_submatrix` can apply `P_B` directly to `V[1..n, 0..n]`.
#[cube(launch_unchecked)]
fn extract_right_reflectors_kernel<F: Float>(a: &[F], p_ref: &mut [F], m_u32: u32, nm1_u32: u32) {
    let m = m_u32 as usize;
    let nm1 = nm1_u32 as usize;
    let total = nm1 * nm1;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % nm1;
        let c = idx / nm1;
        // Reflector c lives in column c, rows c+1..nm1 of p_ref, reading a[c, r+1].
        p_ref[r + c * nm1] = if r > c {
            a[c + (r + 1) * m]
        } else {
            F::new(0.0_f32)
        };
        idx += stride;
    }
}

#[cube]
fn warp_reduce_sum_svd<F: Float>(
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
        sred[base]
    }
}

/// Initial column Householder reflector for column `c = 0` of a `labrd` panel (`j = j0`).
/// Stores `v_0` into `vx_panel[:, 0]` where `vx_panel = [V, X]` (`pm x 2*nb`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn labrd_col0_householder_kernel<F: Float>(
    a: &mut [F],
    vx_panel: &mut [F],
    d_out: &mut [F],
    tauq_out: &mut [F],
    m_u32: u32,
    j0_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let m = m_u32 as usize;
    let j0 = j0_u32 as usize;
    let pm = m - j0;
    let col_base = j0 * m;

    let mut s_scalar = Shared::<[F]>::new_slice(4usize);

    let mut local_max = F::new(0.0_f32);
    let mut r = tid;
    while r < pm {
        let v = F::abs(a[(j0 + r) + col_base]);
        if v > local_max {
            local_max = v;
        }
        r += block_size;
    }
    let max_abs = block_reduce_max::<F>(local_max, block_size, use_plane, num_warps);
    if tid == 0 {
        s_scalar[0] = max_abs;
    }
    sync_cube();
    let max_val = s_scalar[0];

    if max_val == F::new(0.0_f32) {
        if tid == 0 {
            d_out[j0] = F::new(0.0_f32);
            tauq_out[j0] = F::new(0.0_f32);
        }
        let mut rr = tid;
        while rr < pm {
            vx_panel[rr] = if rr == 0 {
                F::new(1.0_f32)
            } else {
                F::new(0.0_f32)
            };
            rr += block_size;
        }
    } else {
        let inv_max = F::new(1.0_f32) / max_val;
        let mut local_sq = F::new(0.0_f32);
        let mut r2 = 1 + tid;
        while r2 < pm {
            let s = a[(j0 + r2) + col_base] * inv_max;
            local_sq += s * s;
            r2 += block_size;
        }
        let tail_sq = block_reduce_sum::<F>(local_sq, block_size, use_plane, num_warps);

        if tid == 0 {
            let alpha = a[j0 + col_base];
            if tail_sq == F::new(0.0_f32) {
                d_out[j0] = alpha;
                tauq_out[j0] = F::new(0.0_f32);
                s_scalar[1] = F::new(0.0_f32);
            } else {
                let alpha_s = alpha * inv_max;
                let norm = max_val * F::sqrt(alpha_s * alpha_s + tail_sq);
                let beta = if alpha >= F::new(0.0_f32) {
                    -norm
                } else {
                    norm
                };
                let tau = (beta - alpha) / beta;
                let inv_denom = F::new(1.0_f32) / (alpha - beta);
                d_out[j0] = beta;
                tauq_out[j0] = tau;
                s_scalar[1] = inv_denom;
            }
        }
        sync_cube();
        let inv_denom = s_scalar[1];

        let mut rr = tid;
        while rr < pm {
            if rr == 0 {
                vx_panel[rr] = F::new(1.0_f32);
            } else if inv_denom == F::new(0.0_f32) {
                vx_panel[rr] = F::new(0.0_f32);
            } else {
                let vi = a[(j0 + rr) + col_base] * inv_denom;
                a[(j0 + rr) + col_base] = vi;
                vx_panel[rr] = vi;
            }
            rr += block_size;
        }
    }
}

/// Fused `labrd` step 2+3:
/// 1. Finish `y_c = tauq[j] * (Y_raw - Y[:,0..c]*(V[:,0..c]^T v_c) - U[:,0..c]*(X[:,0..c]^T v_c))`.
/// 2. Immediately update row `j = j0 + c` in columns `j+1..n` and generate right Householder
///    reflector `(u_c, taup[j], e[j])` into `yu_panel[:, nb + c]`.
///
/// Panel layout: `vx_panel = [V, X]` (`pm x 2*nb`), `yu_panel = [Y, U]` (`pn x 2*nb`).
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::collapsible_if
)]
fn labrd_finish_y_and_row_hh_kernel<F: Float>(
    a: &mut [F],
    vx_panel: &[F],
    yu_panel: &mut [F],
    tauq: &[F],
    e_out: &mut [F],
    taup_out: &mut [F],
    m_u32: u32,
    n_u32: u32,
    j0_u32: u32,
    nb_u32: u32,
    c_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] sred_len: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let j0 = j0_u32 as usize;
    let nb = nb_u32 as usize;
    let c = c_u32 as usize;
    let j = j0 + c;
    let pm = m - j0;
    let pn = n - j0;
    let tau_c = tauq[j];

    let mut s_t1 = Shared::<[F]>::new_slice(GEBRD_BLOCK_SIZE);
    let mut s_t2 = Shared::<[F]>::new_slice(GEBRD_BLOCK_SIZE);
    let mut s_scalar = Shared::<[F]>::new_slice(4usize);
    let mut sred = Shared::<[F]>::new_slice(sred_len);

    // Phase 1: finish y_c in yu_panel[:, c].
    let y_col_base = c * pn;
    let v_col_base = c * pm;

    if tid <= c {
        yu_panel[y_col_base + tid] = F::new(0.0_f32);
    }

    if tau_c == F::new(0.0_f32) {
        let mut r = c + 1 + tid;
        while r < pn {
            yu_panel[y_col_base + r] = F::new(0.0_f32);
            r += block_size;
        }
    } else {
        if c > 0 {
            let iters = (c + 7) / 8;
            let mut step = 0usize;
            while step < iters {
                let k = warp + step * 8;
                let mut acc1 = F::new(0.0_f32);
                let mut acc2 = F::new(0.0_f32);
                if k < c {
                    let vk_base = k * pm;
                    let xk_base = (nb + k) * pm;
                    let mut r = c + lane;
                    while r < pm {
                        let vc = vx_panel[v_col_base + r];
                        acc1 += vx_panel[vk_base + r] * vc;
                        acc2 += vx_panel[xk_base + r] * vc;
                        r += 32;
                    }
                }
                let d1 = warp_reduce_sum_svd::<F>(acc1, lane, warp, &mut sred, use_plane);
                let d2 = warp_reduce_sum_svd::<F>(acc2, lane, warp, &mut sred, use_plane);
                if k < c && lane == 0 {
                    s_t1[k] = d1;
                    s_t2[k] = d2;
                }
                step += 1;
            }
        }
        sync_cube();

        let mut r = c + 1 + tid;
        while r < pn {
            let mut val = yu_panel[y_col_base + r];
            let mut k = 0usize;
            while k < c {
                val -= yu_panel[k * pn + r] * s_t1[k] + yu_panel[(nb + k) * pn + r] * s_t2[k];
                k += 1;
            }
            yu_panel[y_col_base + r] = tau_c * val;
            r += block_size;
        }
    }
    sync_cube();

    // Phase 2: update row j in columns (j+1)..n and compute right Householder reflector u_c.
    // Reuse s_t1 / s_t2 to cache row c of V[:, 0..=c] and X[:, 0..c].
    if tid <= c {
        s_t1[tid] = vx_panel[c + tid * pm];
    }
    if tid < c {
        s_t2[tid] = vx_panel[c + (nb + tid) * pm];
    }
    sync_cube();

    let mut col_off = c + 1 + tid;
    while col_off < pn {
        let col = j0 + col_off;
        let mut val = a[j + col * m];
        let mut k = 0usize;
        while k <= c {
            val -= s_t1[k] * yu_panel[col_off + k * pn];
            k += 1;
        }
        let mut k2 = 0usize;
        while k2 < c {
            val -= s_t2[k2] * yu_panel[col_off + (nb + k2) * pn];
            k2 += 1;
        }
        a[j + col * m] = val;
        col_off += block_size;
    }
    sync_cube();

    // Generate Householder reflector for row A[j, j+1..n].
    let mut local_max = F::new(0.0_f32);
    let mut co = c + 1 + tid;
    while co < pn {
        let v = F::abs(a[j + (j0 + co) * m]);
        if v > local_max {
            local_max = v;
        }
        co += block_size;
    }
    let max_abs = block_reduce_max::<F>(local_max, block_size, use_plane, num_warps);
    if tid == 0 {
        s_scalar[0] = max_abs;
    }
    sync_cube();
    let max_val = s_scalar[0];

    let u_col_base = (nb + c) * pn;
    if max_val == F::new(0.0_f32) {
        if tid == 0 {
            e_out[j] = F::new(0.0_f32);
            taup_out[j] = F::new(0.0_f32);
        }
        let mut rr = tid;
        while rr < pn {
            yu_panel[u_col_base + rr] = if rr == c + 1 {
                F::new(1.0_f32)
            } else {
                F::new(0.0_f32)
            };
            rr += block_size;
        }
    } else {
        let inv_max = F::new(1.0_f32) / max_val;
        let mut local_sq = F::new(0.0_f32);
        let mut co2 = c + 2 + tid;
        while co2 < pn {
            let s = a[j + (j0 + co2) * m] * inv_max;
            local_sq += s * s;
            co2 += block_size;
        }
        let tail_sq = block_reduce_sum::<F>(local_sq, block_size, use_plane, num_warps);

        if tid == 0 {
            let alpha = a[j + (j + 1) * m];
            if tail_sq == F::new(0.0_f32) {
                e_out[j] = alpha;
                taup_out[j] = F::new(0.0_f32);
                s_scalar[1] = F::new(0.0_f32);
            } else {
                let alpha_s = alpha * inv_max;
                let norm = max_val * F::sqrt(alpha_s * alpha_s + tail_sq);
                let beta = if alpha >= F::new(0.0_f32) {
                    -norm
                } else {
                    norm
                };
                let tau = (beta - alpha) / beta;
                let inv_denom = F::new(1.0_f32) / (alpha - beta);
                e_out[j] = beta;
                taup_out[j] = tau;
                s_scalar[1] = inv_denom;
            }
        }
        sync_cube();
        let inv_denom = s_scalar[1];

        let mut rr = tid;
        while rr < pn {
            if rr <= c {
                yu_panel[u_col_base + rr] = F::new(0.0_f32);
            } else if rr == c + 1 {
                yu_panel[u_col_base + rr] = F::new(1.0_f32);
            } else if inv_denom == F::new(0.0_f32) {
                yu_panel[u_col_base + rr] = F::new(0.0_f32);
            } else {
                let ui = a[j + (j0 + rr) * m] * inv_denom;
                a[j + (j0 + rr) * m] = ui;
                yu_panel[u_col_base + rr] = ui;
            }
            rr += block_size;
        }
    }
}

/// Fused `labrd` step 4+1(next):
/// 1. Finish `x_c = taup[j] * (X_raw - V[:,0..=c]*(Y[:,0..=c]^T u_c) - X[:,0..c]*(U[:,0..c]^T u_c))`
///    in `vx_panel[:, nb + c]`.
/// 2. If `do_next` (`c + 1 < nb`), immediately update column `j_next = j0 + c + 1` in rows
///    `j_next..m` and compute left Householder reflector `(v_{c+1}, tauq[j_next], d[j_next])` into
///    `vx_panel[:, c + 1]`.
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::collapsible_if
)]
fn labrd_finish_x_and_next_col_hh_kernel<F: Float>(
    a: &mut [F],
    vx_panel: &mut [F],
    yu_panel: &[F],
    taup: &[F],
    d_out: &mut [F],
    tauq_out: &mut [F],
    m_u32: u32,
    n_u32: u32,
    j0_u32: u32,
    nb_u32: u32,
    c_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] sred_len: usize,
    #[comptime] do_next: bool,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let j0 = j0_u32 as usize;
    let nb = nb_u32 as usize;
    let c = c_u32 as usize;
    let j = j0 + c;
    let pm = m - j0;
    let pn = n - j0;
    let tau_c = taup[j];

    let mut s_t1 = Shared::<[F]>::new_slice(GEBRD_BLOCK_SIZE);
    let mut s_t2 = Shared::<[F]>::new_slice(GEBRD_BLOCK_SIZE);
    let mut s_scalar = Shared::<[F]>::new_slice(4usize);
    let mut sred = Shared::<[F]>::new_slice(sred_len);

    // Phase 1: finish x_c in vx_panel[:, nb + c].
    let x_col_base = (nb + c) * pm;
    let u_col_base = (nb + c) * pn;

    if tid <= c {
        vx_panel[x_col_base + tid] = F::new(0.0_f32);
    }

    if tau_c == F::new(0.0_f32) {
        let mut r = c + 1 + tid;
        while r < pm {
            vx_panel[x_col_base + r] = F::new(0.0_f32);
            r += block_size;
        }
    } else {
        let count = c + 1;
        let iters = (count + 7) / 8;
        let mut step = 0usize;
        while step < iters {
            let k = warp + step * 8;
            let mut acc1 = F::new(0.0_f32);
            let mut acc2 = F::new(0.0_f32);
            if k <= c {
                let yk_base = k * pn;
                let uk_base = (nb + k) * pn;
                let mut r = c + 1 + lane;
                while r < pn {
                    let uc = yu_panel[u_col_base + r];
                    acc1 += yu_panel[yk_base + r] * uc;
                    if k < c {
                        acc2 += yu_panel[uk_base + r] * uc;
                    }
                    r += 32;
                }
            }
            let d1 = warp_reduce_sum_svd::<F>(acc1, lane, warp, &mut sred, use_plane);
            let d2 = warp_reduce_sum_svd::<F>(acc2, lane, warp, &mut sred, use_plane);
            if k <= c && lane == 0 {
                s_t1[k] = d1;
                if k < c {
                    s_t2[k] = d2;
                }
            }
            step += 1;
        }
        sync_cube();

        let mut r = c + 1 + tid;
        while r < pm {
            let mut val = vx_panel[x_col_base + r];
            let mut k = 0usize;
            while k <= c {
                val -= vx_panel[k * pm + r] * s_t1[k];
                k += 1;
            }
            let mut k2 = 0usize;
            while k2 < c {
                val -= vx_panel[(nb + k2) * pm + r] * s_t2[k2];
                k2 += 1;
            }
            vx_panel[x_col_base + r] = tau_c * val;
            r += block_size;
        }
    }

    // Phase 2: fused update + left Householder reflector for next panel column `cn = c + 1`.
    if comptime!(do_next) {
        sync_cube();
        let cn = c + 1;
        let jn = j0 + cn;

        if tid < cn {
            s_t1[tid] = yu_panel[cn + tid * pn];
            s_t2[tid] = yu_panel[cn + (nb + tid) * pn];
        }
        sync_cube();

        let col_base = jn * m;
        let mut r = cn + tid;
        while r < pm {
            let mut val = a[(j0 + r) + col_base];
            let mut k = 0usize;
            while k < cn {
                val -= vx_panel[k * pm + r] * s_t1[k] + vx_panel[(nb + k) * pm + r] * s_t2[k];
                k += 1;
            }
            a[(j0 + r) + col_base] = val;
            r += block_size;
        }
        sync_cube();

        let mut local_max = F::new(0.0_f32);
        let mut rm = cn + tid;
        while rm < pm {
            let v = F::abs(a[(j0 + rm) + col_base]);
            if v > local_max {
                local_max = v;
            }
            rm += block_size;
        }
        let max_abs = block_reduce_max::<F>(local_max, block_size, use_plane, num_warps);
        if tid == 0 {
            s_scalar[0] = max_abs;
        }
        sync_cube();
        let max_val = s_scalar[0];

        let vn_col_base = cn * pm;
        if max_val == F::new(0.0_f32) {
            if tid == 0 {
                d_out[jn] = F::new(0.0_f32);
                tauq_out[jn] = F::new(0.0_f32);
            }
            let mut rr = tid;
            while rr < pm {
                vx_panel[vn_col_base + rr] = if rr == cn {
                    F::new(1.0_f32)
                } else {
                    F::new(0.0_f32)
                };
                rr += block_size;
            }
        } else {
            let inv_max = F::new(1.0_f32) / max_val;
            let mut local_sq = F::new(0.0_f32);
            let mut r2 = cn + 1 + tid;
            while r2 < pm {
                let s = a[(j0 + r2) + col_base] * inv_max;
                local_sq += s * s;
                r2 += block_size;
            }
            let tail_sq = block_reduce_sum::<F>(local_sq, block_size, use_plane, num_warps);

            if tid == 0 {
                let alpha = a[jn + col_base];
                if tail_sq == F::new(0.0_f32) {
                    d_out[jn] = alpha;
                    tauq_out[jn] = F::new(0.0_f32);
                    s_scalar[1] = F::new(0.0_f32);
                } else {
                    let alpha_s = alpha * inv_max;
                    let norm = max_val * F::sqrt(alpha_s * alpha_s + tail_sq);
                    let beta = if alpha >= F::new(0.0_f32) {
                        -norm
                    } else {
                        norm
                    };
                    let tau = (beta - alpha) / beta;
                    let inv_denom = F::new(1.0_f32) / (alpha - beta);
                    d_out[jn] = beta;
                    tauq_out[jn] = tau;
                    s_scalar[1] = inv_denom;
                }
            }
            sync_cube();
            let inv_denom = s_scalar[1];

            let mut rr = tid;
            while rr < pm {
                if rr < cn {
                    vx_panel[vn_col_base + rr] = F::new(0.0_f32);
                } else if rr == cn {
                    vx_panel[vn_col_base + rr] = F::new(1.0_f32);
                } else if inv_denom == F::new(0.0_f32) {
                    vx_panel[vn_col_base + rr] = F::new(0.0_f32);
                } else {
                    let vi = a[(j0 + rr) + col_base] * inv_denom;
                    a[(j0 + rr) + col_base] = vi;
                    vx_panel[vn_col_base + rr] = vi;
                }
                rr += block_size;
            }
        }
    }
}

/// GPU blocked Golub–Kahan upper bidiagonalization (`gebrd`) for `m >= n`.
///
/// Overwrites `work` (`m x n`, tightly packed) with left Householder reflectors below the diagonal
/// and right Householder reflectors strictly above the first superdiagonal, returning
/// `(d_dev, e_dev, tauq_dev, taup_dev)`.
fn gebrd_gpu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    work: &mut DenseMatrix<F>,
) -> (DeviceVec<F>, DeviceVec<F>, DeviceVec<F>, DeviceVec<F>) {
    let m = work.nrows();
    let n = work.ncols();
    debug_assert!(m >= n);
    debug_assert_eq!(work.ld(), m);

    let d_dev = DeviceVec::<F>::uninit(client, n);
    let e_dev = DeviceVec::<F>::uninit(client, n.saturating_sub(1).max(1));
    let tauq_dev = DeviceVec::<F>::uninit(client, n.max(1));
    let taup_dev = DeviceVec::<F>::uninit(client, n.saturating_sub(1).max(1));

    if n == 0 {
        return (d_dev, e_dev, tauq_dev, taup_dev);
    }

    let (use_plane, num_warps) = plane_reduce_params(client);
    let sred_len = if use_plane { 1usize } else { 256usize };

    // Packed double-width panels: vx_panel = [V, X] (pm x 2*nb), yu_panel = [Y, U] (pn x 2*nb).
    // Enables a single K = 2*nb trailing GEMM: A_trail -= vx_trail * yu_trail^T.
    let vx_panel = DeviceVec::<F>::uninit(client, m * 2 * GEBRD_BLOCK_SIZE);
    let yu_panel = DeviceVec::<F>::uninit(client, n * 2 * GEBRD_BLOCK_SIZE);

    let a_buf = work.raw_buf();
    let vx_buf = RawBuf::new(vx_panel.handle(), vx_panel.len());
    let yu_buf = RawBuf::new(yu_panel.handle(), yu_panel.len());
    let d_buf = RawBuf::new(d_dev.handle(), d_dev.len());
    let e_buf = RawBuf::new(e_dev.handle(), e_dev.len());
    let tauq_buf = RawBuf::new(tauq_dev.handle(), tauq_dev.len());
    let taup_buf = RawBuf::new(taup_dev.handle(), taup_dev.len());

    let one = F::new(1.0);
    let zero = F::new(0.0);
    let neg_one = F::new(-1.0);

    let mut j0 = 0usize;
    while j0 < n {
        let pm = m - j0;
        let pn = n - j0;
        let nb = GEBRD_BLOCK_SIZE.min(pn);

        // Initial left Householder reflector for column c = 0.
        unsafe {
            labrd_col0_householder_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                a_buf.as_arg(),
                vx_buf.as_arg(),
                d_buf.as_arg(),
                tauq_buf.as_arg(),
                m as u32,
                j0 as u32,
                REDUCE_BLOCK_SIZE as usize,
                use_plane,
                num_warps,
            );
        }

        for c in 0..nb {
            let j = j0 + c;
            let cols_rem = n - (j + 1);
            if cols_rem > 0 {
                // Step 2: Y_raw = A_orig[j..m, j+1..n]^T * v_c.
                gemv_submatrix(
                    client,
                    Transpose::Trans,
                    m - j,
                    cols_rem,
                    one,
                    a_buf,
                    j + (j + 1) * m,
                    m,
                    vx_buf,
                    c + c * pm,
                    zero,
                    yu_buf,
                    (c + 1) + c * pn,
                );

                // Fused step 2b+3: finish y_c + update row j + right Householder reflector u_c.
                unsafe {
                    labrd_finish_y_and_row_hh_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        a_buf.as_arg(),
                        vx_buf.as_arg(),
                        yu_buf.as_arg(),
                        tauq_buf.as_arg(),
                        e_buf.as_arg(),
                        taup_buf.as_arg(),
                        m as u32,
                        n as u32,
                        j0 as u32,
                        nb as u32,
                        c as u32,
                        REDUCE_BLOCK_SIZE as usize,
                        use_plane,
                        num_warps,
                        sred_len,
                    );
                }

                let rows_rem = m - (j + 1);
                if rows_rem > 0 {
                    // Step 4: X_raw = A_orig[j+1..m, j+1..n] * u_c.
                    gemv_submatrix(
                        client,
                        Transpose::NoTrans,
                        rows_rem,
                        cols_rem,
                        one,
                        a_buf,
                        (j + 1) + (j + 1) * m,
                        m,
                        yu_buf,
                        (c + 1) + (nb + c) * pn,
                        zero,
                        vx_buf,
                        (c + 1) + (nb + c) * pm,
                    );

                    // Fused step 4b+1(next): finish x_c + update & Householder next col (c + 1 < nb).
                    let do_next = c + 1 < nb;
                    unsafe {
                        labrd_finish_x_and_next_col_hh_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(1, 1, 1),
                            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                            a_buf.as_arg(),
                            vx_buf.as_arg(),
                            yu_buf.as_arg(),
                            taup_buf.as_arg(),
                            d_buf.as_arg(),
                            tauq_buf.as_arg(),
                            m as u32,
                            n as u32,
                            j0 as u32,
                            nb as u32,
                            c as u32,
                            REDUCE_BLOCK_SIZE as usize,
                            use_plane,
                            num_warps,
                            sred_len,
                            do_next,
                        );
                    }
                }
            }
        }

        // Single fused trailing block update (K = 2 * nb):
        // A_trail -= [V_trail, X_trail] * [Y_trail, U_trail]^T.
        let m_rem = m - (j0 + nb);
        let n_rem = n - (j0 + nb);
        if m_rem > 0 && n_rem > 0 {
            let trail_off = (j0 + nb) + (j0 + nb) * m;
            gemm_submatrix(
                client,
                Transpose::NoTrans,
                Transpose::Trans,
                m_rem,
                n_rem,
                2 * nb,
                neg_one,
                vx_buf,
                nb,
                pm,
                yu_buf,
                nb,
                pn,
                one,
                a_buf,
                trail_off,
                m,
            );
        }

        j0 += nb;
    }

    (d_dev, e_dev, tauq_dev, taup_dev)
}

/// Complete columns `start_col..n` of an `n x n` column-major matrix `basis` to an orthonormal
/// basis of $\mathbb{R}^n$ using 2-pass Modified Gram-Schmidt seeded from candidate columns
/// followed by standard basis vectors.
fn complete_orthonormal_basis(
    basis: &mut [f64],
    n: usize,
    start_col: usize,
    candidates: &[Vec<f64>],
) {
    let mut cur = start_col;
    let mut cand_idx = 0usize;
    let mut std_idx = 0usize;

    while cur < n {
        let mut vec_work = if cand_idx < candidates.len() {
            let v = candidates[cand_idx].clone();
            cand_idx += 1;
            v
        } else {
            let mut v = vec![0.0f64; n];
            if std_idx < n {
                v[std_idx] = 1.0;
                std_idx += 1;
            }
            v
        };

        // Two-pass Modified Gram-Schmidt against columns 0..cur.
        for _ in 0..2 {
            for j in 0..cur {
                let col_j = &basis[j * n..(j + 1) * n];
                let mut dot = 0.0f64;
                for i in 0..n {
                    dot += col_j[i] * vec_work[i];
                }
                for i in 0..n {
                    vec_work[i] -= dot * col_j[i];
                }
            }
        }

        let norm = vec_work.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if norm > 1e-8 {
            let inv = 1.0 / norm;
            let dst = &mut basis[cur * n..(cur + 1) * n];
            for i in 0..n {
                dst[i] = vec_work[i] * inv;
            }
            cur += 1;
        }
    }
}

/// Extract normalized left (`U_B` zero-padded to `m x n`) and right (`V_B`, `n x n`) singular
/// vectors directly on GPU from the top `n` Jordan–Wielandt eigenvectors `q_top (2n x n)`
/// (ascending eigenvalues `vals[n..2n]`), fixing sign so `u^T (B v) >= 0`.
///
/// Uses 5 storage buffers (within WebGPU's 8-buffer limit) and unconditionally workgroup-uniform
/// `sync_cube()`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn extract_jw_uv_kernel<F: Float>(
    q_top: &[F],
    d_b: &[F],
    e_b: &[F],
    u_out: &mut [F],
    v_out: &mut [F],
    m_u32: u32,
    n_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let k = CUBE_POS_X as usize;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let n2 = 2usize * n;
    let src_col = n - 1usize - k;
    let q_base = src_col * n2;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut s_scalar = Shared::<[F]>::new_slice(4usize);

    // 1. Compute ||v||^2 and ||u||^2 for this singular mode.
    let mut v_sq_loc = zero;
    let mut u_sq_loc = zero;
    let mut i = tid;
    while i < n {
        let vi = q_top[q_base + 2usize * i];
        let ui = q_top[q_base + 2usize * i + 1usize];
        v_sq_loc += vi * vi;
        u_sq_loc += ui * ui;
        i += block_size;
    }
    let v_sq = block_reduce_sum::<F>(v_sq_loc, block_size, use_plane, num_warps);
    let u_sq = block_reduce_sum::<F>(u_sq_loc, block_size, use_plane, num_warps);
    if tid == 0usize {
        s_scalar[0] = if v_sq > zero {
            one / F::sqrt(v_sq)
        } else {
            zero
        };
        s_scalar[1] = if u_sq > zero {
            one / F::sqrt(u_sq)
        } else {
            zero
        };
    }
    sync_cube();
    let inv_v = s_scalar[0];
    let inv_u = s_scalar[1];

    // 2. Write normalized v_out[:, k] and compute u^T (B v) to fix sign.
    let mut u_bv_loc = zero;
    let v_col_base = k * n;
    let mut i2 = tid;
    while i2 < n {
        let vi = q_top[q_base + 2usize * i2] * inv_v;
        let ui = q_top[q_base + 2usize * i2 + 1usize] * inv_u;
        v_out[v_col_base + i2] = vi;
        let mut bvi = d_b[i2] * vi;
        if i2 + 1usize < n {
            let v_next = q_top[q_base + 2usize * (i2 + 1usize)] * inv_v;
            bvi += e_b[i2] * v_next;
        }
        u_bv_loc += ui * bvi;
        i2 += block_size;
    }
    let u_bv = block_reduce_sum::<F>(u_bv_loc, block_size, use_plane, num_warps);
    if tid == 0usize {
        s_scalar[2] = if u_bv < zero { -inv_u } else { inv_u };
    }
    sync_cube();
    let signed_inv_u = s_scalar[2];

    // 3. Write sign-corrected u_out[0..m, k], zero-padding rows n..m directly.
    let u_col_base = k * m;
    let mut r = tid;
    while r < m {
        u_out[u_col_base + r] = if r < n {
            q_top[q_base + 2usize * r + 1usize] * signed_inv_u
        } else {
            zero
        };
        r += block_size;
    }
}

/// Host extraction of `(sigma_desc, U_B, V_B)` from a full `2n x 2n` Jordan–Wielandt
/// eigendecomposition `(vals, q)`, with 2-pass MGS nullspace completion for near-zero modes.
fn extract_jw_uv_host(
    d: &[f64],
    e: &[f64],
    vals: &[f64],
    q: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = d.len();
    let n2 = 2 * n;
    let sigma_max = vals[n2 - 1].abs();
    let null_thresh = 1e-11 * sigma_max;

    let mut sigma = vec![0.0f64; n];
    let mut u_mat = vec![0.0f64; n * n];
    let mut v_mat = vec![0.0f64; n * n];
    let mut num_good = 0usize;

    // Extract clearly positive singular modes (where +sigma and -sigma are well-separated).
    for k in 0..n {
        let col = n2 - 1 - k;
        let s = vals[col].max(0.0);
        if s > null_thresh && sigma_max > 0.0 {
            let base = col * n2;
            let mut u_norm_sq = 0.0f64;
            let mut v_norm_sq = 0.0f64;
            for i in 0..n {
                let vi = q[base + 2 * i];
                let ui = q[base + 2 * i + 1];
                v_mat[k * n + i] = vi;
                u_mat[k * n + i] = ui;
                v_norm_sq += vi * vi;
                u_norm_sq += ui * ui;
            }
            if u_norm_sq > 1e-6 && v_norm_sq > 1e-6 {
                let inv_u = 1.0 / u_norm_sq.sqrt();
                let inv_v = 1.0 / v_norm_sq.sqrt();
                for i in 0..n {
                    u_mat[k * n + i] *= inv_u;
                    v_mat[k * n + i] *= inv_v;
                }
                // Verify sign u^T (B v) >= 0.
                let mut u_bv = 0.0f64;
                for i in 0..n {
                    let bvi = d[i] * v_mat[k * n + i]
                        + if i + 1 < n {
                            e[i] * v_mat[k * n + i + 1]
                        } else {
                            0.0
                        };
                    u_bv += u_mat[k * n + i] * bvi;
                }
                if u_bv < 0.0 {
                    for i in 0..n {
                        u_mat[k * n + i] = -u_mat[k * n + i];
                    }
                }
                sigma[k] = s;
                num_good = k + 1;
            } else {
                break;
            }
        } else {
            break;
        }
    }

    // Complete any near-zero / nullspace modes with exact MGS orthonormality.
    if num_good < n {
        let rem = n - num_good;
        let mut u_cands: Vec<Vec<f64>> = Vec::with_capacity(2 * rem);
        let mut v_cands: Vec<Vec<f64>> = Vec::with_capacity(2 * rem);
        for col in num_good..(n2 - num_good) {
            let base = col * n2;
            let mut uc = Vec::with_capacity(n);
            let mut vc = Vec::with_capacity(n);
            for i in 0..n {
                vc.push(q[base + 2 * i]);
                uc.push(q[base + 2 * i + 1]);
            }
            u_cands.push(uc);
            v_cands.push(vc);
        }
        complete_orthonormal_basis(&mut u_mat, n, num_good, &u_cands);
        complete_orthonormal_basis(&mut v_mat, n, num_good, &v_cands);

        for k in num_good..n {
            let col = n2 - 1 - k;
            let s = vals[col].max(0.0);
            let mut u_bv = 0.0f64;
            for i in 0..n {
                let bvi = d[i] * v_mat[k * n + i]
                    + if i + 1 < n {
                        e[i] * v_mat[k * n + i + 1]
                    } else {
                        0.0
                    };
                u_bv += u_mat[k * n + i] * bvi;
            }
            if u_bv < 0.0 {
                for i in 0..n {
                    u_mat[k * n + i] = -u_mat[k * n + i];
                }
            }
            sigma[k] = if s > 1e-15 * sigma_max { s } else { u_bv.abs() };
        }
    }

    (sigma, u_mat, v_mat)
}

/// Solve the upper bidiagonal SVD $B = U_B \operatorname{diag}(\sigma) V_B^T$ (`n x n`) in `f64`
/// via the Jordan–Wielandt symmetric tridiagonal matrix $T_{2n}$.
///
/// Returns `(sigma_desc, U_B_col_major, V_B_col_major)` (empty vecs if `!compute_vecs`).
pub(crate) fn bidiag_svd<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    d: &[f64],
    e: &[f64],
    compute_vecs: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = d.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    if n == 1 {
        let s = d[0].abs();
        if !compute_vecs {
            return (vec![s], Vec::new(), Vec::new());
        }
        let u0 = if d[0] >= 0.0 { 1.0 } else { -1.0 };
        return (vec![s], vec![u0], vec![1.0]);
    }

    // Build 2n x 2n zero-diagonal Jordan-Wielandt tridiagonal matrix T_{2n}.
    let n2 = 2 * n;
    let td = vec![0.0f64; n2];
    let mut te = vec![0.0f64; n2 - 1];
    for i in 0..n {
        te[2 * i] = d[i];
        if i + 1 < n {
            te[2 * i + 1] = e[i];
        }
    }

    if !compute_vecs {
        let (vals, _) = tridiag_ql(&td, &te, false);
        let sigma: Vec<f64> = (0..n).map(|k| vals[n2 - 1 - k].max(0.0)).collect();
        return (sigma, Vec::new(), Vec::new());
    }

    let (vals, q) = if n <= 24 {
        tridiag_ql(&td, &te, true)
    } else {
        tridiag_stedc::<F>(client, &td, &te)
    };

    extract_jw_uv_host(d, e, &vals, &q)
}

/// Parallel host extraction of `(U_padded_m_x_n, V_n_x_n)` in `f32` from the top `n`
/// Jordan–Wielandt eigenvectors `q_top` (`2n x n` column-major, ascending eigenvalues).
fn extract_jw_uv_top_k_f32(m: usize, d: &[f64], e: &[f64], q_top: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = d.len();
    let n2 = 2 * n;
    let mut u_out = vec![0.0f32; m * n];
    let mut v_out = vec![0.0f32; n * n];
    let pool = stedc_pool();
    let u_ptr = u_out.as_mut_ptr() as usize;
    let v_ptr = v_out.as_mut_ptr() as usize;
    let n_chunks = (pool.n_workers * 2).min(n.div_ceil(8)).max(1);
    let cols_per = n.div_ceil(n_chunks);

    pool.parallel_for(n.div_ceil(cols_per), |ci| {
        let col_start = ci * cols_per;
        let col_end = (col_start + cols_per).min(n);
        for k in col_start..col_end {
            let src_col = n - 1 - k;
            let q_base = src_col * n2;
            let mut v_sq = 0.0f64;
            let mut u_sq = 0.0f64;
            for i in 0..n {
                let vi = q_top[q_base + 2 * i] as f64;
                let ui = q_top[q_base + 2 * i + 1] as f64;
                v_sq += vi * vi;
                u_sq += ui * ui;
            }
            let inv_v = if v_sq > 0.0 { 1.0 / v_sq.sqrt() } else { 0.0 };
            let inv_u = if u_sq > 0.0 { 1.0 / u_sq.sqrt() } else { 0.0 };

            let mut u_bv = 0.0f64;
            // SAFETY: distinct `k` columns across disjoint `col_start..col_end` chunks.
            unsafe {
                let v_col = (v_ptr as *mut f32).add(k * n);
                for i in 0..n {
                    let vi = (q_top[q_base + 2 * i] as f64) * inv_v;
                    let ui = (q_top[q_base + 2 * i + 1] as f64) * inv_u;
                    *v_col.add(i) = vi as f32;
                    let mut bvi = d[i] * vi;
                    if i + 1 < n {
                        let v_next = (q_top[q_base + 2 * (i + 1)] as f64) * inv_v;
                        bvi += e[i] * v_next;
                    }
                    u_bv += ui * bvi;
                }
                let signed_inv_u = if u_bv < 0.0 { -inv_u } else { inv_u };
                let u_col = (u_ptr as *mut f32).add(k * m);
                for r in 0..n {
                    *u_col.add(r) = ((q_top[q_base + 2 * r + 1] as f64) * signed_inv_u) as f32;
                }
            }
        }
    });

    (u_out, v_out)
}

/// Parallel host extraction of `(U_padded_m_x_n, V_n_x_n)` in `f64` from the top `n`
/// Jordan–Wielandt eigenvectors `q_top` (`2n x n` column-major, ascending eigenvalues).
fn extract_jw_uv_top_k_f64(m: usize, d: &[f64], e: &[f64], q_top: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = d.len();
    let n2 = 2 * n;
    let mut u_out = vec![0.0f64; m * n];
    let mut v_out = vec![0.0f64; n * n];
    let pool = stedc_pool();
    let u_ptr = u_out.as_mut_ptr() as usize;
    let v_ptr = v_out.as_mut_ptr() as usize;
    let n_chunks = (pool.n_workers * 2).min(n.div_ceil(8)).max(1);
    let cols_per = n.div_ceil(n_chunks);

    pool.parallel_for(n.div_ceil(cols_per), |ci| {
        let col_start = ci * cols_per;
        let col_end = (col_start + cols_per).min(n);
        for k in col_start..col_end {
            let src_col = n - 1 - k;
            let q_base = src_col * n2;
            let mut v_sq = 0.0f64;
            let mut u_sq = 0.0f64;
            for i in 0..n {
                let vi = q_top[q_base + 2 * i];
                let ui = q_top[q_base + 2 * i + 1];
                v_sq += vi * vi;
                u_sq += ui * ui;
            }
            let inv_v = if v_sq > 0.0 { 1.0 / v_sq.sqrt() } else { 0.0 };
            let inv_u = if u_sq > 0.0 { 1.0 / u_sq.sqrt() } else { 0.0 };

            let mut u_bv = 0.0f64;
            // SAFETY: distinct `k` columns across disjoint `col_start..col_end` chunks.
            unsafe {
                let v_col = (v_ptr as *mut f64).add(k * n);
                for i in 0..n {
                    let vi = q_top[q_base + 2 * i] * inv_v;
                    let ui = q_top[q_base + 2 * i + 1] * inv_u;
                    *v_col.add(i) = vi;
                    let mut bvi = d[i] * vi;
                    if i + 1 < n {
                        let v_next = q_top[q_base + 2 * (i + 1)] * inv_v;
                        bvi += e[i] * v_next;
                    }
                    u_bv += ui * bvi;
                }
                let signed_inv_u = if u_bv < 0.0 { -inv_u } else { inv_u };
                let u_col = (u_ptr as *mut f64).add(k * m);
                for r in 0..n {
                    *u_col.add(r) = q_top[q_base + 2 * r + 1] * signed_inv_u;
                }
            }
        }
    });

    (u_out, v_out)
}

/// Singular vector storage returned by [`bidiag_svd_stage2`]: either already device-resident
/// (after GPU Cuppen D&C) or host-resident (after CPU Cuppen D&C, enabling fused CPU `ormsb`
/// before a single upload).
enum BidiagVecs<F: Float + CubeElement + num_traits::Float> {
    Device(DenseMatrix<F>, DenseMatrix<F>),
    HostF32(Vec<f32>, Vec<f32>),
    HostF64(Vec<f64>, Vec<f64>),
}

/// Solve upper bidiagonal SVD $B = U_B \operatorname{diag}(\sigma) V_B^T$, returning singular
/// vectors on whichever side (host or device) Cuppen D&C completed so two-stage `gesvd` can
/// fuse CPU `ormsb` on host-resident vectors before uploading once.
fn bidiag_svd_stage2<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    m: usize,
    d: &[f64],
    e: &[f64],
    compute_vecs: bool,
) -> Result<(DeviceVec<F>, Option<BidiagVecs<F>>)> {
    let n = d.len();
    if n == 0 {
        return Ok((DeviceVec::zeros(client, 0), None));
    }
    if n == 1 {
        let s: F = num_traits::NumCast::from(d[0].abs()).unwrap();
        let sv = DeviceVec::from_slice(client, &[s]);
        if !compute_vecs {
            return Ok((sv, None));
        }
        let mut u_host = vec![F::new(0.0); m];
        u_host[0] = if d[0] >= 0.0 {
            F::new(1.0)
        } else {
            F::new(-1.0)
        };
        let u_dev = DenseMatrix::from_col_major(client, m, 1, &u_host)?;
        let v_dev = DenseMatrix::from_col_major(client, 1, 1, &[F::new(1.0)])?;
        return Ok((sv, Some(BidiagVecs::Device(u_dev, v_dev))));
    }

    let n2 = 2 * n;
    let td = vec![0.0f64; n2];
    let mut te = vec![0.0f64; n2 - 1];
    for i in 0..n {
        te[2 * i] = d[i];
        if i + 1 < n {
            te[2 * i + 1] = e[i];
        }
    }

    if !compute_vecs {
        let (vals, _) = tridiag_ql(&td, &te, false);
        let sigma_f: Vec<F> = (0..n)
            .map(|k| num_traits::NumCast::from(vals[n2 - 1 - k].max(0.0)).unwrap())
            .collect();
        return Ok((DeviceVec::from_slice(client, &sigma_f), None));
    }

    let min_pos_ratio = if size_of::<F>() == 4 { 1e-6 } else { 1e-11 };
    let stedc_res = if n <= 24 {
        let (vals, q_host) = tridiag_ql(&td, &te, true);
        StedcTopKResult::FullHost { vals, q_host }
    } else {
        tridiag_stedc_top_k_gpu::<F>(client, &td, &te, n, min_pos_ratio)
    };

    match stedc_res {
        StedcTopKResult::TopKDevice { vals, q_dev } => {
            let sigma_f: Vec<F> = (0..n)
                .map(|k| num_traits::NumCast::from(vals[n2 - 1 - k].max(0.0)).unwrap())
                .collect();
            let singular_values = DeviceVec::from_slice(client, &sigma_f);

            let d_f: Vec<F> = d
                .iter()
                .map(|&v| num_traits::NumCast::from(v).unwrap())
                .collect();
            let e_f: Vec<F> = if e.is_empty() {
                vec![F::new(0.0)]
            } else {
                e.iter()
                    .map(|&v| num_traits::NumCast::from(v).unwrap())
                    .collect()
            };
            let d_b_dev = DeviceVec::from_slice(client, &d_f);
            let e_b_dev = DeviceVec::from_slice(client, &e_f);

            let u_dev = DenseMatrix::<F>::uninit(client, m, n);
            let v_dev = DenseMatrix::<F>::uninit(client, n, n);
            let (use_plane, num_warps) = plane_reduce_params(client);
            let q_buf = RawBuf::new(&q_dev, n2 * n);
            let db_buf = RawBuf::new(d_b_dev.handle(), d_b_dev.len());
            let eb_buf = RawBuf::new(e_b_dev.handle(), e_b_dev.len());
            unsafe {
                extract_jw_uv_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(n as u32, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    q_buf.as_arg(),
                    db_buf.as_arg(),
                    eb_buf.as_arg(),
                    u_dev.as_array_arg(),
                    v_dev.as_array_arg(),
                    m as u32,
                    n as u32,
                    REDUCE_BLOCK_SIZE as usize,
                    use_plane,
                    num_warps,
                );
            }

            Ok((singular_values, Some(BidiagVecs::Device(u_dev, v_dev))))
        }
        StedcTopKResult::TopKHostF32 { vals, q_host } => {
            let sigma_f: Vec<F> = (0..n)
                .map(|k| num_traits::NumCast::from(vals[n2 - 1 - k].max(0.0)).unwrap())
                .collect();
            let singular_values = DeviceVec::from_slice(client, &sigma_f);
            let (u_host, v_host) = extract_jw_uv_top_k_f32(m, d, e, &q_host);
            Ok((singular_values, Some(BidiagVecs::HostF32(u_host, v_host))))
        }
        StedcTopKResult::TopKHostF64 { vals, q_host } => {
            let sigma_f: Vec<F> = (0..n)
                .map(|k| num_traits::NumCast::from(vals[n2 - 1 - k].max(0.0)).unwrap())
                .collect();
            let singular_values = DeviceVec::from_slice(client, &sigma_f);
            let (u_host, v_host) = extract_jw_uv_top_k_f64(m, d, e, &q_host);
            Ok((singular_values, Some(BidiagVecs::HostF64(u_host, v_host))))
        }
        StedcTopKResult::FullHost { vals, q_host } => {
            let (sigma_f64, u_b_f64, v_b_f64) = extract_jw_uv_host(d, e, &vals, &q_host);
            let sigma_f: Vec<F> = sigma_f64
                .iter()
                .map(|&v| num_traits::NumCast::from(v).unwrap())
                .collect();
            let singular_values = DeviceVec::from_slice(client, &sigma_f);

            if size_of::<F>() == 4 {
                let u_pad = if m == n {
                    u_b_f64.iter().map(|&v| v as f32).collect()
                } else {
                    let mut pad = vec![0.0f32; m * n];
                    for c in 0..n {
                        for r in 0..n {
                            pad[r + c * m] = u_b_f64[r + c * n] as f32;
                        }
                    }
                    pad
                };
                let v_f32: Vec<f32> = v_b_f64.iter().map(|&v| v as f32).collect();
                Ok((singular_values, Some(BidiagVecs::HostF32(u_pad, v_f32))))
            } else {
                let u_pad = if m == n {
                    u_b_f64
                } else {
                    let mut pad = vec![0.0f64; m * n];
                    for c in 0..n {
                        pad[c * m..c * m + n].copy_from_slice(&u_b_f64[c * n..(c + 1) * n]);
                    }
                    pad
                };
                Ok((singular_values, Some(BidiagVecs::HostF64(u_pad, v_b_f64))))
            }
        }
    }
}

/// GPU-resident upper bidiagonal SVD $B = U_B \operatorname{diag}(\sigma) V_B^T$ returning
/// `(singular_values, Option<(U_padded_m_x_n, V_n_x_n)>)` directly in GPU VRAM.
#[allow(clippy::type_complexity)]
fn bidiag_svd_gpu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    m: usize,
    d: &[f64],
    e: &[f64],
    compute_vecs: bool,
) -> Result<(DeviceVec<F>, Option<(DenseMatrix<F>, DenseMatrix<F>)>)> {
    let n = d.len();
    let (singular_values, vecs_opt) = bidiag_svd_stage2::<F>(client, m, d, e, compute_vecs)?;
    let dev_vecs = match vecs_opt {
        None => None,
        Some(BidiagVecs::Device(u_dev, v_dev)) => Some((u_dev, v_dev)),
        Some(BidiagVecs::HostF32(u_host, v_host)) => {
            let u_h = client.create_from_slice(f32::as_bytes(&u_host));
            let v_h = client.create_from_slice(f32::as_bytes(&v_host));
            Some((
                DenseMatrix::from_raw_handle(u_h, m, n),
                DenseMatrix::from_raw_handle(v_h, n, n),
            ))
        }
        Some(BidiagVecs::HostF64(u_host, v_host)) => {
            if size_of::<F>() == 4 {
                let u_f32: Vec<f32> = u_host.iter().map(|&v| v as f32).collect();
                let v_f32: Vec<f32> = v_host.iter().map(|&v| v as f32).collect();
                let u_h = client.create_from_slice(f32::as_bytes(&u_f32));
                let v_h = client.create_from_slice(f32::as_bytes(&v_f32));
                Some((
                    DenseMatrix::from_raw_handle(u_h, m, n),
                    DenseMatrix::from_raw_handle(v_h, n, n),
                ))
            } else {
                let u_h = client.create_from_slice(f64::as_bytes(&u_host));
                let v_h = client.create_from_slice(f64::as_bytes(&v_host));
                Some((
                    DenseMatrix::from_raw_handle(u_h, m, n),
                    DenseMatrix::from_raw_handle(v_h, n, n),
                ))
            }
        }
    };
    Ok((singular_values, dev_vecs))
}

/// Core SVD for `m >= n` (no transposition needed).
fn gesvd_tall_or_square<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    job: SvdJob,
    a: &DenseMatrix<F>,
) -> Result<SvdResult<F>> {
    let m = a.nrows();
    let n = a.ncols();
    debug_assert!(m >= n);

    if n == 0 {
        return Ok(SvdResult {
            singular_values: DeviceVec::zeros(client, 0),
            u: match job {
                SvdJob::ValuesOnly => None,
                SvdJob::Thin => Some(DenseMatrix::zeros(client, m, 0)),
            },
            vt: match job {
                SvdJob::ValuesOnly => None,
                SvdJob::Thin => Some(DenseMatrix::zeros(client, 0, n)),
            },
        });
    }

    // Chan's R-SVD: for tall matrices (m > 1.6 * n), reduce via QR first.
    if m * CHAN_RSVD_DEN > n * CHAN_RSVD_NUM {
        let mut qr = a.clone_device(client);
        let tau = geqrf(client, &mut qr)?;

        let r_mat = DenseMatrix::<F>::uninit(client, n, n);
        let (grid, dim) = launch_config_1d(n * n);
        unsafe {
            extract_upper_r_kernel::launch_unchecked::<F>(
                client,
                grid,
                dim,
                qr.as_array_arg(),
                r_mat.as_array_arg(),
                n as u32,
                qr.ld() as u32,
            );
        }

        let r_svd = gesvd_tall_or_square(client, job, &r_mat)?;
        let u = match (job, r_svd.u) {
            (SvdJob::Thin, Some(u_r)) => {
                let mut u_full = DenseMatrix::<F>::uninit(client, m, n);
                let (g2, d2) = launch_config_1d(m * n);
                unsafe {
                    pad_top_rows_kernel::launch_unchecked::<F>(
                        client,
                        g2,
                        d2,
                        u_r.as_array_arg(),
                        u_full.as_array_arg(),
                        m as u32,
                        n as u32,
                        n as u32,
                    );
                }
                ormqr(client, Transpose::NoTrans, &qr, &tau, &mut u_full)?;
                Some(u_full)
            }
            _ => None,
        };

        return Ok(SvdResult {
            singular_values: r_svd.singular_values,
            u,
            vt: r_svd.vt,
        });
    }

    let compute_vecs = job == SvdJob::Thin;

    // Two-stage BLAS-3 bidiagonalization (`ge2gb` -> `gb2bd` -> `bidiag_svd_gpu` -> `ormsb` +
    // `ormqr`) for `n >= GE2GB_MIN_N`: replaces ~2*n sequential GEMV launches with O(n/32)
    // BLAS-3 GEMM trailing updates and keeps singular vector extraction 100% GPU-resident.
    if n >= GE2GB_MIN_N {
        let prof = crate::two_stage::spectral_profile_on();
        if prof {
            let _ = crate::context::sync_device(client);
        }
        let t_ge2gb_0 = std::time::Instant::now();
        // Stage 1 (GPU BLAS-3): A = Q_1 * B_band * P_1^T.
        let out = ge2gb_gpu(client, a)?;
        let t_ge2gb = if prof {
            let _ = crate::context::sync_device(client);
            t_ge2gb_0.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };
        let t_d2h_0 = std::time::Instant::now();
        let band_host = out.band_dev.to_vec(client)?;
        let t_d2h = if prof {
            t_d2h_0.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };

        let b = TWO_STAGE_BAND;
        let n_p = n - b;
        // Pad k_p to n_p when 4-aligned (taup_dev[n_p - 1] == 0.0 is a no-op identity reflector)
        // so ormqr_submatrix hits the 100% vec4 GEMM fast path.
        let k_p = if n_p.is_multiple_of(4) && n.is_multiple_of(4) {
            n_p
        } else {
            out.n_ref_p
        };

        // Overlap GPU Stage-1 `ormqr` panel prep (`extract_y` + `syrk` + `larft`) for BOTH Q_1
        // and P_1 with CPU Stage-2 `gb2bd_cpu` so the GPU runs while the CPU chases bulges.
        let t_prep_0 = std::time::Instant::now();
        let (prep_left, prep_right) = if compute_vecs {
            let work_buf = RawBuf::new(out.work.handle(), out.work.len());
            let tauq_buf = RawBuf::new(out.tauq_dev.handle(), n);
            let pl =
                prepare_ormqr_wide_panels::<F>(client, m, n, n, work_buf, 0, out.ld_work, tauq_buf);
            let pr = if k_p > 0 {
                let p_buf = RawBuf::new(out.p_work.handle(), out.p_work.len());
                let taup_buf = RawBuf::new(out.taup_dev.handle(), k_p);
                prepare_ormqr_wide_panels::<F>(client, n_p, k_p, n, p_buf, 0, out.ld_p, taup_buf)
            } else {
                None
            };
            if pl.is_some() || pr.is_some() {
                let _ = client.flush();
            }
            (pl, pr)
        } else {
            (None, None)
        };
        let t_prep = if prof {
            let _ = crate::context::sync_device(client);
            t_prep_0.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };

        // Stage 2 (pipelined multi-threaded CPU AVX2): B_band = Q_2 * B * P_2^T.
        let t_gb2bd_0 = std::time::Instant::now();
        let (d_f64, e_f64, bt_opt) = gb2bd_cpu(&band_host, n, b, compute_vecs);
        let t_gb2bd = if prof {
            t_gb2bd_0.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };

        // Upload Stage-2 back-transform schedules before bidiag SVD only when Cuppen D&C will run
        // on GPU (`n >= stedc_gpu_gemm_threshold(client)` since Jordan-Wielandt has `n1 = n`).
        let will_use_gpu_stedc = n >= stedc_gpu_gemm_threshold(client);
        let uploaded_bt = if will_use_gpu_stedc {
            bt_opt.as_ref().map(|(bt_left, bt_right)| {
                let up_l = upload_band_back_transform::<F>(client, bt_left);
                let up_r = upload_band_back_transform::<F>(client, bt_right);
                let _ = client.flush();
                (up_l, up_r)
            })
        } else {
            None
        };

        // Bidiagonal SVD via half-spectrum Jordan-Wielandt Cuppen D&C.
        let t_bsvd_0 = std::time::Instant::now();
        let (singular_values, vecs_opt) =
            bidiag_svd_stage2::<F>(client, m, &d_f64, &e_f64, compute_vecs)?;
        let t_bsvd = if prof {
            if matches!(vecs_opt, Some(BidiagVecs::Device(_, _))) {
                let _ = crate::context::sync_device(client);
            }
            t_bsvd_0.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };

        if !compute_vecs {
            return Ok(SvdResult {
                singular_values,
                u: None,
                vt: None,
            });
        }

        let vecs = vecs_opt.expect("compute_vecs produces (U, V)");
        let (bt_left, bt_right) = bt_opt.expect("compute_vecs produces (bt_left, bt_right)");

        enum PendingV<F: Float + CubeElement + num_traits::Float> {
            Device(DenseMatrix<F>),
            HostF32(Vec<f32>),
            HostF64(Vec<f64>),
        }

        // Stage 3a (Left): U <- Q_1 * (Q_2 * [U_B; 0]).
        let t_ormsb_l_0 = std::time::Instant::now();
        let (u_dev, pending_v, up_right_opt) = match vecs {
            BidiagVecs::HostF32(mut u_host, v_host) => {
                ormsb_cpu_f32(&bt_left, &mut u_host, m, n);
                let u_h = client.create_from_slice(f32::as_bytes(&u_host));
                (
                    DenseMatrix::from_raw_handle(u_h, m, n),
                    PendingV::HostF32(v_host),
                    None,
                )
            }
            BidiagVecs::HostF64(mut u_host, v_host) => {
                let u_dev = if size_of::<F>() == 4 {
                    let mut u_f32: Vec<f32> = u_host.iter().map(|&v| v as f32).collect();
                    ormsb_cpu_f32(&bt_left, &mut u_f32, m, n);
                    let u_h = client.create_from_slice(f32::as_bytes(&u_f32));
                    DenseMatrix::from_raw_handle(u_h, m, n)
                } else {
                    ormsb_cpu_f64(&bt_left, &mut u_host, m, n);
                    let u_h = client.create_from_slice(f64::as_bytes(&u_host));
                    DenseMatrix::from_raw_handle(u_h, m, n)
                };
                (u_dev, PendingV::HostF64(v_host), None)
            }
            BidiagVecs::Device(u_dev, v_dev) => {
                let (up_left, up_right) = uploaded_bt.unwrap_or_else(|| {
                    (
                        upload_band_back_transform::<F>(client, &bt_left),
                        upload_band_back_transform::<F>(client, &bt_right),
                    )
                });
                ormsb_uploaded_gpu::<F>(client, &up_left, u_dev.raw_buf(), m, n);
                (u_dev, PendingV::Device(v_dev), Some(up_right))
            }
        };
        let t_ormsb_l = if prof {
            let _ = crate::context::sync_device(client);
            t_ormsb_l_0.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };
        let t_ormqr_l_0 = std::time::Instant::now();
        if let Some(ref prep) = prep_left {
            prep.apply(client, Transpose::NoTrans, u_dev.raw_buf(), 0, m, n);
        } else {
            let work_buf = RawBuf::new(out.work.handle(), out.work.len());
            let tauq_buf = RawBuf::new(out.tauq_dev.handle(), n);
            ormqr_submatrix::<F>(
                client,
                Transpose::NoTrans,
                m,
                n,
                n,
                work_buf,
                0,
                out.ld_work,
                tauq_buf,
                u_dev.raw_buf(),
                0,
                m,
            );
        }
        // When `V` is host-resident, kick `ormqr_l` onto the GPU now so it overlaps 100% with
        // CPU `ormsb_r`!
        if !prof && !matches!(pending_v, PendingV::Device(_)) {
            let _ = client.flush();
        }
        let t_ormqr_l = if prof {
            let _ = crate::context::sync_device(client);
            t_ormqr_l_0.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };

        // Stage 3b (Right): V <- P_1 * (P_2 * V_B), then Vt = V^T.
        let t_ormsb_r_0 = std::time::Instant::now();
        let v_dev = match pending_v {
            PendingV::HostF32(mut v_host) => {
                ormsb_cpu_f32(&bt_right, &mut v_host, n, n);
                let v_h = client.create_from_slice(f32::as_bytes(&v_host));
                DenseMatrix::from_raw_handle(v_h, n, n)
            }
            PendingV::HostF64(mut v_host) => {
                if size_of::<F>() == 4 {
                    let mut v_f32: Vec<f32> = v_host.iter().map(|&v| v as f32).collect();
                    ormsb_cpu_f32(&bt_right, &mut v_f32, n, n);
                    let v_h = client.create_from_slice(f32::as_bytes(&v_f32));
                    DenseMatrix::from_raw_handle(v_h, n, n)
                } else {
                    ormsb_cpu_f64(&bt_right, &mut v_host, n, n);
                    let v_h = client.create_from_slice(f64::as_bytes(&v_host));
                    DenseMatrix::from_raw_handle(v_h, n, n)
                }
            }
            PendingV::Device(v_dev) => {
                let up_right = up_right_opt
                    .unwrap_or_else(|| upload_band_back_transform::<F>(client, &bt_right));
                ormsb_uploaded_gpu::<F>(client, &up_right, v_dev.raw_buf(), n, n);
                v_dev
            }
        };
        let t_ormsb_r = if prof {
            let _ = crate::context::sync_device(client);
            t_ormsb_r_0.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };
        let t_ormqr_r_0 = std::time::Instant::now();
        if let Some(ref prep) = prep_right {
            prep.apply(client, Transpose::NoTrans, v_dev.raw_buf(), b, n, n);
        } else if k_p > 0 {
            let p_buf = RawBuf::new(out.p_work.handle(), out.p_work.len());
            let taup_buf = RawBuf::new(out.taup_dev.handle(), k_p);
            ormqr_submatrix::<F>(
                client,
                Transpose::NoTrans,
                n_p,
                k_p,
                n,
                p_buf,
                0,
                out.ld_p,
                taup_buf,
                v_dev.raw_buf(),
                b,
                n,
            );
        }
        let t_ormqr_r = if prof {
            let _ = crate::context::sync_device(client);
            t_ormqr_r_0.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };

        let t_tr_0 = std::time::Instant::now();
        let vt_dev = DenseMatrix::<F>::uninit(client, n, n);
        let (gt, dt) = launch_config_1d(n * n);
        unsafe {
            dense_transpose_kernel::launch_unchecked::<F>(
                client,
                gt,
                dt,
                v_dev.as_array_arg(),
                vt_dev.as_array_arg(),
                n as u32,
                n as u32,
                n as u32,
            );
        }
        if prof {
            let _ = crate::context::sync_device(client);
            let t_tr = t_tr_0.elapsed().as_secs_f64() * 1e3;
            let tot = t_ge2gb
                + t_d2h
                + t_prep
                + t_gb2bd
                + t_bsvd
                + t_ormsb_l
                + t_ormqr_l
                + t_ormsb_r
                + t_ormqr_r
                + t_tr;
            let prec = if core::mem::size_of::<F>() == 4 {
                "f32"
            } else {
                "f64"
            };
            println!(
                "[SPECTRAL_PROFILE] gesvd({prec}, {m}x{n}, prep=({},{})): sum={tot:.3}ms | ge2gb={t_ge2gb:.3} d2h={t_d2h:.3} ormqr_prep={t_prep:.3} gb2bd={t_gb2bd:.3} bidiag_svd={t_bsvd:.3} ormsb_l={t_ormsb_l:.3} ormqr_l={t_ormqr_l:.3} ormsb_r={t_ormsb_r:.3} ormqr_r={t_ormqr_r:.3} tr={t_tr:.3}",
                prep_left.is_some(),
                prep_right.is_some(),
            );
        }

        return Ok(SvdResult {
            singular_values,
            u: Some(u_dev),
            vt: Some(vt_dev),
        });
    }

    // Single-stage path (`n < GE2GB_MIN_N`):
    // 1. Copy A into tightly-packed working matrix (ld = m) and run GPU blocked gebrd.
    let mut work = a.clone_device(client);
    let (d_dev, e_dev, tauq_dev, taup_dev) = gebrd_gpu(client, &mut work);

    // 2. Solve upper bidiagonal SVD in f64.
    let d_host = d_dev.to_vec(client)?;
    let e_host = e_dev.to_vec(client)?;
    let d_f64: Vec<f64> = d_host
        .iter()
        .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap())
        .collect();
    let e_f64: Vec<f64> = if n > 1 {
        e_host[..n - 1]
            .iter()
            .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap())
            .collect()
    } else {
        Vec::new()
    };

    let (singular_values, vecs_opt) = bidiag_svd_gpu::<F>(client, m, &d_f64, &e_f64, compute_vecs)?;

    if !compute_vecs {
        return Ok(SvdResult {
            singular_values,
            u: None,
            vt: None,
        });
    }

    let (u_dev, v_dev) = vecs_opt.expect("compute_vecs produces (U, V)");

    // 3. Back-transform left singular vectors: U = Q_B * [U_B; 0] (m x n).
    let tauq_buf = RawBuf::new(tauq_dev.handle(), n);
    ormqr_submatrix::<F>(
        client,
        Transpose::NoTrans,
        m,
        n,
        n,
        work.raw_buf(),
        0,
        m,
        tauq_buf,
        u_dev.raw_buf(),
        0,
        m,
    );

    // 4. Back-transform right singular vectors: V = P_B * V_B, then Vt = V^T (n x n).
    if n > 1 {
        let nm1 = n - 1;
        let p_ref = DenseMatrix::<F>::uninit(client, nm1, nm1);
        let (g, d) = launch_config_1d(nm1 * nm1);
        unsafe {
            extract_right_reflectors_kernel::launch_unchecked::<F>(
                client,
                g,
                d,
                work.as_array_arg(),
                p_ref.as_array_arg(),
                m as u32,
                nm1 as u32,
            );
        }
        let taup_buf = RawBuf::new(taup_dev.handle(), nm1);
        ormqr_submatrix::<F>(
            client,
            Transpose::NoTrans,
            nm1,
            nm1,
            n,
            p_ref.raw_buf(),
            0,
            nm1,
            taup_buf,
            v_dev.raw_buf(),
            1,
            n,
        );
    }

    let vt_dev = DenseMatrix::<F>::uninit(client, n, n);
    let (gt, dt) = launch_config_1d(n * n);
    unsafe {
        dense_transpose_kernel::launch_unchecked::<F>(
            client,
            gt,
            dt,
            v_dev.as_array_arg(),
            vt_dev.as_array_arg(),
            n as u32,
            n as u32,
            n as u32,
        );
    }

    Ok(SvdResult {
        singular_values,
        u: Some(u_dev),
        vt: Some(vt_dev),
    })
}

/// Compute the Singular Value Decomposition `A = U Σ Vᵀ` (`A = U diag(σ) Vᵀ`) of a general real
/// `m × n` dense matrix `a` (`gesvd`).
///
/// # Algorithm
/// - **Wide matrices (`m < n`)**: Transposes `A` on GPU, computes the thin SVD of `Aᵀ = U_t Σ V_tᵀ`,
///   and returns `U = V_tᵀᵀ` and `Vᵀ = U_tᵀ`.
/// - **Tall matrices (`m > 1.6 n`)**: Applies Chan's R-SVD pre-reduction — computes a thin QR
///   factorization `A = Q R` (`geqrf`), runs the square SVD of `R` (`n × n`), and back-transforms
///   `U ← Q U_R` (`ormqr`).
/// - **Square / near-square matrices**: Executes GPU blocked Golub–Kahan Householder
///   bidiagonalization (`gebrd` / `labrd`, panel width 32) reducing `A = Q_B B P_Bᵀ`, solves the
///   bidiagonal singular spectrum via the Jordan–Wielandt symmetric tridiagonal embedding using
///   implicit QL (for [`SvdJob::ValuesOnly`] or small sizes) or Divide-and-Conquer with GPU GEMM
///   merging (for [`SvdJob::Thin`]), and applies GPU blocked compact-WY back-transformation
///   (`ormbr`).
///
/// # Parameters
/// - `client`: CubeCL compute client used to allocate device buffers and launch GPU kernels.
/// - `job`: Singular vector computation mode — [`SvdJob::ValuesOnly`] computes only `σ`, while
///   [`SvdJob::Thin`] also computes economy factors `U` (`m × k`) and `Vᵀ` (`k × n`),
///   `k = min(m, n)`.
/// - `a`: Real `m × n` column-major [`DenseMatrix`] on device (not modified).
///
/// # Returns
/// A [`SvdResult`] containing non-negative singular values in descending order
/// (`σ₀ ≥ σ₁ ≥ … ≥ σₖ₋₁ ≥ 0`) and, when `job == SvdJob::Thin`, orthonormal `U` (`Uᵀ U = Iₖ`) and
/// `Vᵀ` (`Vᵀ V = Iₖ`). Degenerate empty matrices (`m == 0` or `n == 0`) return empty outputs.
///
/// # Errors
/// Propagates device/BLAS errors from internal QR or GEMM operations if allocation or kernel
/// dispatch fails.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §5.4 & §8.6. Johns
///   Hopkins University Press.
/// - Chan, T. F. (1982). An improved algorithm for computing the singular value decomposition.
///   *ACM Transactions on Mathematical Software*, 8(1), 72–83.
/// - Gu, M., & Eisenstat, S. C. (1995). A divide-and-conquer algorithm for the bidiagonal SVD.
///   *SIAM Journal on Matrix Analysis and Applications*, 16(1), 79–92.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `dgesvd`/`sgesvd`. SIAM.
pub fn gesvd<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    job: SvdJob,
    a: &DenseMatrix<F>,
) -> Result<SvdResult<F>> {
    crate::context::require_float_support::<F>(client, "gesvd")?;
    let m = a.nrows();
    let n = a.ncols();

    if m >= n {
        return gesvd_tall_or_square(client, job, a);
    }

    // Wide matrix (m < n): transpose A -> At (n x m, tall), compute SVD(At), transpose factors.
    let at = DenseMatrix::<F>::uninit(client, n, m);
    if m * n > 0 {
        let (g, d) = launch_config_1d(m * n);
        unsafe {
            dense_transpose_kernel::launch_unchecked::<F>(
                client,
                g,
                d,
                a.as_array_arg(),
                at.as_array_arg(),
                m as u32,
                n as u32,
                a.ld() as u32,
            );
        }
    }

    let at_svd = gesvd_tall_or_square(client, job, &at)?;
    if job == SvdJob::ValuesOnly {
        return Ok(SvdResult {
            singular_values: at_svd.singular_values,
            u: None,
            vt: None,
        });
    }

    let u_t = at_svd.u.unwrap(); // n x m
    let vt_t = at_svd.vt.unwrap(); // m x m

    // U = vt_t^T (m x m), Vt = u_t^T (m x n).
    let u = DenseMatrix::<F>::uninit(client, m, m);
    if m * m > 0 {
        let (g, d) = launch_config_1d(m * m);
        unsafe {
            dense_transpose_kernel::launch_unchecked::<F>(
                client,
                g,
                d,
                vt_t.as_array_arg(),
                u.as_array_arg(),
                m as u32,
                m as u32,
                vt_t.ld() as u32,
            );
        }
    }

    let vt = DenseMatrix::<F>::uninit(client, m, n);
    if m * n > 0 {
        let (g, d) = launch_config_1d(n * m);
        unsafe {
            dense_transpose_kernel::launch_unchecked::<F>(
                client,
                g,
                d,
                u_t.as_array_arg(),
                vt.as_array_arg(),
                n as u32,
                m as u32,
                u_t.ld() as u32,
            );
        }
    }

    Ok(SvdResult {
        singular_values: at_svd.singular_values,
        u: Some(u),
        vt: Some(vt),
    })
}

// ============================================================================
// Divide-and-Conquer SVD Least Squares (`gelsd`, `gelsd_mat`)
// ============================================================================

/// Result of the single-right-hand-side SVD minimum-norm least-squares solver [`gelsd`].
///
/// Used for overdetermined regression, underdetermined minimum-norm interpolation, and
/// rank-deficient or ill-conditioned linear systems where normal equations or QR without column
/// pivoting lose accuracy. Computes `x = A⁺ b = V Σ⁺ Uᵀ b` using a truncated singular value
/// threshold `rcond`.
pub struct GelsdResult<F: Float> {
    /// Minimum-2-norm solution vector `x` on device (length `n`) minimizing `‖A x - b‖₂` and,
    /// among all minimizers, minimizing `‖x‖₂`.
    pub x: DeviceVec<F>,
    /// Singular values of `A` on device in descending order (`σ₀ ≥ … ≥ σₖ₋₁ ≥ 0`, length
    /// `k = min(m, n)`).
    pub singular_values: DeviceVec<F>,
    /// Effective numerical rank of `A`: the number of singular values strictly greater than
    /// `rcond_eff · σ₀`.
    pub rank: usize,
}

/// Result of the multi-right-hand-side SVD minimum-norm least-squares solver [`gelsd_mat`].
///
/// Used for batch rank-deficient least-squares regression, multivariate calibration, and
/// Moore–Penrose pseudoinverse application `X = A⁺ B = V Σ⁺ Uᵀ B` across `nrhs` right-hand sides
/// simultaneously while sharing a single SVD of `A`.
pub struct GelsdMatResult<F: Float> {
    /// Minimum-Frobenius-norm solution matrix `X` on device (`n × nrhs`) minimizing `‖A X - B‖_F`
    /// with each column `X[:, j]` having minimum 2-norm among all minimizers of `‖A x - B[:, j]‖₂`.
    pub x: DenseMatrix<F>,
    /// Singular values of `A` on device in descending order (`σ₀ ≥ … ≥ σₖ₋₁ ≥ 0`, length
    /// `k = min(m, n)`).
    pub singular_values: DeviceVec<F>,
    /// Effective numerical rank of `A`: the number of singular values strictly greater than
    /// `rcond_eff · σ₀`.
    pub rank: usize,
}

/// Scale vector `y[i] *= scale[i]`.
#[cube(launch_unchecked)]
fn scale_vec_elemwise_kernel<F: Float + CubeElement>(scale: &[F], y: &mut [F], k_u32: u32) {
    let k = k_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < k {
        y[i] = y[i] * scale[i];
        i += stride;
    }
}

/// Scale rows of column-major `Y` (`k x nrhs`, `ld = k`): `Y[r + c * k] *= scale[r]`.
#[cube(launch_unchecked)]
fn scale_mat_rows_kernel<F: Float + CubeElement>(
    scale: &[F],
    y: &mut [F],
    k_u32: u32,
    nrhs_u32: u32,
) {
    let k = k_u32 as usize;
    let nrhs = nrhs_u32 as usize;
    let total = k * nrhs;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % k;
        y[idx] = y[idx] * scale[r];
        idx += stride;
    }
}

fn compute_svd_inv_scale<F: Float + num_traits::Float>(
    sv: &[F],
    m: usize,
    n: usize,
    rcond: Option<f64>,
) -> (Vec<F>, usize) {
    let k = sv.len();
    if k == 0 {
        return (Vec::new(), 0);
    }
    let s_max = sv[0].to_f64().unwrap_or(0.0);
    if !s_max.is_finite() || s_max <= 0.0 {
        return (vec![F::new(0.0); k], 0);
    }
    let eps = if size_of::<F>() == 4 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    };
    let rcond_eff = rcond
        .filter(|&r| r.is_finite() && r >= 0.0)
        .unwrap_or_else(|| (m.max(n) as f64) * eps);
    let thresh = rcond_eff * s_max;

    let mut inv = Vec::with_capacity(k);
    let mut rank = 0usize;
    for &s in sv {
        let sf = s.to_f64().unwrap_or(0.0);
        if sf > thresh {
            rank += 1;
            let inv_val = 1.0 / sf;
            inv.push(F::new(inv_val as f32) + F::new((inv_val - (inv_val as f32) as f64) as f32));
        } else {
            inv.push(F::new(0.0));
        }
    }
    (inv, rank)
}

/// Solve the general (possibly rank-deficient, overdetermined, or underdetermined) linear
/// least-squares problem `min_x ‖A x - b‖₂` via divide-and-conquer SVD ([`gesvd`]), returning
/// the **minimum-2-norm** solution `x = A⁺ b = V Σ⁺ Uᵀ b` and effective numerical rank.
///
/// Mirrors LAPACK `dgelsd`/`sgelsd`.
///
/// # Algorithm
/// 1. Computes the economy SVD `A = U diag(σ) Vᵀ` via [`gesvd`] with [`SvdJob::Thin`].
/// 2. Determines the effective numerical rank `r` by zeroing singular values
///    `σᵢ ≤ rcond_eff · σ₀`, where `rcond_eff = rcond` if finite and non-negative, or
///    `max(m, n) · ε` otherwise (with `ε = f32::EPSILON` or `f64::EPSILON`).
/// 3. Evaluates `y = Uᵀ b` via GPU `gemv`, scales `y[i] ← σᵢ⁻¹ y[i]` for `i < r` (and `0` for
///    `i ≥ r`), and back-projects `x = V y = (Vᵀ)ᵀ y` via GPU `gemv`.
///
/// # Parameters
/// - `client`: CubeCL compute client used to allocate buffers and launch GPU kernels.
/// - `a`: Real `m × n` column-major design matrix on device (not modified).
/// - `b`: Right-hand-side vector on device of length `m`.
/// - `rcond`: Optional relative singular-value cutoff threshold. Passing `None` (or a negative /
///   non-finite value) selects the machine-precision default `max(m, n) · ε`.
///
/// # Returns
/// A [`GelsdResult`] containing the minimum-2-norm solution `x` (length `n`), all `min(m, n)`
/// descending singular values of `A`, and the effective numerical `rank`.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `b.len() != a.nrows()`.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §5.5. Johns Hopkins
///   University Press.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `dgelsd`/`sgelsd`. SIAM.
pub fn gelsd<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DeviceVec<F>,
    rcond: Option<f64>,
) -> Result<GelsdResult<F>> {
    crate::context::require_float_support::<F>(client, "gelsd")?;
    let m = a.nrows();
    let n = a.ncols();
    if b.len() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gelsd b length",
            expected: m,
            actual: b.len(),
        });
    }
    if m == 0 || n == 0 {
        return Ok(GelsdResult {
            x: DeviceVec::zeros(client, n),
            singular_values: DeviceVec::zeros(client, 0),
            rank: 0,
        });
    }

    let svd = gesvd(client, SvdJob::Thin, a)?;
    let u = svd.u.expect("SvdJob::Thin produces U");
    let vt = svd.vt.expect("SvdJob::Thin produces Vt");
    let k = m.min(n);

    let sv_host = svd.singular_values.to_vec(client)?;
    let (inv_host, rank) = compute_svd_inv_scale(&sv_host, m, n, rcond);
    if rank == 0 {
        return Ok(GelsdResult {
            x: DeviceVec::zeros(client, n),
            singular_values: svd.singular_values,
            rank: 0,
        });
    }

    // y = U^T * b (length k)
    let mut y = DeviceVec::<F>::zeros(client, k);
    gemv(
        client,
        Transpose::Trans,
        F::new(1.0),
        &u,
        b,
        F::new(0.0),
        &mut y,
    )?;

    // y[i] *= inv_sigma[i]
    let inv_dev = DeviceVec::<F>::from_slice(client, &inv_host);
    let (cc, cd) = launch_config_1d(k);
    unsafe {
        scale_vec_elemwise_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            inv_dev.as_array_arg(),
            y.as_array_arg(),
            k as u32,
        );
    }

    // x = V * y = (Vt)^T * y (length n)
    let mut x = DeviceVec::<F>::zeros(client, n);
    gemv(
        client,
        Transpose::Trans,
        F::new(1.0),
        &vt,
        &y,
        F::new(0.0),
        &mut x,
    )?;

    Ok(GelsdResult {
        x,
        singular_values: svd.singular_values,
        rank,
    })
}

/// Multi-right-hand-side divide-and-conquer SVD minimum-norm least-squares solver
/// `min_X ‖A X - B‖_F`, returning `X = A⁺ B = V Σ⁺ Uᵀ B` (`n × nrhs`) and the effective numerical
/// rank.
///
/// Mirrors LAPACK `dgelsd`/`sgelsd` for multiple right-hand sides, reusing a single economy SVD of
/// `A` across all `nrhs` columns of `B`.
///
/// # Algorithm
/// 1. Computes the economy SVD `A = U diag(σ) Vᵀ` via [`gesvd`] with [`SvdJob::Thin`].
/// 2. Computes the effective numerical rank `r` using threshold `rcond_eff · σ₀` (defaulting to
///    `max(m, n) · ε` when `rcond` is `None`, negative, or non-finite).
/// 3. Computes `Y = Uᵀ B` (`k × nrhs`) via GPU `gemm`, scales each row `i < r` by `σᵢ⁻¹` (and
///    zeros rows `i ≥ r`), and back-projects `X = V Y = (Vᵀ)ᵀ Y` (`n × nrhs`) via GPU `gemm`.
///
/// # Parameters
/// - `client`: CubeCL compute client used to allocate buffers and launch GPU kernels.
/// - `a`: Real `m × n` column-major design matrix on device (not modified).
/// - `b`: Real `m × nrhs` column-major right-hand-side matrix on device (not modified).
/// - `rcond`: Optional relative singular-value cutoff threshold. Passing `None` (or a negative /
///   non-finite value) selects the machine-precision default `max(m, n) · ε`.
///
/// # Returns
/// A [`GelsdMatResult`] containing the `n × nrhs` minimum-Frobenius-norm solution `X`, all
/// `min(m, n)` descending singular values of `A`, and the effective numerical `rank`.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != a.nrows()`.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §5.5. Johns Hopkins
///   University Press.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `dgelsd`/`sgelsd`. SIAM.
pub fn gelsd_mat<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DenseMatrix<F>,
    rcond: Option<f64>,
) -> Result<GelsdMatResult<F>> {
    crate::context::require_float_support::<F>(client, "gelsd_mat")?;
    let m = a.nrows();
    let n = a.ncols();
    let nrhs = b.ncols();
    if b.nrows() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gelsd_mat B nrows",
            expected: m,
            actual: b.nrows(),
        });
    }
    if m == 0 || n == 0 || nrhs == 0 {
        return Ok(GelsdMatResult {
            x: DenseMatrix::zeros(client, n, nrhs),
            singular_values: DeviceVec::zeros(client, m.min(n)),
            rank: 0,
        });
    }

    let svd = gesvd(client, SvdJob::Thin, a)?;
    let u = svd.u.expect("SvdJob::Thin produces U");
    let vt = svd.vt.expect("SvdJob::Thin produces Vt");
    let k = m.min(n);

    let sv_host = svd.singular_values.to_vec(client)?;
    let (inv_host, rank) = compute_svd_inv_scale(&sv_host, m, n, rcond);
    if rank == 0 {
        return Ok(GelsdMatResult {
            x: DenseMatrix::zeros(client, n, nrhs),
            singular_values: svd.singular_values,
            rank: 0,
        });
    }

    // Y = U^T * B (k x nrhs)
    let mut y = DenseMatrix::<F>::zeros(client, k, nrhs);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        &u,
        b,
        F::new(0.0),
        &mut y,
    )?;

    // Y[i, :] *= inv_sigma[i]
    let inv_dev = DeviceVec::<F>::from_slice(client, &inv_host);
    let (cc, cd) = launch_config_1d(k * nrhs);
    unsafe {
        scale_mat_rows_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            inv_dev.as_array_arg(),
            y.as_array_arg(),
            k as u32,
            nrhs as u32,
        );
    }

    // X = (Vt)^T * Y (n x nrhs)
    let mut x = DenseMatrix::<F>::zeros(client, n, nrhs);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        &vt,
        &y,
        F::new(0.0),
        &mut x,
    )?;

    Ok(GelsdMatResult {
        x,
        singular_values: svd.singular_values,
        rank,
    })
}
