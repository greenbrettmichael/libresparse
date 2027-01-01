//! Dense symmetric eigensolvers (`syevd` and `sygvd`) for standard and generalized
//! symmetric-definite eigenproblems on GPU.
//!
//! # Solvers
//! - [`syevd`]: Standard real symmetric eigendecomposition `A V = V Λ` (equivalently
//!   `A = V Λ Vᵀ` with `Vᵀ V = I`) via GPU blocked Householder tridiagonalization (`sytrd`),
//!   Cuppen Divide-and-Conquer (`stedc`) with Gu–Eisenstat secular equation solver and GPU GEMM
//!   eigenvector merging (or implicit QL for eigenvalues-only / small sizes), and GPU blocked
//!   compact-WY back-transformation (`ormtr`).
//! - [`sygvd`]: Generalized symmetric-definite eigendecomposition (`A X = B X Λ`, `A B X = X Λ`,
//!   or `B A X = X Λ`, with symmetric positive-definite `B`) via GPU Cholesky factorization of
//!   `B`, two-sided triangular reduction to standard symmetric form, [`syevd`], and triangular
//!   back-transformation.
//!
//! # Conventions
//! Conventions match LAPACK (`dsyevd`/`ssyevd`, `dsygvd`/`ssygvd`) and NVIDIA cuSOLVER
//! (`cusolverDn*syevd`, `cusolverDn*sygvd`):
//! - Reads only the triangle specified by `uplo` (`Uplo::Lower` or `Uplo::Upper`).
//! - Returns eigenvalues in ascending algebraic order (`λ₀ ≤ λ₁ ≤ … ≤ λₙ₋₁`).
//! - When [`EigJob::ValuesAndVectors`] is requested for [`syevd`], column `j` of
//!   `eigenvectors` (`V`) is the unit-norm eigenvector for `eigenvalues[j]` satisfying
//!   `A = V diag(λ) Vᵀ` and `Vᵀ V = I`.
//!
//! # References
//! - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins
//!   University Press.
//! - Cuppen, J. J. M. (1981). A divide and conquer method for the symmetric tridiagonal
//!   eigenproblem. *Numerische Mathematik*, 36(2), 177–195.
//! - Gu, M., & Eisenstat, S. C. (1995). A divide-and-conquer algorithm for the symmetric
//!   tridiagonal eigenproblem. *SIAM Journal on Matrix Analysis and Applications*, 16(1), 172–191.
//! - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.). SIAM.

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::{REDUCE_BLOCK_SIZE, block_reduce_max, block_reduce_sum, plane_reduce_params};
use crate::blas3::{gemm, gemm_submatrix, gemm_tri_submatrix, trsm};
use crate::cholesky::{
    CholeskyStatus, build_tri_diag_inverses, potrf_uplo_device_status, trsm_left_with_inverses,
    trsm_right_with_inverses,
};
use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::{Diag, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::qr::{ormqr_submatrix, prepare_ormqr_wide_panels};
use crate::types::{DeviceVec, launch_config_1d};

/// Panel width for blocked Householder tridiagonalization (`sytrd` / `latrd`).
const SYTRD_BLOCK_SIZE: usize = 32;
/// Minimum half-matrix dimension (`n1 >= threshold`) for GPU GEMM offloading inside `stedc`
/// on discrete GPUs (`n >= 512` runs GPU-resident Cuppen merges + `0.26 ms` GPU `ormsb`).
const STEDC_GPU_GEMM_THRESHOLD: usize = 256;

/// Returns true on low-CU integrated GPUs (e.g. Intel UHD 770 Mesa ANV with `plane_size_min < 32`
/// or `<= 16` SMs/CUs) where small/medium spectral workloads benefit from multi-core AVX2 host
/// execution over high-latency GPU dispatch/barrier paths.
pub(crate) fn is_low_cu_igpu(client: &Client) -> bool {
    let hw = &client.properties().hardware;
    hw.plane_size_min < 32 || hw.num_streaming_multiprocessors.is_some_and(|sm| sm <= 16)
}

/// Adaptive Cuppen GPU-GEMM half-size threshold (`n1 >= threshold`):
/// - Discrete GPUs (NVIDIA/AMD): `STEDC_GPU_GEMM_THRESHOLD` (`256`, i.e., `n >= 512`).
/// - Low-CU iGPUs (e.g., Intel UHD 770): `1024` (i.e., `n >= 2048`), keeping `n = 512` (`syevd`/`sygvd`)
///   and `n = 1024` top-k (`gesvd` Jordan–Wielandt) on multi-core AVX2 host CPU with CPU `ormsb`.
pub(crate) fn stedc_gpu_gemm_threshold(client: &Client) -> usize {
    if is_low_cu_igpu(client) {
        1024
    } else {
        STEDC_GPU_GEMM_THRESHOLD
    }
}
/// Leaf threshold below which `stedc` switches to implicit QL (`tql2`).
const STEDC_LEAF_SIZE: usize = 32;

/// Eigenvector computation mode for [`syevd`] and [`sygvd`] (matching LAPACK `JOBZ` and
/// cuSOLVER `CUSOLVER_EIG_MODE_*`).
///
/// Selecting [`EigJob::ValuesOnly`] avoids eigenvector accumulation inside the tridiagonal solver
/// and skips the Householder back-transformation (`ormtr`), substantially reducing runtime and
/// device memory traffic when only the spectrum is needed (e.g., spectral norm bounds, condition
/// number estimation, or inertia/definiteness checks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EigJob {
    /// Compute eigenvalues only (`JOBZ = 'N'`).
    ValuesOnly,
    /// Compute both eigenvalues and eigenvectors (`JOBZ = 'V'`).
    ValuesAndVectors,
}

/// Result of dense symmetric eigensolvers [`syevd`] and [`sygvd`].
///
/// Stores the full real spectrum in ascending order on device together with the optional
/// column-major eigenvector matrix. Used for spectral decomposition, principal component
/// analysis (PCA), covariance/correlation eigendecomposition, modal vibration analysis,
/// matrix functions of symmetric matrices (`f(A) = V f(Λ) Vᵀ`), and generalized SPD pencils.
pub struct EigenResult<F: Float> {
    /// Eigenvalues on device in ascending algebraic order (`λ₀ ≤ λ₁ ≤ … ≤ λₙ₋₁`), length `n`.
    pub eigenvalues: DeviceVec<F>,
    /// Column-major eigenvector matrix (`n × n`, column `j` corresponds to `eigenvalues[j]`) when
    /// [`EigJob::ValuesAndVectors`] is requested, or `None` for [`EigJob::ValuesOnly`].
    ///
    /// For [`syevd`], the columns are Euclidean-orthonormal (`Vᵀ V = I`). For [`sygvd`], the
    /// normalization follows [`GenEigType`] (`Xᵀ B X = I` for `AxEqLambdaBx` and `AbxEqLambdaX`,
    /// or `Xᵀ B⁻¹ X = I` for `BaxEqLambdaX`).
    pub eigenvectors: Option<DenseMatrix<F>>,
}

/// Copy triangle `uplo` of `src` (`n x n`, leading dimension `ld_src`) into the lower triangle of
/// `dst` (`ld_dst x n`), zeroing padding rows `n..ld_dst` so padded `ormtr` can apply 4-aligned
/// Householder reflectors without reading uninitialized memory.
#[cube(launch_unchecked)]
fn copy_lower_pad_kernel<F: Float>(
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
    while idx < total {
        let r = idx % ld_dst;
        let c = idx / ld_dst;
        if r < n {
            if r >= c {
                let val = if comptime!(is_lower) {
                    src[r + c * ld_src]
                } else {
                    src[c + r * ld_src]
                };
                dst[r + c * ld_dst] = val;
            }
        } else {
            dst[r + c * ld_dst] = F::new(0.0_f32);
        }
        idx += stride;
    }
}

/// Copy triangle `uplo` of `src` (`n x n`, leading dimension `ld_src`) into a full symmetric
/// `n x n` matrix `dst` with leading dimension `ld_dst`.
#[cube(launch_unchecked)]
fn symmetrize_copy_kernel<F: Float>(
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
    let total = n * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % n;
        let c = idx / n;
        let val = if comptime!(is_lower) {
            if r >= c {
                src[r + c * ld_src]
            } else {
                src[c + r * ld_src]
            }
        } else if r <= c {
            src[r + c * ld_src]
        } else {
            src[c + r * ld_src]
        };
        dst[r + c * ld_dst] = val;
        idx += stride;
    }
}

/// Initial column Householder reflector for column `c = 0` of a `latrd` panel (`j = j0`).
/// Writes `v_0` into both `vw_panel[:, 0]` and `wv_panel[:, nb]` so the trailing rank-2k update
/// runs as a single `K = 2 * nb` symmetric update (`A_trail -= [V, W] * [W, V]^T`), and writes
/// `d[j0]` to `de_out[j0]` and `e[j0]` to `de_out[n + j0]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn latrd_col0_householder_kernel<F: Float>(
    a: &mut [F],
    vw_panel: &mut [F],
    wv_panel: &mut [F],
    de_out: &mut [F],
    tau_out: &mut [F],
    n_u32: u32,
    lda_u32: u32,
    j0_u32: u32,
    nb_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let j0 = j0_u32 as usize;
    let nb = nb_u32 as usize;
    let pm = n - j0;

    let mut s_scalar = Shared::<[F]>::new_slice(4usize);

    if tid == 0 {
        de_out[j0] = a[j0 + j0 * lda];
    }

    if j0 + 1 < n {
        let col_base = j0 * lda;
        let mut local_max = F::new(0.0_f32);
        let mut r = 1 + tid;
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

        let wv_v_base = nb * pm;
        if max_val == F::new(0.0_f32) {
            if tid == 0 {
                de_out[n + j0] = F::new(0.0_f32);
                tau_out[j0] = F::new(0.0_f32);
            }
            let mut rr = tid;
            while rr < pm {
                let val = if rr == 1 {
                    F::new(1.0_f32)
                } else {
                    F::new(0.0_f32)
                };
                vw_panel[rr] = val;
                wv_panel[wv_v_base + rr] = val;
                rr += block_size;
            }
        } else {
            let inv_max = F::new(1.0_f32) / max_val;
            let mut local_sq = F::new(0.0_f32);
            let mut r2 = 2 + tid;
            while r2 < pm {
                let s = a[(j0 + r2) + col_base] * inv_max;
                local_sq += s * s;
                r2 += block_size;
            }
            let tail_sq = block_reduce_sum::<F>(local_sq, block_size, use_plane, num_warps);

            if tid == 0 {
                let alpha = a[(j0 + 1) + col_base];
                if tail_sq == F::new(0.0_f32) {
                    de_out[n + j0] = alpha;
                    tau_out[j0] = F::new(0.0_f32);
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
                    de_out[n + j0] = beta;
                    tau_out[j0] = tau;
                    s_scalar[1] = inv_denom;
                }
            }
            sync_cube();
            let inv_denom = s_scalar[1];

            let mut rr = tid;
            while rr < pm {
                let mut val = F::new(0.0_f32);
                if rr == 1 {
                    val = F::new(1.0_f32);
                } else if rr > 1 && inv_denom != F::new(0.0_f32) {
                    let vi = a[(j0 + rr) + col_base] * inv_denom;
                    a[(j0 + rr) + col_base] = vi;
                    val = vi;
                }
                vw_panel[rr] = val;
                wv_panel[wv_v_base + rr] = val;
                rr += block_size;
            }
        }
    }
}

#[cube]
fn warp_reduce_sum<F: Float>(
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

/// Fused 2D lower-triangle-only symmetric matrix-vector product + panel dot-product kernel for
/// `latrd` (100% portable across CUDA, Vulkan SPIR-V, and WebGPU/WGSL).
///
/// Launched with `grid_x = grid_a + c`, `CubeDim::new_2d(32, 4)` (128 threads = 4 warps), where
/// `nb_t = ceil(m_rem / 32)` and `grid_a = nb_t * (nb_t + 1) / 2`:
/// - Blocks `0..grid_a`: each CTA owns one `32 x 32` lower-triangular tile `(bi >= bj)` of
///   `A[j+1..n, j+1..n]`, reading ONLY the lower triangle (50% DRAM bandwidth vs full `gemv`)
///   with coalesced 32-lane column loads and writing both row and transpose-column partial sums
///   into collision-free `y_ws[m_rem * nb_t]` (zero atomics!).
/// - Blocks `grid_a..grid_a + c`: block `grid_a + k` computes `u1[k] = W[:, k]^T * v_c` and
///   `u2[k] = V[:, k]^T * v_c` across all 128 threads in parallel.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn sytrd_symv_lower_u_kernel<F: Float>(
    a: &[F],
    vw_panel: &[F],
    wv_panel: &[F],
    y_ws: &mut [F],
    u12_out: &mut [F],
    a_off_u32: u32,
    lda_u32: u32,
    m_rem_u32: u32,
    pm_u32: u32,
    c_u32: u32,
    grid_a_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] sred_len: usize,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let bx = CUBE_POS_X as usize;
    let grid_a = grid_a_u32 as usize;
    let m_rem = m_rem_u32 as usize;
    let pm = pm_u32 as usize;
    let c = c_u32 as usize;
    let v_off = (c + 1) + c * pm;

    let mut s_x = Shared::<[F]>::new_slice(32usize);
    let mut s_yrow = Shared::<[F]>::new_slice(128usize);
    let mut s_diag_col = Shared::<[F]>::new_slice(32usize);
    let mut s_red = Shared::<[F]>::new_slice(sred_len);

    if bx < grid_a {
        // Decode lower-triangular block coordinates (bi >= bj) from 1D index bx (workgroup-uniform).
        let disc = (8u32 * (bx as u32) + 1u32) as f32;
        let bi_init = ((f32::sqrt(disc) - 1.0f32) * 0.5f32) as u32;
        let mut bi = bi_init as usize;
        while (bi + 1) * (bi + 2) / 2 <= bx {
            bi += 1;
        }
        while bi * (bi + 1) / 2 > bx {
            bi -= 1;
        }
        let bj = bx - bi * (bi + 1) / 2;

        let a_off = a_off_u32 as usize;
        let lda = lda_u32 as usize;
        let row0 = bi * 32;
        let col0 = bj * 32;
        let r_glob = row0 + lane;
        let r_valid = r_glob < m_rem;

        let x_r = if r_valid {
            vw_panel[v_off + r_glob]
        } else {
            F::new(0.0_f32)
        };
        if warp == 0 {
            let c_glob = col0 + lane;
            s_x[lane] = if c_glob < m_rem {
                vw_panel[v_off + c_glob]
            } else {
                F::new(0.0_f32)
            };
        }
        sync_cube();

        let lc_start = warp * 8;
        if bi > bj {
            let mut y_row_acc = F::new(0.0_f32);
            if row0 + 32 <= m_rem {
                // Interior strictly-lower 32x32 tile (zero bounds checks, 2x unrolled columns).
                let mut k = 0usize;
                while k < 8 {
                    let lc0 = lc_start + k;
                    let lc1 = lc0 + 1;
                    let c0 = col0 + lc0;
                    let c1 = col0 + lc1;
                    let a0 = a[a_off + r_glob + c0 * lda];
                    let a1 = a[a_off + r_glob + c1 * lda];
                    y_row_acc += a0 * s_x[lc0] + a1 * s_x[lc1];
                    let dot0 = warp_reduce_sum::<F>(a0 * x_r, lane, warp, &mut s_red, use_plane);
                    let dot1 = warp_reduce_sum::<F>(a1 * x_r, lane, warp, &mut s_red, use_plane);
                    if lane == 0 {
                        y_ws[c0 + bi * m_rem] = dot0;
                        y_ws[c1 + bi * m_rem] = dot1;
                    }
                    k += 2;
                }
            } else {
                // Bottom-edge strictly-lower tile (col0 + 32 <= row0 < m_rem).
                let mut k = 0usize;
                while k < 8 {
                    let lc0 = lc_start + k;
                    let lc1 = lc0 + 1;
                    let c0 = col0 + lc0;
                    let c1 = col0 + lc1;
                    let a0 = if r_valid {
                        a[a_off + r_glob + c0 * lda]
                    } else {
                        F::new(0.0_f32)
                    };
                    let a1 = if r_valid {
                        a[a_off + r_glob + c1 * lda]
                    } else {
                        F::new(0.0_f32)
                    };
                    y_row_acc += a0 * s_x[lc0] + a1 * s_x[lc1];
                    let dot0 = warp_reduce_sum::<F>(a0 * x_r, lane, warp, &mut s_red, use_plane);
                    let dot1 = warp_reduce_sum::<F>(a1 * x_r, lane, warp, &mut s_red, use_plane);
                    if lane == 0 {
                        y_ws[c0 + bi * m_rem] = dot0;
                        y_ws[c1 + bi * m_rem] = dot1;
                    }
                    k += 2;
                }
            }
            s_yrow[warp * 32 + lane] = y_row_acc;
            sync_cube();
            if warp == 0 && r_valid {
                let sum = s_yrow[lane] + s_yrow[32 + lane] + s_yrow[64 + lane] + s_yrow[96 + lane];
                y_ws[r_glob + bj * m_rem] = sum;
            }
        } else {
            // Diagonal 32x32 tile: read lower triangle (lane >= lc); strict lower (lane > lc)
            // contributes to both row `lane` and column `lc`.
            let mut y_row_acc = F::new(0.0_f32);
            let mut k = 0usize;
            while k < 8 {
                let lc = lc_start + k;
                let c_glob = col0 + lc;
                let mut a_row = F::new(0.0_f32);
                let mut a_col = F::new(0.0_f32);
                if r_valid && c_glob < m_rem {
                    if lane > lc {
                        let v = a[a_off + r_glob + c_glob * lda];
                        a_row = v;
                        a_col = v;
                    } else if lane == lc {
                        a_row = a[a_off + r_glob + c_glob * lda];
                    }
                }
                y_row_acc += a_row * s_x[lc];
                let dot = warp_reduce_sum::<F>(a_col * x_r, lane, warp, &mut s_red, use_plane);
                if lane == 0 {
                    s_diag_col[lc] = dot;
                }
                k += 1;
            }
            s_yrow[warp * 32 + lane] = y_row_acc;
            sync_cube();
            if warp == 0 && r_valid {
                let sum = s_yrow[lane]
                    + s_yrow[32 + lane]
                    + s_yrow[64 + lane]
                    + s_yrow[96 + lane]
                    + s_diag_col[lane];
                y_ws[r_glob + bi * m_rem] = sum;
            }
        }
    } else {
        let k = bx - grid_a;
        let k_base = (c + 1) + k * pm;
        let tid = warp * 32 + lane;
        let mut acc1 = F::new(0.0_f32);
        let mut acc2 = F::new(0.0_f32);
        let mut r = tid;
        while r < m_rem {
            let vc = vw_panel[v_off + r];
            acc1 += wv_panel[k_base + r] * vc;
            acc2 += vw_panel[k_base + r] * vc;
            r += 128;
        }
        let d1 = warp_reduce_sum::<F>(acc1, lane, warp, &mut s_red, use_plane);
        let d2 = warp_reduce_sum::<F>(acc2, lane, warp, &mut s_red, use_plane);
        if lane == 0 {
            s_yrow[warp] = d1;
            s_yrow[4 + warp] = d2;
        }
        sync_cube();
        if warp == 0 && lane == 0 {
            u12_out[k] = s_yrow[0] + s_yrow[1] + s_yrow[2] + s_yrow[3];
            u12_out[SYTRD_BLOCK_SIZE + k] = s_yrow[4] + s_yrow[5] + s_yrow[6] + s_yrow[7];
        }
    }
}

/// Fused `latrd` step (7 storage buffers <= 8 WGSL limit):
/// 1. Reduce `y_ws[m_rem x nb_t]` partials into `y`, subtract `V * u1 + W * u2`, and finalize
///    `w_c = p - 0.5 * tau_c * (p^T v_c) * v_c` in both `wv_panel[:, c]` and `vw_panel[:, nb + c]`.
/// 2. If `do_next` (`c + 1 < nb`), immediately update column `j_next = j0 + c + 1` of `A`, record
///    `d[j_next]` and `e[j_next]` in packed `de_out`, and compute Householder reflector `v_{c+1}`
///    into both `vw_panel[:, c + 1]` and `wv_panel[:, nb + c + 1]` inside the same CTA.
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::collapsible_if
)]
fn latrd_finish_w_and_next_col_kernel<F: Float>(
    a: &mut [F],
    vw_panel: &mut [F],
    wv_panel: &mut [F],
    y_ws: &[F],
    u12_in: &[F],
    de_out: &mut [F],
    tau_out: &mut [F],
    n_u32: u32,
    lda_u32: u32,
    j0_u32: u32,
    nb_u32: u32,
    c_u32: u32,
    nb_t_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] do_next: bool,
) {
    let tid = UNIT_POS_X as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let j0 = j0_u32 as usize;
    let nb = nb_u32 as usize;
    let c = c_u32 as usize;
    let nb_t = nb_t_u32 as usize;
    let pm = n - j0;
    let j = j0 + c;
    let m_rem = n - (j + 1);
    let tau_c = tau_out[j];

    let mut s_u1 = Shared::<[F]>::new_slice(SYTRD_BLOCK_SIZE);
    let mut s_u2 = Shared::<[F]>::new_slice(SYTRD_BLOCK_SIZE);
    let mut s_scalar = Shared::<[F]>::new_slice(4usize);

    // Panel layout:
    // vw_panel: cols 0..nb = V, cols nb..2*nb = W
    // wv_panel: cols 0..nb = W, cols nb..2*nb = V
    let v_col_base = c * pm;
    let w_col_base = c * pm;
    let vw_w_base = (nb + c) * pm;

    // Zero top entries 0..=c of column c of W in both panels.
    if tid <= c {
        wv_panel[w_col_base + tid] = F::new(0.0_f32);
        vw_panel[vw_w_base + tid] = F::new(0.0_f32);
    }

    if tau_c == F::new(0.0_f32) {
        let mut r = c + 1 + tid;
        while r < pm {
            wv_panel[w_col_base + r] = F::new(0.0_f32);
            vw_panel[vw_w_base + r] = F::new(0.0_f32);
            r += block_size;
        }
    } else {
        // 1. Load precomputed u1/u2 from sytrd_symv_lower_u_kernel.
        if c > 0 && tid < c {
            s_u1[tid] = u12_in[tid];
            s_u2[tid] = u12_in[SYTRD_BLOCK_SIZE + tid];
        }
        sync_cube();

        // 2. Reduce y_ws partials (4x unrolled), subtract V*u1 + W*u2 (4x unrolled), scale by
        //    tau_c, and accumulate dot(p, v_c).
        let mut local_pv = F::new(0.0_f32);
        let mut r = c + 1 + tid;
        while r < pm {
            let r_sub = r - (c + 1);
            let mut y = F::new(0.0_f32);
            let mut b = 0usize;
            while b + 4 <= nb_t {
                y += y_ws[r_sub + b * m_rem]
                    + y_ws[r_sub + (b + 1) * m_rem]
                    + y_ws[r_sub + (b + 2) * m_rem]
                    + y_ws[r_sub + (b + 3) * m_rem];
                b += 4;
            }
            while b < nb_t {
                y += y_ws[r_sub + b * m_rem];
                b += 1;
            }
            let mut k = 0usize;
            while k + 4 <= c {
                let k0 = k * pm + r;
                let k1 = k0 + pm;
                let k2 = k1 + pm;
                let k3 = k2 + pm;
                y -= vw_panel[k0] * s_u1[k]
                    + wv_panel[k0] * s_u2[k]
                    + vw_panel[k1] * s_u1[k + 1]
                    + wv_panel[k1] * s_u2[k + 1]
                    + vw_panel[k2] * s_u1[k + 2]
                    + wv_panel[k2] * s_u2[k + 2]
                    + vw_panel[k3] * s_u1[k + 3]
                    + wv_panel[k3] * s_u2[k + 3];
                k += 4;
            }
            while k < c {
                let k_base = k * pm + r;
                y -= vw_panel[k_base] * s_u1[k] + wv_panel[k_base] * s_u2[k];
                k += 1;
            }
            let p = tau_c * y;
            wv_panel[w_col_base + r] = p;
            local_pv += p * vw_panel[v_col_base + r];
            r += block_size;
        }

        let pv = block_reduce_sum::<F>(local_pv, block_size, use_plane, num_warps);
        if tid == 0 {
            s_scalar[0] = F::new(-0.5_f32) * tau_c * pv;
        }
        sync_cube();
        let alpha_w = s_scalar[0];

        // 3. Finalize w_c = p + alpha_w * v_c into both wv_panel[:, c] and vw_panel[:, nb + c].
        let mut r2 = c + 1 + tid;
        while r2 < pm {
            let w_val = wv_panel[w_col_base + r2] + alpha_w * vw_panel[v_col_base + r2];
            wv_panel[w_col_base + r2] = w_val;
            vw_panel[vw_w_base + r2] = w_val;
            r2 += block_size;
        }
    }

    // Phase 2: fused update + Householder reflector for next panel column `cn = c + 1`.
    if comptime!(do_next) {
        sync_cube();
        let cn = c + 1;
        let jn = j0 + cn;

        // Reuse s_u1 / s_u2 to cache row `cn` of V[:, 0..cn] and W[:, 0..cn].
        if tid < cn {
            s_u1[tid] = vw_panel[cn + tid * pm];
            s_u2[tid] = wv_panel[cn + tid * pm];
        }
        sync_cube();

        // Apply accumulated rank-2*cn update to column `jn` in rows `jn..n` (4x unrolled),
        // simultaneously tracking max_abs of subdiagonal entries `cn + 1 .. pm`.
        let col_base = jn * lda;
        let mut local_max = F::new(0.0_f32);
        let mut r = cn + tid;
        while r < pm {
            let mut val = a[(j0 + r) + col_base];
            let mut k = 0usize;
            while k + 4 <= cn {
                let k0 = k * pm + r;
                let k1 = k0 + pm;
                let k2 = k1 + pm;
                let k3 = k2 + pm;
                val -= vw_panel[k0] * s_u2[k]
                    + wv_panel[k0] * s_u1[k]
                    + vw_panel[k1] * s_u2[k + 1]
                    + wv_panel[k1] * s_u1[k + 1]
                    + vw_panel[k2] * s_u2[k + 2]
                    + wv_panel[k2] * s_u1[k + 2]
                    + vw_panel[k3] * s_u2[k + 3]
                    + wv_panel[k3] * s_u1[k + 3];
                k += 4;
            }
            while k < cn {
                let k_base = k * pm + r;
                val -= vw_panel[k_base] * s_u2[k] + wv_panel[k_base] * s_u1[k];
                k += 1;
            }
            a[(j0 + r) + col_base] = val;
            if r == cn {
                de_out[jn] = val;
            } else {
                let av = F::abs(val);
                if av > local_max {
                    local_max = av;
                }
            }
            r += block_size;
        }

        if jn + 1 < n {
            let max_abs = block_reduce_max::<F>(local_max, block_size, use_plane, num_warps);
            if tid == 0 {
                s_scalar[0] = max_abs;
            }
            sync_cube();
            let max_val = s_scalar[0];

            let vn_col_base = cn * pm;
            let wv_vn_base = (nb + cn) * pm;

            if max_val == F::new(0.0_f32) {
                if tid == 0 {
                    de_out[n + jn] = F::new(0.0_f32);
                    tau_out[jn] = F::new(0.0_f32);
                }
                let mut rr = tid;
                while rr < pm {
                    let val = if rr == cn + 1 {
                        F::new(1.0_f32)
                    } else {
                        F::new(0.0_f32)
                    };
                    vw_panel[vn_col_base + rr] = val;
                    wv_panel[wv_vn_base + rr] = val;
                    rr += block_size;
                }
            } else {
                let inv_max = F::new(1.0_f32) / max_val;
                let mut local_sq = F::new(0.0_f32);
                let mut r2 = cn + 2 + tid;
                while r2 < pm {
                    let s = a[(j0 + r2) + col_base] * inv_max;
                    local_sq += s * s;
                    r2 += block_size;
                }
                let tail_sq = block_reduce_sum::<F>(local_sq, block_size, use_plane, num_warps);

                if tid == 0 {
                    let alpha = a[(jn + 1) + col_base];
                    if tail_sq == F::new(0.0_f32) {
                        de_out[n + jn] = alpha;
                        tau_out[jn] = F::new(0.0_f32);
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
                        de_out[n + jn] = beta;
                        tau_out[jn] = tau;
                        s_scalar[1] = inv_denom;
                    }
                }
                sync_cube();
                let inv_denom = s_scalar[1];

                let mut rr = tid;
                while rr < pm {
                    let mut val = F::new(0.0_f32);
                    if rr == cn + 1 {
                        val = F::new(1.0_f32);
                    } else if rr > cn + 1 && inv_denom != F::new(0.0_f32) {
                        let vi = a[(j0 + rr) + col_base] * inv_denom;
                        a[(j0 + rr) + col_base] = vi;
                        val = vi;
                    }
                    vw_panel[vn_col_base + rr] = val;
                    wv_panel[wv_vn_base + rr] = val;
                    rr += block_size;
                }
            }
        }
    }
}

/// Mirror strict lower triangle of trailing submatrix `a[j0..n, j0..n]` (`ld = lda`) into its
/// strict upper triangle so `sytrd_l2_kernel` performs 100% unit-stride coalesced column loads.
#[cube(launch_unchecked)]
pub(crate) fn mirror_lower_to_upper_sub_kernel<F: Float>(
    a: &mut [F],
    j0_u32: u32,
    m_u32: u32,
    lda_u32: u32,
) {
    let j0 = j0_u32 as usize;
    let m = m_u32 as usize;
    let lda = lda_u32 as usize;
    let total = m * m;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % m;
        let c = idx / m;
        if r > c {
            a[(j0 + c) + (j0 + r) * lda] = a[(j0 + r) + (j0 + c) * lda];
        }
        idx += stride;
    }
}

/// Single-CTA fused L2-resident Householder tridiagonalization (`sytrd`) for trailing symmetric
/// submatrix `a[j0..n, j0..n]` (`m = n - j0 <= max_m`, full symmetric input).
///
/// Uses a 2D logical thread layout (`32` consecutive rows per warp × `col_dim` column-strip warps)
/// so every warp performs 100% coalesced 128-byte column loads/stores and all `16` warps stay
/// active even as `m - k` shrinks to `32`. Fuses step `k`'s symmetric rank-2 update with step
/// `k+1`'s matvec `p_{k+1} = tau_{k+1} * A_new * v_{k+1}` in a single pass inside one CTA with
/// 100% WGSL-uniform `sync_cube()` barriers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn sytrd_l2_kernel<F: Float>(
    a: &mut [F],
    de_out: &mut [F],
    tau_out: &mut [F],
    n_u32: u32,
    j0_u32: u32,
    lda_u32: u32,
    #[comptime] max_m: usize,
    #[comptime] block_size: usize,
    #[comptime] col_dim: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let rx = tid % 32usize;
    let cy = tid / 32usize;
    let n = n_u32 as usize;
    let j0 = j0_u32 as usize;
    let lda = lda_u32 as usize;
    let m = n - j0;

    let mut s_v = Shared::<[F]>::new_slice(max_m);
    let mut s_w = Shared::<[F]>::new_slice(max_m);
    let mut s_vn = Shared::<[F]>::new_slice(max_m);
    let mut s_p = Shared::<[F]>::new_slice(max_m);
    let mut s_p_part = Shared::<[F]>::new_slice(comptime!(max_m * col_dim));
    let mut s_scalar = Shared::<[F]>::new_slice(4usize);

    if tid == 0 {
        de_out[j0] = a[j0 + j0 * lda];
    }
    if m <= 1 {
        terminate!();
    }

    // --- Initial column k = 0: Householder reflector (v_0, tau_0) + initial w_0 ---
    {
        let col_base = j0 * lda;
        let mut local_max = F::new(0.0_f32);
        let mut r = 1 + tid;
        while r < m {
            let av = F::abs(a[(j0 + r) + col_base]);
            if av > local_max {
                local_max = av;
            }
            r += block_size;
        }
        let max_abs = block_reduce_max::<F>(local_max, block_size, use_plane, num_warps);
        if tid == 0 {
            s_scalar[0] = max_abs;
        }
        sync_cube();
        let max_val = s_scalar[0];
        let inv_max = if max_val > F::new(0.0_f32) {
            F::new(1.0_f32) / max_val
        } else {
            F::new(0.0_f32)
        };

        let mut local_sq = F::new(0.0_f32);
        let mut r2 = 2 + tid;
        while r2 < m {
            let s = a[(j0 + r2) + col_base] * inv_max;
            local_sq += s * s;
            r2 += block_size;
        }
        let tail_sq = block_reduce_sum::<F>(local_sq, block_size, use_plane, num_warps);

        if tid == 0 {
            let alpha = a[(j0 + 1) + col_base];
            if max_val == F::new(0.0_f32) {
                de_out[n + j0] = F::new(0.0_f32);
                tau_out[j0] = F::new(0.0_f32);
                s_scalar[1] = F::new(0.0_f32);
                s_scalar[2] = F::new(0.0_f32);
            } else if tail_sq == F::new(0.0_f32) {
                de_out[n + j0] = alpha;
                tau_out[j0] = F::new(0.0_f32);
                s_scalar[1] = F::new(0.0_f32);
                s_scalar[2] = F::new(0.0_f32);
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
                de_out[n + j0] = beta;
                tau_out[j0] = tau;
                s_scalar[1] = inv_denom;
                s_scalar[2] = tau;
            }
        }
        sync_cube();
        let inv_denom = s_scalar[1];
        let tau0 = s_scalar[2];

        let mut rr = 1 + tid;
        while rr < m {
            let mut val = F::new(0.0_f32);
            if rr == 1 {
                val = F::new(1.0_f32);
            } else if inv_denom != F::new(0.0_f32) {
                let vi = a[(j0 + rr) + col_base] * inv_denom;
                a[(j0 + rr) + col_base] = vi;
                val = vi;
            }
            s_v[rr] = val;
            rr += block_size;
        }
        sync_cube();

        // 2D column-striped p_0 = tau_0 * A[1..m, 1..m] * v_0.
        let part_base = cy * max_m;
        let mut r3 = 1 + rx;
        while r3 < m {
            let mut acc = F::new(0.0_f32);
            if tau0 != F::new(0.0_f32) {
                let row_g = j0 + r3;
                let mut c = 1 + cy;
                while c + col_dim < m {
                    let c1 = c + col_dim;
                    acc = fma(a[row_g + (j0 + c) * lda], s_v[c], acc);
                    acc = fma(a[row_g + (j0 + c1) * lda], s_v[c1], acc);
                    c += 2 * col_dim;
                }
                while c < m {
                    acc = fma(a[row_g + (j0 + c) * lda], s_v[c], acc);
                    c += col_dim;
                }
            }
            s_p_part[r3 + part_base] = acc;
            r3 += 32usize;
        }
        sync_cube();

        let mut local_pv = F::new(0.0_f32);
        let mut rp = 1 + tid;
        while rp < m {
            let mut sum = F::new(0.0_f32);
            #[unroll]
            for cc in 0..col_dim {
                sum += s_p_part[rp + cc * max_m];
            }
            let p_r = tau0 * sum;
            s_p[rp] = p_r;
            local_pv += p_r * s_v[rp];
            rp += block_size;
        }
        let pv = block_reduce_sum::<F>(local_pv, block_size, use_plane, num_warps);
        if tid == 0 {
            s_scalar[3] = F::new(-0.5_f32) * tau0 * pv;
        }
        sync_cube();
        let alpha_w = s_scalar[3];

        let mut r4 = 1 + tid;
        while r4 < m {
            s_w[r4] = if tau0 != F::new(0.0_f32) {
                s_p[r4] + alpha_w * s_v[r4]
            } else {
                F::new(0.0_f32)
            };
            r4 += block_size;
        }
        sync_cube();
    }

    // --- Fused main loop k = 0 .. m - 1 ---
    let part_base = cy * max_m;
    let mut k = 0usize;
    while k + 1 < m {
        let kn = k + 1;
        let jn = j0 + kn;
        let vk_kn = s_v[kn];
        let wk_kn = s_w[kn];
        let col_base = jn * lda;

        // Step A: Update column kn of A and track max_abs of subdiagonal entries kn+1..m.
        let mut local_max = F::new(0.0_f32);
        let mut r = kn + tid;
        while r < m {
            let val = a[(j0 + r) + col_base] - s_v[r] * wk_kn - s_w[r] * vk_kn;
            a[(j0 + r) + col_base] = val;
            if r == kn {
                de_out[jn] = val;
            } else {
                let av = F::abs(val);
                if av > local_max {
                    local_max = av;
                }
            }
            r += block_size;
        }

        if kn + 1 < m {
            // Step B: Compute next Householder reflector (v_{kn}, tau_{kn}) on updated column kn.
            let max_abs = block_reduce_max::<F>(local_max, block_size, use_plane, num_warps);
            if tid == 0 {
                s_scalar[0] = max_abs;
            }
            sync_cube();
            let max_val = s_scalar[0];
            let inv_max = if max_val > F::new(0.0_f32) {
                F::new(1.0_f32) / max_val
            } else {
                F::new(0.0_f32)
            };

            let mut local_sq = F::new(0.0_f32);
            let mut r2 = kn + 2 + tid;
            while r2 < m {
                let s = a[(j0 + r2) + col_base] * inv_max;
                local_sq += s * s;
                r2 += block_size;
            }
            let tail_sq = block_reduce_sum::<F>(local_sq, block_size, use_plane, num_warps);

            if tid == 0 {
                let alpha = a[(jn + 1) + col_base];
                if max_val == F::new(0.0_f32) {
                    de_out[n + jn] = F::new(0.0_f32);
                    tau_out[jn] = F::new(0.0_f32);
                    s_scalar[1] = F::new(0.0_f32);
                    s_scalar[2] = F::new(0.0_f32);
                } else if tail_sq == F::new(0.0_f32) {
                    de_out[n + jn] = alpha;
                    tau_out[jn] = F::new(0.0_f32);
                    s_scalar[1] = F::new(0.0_f32);
                    s_scalar[2] = F::new(0.0_f32);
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
                    de_out[n + jn] = beta;
                    tau_out[jn] = tau;
                    s_scalar[1] = inv_denom;
                    s_scalar[2] = tau;
                }
            }
            sync_cube();
            let inv_denom = s_scalar[1];
            let tau_n = s_scalar[2];

            let mut rr = kn + 1 + tid;
            while rr < m {
                let mut val = F::new(0.0_f32);
                if rr == kn + 1 {
                    val = F::new(1.0_f32);
                } else if inv_denom != F::new(0.0_f32) {
                    let vi = a[(j0 + rr) + col_base] * inv_denom;
                    a[(j0 + rr) + col_base] = vi;
                    val = vi;
                }
                s_vn[rr] = val;
                rr += block_size;
            }
            sync_cube();

            // Step C (FUSED 2D): Apply step k's rank-2 update to A[kn+1..m, kn+1..m] and
            // simultaneously accumulate partial p_{kn} = A_new * v_{kn} across `col_dim` warps.
            let mut r3 = kn + 1 + rx;
            while r3 < m {
                let row_g = j0 + r3;
                let vr = s_v[r3];
                let wr = s_w[r3];
                let mut acc = F::new(0.0_f32);
                let mut c = kn + 1 + cy;
                while c + col_dim < m {
                    let c1 = c + col_dim;
                    let i0 = row_g + (j0 + c) * lda;
                    let i1 = row_g + (j0 + c1) * lda;
                    let a0 = a[i0] - vr * s_w[c] - wr * s_v[c];
                    let a1 = a[i1] - vr * s_w[c1] - wr * s_v[c1];
                    a[i0] = a0;
                    a[i1] = a1;
                    acc = fma(a0, s_vn[c], acc);
                    acc = fma(a1, s_vn[c1], acc);
                    c += 2 * col_dim;
                }
                while c < m {
                    let ic = row_g + (j0 + c) * lda;
                    let ac = a[ic] - vr * s_w[c] - wr * s_v[c];
                    a[ic] = ac;
                    acc = fma(ac, s_vn[c], acc);
                    c += col_dim;
                }
                s_p_part[r3 + part_base] = acc;
                r3 += 32usize;
            }
            sync_cube();

            let mut local_pv = F::new(0.0_f32);
            let mut rp = kn + 1 + tid;
            while rp < m {
                let mut sum = F::new(0.0_f32);
                #[unroll]
                for cc in 0..col_dim {
                    sum += s_p_part[rp + cc * max_m];
                }
                let p_r = tau_n * sum;
                s_p[rp] = p_r;
                local_pv += p_r * s_vn[rp];
                rp += block_size;
            }

            let pv = block_reduce_sum::<F>(local_pv, block_size, use_plane, num_warps);
            if tid == 0 {
                s_scalar[3] = F::new(-0.5_f32) * tau_n * pv;
            }
            sync_cube();
            let alpha_w = s_scalar[3];

            let mut r4 = kn + 1 + tid;
            while r4 < m {
                let vn = s_vn[r4];
                s_v[r4] = vn;
                s_w[r4] = if tau_n != F::new(0.0_f32) {
                    s_p[r4] + alpha_w * vn
                } else {
                    F::new(0.0_f32)
                };
                r4 += block_size;
            }
            sync_cube();
        }

        k += 1;
    }
}

type SytrdOutput<F> = (DeviceVec<F>, usize, DeviceVec<F>, DeviceVec<F>);

/// GPU blocked Householder symmetric tridiagonalization (`sytrd`).
///
/// Copies triangle `uplo` of `a` into the lower triangle of a padded `ld_work x n` working buffer
/// `work` (zeroing padding rows `n..ld_work`), reduces `work` to tridiagonal `(d, e)` packed in
/// `de_dev` (`[d[0..n], e[0..n-1]]`), and leaves Householder reflectors `v_j` in
/// `work[j+2..n, j]` (leading dimension `ld_work`) with scalars `tau[0..n-1]` (zero-padded to
/// `tau_len >= (n - 1).next_multiple_of(4)`).
fn sytrd_gpu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    a: &DenseMatrix<F>,
) -> Result<SytrdOutput<F>> {
    let n = a.nrows();
    let m_pad = n.saturating_sub(1).next_multiple_of(4);
    // Pad leading dimension so (a) `ld_work >= 1 + m_pad` for 4-aligned padded `ormtr`,
    // (b) `ld_work` is a multiple of 8 (4-aligned for vec4 + 64B aligned in f64), and
    // (c) `ld_work` is not a multiple of 16 (eliminates power-of-two L1/L2 set conflicts).
    let ld_work = if n >= 64 {
        let min_ld = (1 + m_pad).next_multiple_of(8);
        if min_ld.is_multiple_of(16) {
            min_ld + 8
        } else {
            min_ld
        }
    } else {
        n
    };
    let work_len = (ld_work * n).max(1).next_multiple_of(4);
    let work = DeviceVec::<F>::uninit(client, work_len);
    let de_dev = DeviceVec::<F>::uninit(client, (2 * n).max(1));
    let tau_len = m_pad.max(n.saturating_sub(1)).max(1);
    let tau_dev = DeviceVec::<F>::zeros(client, tau_len);

    if n == 0 {
        return Ok((work, ld_work, de_dev, tau_dev));
    }

    // 1. Copy triangle `uplo` into lower triangle of `work` and zero padding rows `n..ld_work`.
    let (grid, dim) = launch_config_1d(ld_work * n);
    unsafe {
        copy_lower_pad_kernel::launch_unchecked::<F>(
            client,
            grid,
            dim,
            a.as_array_arg(),
            work.as_array_arg(),
            n as u32,
            a.ld() as u32,
            ld_work as u32,
            uplo == Uplo::Lower,
        );
    }

    if n == 1 {
        let a_host = work.to_vec(client)?;
        let de_out = DeviceVec::from_slice(client, &[a_host[0], F::new(0.0)]);
        return Ok((work, ld_work, de_out, tau_dev));
    }

    let (use_plane_raw, num_warps) = plane_reduce_params(client);
    let use_plane32 = use_plane_raw && num_warps == 8;
    let symv_sred_len = if use_plane32 { 1usize } else { 128usize };

    let a_buf = RawBuf::new(work.handle(), work.len());
    let de_buf = RawBuf::new(de_dev.handle(), de_dev.len());
    let tau_buf = RawBuf::new(tau_dev.handle(), tau_dev.len());

    // Single-CTA 2D column-striped L2-resident fused threshold:
    // SMEM = (4 + col_dim) * l2_max_m * sizeof(F):
    //   f32 m<=256: 20 KB (col_dim=16 on CUDA/SPIR-V) / 12 KB (col_dim=8 on WGSL <= 16 KB)
    //   f64 m<=128: 20 KB (col_dim=16 on CUDA/SPIR-V) / 12 KB (col_dim=8 on WGSL <= 16 KB)
    let elem_bytes = core::mem::size_of::<F>();
    let max_smem = client.properties().hardware.max_shared_memory_size;
    let l2_max_m: usize = if max_smem >= 24 * 1024 {
        if elem_bytes == 4 { 256 } else { 128 }
    } else if elem_bytes == 4 {
        128
    } else {
        64
    };
    let use_512_l2 = use_plane32 && (20 * l2_max_m * elem_bytes + 512) <= max_smem;
    let (l2_threads, l2_col_dim, l2_warps) = if use_512_l2 {
        (512u32, 16usize, 16usize)
    } else {
        (REDUCE_BLOCK_SIZE, 8usize, num_warps)
    };

    if n <= l2_max_m {
        let (gm, dm) = launch_config_1d(n * n);
        unsafe {
            mirror_lower_to_upper_sub_kernel::launch_unchecked::<F>(
                client,
                gm,
                dm,
                a_buf.as_arg(),
                0u32,
                n as u32,
                ld_work as u32,
            );
        }
        unsafe {
            sytrd_l2_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(l2_threads),
                a_buf.as_arg(),
                de_buf.as_arg(),
                tau_buf.as_arg(),
                n as u32,
                0u32,
                ld_work as u32,
                l2_max_m,
                l2_threads as usize,
                l2_col_dim,
                use_plane_raw,
                l2_warps,
            );
        }
        return Ok((work, ld_work, de_dev, tau_dev));
    }

    // Double-width panel buffers for fused K = 2*nb trailing symmetric rank-2k update:
    // vw_panel = [V, W], wv_panel = [W, V]. Padded to multiple of 4 for `gemm_tri_submatrix` vec4.
    let panel_len = (n * 2 * SYTRD_BLOCK_SIZE).next_multiple_of(4);
    let vw_panel = DeviceVec::<F>::uninit(client, panel_len);
    let wv_panel = DeviceVec::<F>::uninit(client, panel_len);
    let y_ws = DeviceVec::<F>::uninit(client, (n * n.div_ceil(32)).max(1));
    let u12_panel = DeviceVec::<F>::uninit(client, 2 * SYTRD_BLOCK_SIZE);

    let vw_buf = RawBuf::new(vw_panel.handle(), vw_panel.len());
    let wv_buf = RawBuf::new(wv_panel.handle(), wv_panel.len());
    let y_ws_buf = RawBuf::new(y_ws.handle(), y_ws.len());
    let u12_buf = RawBuf::new(u12_panel.handle(), u12_panel.len());

    let mut j0 = 0usize;
    while j0 < n {
        let pm = n - j0;
        if pm <= l2_max_m {
            let (gm, dm) = launch_config_1d(pm * pm);
            unsafe {
                mirror_lower_to_upper_sub_kernel::launch_unchecked::<F>(
                    client,
                    gm,
                    dm,
                    a_buf.as_arg(),
                    j0 as u32,
                    pm as u32,
                    ld_work as u32,
                );
            }
            unsafe {
                sytrd_l2_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(l2_threads),
                    a_buf.as_arg(),
                    de_buf.as_arg(),
                    tau_buf.as_arg(),
                    n as u32,
                    j0 as u32,
                    ld_work as u32,
                    l2_max_m,
                    l2_threads as usize,
                    l2_col_dim,
                    use_plane_raw,
                    l2_warps,
                );
            }
            break;
        }

        let nb = SYTRD_BLOCK_SIZE.min(pm);
        let (panel_threads, panel_warps) = if use_plane32 && pm >= 512 {
            (512u32, 16usize)
        } else {
            (REDUCE_BLOCK_SIZE, num_warps)
        };

        // Initial column c = 0 Householder reflector.
        unsafe {
            latrd_col0_householder_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(panel_threads),
                a_buf.as_arg(),
                vw_buf.as_arg(),
                wv_buf.as_arg(),
                de_buf.as_arg(),
                tau_buf.as_arg(),
                n as u32,
                ld_work as u32,
                j0 as u32,
                nb as u32,
                panel_threads as usize,
                use_plane_raw,
                panel_warps,
            );
        }

        for c in 0..nb {
            let j = j0 + c;
            let m_rem = n - (j + 1);
            if m_rem > 0 {
                // Step 2: lower-triangle-only 2D tiled y = A[j+1..n, j+1..n] * v_c + u1/u2 dots.
                let nb_t = m_rem.div_ceil(32);
                let grid_a = nb_t * (nb_t + 1) / 2;
                let grid_total = (grid_a + c) as u32;
                unsafe {
                    sytrd_symv_lower_u_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(grid_total, 1, 1),
                        CubeDim::new_2d(32, 4),
                        a_buf.as_arg(),
                        vw_buf.as_arg(),
                        wv_buf.as_arg(),
                        y_ws_buf.as_arg(),
                        u12_buf.as_arg(),
                        ((j + 1) + (j + 1) * ld_work) as u32,
                        ld_work as u32,
                        m_rem as u32,
                        pm as u32,
                        c as u32,
                        grid_a as u32,
                        use_plane32,
                        symv_sred_len,
                    );
                }

                // Step 3 (fused): reduce y_ws, finish w_c, update & Householder next col (c+1 < nb).
                let do_next = c + 1 < nb;
                unsafe {
                    latrd_finish_w_and_next_col_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(panel_threads),
                        a_buf.as_arg(),
                        vw_buf.as_arg(),
                        wv_buf.as_arg(),
                        y_ws_buf.as_arg(),
                        u12_buf.as_arg(),
                        de_buf.as_arg(),
                        tau_buf.as_arg(),
                        n as u32,
                        ld_work as u32,
                        j0 as u32,
                        nb as u32,
                        c as u32,
                        nb_t as u32,
                        panel_threads as usize,
                        use_plane_raw,
                        panel_warps,
                        do_next,
                    );
                }
            }
        }

        // Lower-triangular trailing rank-2k update via BLAS-3 `gemm_tri_submatrix`
        // (`A_trail_L -= [V, W] * [W, V]^T`, 100% vec4 + tile128/64/32 + zero mirror writes).
        let trail = n - (j0 + nb);
        if trail > 0 {
            let trail_off = (j0 + nb) + (j0 + nb) * ld_work;
            gemm_tri_submatrix::<F>(
                client,
                Uplo::Lower,
                Transpose::NoTrans,
                trail,
                2 * nb,
                F::new(-1.0),
                vw_buf,
                nb,
                pm,
                wv_buf,
                nb,
                pm,
                F::new(1.0),
                a_buf,
                trail_off,
                ld_work,
            );
        }

        j0 += nb;
    }

    Ok((work, ld_work, de_dev, tau_dev))
}

// ================================================================================================
// Tridiagonal eigensolver: Implicit QL (`tql1`/`tql2`) + Cuppen Divide-and-Conquer (`stedc`)
// ================================================================================================

/// Implicit QL algorithm with Wilkinson shifts for a symmetric tridiagonal matrix `(d, e)` in `f64`.
///
/// Sorts eigenvalues in ascending order. If `compute_vecs` is `true`, returns column-major
/// eigenvectors `Q` (`n x n`).
pub(crate) fn tridiag_ql(d_in: &[f64], e_in: &[f64], compute_vecs: bool) -> (Vec<f64>, Vec<f64>) {
    let n = d_in.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut d = d_in.to_vec();
    let mut e = vec![0.0f64; n];
    if n > 1 {
        e[..n - 1].copy_from_slice(&e_in[..n - 1]);
    }
    let mut z = if compute_vecs {
        let mut eye = vec![0.0f64; n * n];
        for i in 0..n {
            eye[i + i * n] = 1.0;
        }
        eye
    } else {
        Vec::new()
    };

    if n == 1 {
        return (d, z);
    }

    let eps = f64::EPSILON;

    for l in 0..n {
        let mut iter = 0usize;
        loop {
            // Find smallest m >= l such that e[m] is negligible.
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= eps * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                // Force split if stagnant (should never occur in IEEE 754 f64).
                e[l] = 0.0;
                break;
            }

            // Wilkinson shift from leading 2x2 submatrix.
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));

            let mut s = 1.0f64;
            let mut c = 1.0f64;
            let mut p = 0.0f64;
            let mut underflow_break = false;

            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                let r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    underflow_break = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                let t = (d[i] - g) * s + 2.0 * c * b;
                p = s * t;
                d[i + 1] = g + p;
                g = c * t - b;

                if compute_vecs {
                    let col_i = i * n;
                    let col_ip1 = (i + 1) * n;
                    for k in 0..n {
                        let z_ki = z[col_i + k];
                        let z_kip1 = z[col_ip1 + k];
                        z[col_ip1 + k] = s * z_ki + c * z_kip1;
                        z[col_i + k] = c * z_ki - s * z_kip1;
                    }
                }
            }

            if !underflow_break {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }

    // Sort eigenvalues ascending (and permute eigenvector columns if computed).
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[a].total_cmp(&d[b]));

    let d_sorted: Vec<f64> = order.iter().map(|&idx| d[idx]).collect();
    if compute_vecs {
        let mut z_sorted = vec![0.0f64; n * n];
        for (new_col, &old_col) in order.iter().enumerate() {
            let src = old_col * n;
            let dst = new_col * n;
            z_sorted[dst..dst + n].copy_from_slice(&z[src..src + n]);
        }
        (d_sorted, z_sorted)
    } else {
        (d_sorted, Vec::new())
    }
}

/// Solve the `i`-th root of the secular equation
/// `f(lambda) = 1 + sigma * sum_j (z_j^2 / (d_j - lambda)) = 0`
/// where `d[0] < d[1] < ... < d[k-1]`, `z[j] > 0`, `sum(z^2) = 1`, `sigma > 0`.
///
/// Returns `(origin_idx, tau)` where `lambda = d[origin_idx] + tau`, preserving full 53-bit
/// relative precision for `d[j] - lambda = (d[j] - d[origin_idx]) - tau`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_pd_eigen(v: core::arch::x86_64::__m256d) -> f64 {
    use core::arch::x86_64::*;
    let lo = _mm256_castpd256_pd128(v);
    let hi = _mm256_extractf128_pd(v, 1);
    let s = _mm_add_pd(lo, hi);
    let shuf = _mm_unpackhi_pd(s, s);
    _mm_cvtsd_f64(_mm_add_sd(s, shuf))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_secular_sum_avx2(d: &[f64], z2: &[f64], d_orig: f64, tau: f64) -> (f64, f64) {
    use core::arch::x86_64::*;
    let n = d.len();
    let v_orig = _mm256_set1_pd(d_orig);
    let v_tau = _mm256_set1_pd(tau);
    let v_one = _mm256_set1_pd(1.0);
    let mut v_sum0 = _mm256_setzero_pd();
    let mut v_dsum0 = _mm256_setzero_pd();
    let mut v_sum1 = _mm256_setzero_pd();
    let mut v_dsum1 = _mm256_setzero_pd();
    let dp = d.as_ptr();
    let zp = z2.as_ptr();
    let mut j = 0usize;
    while j + 8 <= n {
        unsafe {
            let vd0 = _mm256_loadu_pd(dp.add(j));
            let vz0 = _mm256_loadu_pd(zp.add(j));
            let vd1 = _mm256_loadu_pd(dp.add(j + 4));
            let vz1 = _mm256_loadu_pd(zp.add(j + 4));
            let diff0 = _mm256_sub_pd(_mm256_sub_pd(vd0, v_orig), v_tau);
            let diff1 = _mm256_sub_pd(_mm256_sub_pd(vd1, v_orig), v_tau);
            let inv0 = _mm256_div_pd(v_one, diff0);
            let inv1 = _mm256_div_pd(v_one, diff1);
            let t0 = _mm256_mul_pd(vz0, inv0);
            let t1 = _mm256_mul_pd(vz1, inv1);
            v_sum0 = _mm256_add_pd(v_sum0, t0);
            v_dsum0 = _mm256_fmadd_pd(t0, inv0, v_dsum0);
            v_sum1 = _mm256_add_pd(v_sum1, t1);
            v_dsum1 = _mm256_fmadd_pd(t1, inv1, v_dsum1);
        }
        j += 8;
    }
    let mut v_sum = _mm256_add_pd(v_sum0, v_sum1);
    let mut v_dsum = _mm256_add_pd(v_dsum0, v_dsum1);
    while j + 4 <= n {
        unsafe {
            let vd = _mm256_loadu_pd(dp.add(j));
            let vz = _mm256_loadu_pd(zp.add(j));
            let diff = _mm256_sub_pd(_mm256_sub_pd(vd, v_orig), v_tau);
            let inv = _mm256_div_pd(v_one, diff);
            let t = _mm256_mul_pd(vz, inv);
            v_sum = _mm256_add_pd(v_sum, t);
            v_dsum = _mm256_fmadd_pd(t, inv, v_dsum);
        }
        j += 4;
    }
    let mut sum = unsafe { hsum256_pd_eigen(v_sum) };
    let mut dsum = unsafe { hsum256_pd_eigen(v_dsum) };
    while j < n {
        let inv = 1.0 / ((d[j] - d_orig) - tau);
        let t = z2[j] * inv;
        sum += t;
        dsum += t * inv;
        j += 1;
    }
    (sum, dsum)
}

#[inline]
fn eval_secular_sum(d: &[f64], z2: &[f64], d_orig: f64, tau: f64, use_avx2: bool) -> (f64, f64) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && d.len() >= 8 {
        // SAFETY: caller verified AVX2 + FMA.
        return unsafe { eval_secular_sum_avx2(d, z2, d_orig, tau) };
    }
    let _ = use_avx2;
    let mut sum = 0.0f64;
    let mut dsum = 0.0f64;
    for j in 0..d.len() {
        let inv = 1.0 / ((d[j] - d_orig) - tau);
        let t = z2[j] * inv;
        sum += t;
        dsum += t * inv;
    }
    (sum, dsum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_secular_f_mid_avx2(d: &[f64], z2: &[f64], mid: f64) -> f64 {
    use core::arch::x86_64::*;
    let n = d.len();
    let v_mid = _mm256_set1_pd(mid);
    let mut v_sum = _mm256_setzero_pd();
    let dp = d.as_ptr();
    let zp = z2.as_ptr();
    let mut j = 0usize;
    while j + 4 <= n {
        unsafe {
            let vd = _mm256_loadu_pd(dp.add(j));
            let vz = _mm256_loadu_pd(zp.add(j));
            v_sum = _mm256_add_pd(v_sum, _mm256_div_pd(vz, _mm256_sub_pd(vd, v_mid)));
        }
        j += 4;
    }
    let mut sum = unsafe { hsum256_pd_eigen(v_sum) };
    while j < n {
        sum += z2[j] / (d[j] - mid);
        j += 1;
    }
    sum
}

/// Fill `col_buf[j] = if diff == 0 { 1.0 } else { z_tilde[j] / diff }` where
/// `diff = (d_act[j] - d_orig) - tau_c`, returning `sum_j col_buf[j]^2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn build_u_col_f64_avx2(
    d_act: &[f64],
    z_tilde: &[f64],
    d_orig: f64,
    tau_c: f64,
    col_buf: &mut [f64],
) -> f64 {
    use core::arch::x86_64::*;
    let k = d_act.len();
    let v_orig = _mm256_set1_pd(d_orig);
    let v_tau = _mm256_set1_pd(tau_c);
    let v_zero = _mm256_setzero_pd();
    let v_one = _mm256_set1_pd(1.0);
    let mut v_nsq = _mm256_setzero_pd();
    let dp = d_act.as_ptr();
    let zp = z_tilde.as_ptr();
    let cp = col_buf.as_mut_ptr();
    let mut j = 0usize;
    while j + 4 <= k {
        unsafe {
            let vd = _mm256_loadu_pd(dp.add(j));
            let vz = _mm256_loadu_pd(zp.add(j));
            let diff = _mm256_sub_pd(_mm256_sub_pd(vd, v_orig), v_tau);
            let is_zero = _mm256_cmp_pd::<_CMP_EQ_OQ>(diff, v_zero);
            let safe_diff = _mm256_blendv_pd(diff, v_one, is_zero);
            let raw = _mm256_div_pd(vz, safe_diff);
            let val = _mm256_blendv_pd(raw, v_one, is_zero);
            _mm256_storeu_pd(cp.add(j), val);
            v_nsq = _mm256_fmadd_pd(val, val, v_nsq);
        }
        j += 4;
    }
    let mut norm_sq = unsafe { hsum256_pd_eigen(v_nsq) };
    while j < k {
        let diff = (d_act[j] - d_orig) - tau_c;
        let val = if diff == 0.0 { 1.0 } else { z_tilde[j] / diff };
        col_buf[j] = val;
        norm_sq += val * val;
        j += 1;
    }
    norm_sq
}

#[inline]
fn build_u_col_f64(
    d_act: &[f64],
    z_tilde: &[f64],
    d_orig: f64,
    tau_c: f64,
    col_buf: &mut [f64],
    use_avx2: bool,
) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && d_act.len() >= 8 {
        // SAFETY: caller verified AVX2 + FMA.
        return unsafe { build_u_col_f64_avx2(d_act, z_tilde, d_orig, tau_c, col_buf) };
    }
    let _ = use_avx2;
    let mut norm_sq = 0.0f64;
    for j in 0..d_act.len() {
        let diff = (d_act[j] - d_orig) - tau_c;
        let val = if diff == 0.0 { 1.0 } else { z_tilde[j] / diff };
        col_buf[j] = val;
        norm_sq += val * val;
    }
    norm_sq
}

#[inline]
fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn solve_secular_root(
    d: &[f64],
    z2: &[f64],
    sigma: f64,
    i: usize,
    root_eps: f64,
    use_avx2: bool,
) -> (usize, f64) {
    let k = d.len();
    let eps = root_eps;

    if i + 1 < k {
        // Interior root in (d[i], d[i+1]).
        let mid = 0.5 * (d[i] + d[i + 1]);
        let mid_sum = {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && k >= 8 {
                // SAFETY: caller verified AVX2 + FMA.
                unsafe { eval_secular_f_mid_avx2(d, z2, mid) }
            } else {
                let mut s = 0.0f64;
                for j in 0..k {
                    s += z2[j] / (d[j] - mid);
                }
                s
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let mut s = 0.0f64;
                for j in 0..k {
                    s += z2[j] / (d[j] - mid);
                }
                s
            }
        };
        let f_mid = 1.0 + sigma * mid_sum;

        let (origin, mut lo, mut hi) = if f_mid >= 0.0 {
            // Root in (d[i], mid], shift to d[i].
            (i, 0.0f64, 0.5 * (d[i + 1] - d[i]))
        } else {
            // Root in (mid, d[i+1]), shift to d[i+1].
            (i + 1, -0.5 * (d[i + 1] - d[i]), 0.0f64)
        };
        let d_orig = d[origin];
        let delta_i = d[i] - d_orig;
        let delta_ip1 = d[i + 1] - d_orig;

        // Initial guess from 2-pole quadratic approximation at midpoint or safeguarded midpoint.
        let mut tau = 0.5 * (lo + hi);
        if origin == i {
            // Better initial guess near d[i] using 2-pole model.
            let c = f_mid - sigma * (z2[i] / (d[i] - mid) + z2[i + 1] / (d[i + 1] - mid));
            let gap = d[i + 1] - d[i];
            let a = c;
            let b = -(c * gap + sigma * (z2[i] + z2[i + 1]));
            let cc = sigma * z2[i] * gap;
            let disc = (b * b - 4.0 * a * cc).max(0.0).sqrt();
            let guess = if b <= 0.0 {
                (2.0 * cc) / (-b + disc)
            } else if a != 0.0 {
                (-b - disc) / (2.0 * a)
            } else {
                tau
            };
            if guess > lo && guess < hi {
                tau = guess;
            }
        } else {
            let c = f_mid - sigma * (z2[i] / (d[i] - mid) + z2[i + 1] / (d[i + 1] - mid));
            let gap = d[i + 1] - d[i];
            let a = c;
            let b = c * gap - sigma * (z2[i] + z2[i + 1]);
            let cc = -sigma * z2[i + 1] * gap;
            let disc = (b * b - 4.0 * a * cc).max(0.0).sqrt();
            let guess = if b >= 0.0 {
                (2.0 * cc) / (b + disc)
            } else if a != 0.0 {
                (-b + disc) / (2.0 * a)
            } else {
                tau
            };
            if guess > lo && guess < hi {
                tau = guess;
            }
        }

        let (d_lo, d_hi) = d.split_at(i + 1);
        let (z_lo, z_hi) = z2.split_at(i + 1);
        for _ in 0..80 {
            let (mut psi, mut dpsi) = eval_secular_sum(d_lo, z_lo, d_orig, tau, use_avx2);
            psi *= sigma;
            dpsi *= sigma;

            let (mut phi, mut dphi) = eval_secular_sum(d_hi, z_hi, d_orig, tau, use_avx2);
            phi *= sigma;
            dphi *= sigma;

            let f = 1.0 + psi + phi;
            let err_bound = 8.0 * eps * (1.0 + psi.abs() + phi.abs());
            if f.abs() <= err_bound || (hi - lo) <= 2.0 * eps * (tau.abs() + 1e-300) {
                return (origin, tau);
            }

            if f < 0.0 {
                lo = tau;
            } else {
                hi = tau;
            }

            // 2-pole rational interpolation (Bunch-Nielsen-Sorensen / Li).
            let d0 = delta_i - tau; // < 0
            let d1 = delta_ip1 - tau; // > 0
            let a_rat = d0 * d0 * dpsi;
            let b_rat = d1 * d1 * dphi;
            let c_rat = f - d0 * dpsi - d1 * dphi;

            let qb = c_rat * (d0 + d1) + a_rat + b_rat;
            let qc = d0 * d1 * f;
            let disc = (qb * qb - 4.0 * c_rat * qc).max(0.0).sqrt();
            let eta = if c_rat == 0.0 {
                if qb != 0.0 {
                    qc / qb
                } else {
                    -f / (dpsi + dphi)
                }
            } else if qb >= 0.0 {
                (2.0 * qc) / (qb + disc)
            } else {
                (qb - disc) / (2.0 * c_rat)
            };

            let next = tau + eta;
            if next > lo && next < hi && next.is_finite() {
                tau = next;
            } else {
                // Safeguard with Newton or bisection.
                let newton = tau - f / (dpsi + dphi);
                if newton > lo && newton < hi && newton.is_finite() {
                    tau = newton;
                } else {
                    tau = 0.5 * (lo + hi);
                }
            }
        }
        (origin, 0.5 * (lo + hi))
    } else {
        // Last root i = k - 1 in (d[k-1], d[k-1] + sigma].
        let origin = k - 1;
        let d_orig = d[origin];
        let mut lo = (sigma * z2[origin]).max(0.0);
        let mut hi = sigma;
        if k == 1 {
            return (origin, sigma);
        }

        let mut tau = 0.5 * (lo + hi);
        let gap = d[k - 1] - d[k - 2];
        let sum_rest = (1.0 - z2[k - 1]).max(0.0);
        let b = gap - sigma;
        let cc = -sigma * z2[k - 1] * gap;
        let disc = (b * b - 4.0 * cc).max(0.0).sqrt();
        let guess = if b >= 0.0 {
            (-2.0 * cc) / (b + disc)
        } else {
            (-b + disc) * 0.5
        };
        if guess > lo && guess < hi && sum_rest >= 0.0 {
            tau = guess;
        }

        for _ in 0..80 {
            let (mut psi, mut dpsi) = eval_secular_sum(d, z2, d_orig, tau, use_avx2);
            psi *= sigma;
            dpsi *= sigma;

            let f = 1.0 + psi;
            let err_bound = 8.0 * eps * (1.0 + psi.abs());
            if f.abs() <= err_bound || (hi - lo) <= 2.0 * eps * (tau.abs() + 1e-300) {
                return (origin, tau);
            }

            if f < 0.0 {
                lo = tau;
            } else {
                hi = tau;
            }

            // 1-pole rational model: c_rat + a_rat / (-tau - eta) = 0.
            let d0 = -tau;
            let c_rat = f - d0 * dpsi;
            let next = if c_rat > 0.0 {
                tau + (d0 * f) / c_rat
            } else {
                tau - f / dpsi
            };
            if next > lo && next < hi && next.is_finite() {
                tau = next;
            } else {
                let newton = tau - f / dpsi;
                if newton > lo && newton < hi && newton.is_finite() {
                    tau = newton;
                } else {
                    tau = 0.5 * (lo + hi);
                }
            }
        }
        (origin, 0.5 * (lo + hi))
    }
}

// ================================================================================================
// Persistent worker pool for zero-spawn-overhead parallel `stedc`
// ================================================================================================

struct PoolShared {
    job_gen: std::sync::atomic::AtomicU64,
    active_bg: std::sync::atomic::AtomicUsize,
    finished_bg: std::sync::atomic::AtomicUsize,
    trampoline: std::sync::atomic::AtomicUsize,
    ctx: std::sync::atomic::AtomicUsize,
    n_tasks: std::sync::atomic::AtomicUsize,
    next_task: std::sync::atomic::AtomicUsize,
    parked_bg: std::sync::atomic::AtomicUsize,
    park_mu: std::sync::Mutex<()>,
    work_cvar: std::sync::Condvar,
}

pub(crate) struct StedcPool {
    busy: std::sync::Mutex<()>,
    shared: std::sync::Arc<PoolShared>,
    pub(crate) n_workers: usize,
}

impl StedcPool {
    fn new() -> Self {
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 16);
        let shared = std::sync::Arc::new(PoolShared {
            job_gen: AtomicU64::new(0),
            active_bg: AtomicUsize::new(0),
            finished_bg: AtomicUsize::new(0),
            trampoline: AtomicUsize::new(0),
            ctx: AtomicUsize::new(0),
            n_tasks: AtomicUsize::new(0),
            next_task: AtomicUsize::new(0),
            parked_bg: AtomicUsize::new(0),
            park_mu: std::sync::Mutex::new(()),
            work_cvar: std::sync::Condvar::new(),
        });

        let bg = n_workers.saturating_sub(1);
        for tid in 0..bg {
            let shared_bg = std::sync::Arc::clone(&shared);
            let _ = std::thread::Builder::new()
                .name(format!("libresparse-stedc-{tid}"))
                .spawn(move || {
                    let mut my_gen = 0u64;
                    loop {
                        // Brief lock-free spin so back-to-back Cuppen levels dispatch in ~0.2 us
                        // without Linux futex wakeups; parks cleanly when idle.
                        let mut observed = shared_bg.job_gen.load(Ordering::Acquire);
                        if observed == my_gen {
                            let mut spins = 0u32;
                            while spins < 8000 {
                                core::hint::spin_loop();
                                observed = shared_bg.job_gen.load(Ordering::Acquire);
                                if observed != my_gen {
                                    break;
                                }
                                spins += 1;
                            }
                            if observed == my_gen {
                                let mut guard = shared_bg.park_mu.lock().unwrap();
                                shared_bg.parked_bg.fetch_add(1, Ordering::SeqCst);
                                loop {
                                    observed = shared_bg.job_gen.load(Ordering::SeqCst);
                                    if observed != my_gen {
                                        break;
                                    }
                                    guard = shared_bg.work_cvar.wait(guard).unwrap();
                                }
                                shared_bg.parked_bg.fetch_sub(1, Ordering::SeqCst);
                                drop(guard);
                            }
                        }
                        my_gen = observed;

                        struct BgFinishGuard<'a>(&'a PoolShared);
                        impl Drop for BgFinishGuard<'_> {
                            fn drop(&mut self) {
                                self.0.finished_bg.fetch_add(1, Ordering::Release);
                            }
                        }
                        let _finish = BgFinishGuard(&shared_bg);

                        if tid >= shared_bg.active_bg.load(Ordering::Relaxed) {
                            continue;
                        }
                        let trampoline_addr = shared_bg.trampoline.load(Ordering::Relaxed);
                        let ctx = shared_bg.ctx.load(Ordering::Relaxed) as *const ();
                        let n_tasks = shared_bg.n_tasks.load(Ordering::Relaxed);
                        // SAFETY: `trampoline_addr` was written from `fn(*const (), usize)` before
                        // the Release/SeqCst store to `job_gen`.
                        let trampoline: fn(*const (), usize) =
                            unsafe { core::mem::transmute(trampoline_addr) };

                        loop {
                            let idx = shared_bg.next_task.fetch_add(1, Ordering::Relaxed);
                            if idx >= n_tasks {
                                break;
                            }
                            trampoline(ctx, idx);
                        }
                    }
                });
        }

        Self {
            busy: std::sync::Mutex::new(()),
            shared,
            n_workers,
        }
    }

    pub(crate) fn parallel_for<FnTask: Fn(usize) + Sync>(&self, n_tasks: usize, f: FnTask) {
        use std::sync::atomic::Ordering;

        if n_tasks == 0 {
            return;
        }
        if n_tasks == 1 || self.n_workers <= 1 {
            for i in 0..n_tasks {
                f(i);
            }
            return;
        }
        let Ok(_busy_guard) = self.busy.try_lock() else {
            // Concurrent caller (e.g. parallel test runner): execute serially without deadlocking.
            for i in 0..n_tasks {
                f(i);
            }
            return;
        };

        let bg = self.n_workers - 1;
        let active_bg = (n_tasks - 1).min(bg);

        fn trampoline<FnTask: Fn(usize) + Sync>(ctx: *const (), idx: usize) {
            // SAFETY: `ctx` points to `f` on the calling thread's stack, which remains live until
            // all `bg` background workers increment `finished_bg`.
            let f = unsafe { &*(ctx as *const FnTask) };
            f(idx);
        }

        self.shared.next_task.store(0, Ordering::Relaxed);
        self.shared.finished_bg.store(0, Ordering::Relaxed);
        self.shared.active_bg.store(active_bg, Ordering::Relaxed);
        self.shared.trampoline.store(
            trampoline::<FnTask> as fn(*const (), usize) as usize,
            Ordering::Relaxed,
        );
        self.shared
            .ctx
            .store(&f as *const FnTask as usize, Ordering::Relaxed);
        self.shared.n_tasks.store(n_tasks, Ordering::Relaxed);
        self.shared.job_gen.fetch_add(1, Ordering::SeqCst);

        if self.shared.parked_bg.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.park_mu.lock().unwrap();
            self.shared.work_cvar.notify_all();
        }

        struct MainWaitGuard<'a> {
            shared: &'a PoolShared,
            bg: usize,
        }
        impl Drop for MainWaitGuard<'_> {
            fn drop(&mut self) {
                while self.shared.finished_bg.load(Ordering::Acquire) < self.bg {
                    core::hint::spin_loop();
                }
                self.shared.ctx.store(0, Ordering::Relaxed);
            }
        }
        let _wait = MainWaitGuard {
            shared: &self.shared,
            bg,
        };

        loop {
            let idx = self.shared.next_task.fetch_add(1, Ordering::Relaxed);
            if idx >= n_tasks {
                break;
            }
            f(idx);
        }
    }

    pub(crate) fn parallel_chunks_mut<T: Send, FnChunk: Fn(usize, &mut [T]) + Sync>(
        &self,
        slice: &mut [T],
        chunk_size: usize,
        f: FnChunk,
    ) {
        if slice.is_empty() {
            return;
        }
        let chunk_size = chunk_size.max(1);
        let n_chunks = slice.len().div_ceil(chunk_size);
        if n_chunks == 1 || self.n_workers <= 1 {
            f(0, slice);
            return;
        }
        let base_ptr = slice.as_mut_ptr() as usize;
        let total_len = slice.len();
        self.parallel_for(n_chunks, |ci| {
            let start = ci * chunk_size;
            let len = (total_len - start).min(chunk_size);
            // SAFETY: distinct `ci` values address strictly disjoint ranges of `slice`, and
            // `parallel_for` joins all workers before `slice` is accessed again.
            let sub =
                unsafe { core::slice::from_raw_parts_mut((base_ptr as *mut T).add(start), len) };
            f(start, sub);
        });
    }
}

pub(crate) fn stedc_pool() -> &'static StedcPool {
    static POOL: std::sync::OnceLock<StedcPool> = std::sync::OnceLock::new();
    POOL.get_or_init(StedcPool::new)
}

fn f64_slice_to_f32(src: &[f64], pool: Option<&StedcPool>) -> Vec<f32> {
    let len = src.len();
    let Some(pool) = pool.filter(|p| p.n_workers > 1 && len >= 65_536) else {
        return src.iter().map(|&v| v as f32).collect();
    };
    let mut out = vec![0.0f32; len];
    let chunk = len.div_ceil(pool.n_workers);
    pool.parallel_chunks_mut(&mut out, chunk, |start, dst| {
        let s = &src[start..start + dst.len()];
        for (d, &v) in dst.iter_mut().zip(s.iter()) {
            *d = v as f32;
        }
    });
    out
}

fn f32_slice_to_f64(src: &[f32], pool: Option<&StedcPool>) -> Vec<f64> {
    let len = src.len();
    let Some(pool) = pool.filter(|p| p.n_workers > 1 && len >= 65_536) else {
        return src.iter().map(|&v| v as f64).collect();
    };
    let mut out = vec![0.0f64; len];
    let chunk = len.div_ceil(pool.n_workers);
    pool.parallel_chunks_mut(&mut out, chunk, |start, dst| {
        let s = &src[start..start + dst.len()];
        for (d, &v) in dst.iter_mut().zip(s.iter()) {
            *d = v as f64;
        }
    });
    out
}

/// Upload an `f64` host slice as a device buffer of element type `F`.
/// Zero-copy when `F` is `f64`; pool-parallel cast when `F` is `f32`.
fn upload_f64_as_handle<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    src: &[f64],
    pool: Option<&StedcPool>,
) -> Handle {
    if src.is_empty() {
        return client.empty(core::mem::size_of::<F>());
    }
    if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f64>() {
        return client.create_from_slice(f64::as_bytes(src));
    }
    if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>() {
        let tmp = f64_slice_to_f32(src, pool);
        return client.create_from_slice(f32::as_bytes(&tmp));
    }
    let tmp: Vec<F> = src
        .iter()
        .map(|&v| num_traits::NumCast::from(v).unwrap())
        .collect();
    client.create_from_slice(F::as_bytes(&tmp))
}

/// Download a device buffer of element type `F` into a `Vec<f64>`.
/// Zero-conversion copy when `F` is `f64`; pool-parallel widen when `F` is `f32`.
fn download_handle_as_f64<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    handle: Handle,
    pool: Option<&StedcPool>,
) -> Vec<f64> {
    let bytes = client.read_one(handle).unwrap();
    if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f64>() {
        return f64::from_bytes(&bytes).to_vec();
    }
    if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>() {
        return f32_slice_to_f64(f32::from_bytes(&bytes), pool);
    }
    F::from_bytes(&bytes)
        .iter()
        .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap())
        .collect()
}

/// AVX2+FMA 8×6 register-blocked, L1-tiled CPU `f64` matmul microkernel for `matmul_cpu_block`
/// (`KB = 128`, interleaved `b_pack`, zero-init on `p0 == 0` so `C` is not loaded redundantly).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_cpu_block_avx2(
    m: usize,
    k: usize,
    a: &[f64],
    b: &[f64],
    col_start: usize,
    col_count: usize,
    c_out: &mut [f64],
) {
    use std::arch::x86_64::*;

    #[repr(align(32))]
    struct Align32<T>(T);

    const KB: usize = 128;
    const NB: usize = 48;
    let mut a_pack = Align32([0.0f64; 8 * KB]);
    let mut b_pack = Align32([0.0f64; NB * KB]);

    let mut p0 = 0usize;
    while p0 < k {
        let pb = (k - p0).min(KB);
        let first_k = p0 == 0;

        let mut j0_blk = 0usize;
        while j0_blk < col_count {
            let jb = (col_count - j0_blk).min(NB);
            let j_abs = col_start + j0_blk;

            // Pack B into 6-col, 4-col, and 1-col interleaved micro-panels.
            let mut lj_p = 0usize;
            while lj_p + 6 <= jb {
                let off = lj_p * pb;
                let j = j_abs + lj_p;
                for lp in 0..pb {
                    let dst = &mut b_pack.0[off + lp * 6..off + lp * 6 + 6];
                    dst[0] = b[j * k + p0 + lp];
                    dst[1] = b[(j + 1) * k + p0 + lp];
                    dst[2] = b[(j + 2) * k + p0 + lp];
                    dst[3] = b[(j + 3) * k + p0 + lp];
                    dst[4] = b[(j + 4) * k + p0 + lp];
                    dst[5] = b[(j + 5) * k + p0 + lp];
                }
                lj_p += 6;
            }
            if lj_p + 4 <= jb {
                let off = lj_p * pb;
                let j = j_abs + lj_p;
                for lp in 0..pb {
                    let dst = &mut b_pack.0[off + lp * 4..off + lp * 4 + 4];
                    dst[0] = b[j * k + p0 + lp];
                    dst[1] = b[(j + 1) * k + p0 + lp];
                    dst[2] = b[(j + 2) * k + p0 + lp];
                    dst[3] = b[(j + 3) * k + p0 + lp];
                }
                lj_p += 4;
            }
            while lj_p < jb {
                let j = j_abs + lj_p;
                b_pack.0[lj_p * pb..(lj_p + 1) * pb]
                    .copy_from_slice(&b[j * k + p0..j * k + p0 + pb]);
                lj_p += 1;
            }

            let mut i = 0usize;
            while i + 8 <= m {
                for lp in 0..pb {
                    let src = unsafe { a.as_ptr().add((p0 + lp) * m + i) };
                    let dst = unsafe { a_pack.0.as_mut_ptr().add(lp * 8) };
                    unsafe {
                        _mm256_storeu_pd(dst, _mm256_loadu_pd(src));
                        _mm256_storeu_pd(dst.add(4), _mm256_loadu_pd(src.add(4)));
                    }
                }

                let mut lj = 0usize;
                while lj + 6 <= jb {
                    unsafe {
                        let c0 = c_out.as_mut_ptr().add((j0_blk + lj) * m + i);
                        let c1 = c_out.as_mut_ptr().add((j0_blk + lj + 1) * m + i);
                        let c2 = c_out.as_mut_ptr().add((j0_blk + lj + 2) * m + i);
                        let c3 = c_out.as_mut_ptr().add((j0_blk + lj + 3) * m + i);
                        let c4 = c_out.as_mut_ptr().add((j0_blk + lj + 4) * m + i);
                        let c5 = c_out.as_mut_ptr().add((j0_blk + lj + 5) * m + i);

                        let (
                            mut v00,
                            mut v10,
                            mut v01,
                            mut v11,
                            mut v02,
                            mut v12,
                            mut v03,
                            mut v13,
                            mut v04,
                            mut v14,
                            mut v05,
                            mut v15,
                        ) = if first_k {
                            let z = _mm256_setzero_pd();
                            (z, z, z, z, z, z, z, z, z, z, z, z)
                        } else {
                            (
                                _mm256_loadu_pd(c0),
                                _mm256_loadu_pd(c0.add(4)),
                                _mm256_loadu_pd(c1),
                                _mm256_loadu_pd(c1.add(4)),
                                _mm256_loadu_pd(c2),
                                _mm256_loadu_pd(c2.add(4)),
                                _mm256_loadu_pd(c3),
                                _mm256_loadu_pd(c3.add(4)),
                                _mm256_loadu_pd(c4),
                                _mm256_loadu_pd(c4.add(4)),
                                _mm256_loadu_pd(c5),
                                _mm256_loadu_pd(c5.add(4)),
                            )
                        };

                        let mut bp = b_pack.0.as_ptr().add(lj * pb);
                        let mut ap = a_pack.0.as_ptr();
                        for _ in 0..pb {
                            let va0 = _mm256_load_pd(ap);
                            let va1 = _mm256_load_pd(ap.add(4));
                            let vb0 = _mm256_broadcast_sd(&*bp);
                            v00 = _mm256_fmadd_pd(va0, vb0, v00);
                            v10 = _mm256_fmadd_pd(va1, vb0, v10);
                            let vb1 = _mm256_broadcast_sd(&*bp.add(1));
                            v01 = _mm256_fmadd_pd(va0, vb1, v01);
                            v11 = _mm256_fmadd_pd(va1, vb1, v11);
                            let vb2 = _mm256_broadcast_sd(&*bp.add(2));
                            v02 = _mm256_fmadd_pd(va0, vb2, v02);
                            v12 = _mm256_fmadd_pd(va1, vb2, v12);
                            let vb3 = _mm256_broadcast_sd(&*bp.add(3));
                            v03 = _mm256_fmadd_pd(va0, vb3, v03);
                            v13 = _mm256_fmadd_pd(va1, vb3, v13);
                            let vb4 = _mm256_broadcast_sd(&*bp.add(4));
                            v04 = _mm256_fmadd_pd(va0, vb4, v04);
                            v14 = _mm256_fmadd_pd(va1, vb4, v14);
                            let vb5 = _mm256_broadcast_sd(&*bp.add(5));
                            v05 = _mm256_fmadd_pd(va0, vb5, v05);
                            v15 = _mm256_fmadd_pd(va1, vb5, v15);
                            ap = ap.add(8);
                            bp = bp.add(6);
                        }

                        _mm256_storeu_pd(c0, v00);
                        _mm256_storeu_pd(c0.add(4), v10);
                        _mm256_storeu_pd(c1, v01);
                        _mm256_storeu_pd(c1.add(4), v11);
                        _mm256_storeu_pd(c2, v02);
                        _mm256_storeu_pd(c2.add(4), v12);
                        _mm256_storeu_pd(c3, v03);
                        _mm256_storeu_pd(c3.add(4), v13);
                        _mm256_storeu_pd(c4, v04);
                        _mm256_storeu_pd(c4.add(4), v14);
                        _mm256_storeu_pd(c5, v05);
                        _mm256_storeu_pd(c5.add(4), v15);
                    }
                    lj += 6;
                }
                if lj + 4 <= jb {
                    unsafe {
                        let c0 = c_out.as_mut_ptr().add((j0_blk + lj) * m + i);
                        let c1 = c_out.as_mut_ptr().add((j0_blk + lj + 1) * m + i);
                        let c2 = c_out.as_mut_ptr().add((j0_blk + lj + 2) * m + i);
                        let c3 = c_out.as_mut_ptr().add((j0_blk + lj + 3) * m + i);

                        let (
                            mut v00,
                            mut v10,
                            mut v01,
                            mut v11,
                            mut v02,
                            mut v12,
                            mut v03,
                            mut v13,
                        ) = if first_k {
                            let z = _mm256_setzero_pd();
                            (z, z, z, z, z, z, z, z)
                        } else {
                            (
                                _mm256_loadu_pd(c0),
                                _mm256_loadu_pd(c0.add(4)),
                                _mm256_loadu_pd(c1),
                                _mm256_loadu_pd(c1.add(4)),
                                _mm256_loadu_pd(c2),
                                _mm256_loadu_pd(c2.add(4)),
                                _mm256_loadu_pd(c3),
                                _mm256_loadu_pd(c3.add(4)),
                            )
                        };

                        let mut bp = b_pack.0.as_ptr().add(lj * pb);
                        let mut ap = a_pack.0.as_ptr();
                        for _ in 0..pb {
                            let va0 = _mm256_load_pd(ap);
                            let va1 = _mm256_load_pd(ap.add(4));
                            let vb0 = _mm256_broadcast_sd(&*bp);
                            let vb1 = _mm256_broadcast_sd(&*bp.add(1));
                            let vb2 = _mm256_broadcast_sd(&*bp.add(2));
                            let vb3 = _mm256_broadcast_sd(&*bp.add(3));
                            v00 = _mm256_fmadd_pd(va0, vb0, v00);
                            v10 = _mm256_fmadd_pd(va1, vb0, v10);
                            v01 = _mm256_fmadd_pd(va0, vb1, v01);
                            v11 = _mm256_fmadd_pd(va1, vb1, v11);
                            v02 = _mm256_fmadd_pd(va0, vb2, v02);
                            v12 = _mm256_fmadd_pd(va1, vb2, v12);
                            v03 = _mm256_fmadd_pd(va0, vb3, v03);
                            v13 = _mm256_fmadd_pd(va1, vb3, v13);
                            ap = ap.add(8);
                            bp = bp.add(4);
                        }

                        _mm256_storeu_pd(c0, v00);
                        _mm256_storeu_pd(c0.add(4), v10);
                        _mm256_storeu_pd(c1, v01);
                        _mm256_storeu_pd(c1.add(4), v11);
                        _mm256_storeu_pd(c2, v02);
                        _mm256_storeu_pd(c2.add(4), v12);
                        _mm256_storeu_pd(c3, v03);
                        _mm256_storeu_pd(c3.add(4), v13);
                    }
                    lj += 4;
                }
                while lj < jb {
                    unsafe {
                        let cj = c_out.as_mut_ptr().add((j0_blk + lj) * m + i);
                        let (mut v0, mut v1) = if first_k {
                            (_mm256_setzero_pd(), _mm256_setzero_pd())
                        } else {
                            (_mm256_loadu_pd(cj), _mm256_loadu_pd(cj.add(4)))
                        };
                        let bp = b_pack.0.as_ptr().add(lj * pb);
                        let mut ap = a_pack.0.as_ptr();
                        for lp in 0..pb {
                            let vb = _mm256_broadcast_sd(&*bp.add(lp));
                            v0 = _mm256_fmadd_pd(_mm256_load_pd(ap), vb, v0);
                            v1 = _mm256_fmadd_pd(_mm256_load_pd(ap.add(4)), vb, v1);
                            ap = ap.add(8);
                        }
                        _mm256_storeu_pd(cj, v0);
                        _mm256_storeu_pd(cj.add(4), v1);
                    }
                    lj += 1;
                }
                i += 8;
            }

            if i < m {
                for lj in 0..jb {
                    let j = j_abs + lj;
                    let bj = &b[j * k + p0..j * k + p0 + pb];
                    let cj = &mut c_out[(j0_blk + lj) * m..(j0_blk + lj + 1) * m];
                    if first_k {
                        cj[i..m].fill(0.0);
                    }
                    for (lp, &bval) in bj.iter().enumerate() {
                        let a_col = &a[(p0 + lp) * m..(p0 + lp) * m + m];
                        for ii in i..m {
                            cj[ii] += a_col[ii] * bval;
                        }
                    }
                }
            }
            j0_blk += jb;
        }
        p0 += pb;
    }
}

/// Column-major 4-column register-blocked, L1-tiled CPU matmul into `c_out` (`m x col_count`)
/// for columns `col_start .. col_start + col_count` of `b` (`k x n_b`). `c_out` must be zeroed.
fn matmul_cpu_block(
    m: usize,
    k: usize,
    a: &[f64],
    b: &[f64],
    col_start: usize,
    col_count: usize,
    c_out: &mut [f64],
) {
    if m == 0 || k == 0 || col_count == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: runtime feature check verified AVX2 + FMA support.
        unsafe {
            matmul_cpu_block_avx2(m, k, a, b, col_start, col_count, c_out);
        }
        return;
    }
    const MB: usize = 64;
    const KB: usize = 64;

    let mut lj = 0usize;
    while lj + 4 <= col_count {
        let j0 = col_start + lj;
        let b0 = &b[j0 * k..(j0 + 1) * k];
        let b1 = &b[(j0 + 1) * k..(j0 + 2) * k];
        let b2 = &b[(j0 + 2) * k..(j0 + 3) * k];
        let b3 = &b[(j0 + 3) * k..(j0 + 4) * k];

        let (c0_all, rest) = c_out[lj * m..(lj + 4) * m].split_at_mut(m);
        let (c1_all, rest) = rest.split_at_mut(m);
        let (c2_all, c3_all) = rest.split_at_mut(m);

        let mut i0 = 0usize;
        while i0 < m {
            let ib = (m - i0).min(MB);
            let c0 = &mut c0_all[i0..i0 + ib];
            let c1 = &mut c1_all[i0..i0 + ib];
            let c2 = &mut c2_all[i0..i0 + ib];
            let c3 = &mut c3_all[i0..i0 + ib];

            let mut p0 = 0usize;
            while p0 < k {
                let pb = (k - p0).min(KB);
                for p in p0..p0 + pb {
                    let bp0 = b0[p];
                    let bp1 = b1[p];
                    let bp2 = b2[p];
                    let bp3 = b3[p];
                    let a_col = &a[p * m + i0..p * m + i0 + ib];
                    for ii in 0..ib {
                        let av = a_col[ii];
                        c0[ii] += av * bp0;
                        c1[ii] += av * bp1;
                        c2[ii] += av * bp2;
                        c3[ii] += av * bp3;
                    }
                }
                p0 += pb;
            }
            i0 += ib;
        }
        lj += 4;
    }

    while lj < col_count {
        let j = col_start + lj;
        let b_col = &b[j * k..(j + 1) * k];
        let c_col = &mut c_out[lj * m..(lj + 1) * m];
        for p in 0..k {
            let bpj = b_col[p];
            if bpj != 0.0 {
                let a_col = &a[p * m..(p + 1) * m];
                for i in 0..m {
                    c_col[i] += a_col[i] * bpj;
                }
            }
        }
        lj += 1;
    }
}

/// Column-major CPU matrix multiply `C (m x n) = A (m x k) * B (k x n)`, optionally parallelized
/// over column blocks via `StedcPool`.
fn matmul_cpu(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    b: &[f64],
    pool: Option<&StedcPool>,
) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    if m == 0 || n == 0 || k == 0 {
        return c;
    }
    if let Some(pool) = pool.filter(|p| p.n_workers > 1 && n >= 32 && m * n * k >= 65_536) {
        let n_chunks = (pool.n_workers * 2).min(n / 8).max(1);
        let cols_per = n.div_ceil(n_chunks);
        pool.parallel_chunks_mut(&mut c, cols_per * m, |elem_start, chunk| {
            let col_start = elem_start / m;
            let col_count = chunk.len() / m;
            matmul_cpu_block(m, k, a, b, col_start, col_count, chunk);
        });
    } else {
        matmul_cpu_block(m, k, a, b, 0, n, &mut c);
    }
    c
}

/// Column-major CPU `f32` matrix multiply `C (m x n) = A (m x k) * B (k x n)`.
fn matmul_cpu_f32(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    pool: Option<&StedcPool>,
) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    if m == 0 || n == 0 || k == 0 {
        return c;
    }
    gemm_cpu_f32(
        Transpose::NoTrans,
        Transpose::NoTrans,
        m,
        n,
        k,
        1.0,
        a,
        m,
        b,
        k,
        0.0,
        &mut c,
        m,
        pool,
    );
    c
}

/// Column-major CPU `f32` BLAS-3 GEMM sub-block kernel operating on rows
/// `row_start..row_start+row_count` and cols `col_start..col_start+col_count` of `C (ld = ldc)`
/// via raw pointer `c_base` (pointing to `C[0, 0]`) so callers can parallelize either over
/// disjoint column slabs or disjoint row strips without overlapping `&mut [f32]` borrows.
///
/// When `lower_only` is true (`row_start == 0`), only rows `r >= col_slab_start & !15` are
/// updated for each column slab, cutting symmetric trailing update work in half (callers mirror
/// `lower -> upper` or only read `r >= c`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_cpu_f32_block_avx2(
    trans_a: bool,
    trans_b: bool,
    row_start: usize,
    row_count: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    col_start: usize,
    col_count: usize,
    c_base: *mut f32,
    ldc: usize,
    lower_only: bool,
) {
    use std::arch::x86_64::*;

    #[repr(align(32))]
    struct Align32<T>(T);

    let row_end = row_start + row_count;
    if k == 0 || alpha == 0.0 {
        if beta == 0.0 {
            for lj in 0..col_count {
                let j = col_start + lj;
                let r0 = if lower_only {
                    (j & !15).max(row_start)
                } else {
                    row_start
                };
                if r0 < row_end {
                    unsafe {
                        core::ptr::write_bytes(c_base.add(j * ldc + r0), 0, row_end - r0);
                    }
                }
            }
        } else if beta != 1.0 {
            let v_beta = _mm256_set1_ps(beta);
            for lj in 0..col_count {
                let j = col_start + lj;
                let mut r = if lower_only {
                    j.max(row_start)
                } else {
                    row_start
                };
                let col_ptr = unsafe { c_base.add(j * ldc) };
                while r + 8 <= row_end {
                    unsafe {
                        let ptr = col_ptr.add(r);
                        _mm256_storeu_ps(ptr, _mm256_mul_ps(_mm256_loadu_ps(ptr), v_beta));
                    }
                    r += 8;
                }
                while r < row_end {
                    unsafe {
                        *col_ptr.add(r) *= beta;
                    }
                    r += 1;
                }
            }
        }
        return;
    }

    const KB: usize = 128;
    const NB_MAX: usize = 48;
    let nb = if lower_only { 16usize } else { NB_MAX };
    let mut a_pack = Align32([0.0f32; 16 * KB]);
    let mut b_pack = Align32([0.0f32; NB_MAX * KB]);
    let v_beta = _mm256_set1_ps(beta);

    let mut p0 = 0usize;
    while p0 < k {
        let pb = (k - p0).min(KB);
        let first_k = p0 == 0;

        let mut j0_blk = 0usize;
        while j0_blk < col_count {
            let jb = (col_count - j0_blk).min(nb);
            let j_abs = col_start + j0_blk;

            // Pack `alpha * op(B)[p0..p0+pb, j_abs..j_abs+jb]` into 6-col, 4-col, and 1-col
            // interleaved micro-panels for contiguous single-cache-line broadcasts.
            let mut lj_p = 0usize;
            while lj_p + 6 <= jb {
                let off = lj_p * pb;
                let j = j_abs + lj_p;
                if !trans_b {
                    let b0 = &b[j * ldb + p0..j * ldb + p0 + pb];
                    let b1 = &b[(j + 1) * ldb + p0..(j + 1) * ldb + p0 + pb];
                    let b2 = &b[(j + 2) * ldb + p0..(j + 2) * ldb + p0 + pb];
                    let b3 = &b[(j + 3) * ldb + p0..(j + 3) * ldb + p0 + pb];
                    let b4 = &b[(j + 4) * ldb + p0..(j + 4) * ldb + p0 + pb];
                    let b5 = &b[(j + 5) * ldb + p0..(j + 5) * ldb + p0 + pb];
                    if alpha == 1.0 {
                        for lp in 0..pb {
                            let dst = &mut b_pack.0[off + lp * 6..off + lp * 6 + 6];
                            dst[0] = b0[lp];
                            dst[1] = b1[lp];
                            dst[2] = b2[lp];
                            dst[3] = b3[lp];
                            dst[4] = b4[lp];
                            dst[5] = b5[lp];
                        }
                    } else {
                        for lp in 0..pb {
                            let dst = &mut b_pack.0[off + lp * 6..off + lp * 6 + 6];
                            dst[0] = b0[lp] * alpha;
                            dst[1] = b1[lp] * alpha;
                            dst[2] = b2[lp] * alpha;
                            dst[3] = b3[lp] * alpha;
                            dst[4] = b4[lp] * alpha;
                            dst[5] = b5[lp] * alpha;
                        }
                    }
                } else {
                    for lp in 0..pb {
                        let base = (p0 + lp) * ldb + j;
                        let dst = &mut b_pack.0[off + lp * 6..off + lp * 6 + 6];
                        dst[0] = b[base] * alpha;
                        dst[1] = b[base + 1] * alpha;
                        dst[2] = b[base + 2] * alpha;
                        dst[3] = b[base + 3] * alpha;
                        dst[4] = b[base + 4] * alpha;
                        dst[5] = b[base + 5] * alpha;
                    }
                }
                lj_p += 6;
            }
            if lj_p + 4 <= jb {
                let off = lj_p * pb;
                let j = j_abs + lj_p;
                if !trans_b {
                    let b0 = &b[j * ldb + p0..j * ldb + p0 + pb];
                    let b1 = &b[(j + 1) * ldb + p0..(j + 1) * ldb + p0 + pb];
                    let b2 = &b[(j + 2) * ldb + p0..(j + 2) * ldb + p0 + pb];
                    let b3 = &b[(j + 3) * ldb + p0..(j + 3) * ldb + p0 + pb];
                    if alpha == 1.0 {
                        for lp in 0..pb {
                            let dst = &mut b_pack.0[off + lp * 4..off + lp * 4 + 4];
                            dst[0] = b0[lp];
                            dst[1] = b1[lp];
                            dst[2] = b2[lp];
                            dst[3] = b3[lp];
                        }
                    } else {
                        for lp in 0..pb {
                            let dst = &mut b_pack.0[off + lp * 4..off + lp * 4 + 4];
                            dst[0] = b0[lp] * alpha;
                            dst[1] = b1[lp] * alpha;
                            dst[2] = b2[lp] * alpha;
                            dst[3] = b3[lp] * alpha;
                        }
                    }
                } else {
                    for lp in 0..pb {
                        let base = (p0 + lp) * ldb + j;
                        let dst = &mut b_pack.0[off + lp * 4..off + lp * 4 + 4];
                        dst[0] = b[base] * alpha;
                        dst[1] = b[base + 1] * alpha;
                        dst[2] = b[base + 2] * alpha;
                        dst[3] = b[base + 3] * alpha;
                    }
                }
                lj_p += 4;
            }
            while lj_p < jb {
                let j = j_abs + lj_p;
                let dst = &mut b_pack.0[lj_p * pb..(lj_p + 1) * pb];
                if !trans_b {
                    let src = &b[j * ldb + p0..j * ldb + p0 + pb];
                    if alpha == 1.0 {
                        dst.copy_from_slice(src);
                    } else {
                        for lp in 0..pb {
                            dst[lp] = src[lp] * alpha;
                        }
                    }
                } else {
                    for lp in 0..pb {
                        dst[lp] = b[(p0 + lp) * ldb + j] * alpha;
                    }
                }
                lj_p += 1;
            }

            let mut i = if lower_only {
                (j_abs & !15).max(row_start)
            } else {
                row_start
            };
            while i + 16 <= row_end {
                if !trans_a {
                    for lp in 0..pb {
                        let src = unsafe { a.as_ptr().add((p0 + lp) * lda + i) };
                        let dst = unsafe { a_pack.0.as_mut_ptr().add(lp * 16) };
                        unsafe {
                            _mm256_store_ps(dst, _mm256_loadu_ps(src));
                            _mm256_store_ps(dst.add(8), _mm256_loadu_ps(src.add(8)));
                        }
                    }
                } else {
                    for lp in 0..pb {
                        let dst = &mut a_pack.0[lp * 16..(lp + 1) * 16];
                        for r in 0..16 {
                            dst[r] = a[(i + r) * lda + (p0 + lp)];
                        }
                    }
                }

                let mut lj = 0usize;
                while lj + 6 <= jb {
                    unsafe {
                        let c0 = c_base.add((j_abs + lj) * ldc + i);
                        let c1 = c_base.add((j_abs + lj + 1) * ldc + i);
                        let c2 = c_base.add((j_abs + lj + 2) * ldc + i);
                        let c3 = c_base.add((j_abs + lj + 3) * ldc + i);
                        let c4 = c_base.add((j_abs + lj + 4) * ldc + i);
                        let c5 = c_base.add((j_abs + lj + 5) * ldc + i);

                        let (
                            mut v00,
                            mut v10,
                            mut v01,
                            mut v11,
                            mut v02,
                            mut v12,
                            mut v03,
                            mut v13,
                            mut v04,
                            mut v14,
                            mut v05,
                            mut v15,
                        ) = if first_k && beta == 0.0 {
                            let z = _mm256_setzero_ps();
                            (z, z, z, z, z, z, z, z, z, z, z, z)
                        } else if first_k && beta != 1.0 {
                            (
                                _mm256_mul_ps(_mm256_loadu_ps(c0), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c0.add(8)), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c1), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c1.add(8)), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c2), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c2.add(8)), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c3), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c3.add(8)), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c4), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c4.add(8)), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c5), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c5.add(8)), v_beta),
                            )
                        } else {
                            (
                                _mm256_loadu_ps(c0),
                                _mm256_loadu_ps(c0.add(8)),
                                _mm256_loadu_ps(c1),
                                _mm256_loadu_ps(c1.add(8)),
                                _mm256_loadu_ps(c2),
                                _mm256_loadu_ps(c2.add(8)),
                                _mm256_loadu_ps(c3),
                                _mm256_loadu_ps(c3.add(8)),
                                _mm256_loadu_ps(c4),
                                _mm256_loadu_ps(c4.add(8)),
                                _mm256_loadu_ps(c5),
                                _mm256_loadu_ps(c5.add(8)),
                            )
                        };

                        let mut bp = b_pack.0.as_ptr().add(lj * pb);
                        let mut ap = a_pack.0.as_ptr();
                        for _ in 0..pb {
                            let va0 = _mm256_load_ps(ap);
                            let va1 = _mm256_load_ps(ap.add(8));
                            let vb0 = _mm256_broadcast_ss(&*bp);
                            v00 = _mm256_fmadd_ps(va0, vb0, v00);
                            v10 = _mm256_fmadd_ps(va1, vb0, v10);
                            let vb1 = _mm256_broadcast_ss(&*bp.add(1));
                            v01 = _mm256_fmadd_ps(va0, vb1, v01);
                            v11 = _mm256_fmadd_ps(va1, vb1, v11);
                            let vb2 = _mm256_broadcast_ss(&*bp.add(2));
                            v02 = _mm256_fmadd_ps(va0, vb2, v02);
                            v12 = _mm256_fmadd_ps(va1, vb2, v12);
                            let vb3 = _mm256_broadcast_ss(&*bp.add(3));
                            v03 = _mm256_fmadd_ps(va0, vb3, v03);
                            v13 = _mm256_fmadd_ps(va1, vb3, v13);
                            let vb4 = _mm256_broadcast_ss(&*bp.add(4));
                            v04 = _mm256_fmadd_ps(va0, vb4, v04);
                            v14 = _mm256_fmadd_ps(va1, vb4, v14);
                            let vb5 = _mm256_broadcast_ss(&*bp.add(5));
                            v05 = _mm256_fmadd_ps(va0, vb5, v05);
                            v15 = _mm256_fmadd_ps(va1, vb5, v15);
                            ap = ap.add(16);
                            bp = bp.add(6);
                        }

                        _mm256_storeu_ps(c0, v00);
                        _mm256_storeu_ps(c0.add(8), v10);
                        _mm256_storeu_ps(c1, v01);
                        _mm256_storeu_ps(c1.add(8), v11);
                        _mm256_storeu_ps(c2, v02);
                        _mm256_storeu_ps(c2.add(8), v12);
                        _mm256_storeu_ps(c3, v03);
                        _mm256_storeu_ps(c3.add(8), v13);
                        _mm256_storeu_ps(c4, v04);
                        _mm256_storeu_ps(c4.add(8), v14);
                        _mm256_storeu_ps(c5, v05);
                        _mm256_storeu_ps(c5.add(8), v15);
                    }
                    lj += 6;
                }
                if lj + 4 <= jb {
                    unsafe {
                        let c0 = c_base.add((j_abs + lj) * ldc + i);
                        let c1 = c_base.add((j_abs + lj + 1) * ldc + i);
                        let c2 = c_base.add((j_abs + lj + 2) * ldc + i);
                        let c3 = c_base.add((j_abs + lj + 3) * ldc + i);

                        let (
                            mut v00,
                            mut v10,
                            mut v01,
                            mut v11,
                            mut v02,
                            mut v12,
                            mut v03,
                            mut v13,
                        ) = if first_k && beta == 0.0 {
                            let z = _mm256_setzero_ps();
                            (z, z, z, z, z, z, z, z)
                        } else if first_k && beta != 1.0 {
                            (
                                _mm256_mul_ps(_mm256_loadu_ps(c0), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c0.add(8)), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c1), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c1.add(8)), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c2), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c2.add(8)), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c3), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c3.add(8)), v_beta),
                            )
                        } else {
                            (
                                _mm256_loadu_ps(c0),
                                _mm256_loadu_ps(c0.add(8)),
                                _mm256_loadu_ps(c1),
                                _mm256_loadu_ps(c1.add(8)),
                                _mm256_loadu_ps(c2),
                                _mm256_loadu_ps(c2.add(8)),
                                _mm256_loadu_ps(c3),
                                _mm256_loadu_ps(c3.add(8)),
                            )
                        };

                        let mut bp = b_pack.0.as_ptr().add(lj * pb);
                        let mut ap = a_pack.0.as_ptr();
                        for _ in 0..pb {
                            let va0 = _mm256_load_ps(ap);
                            let va1 = _mm256_load_ps(ap.add(8));
                            let vb0 = _mm256_broadcast_ss(&*bp);
                            let vb1 = _mm256_broadcast_ss(&*bp.add(1));
                            let vb2 = _mm256_broadcast_ss(&*bp.add(2));
                            let vb3 = _mm256_broadcast_ss(&*bp.add(3));
                            v00 = _mm256_fmadd_ps(va0, vb0, v00);
                            v10 = _mm256_fmadd_ps(va1, vb0, v10);
                            v01 = _mm256_fmadd_ps(va0, vb1, v01);
                            v11 = _mm256_fmadd_ps(va1, vb1, v11);
                            v02 = _mm256_fmadd_ps(va0, vb2, v02);
                            v12 = _mm256_fmadd_ps(va1, vb2, v12);
                            v03 = _mm256_fmadd_ps(va0, vb3, v03);
                            v13 = _mm256_fmadd_ps(va1, vb3, v13);
                            ap = ap.add(16);
                            bp = bp.add(4);
                        }

                        _mm256_storeu_ps(c0, v00);
                        _mm256_storeu_ps(c0.add(8), v10);
                        _mm256_storeu_ps(c1, v01);
                        _mm256_storeu_ps(c1.add(8), v11);
                        _mm256_storeu_ps(c2, v02);
                        _mm256_storeu_ps(c2.add(8), v12);
                        _mm256_storeu_ps(c3, v03);
                        _mm256_storeu_ps(c3.add(8), v13);
                    }
                    lj += 4;
                }
                while lj < jb {
                    unsafe {
                        let cj = c_base.add((j_abs + lj) * ldc + i);
                        let (mut v0, mut v1) = if first_k && beta == 0.0 {
                            (_mm256_setzero_ps(), _mm256_setzero_ps())
                        } else if first_k && beta != 1.0 {
                            (
                                _mm256_mul_ps(_mm256_loadu_ps(cj), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(cj.add(8)), v_beta),
                            )
                        } else {
                            (_mm256_loadu_ps(cj), _mm256_loadu_ps(cj.add(8)))
                        };
                        let bp = b_pack.0.as_ptr().add(lj * pb);
                        let mut ap = a_pack.0.as_ptr();
                        for lp in 0..pb {
                            let vb = _mm256_broadcast_ss(&*bp.add(lp));
                            v0 = _mm256_fmadd_ps(_mm256_load_ps(ap), vb, v0);
                            v1 = _mm256_fmadd_ps(_mm256_load_ps(ap.add(8)), vb, v1);
                            ap = ap.add(16);
                        }
                        _mm256_storeu_ps(cj, v0);
                        _mm256_storeu_ps(cj.add(8), v1);
                    }
                    lj += 1;
                }
                i += 16;
            }

            if i + 8 <= row_end {
                if !trans_a {
                    for lp in 0..pb {
                        let src = unsafe { a.as_ptr().add((p0 + lp) * lda + i) };
                        let dst = unsafe { a_pack.0.as_mut_ptr().add(lp * 8) };
                        unsafe {
                            _mm256_store_ps(dst, _mm256_loadu_ps(src));
                        }
                    }
                } else {
                    for lp in 0..pb {
                        let dst = &mut a_pack.0[lp * 8..(lp + 1) * 8];
                        for r in 0..8 {
                            dst[r] = a[(i + r) * lda + (p0 + lp)];
                        }
                    }
                }
                let mut lj = 0usize;
                while lj + 6 <= jb {
                    unsafe {
                        let c0 = c_base.add((j_abs + lj) * ldc + i);
                        let c1 = c_base.add((j_abs + lj + 1) * ldc + i);
                        let c2 = c_base.add((j_abs + lj + 2) * ldc + i);
                        let c3 = c_base.add((j_abs + lj + 3) * ldc + i);
                        let c4 = c_base.add((j_abs + lj + 4) * ldc + i);
                        let c5 = c_base.add((j_abs + lj + 5) * ldc + i);
                        let (mut v0, mut v1, mut v2, mut v3, mut v4, mut v5) =
                            if first_k && beta == 0.0 {
                                let z = _mm256_setzero_ps();
                                (z, z, z, z, z, z)
                            } else if first_k && beta != 1.0 {
                                (
                                    _mm256_mul_ps(_mm256_loadu_ps(c0), v_beta),
                                    _mm256_mul_ps(_mm256_loadu_ps(c1), v_beta),
                                    _mm256_mul_ps(_mm256_loadu_ps(c2), v_beta),
                                    _mm256_mul_ps(_mm256_loadu_ps(c3), v_beta),
                                    _mm256_mul_ps(_mm256_loadu_ps(c4), v_beta),
                                    _mm256_mul_ps(_mm256_loadu_ps(c5), v_beta),
                                )
                            } else {
                                (
                                    _mm256_loadu_ps(c0),
                                    _mm256_loadu_ps(c1),
                                    _mm256_loadu_ps(c2),
                                    _mm256_loadu_ps(c3),
                                    _mm256_loadu_ps(c4),
                                    _mm256_loadu_ps(c5),
                                )
                            };
                        let mut bp = b_pack.0.as_ptr().add(lj * pb);
                        let mut ap = a_pack.0.as_ptr();
                        for _ in 0..pb {
                            let va = _mm256_load_ps(ap);
                            v0 = _mm256_fmadd_ps(va, _mm256_broadcast_ss(&*bp), v0);
                            v1 = _mm256_fmadd_ps(va, _mm256_broadcast_ss(&*bp.add(1)), v1);
                            v2 = _mm256_fmadd_ps(va, _mm256_broadcast_ss(&*bp.add(2)), v2);
                            v3 = _mm256_fmadd_ps(va, _mm256_broadcast_ss(&*bp.add(3)), v3);
                            v4 = _mm256_fmadd_ps(va, _mm256_broadcast_ss(&*bp.add(4)), v4);
                            v5 = _mm256_fmadd_ps(va, _mm256_broadcast_ss(&*bp.add(5)), v5);
                            ap = ap.add(8);
                            bp = bp.add(6);
                        }
                        _mm256_storeu_ps(c0, v0);
                        _mm256_storeu_ps(c1, v1);
                        _mm256_storeu_ps(c2, v2);
                        _mm256_storeu_ps(c3, v3);
                        _mm256_storeu_ps(c4, v4);
                        _mm256_storeu_ps(c5, v5);
                    }
                    lj += 6;
                }
                if lj + 4 <= jb {
                    unsafe {
                        let c0 = c_base.add((j_abs + lj) * ldc + i);
                        let c1 = c_base.add((j_abs + lj + 1) * ldc + i);
                        let c2 = c_base.add((j_abs + lj + 2) * ldc + i);
                        let c3 = c_base.add((j_abs + lj + 3) * ldc + i);
                        let (mut v0, mut v1, mut v2, mut v3) = if first_k && beta == 0.0 {
                            let z = _mm256_setzero_ps();
                            (z, z, z, z)
                        } else if first_k && beta != 1.0 {
                            (
                                _mm256_mul_ps(_mm256_loadu_ps(c0), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c1), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c2), v_beta),
                                _mm256_mul_ps(_mm256_loadu_ps(c3), v_beta),
                            )
                        } else {
                            (
                                _mm256_loadu_ps(c0),
                                _mm256_loadu_ps(c1),
                                _mm256_loadu_ps(c2),
                                _mm256_loadu_ps(c3),
                            )
                        };
                        let mut bp = b_pack.0.as_ptr().add(lj * pb);
                        let mut ap = a_pack.0.as_ptr();
                        for _ in 0..pb {
                            let va = _mm256_load_ps(ap);
                            v0 = _mm256_fmadd_ps(va, _mm256_broadcast_ss(&*bp), v0);
                            v1 = _mm256_fmadd_ps(va, _mm256_broadcast_ss(&*bp.add(1)), v1);
                            v2 = _mm256_fmadd_ps(va, _mm256_broadcast_ss(&*bp.add(2)), v2);
                            v3 = _mm256_fmadd_ps(va, _mm256_broadcast_ss(&*bp.add(3)), v3);
                            ap = ap.add(8);
                            bp = bp.add(4);
                        }
                        _mm256_storeu_ps(c0, v0);
                        _mm256_storeu_ps(c1, v1);
                        _mm256_storeu_ps(c2, v2);
                        _mm256_storeu_ps(c3, v3);
                    }
                    lj += 4;
                }
                while lj < jb {
                    unsafe {
                        let cj = c_base.add((j_abs + lj) * ldc + i);
                        let mut v0 = if first_k && beta == 0.0 {
                            _mm256_setzero_ps()
                        } else if first_k && beta != 1.0 {
                            _mm256_mul_ps(_mm256_loadu_ps(cj), v_beta)
                        } else {
                            _mm256_loadu_ps(cj)
                        };
                        let bp = b_pack.0.as_ptr().add(lj * pb);
                        let mut ap = a_pack.0.as_ptr();
                        for lp in 0..pb {
                            v0 = _mm256_fmadd_ps(
                                _mm256_load_ps(ap),
                                _mm256_broadcast_ss(&*bp.add(lp)),
                                v0,
                            );
                            ap = ap.add(8);
                        }
                        _mm256_storeu_ps(cj, v0);
                    }
                    lj += 1;
                }
                i += 8;
            }

            if i < row_end {
                for lj in 0..jb {
                    let j = j_abs + lj;
                    let cj = unsafe { c_base.add(j * ldc) };
                    if first_k {
                        if beta == 0.0 {
                            for ii in i..row_end {
                                unsafe {
                                    *cj.add(ii) = 0.0;
                                }
                            }
                        } else if beta != 1.0 {
                            for ii in i..row_end {
                                unsafe {
                                    *cj.add(ii) *= beta;
                                }
                            }
                        }
                    }
                    if !trans_a {
                        for lp in 0..pb {
                            let bval = if !trans_b {
                                b[j * ldb + p0 + lp]
                            } else {
                                b[(p0 + lp) * ldb + j]
                            } * alpha;
                            let a_col = &a[(p0 + lp) * lda..(p0 + lp) * lda + row_end];
                            for ii in i..row_end {
                                unsafe {
                                    *cj.add(ii) += a_col[ii] * bval;
                                }
                            }
                        }
                    } else {
                        for ii in i..row_end {
                            let a_row = &a[ii * lda + p0..ii * lda + p0 + pb];
                            let mut acc = unsafe { *cj.add(ii) };
                            for lp in 0..pb {
                                let bval = if !trans_b {
                                    b[j * ldb + p0 + lp]
                                } else {
                                    b[(p0 + lp) * ldb + j]
                                } * alpha;
                                acc += a_row[lp] * bval;
                            }
                            unsafe {
                                *cj.add(ii) = acc;
                            }
                        }
                    }
                }
            }

            j0_blk += jb;
        }
        p0 += pb;
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn gemm_cpu_f32_block_raw(
    trans_a: bool,
    trans_b: bool,
    row_start: usize,
    row_count: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    col_start: usize,
    col_count: usize,
    c_base: *mut f32,
    ldc: usize,
    lower_only: bool,
) {
    if row_count == 0 || col_count == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: runtime check verified AVX2 + FMA; caller guarantees disjoint C sub-block.
        unsafe {
            gemm_cpu_f32_block_avx2(
                trans_a, trans_b, row_start, row_count, k, alpha, a, lda, b, ldb, beta, col_start,
                col_count, c_base, ldc, lower_only,
            );
        }
        return;
    }
    let row_end = row_start + row_count;
    for lj in 0..col_count {
        let j = col_start + lj;
        let r0 = if lower_only {
            j.max(row_start)
        } else {
            row_start
        };
        let c_col = unsafe { c_base.add(j * ldc) };
        if beta == 0.0 {
            for r in r0..row_end {
                unsafe {
                    *c_col.add(r) = 0.0;
                }
            }
        } else if beta != 1.0 {
            for r in r0..row_end {
                unsafe {
                    *c_col.add(r) *= beta;
                }
            }
        }
        if k == 0 || alpha == 0.0 {
            continue;
        }
        for p in 0..k {
            let bpj = if !trans_b {
                b[j * ldb + p]
            } else {
                b[p * ldb + j]
            } * alpha;
            if bpj != 0.0 {
                if !trans_a {
                    let a_col = &a[p * lda..p * lda + row_end];
                    for r in r0..row_end {
                        unsafe {
                            *c_col.add(r) += a_col[r] * bpj;
                        }
                    }
                } else {
                    for r in r0..row_end {
                        unsafe {
                            *c_col.add(r) += a[r * lda + p] * bpj;
                        }
                    }
                }
            }
        }
    }
}

/// Multi-core L1-packed AVX2 column-major `f32` GEMM:
/// `C (m x n, ld = ldc) = alpha * op(A) * op(B) + beta * C`.
///
/// Automatically selects row-strip parallelism for tall-skinny outputs (`n <= 64 && m >= 128`)
/// so every worker streams its own disjoint row slice of `A` instead of redundantly packing all
/// of `A` for 2–4 columns each, and column-slab parallelism for wide outputs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_cpu_f32(
    trans_a: Transpose,
    trans_b: Transpose,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
    pool: Option<&StedcPool>,
) {
    if m == 0 || n == 0 {
        return;
    }
    let ta = trans_a != Transpose::NoTrans;
    let tb = trans_b != Transpose::NoTrans;
    let c_ptr = c.as_mut_ptr() as usize;

    if let Some(pool) = pool.filter(|p| p.n_workers > 1 && m * n * k.max(1) >= 65_536) {
        if n <= 64 && m >= 128 {
            // Row-strip parallelism for tall-skinny matrices (e.g. `P = A_trail * V`, `480 x 32`):
            // each worker owns a 16-row-aligned disjoint row strip across all `n` columns.
            let n_chunks = (pool.n_workers * 2).min(m / 16).max(1);
            let rows_per = m.div_ceil(n_chunks).next_multiple_of(16);
            let tasks = m.div_ceil(rows_per);
            pool.parallel_for(tasks, |ti| {
                let row_start = ti * rows_per;
                let row_count = (m - row_start).min(rows_per);
                // SAFETY: distinct `ti` address strictly disjoint row ranges `[row_start..+row_count]`
                // across all columns of `c`, and `parallel_for` joins before returning.
                unsafe {
                    gemm_cpu_f32_block_raw(
                        ta,
                        tb,
                        row_start,
                        row_count,
                        k,
                        alpha,
                        a,
                        lda,
                        b,
                        ldb,
                        beta,
                        0,
                        n,
                        c_ptr as *mut f32,
                        ldc,
                        false,
                    );
                }
            });
            return;
        }
        if n >= 16 {
            let n_chunks = (pool.n_workers * 2).min(n / 4).max(1);
            let cols_per = n.div_ceil(n_chunks);
            let tasks = n.div_ceil(cols_per);
            pool.parallel_for(tasks, |ti| {
                let col_start = ti * cols_per;
                let col_count = (n - col_start).min(cols_per);
                // SAFETY: distinct `ti` address strictly disjoint column slabs of `c`.
                unsafe {
                    gemm_cpu_f32_block_raw(
                        ta,
                        tb,
                        0,
                        m,
                        k,
                        alpha,
                        a,
                        lda,
                        b,
                        ldb,
                        beta,
                        col_start,
                        col_count,
                        c_ptr as *mut f32,
                        ldc,
                        false,
                    );
                }
            });
            return;
        }
    }
    // SAFETY: single-threaded access to full `c`.
    unsafe {
        gemm_cpu_f32_block_raw(
            ta,
            tb,
            0,
            m,
            k,
            alpha,
            a,
            lda,
            b,
            ldb,
            beta,
            0,
            n,
            c_ptr as *mut f32,
            ldc,
            false,
        );
    }
}

/// Multi-core L1-packed AVX2 lower-triangle-only column-major `f32` GEMM (`NoTrans / NoTrans`):
/// computes `C[r, j] = alpha * (A * B)[r, j] + beta * C[r, j]` accurately for all lower-triangle
/// entries `r >= j` of square `m x m` `C` (`ld = ldc`).
///
/// May also update a narrow band (`< 16` rows) immediately above the diagonal of each column slab
/// for 16-wide SIMD alignment; callers either read only `r >= j` or mirror lower -> upper afterward.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_cpu_f32_lower(
    m: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
    pool: Option<&StedcPool>,
) {
    if m == 0 {
        return;
    }
    let c_ptr = c.as_mut_ptr() as usize;
    if let Some(pool) = pool.filter(|p| p.n_workers > 1 && m >= 64 && m * m * k.max(1) >= 131_072) {
        const SLAB_COLS: usize = 16;
        let tasks = m.div_ceil(SLAB_COLS);
        pool.parallel_for(tasks, |ti| {
            let col_start = ti * SLAB_COLS;
            let col_count = (m - col_start).min(SLAB_COLS);
            // SAFETY: distinct `ti` address strictly disjoint column slabs of `c`.
            unsafe {
                gemm_cpu_f32_block_raw(
                    false,
                    false,
                    0,
                    m,
                    k,
                    alpha,
                    a,
                    lda,
                    b,
                    ldb,
                    beta,
                    col_start,
                    col_count,
                    c_ptr as *mut f32,
                    ldc,
                    true,
                );
            }
        });
    } else {
        // SAFETY: single-threaded access to full `c`.
        unsafe {
            gemm_cpu_f32_block_raw(
                false,
                false,
                0,
                m,
                k,
                alpha,
                a,
                lda,
                b,
                ldb,
                beta,
                0,
                m,
                c_ptr as *mut f32,
                ldc,
                true,
            );
        }
    }
}

/// Return a column stride `>= n` that avoids power-of-2 L1D cache-set aliasing (e.g. `512 -> 520`
/// floats = `2080` bytes) while preserving 8-float (32-byte) AVX2 alignment.
#[inline]
pub(crate) fn padded_ld_f32(n: usize) -> usize {
    if n >= 64 && n.is_multiple_of(64) {
        n + 8
    } else {
        n
    }
}

/// Cache-blocked (`16 x 16`) multi-core out-of-place transpose of column-major `f32` matrix
/// `src (nrows x ncols, ld = ld_src)` into `dst (ncols x nrows, ld = ld_dst)`:
/// `dst[c + r * ld_dst] = src[r + c * ld_src]`.
pub(crate) fn transpose_cpu_f32(
    src: &[f32],
    ld_src: usize,
    dst: &mut [f32],
    ld_dst: usize,
    nrows: usize,
    ncols: usize,
    pool: Option<&StedcPool>,
) {
    if nrows == 0 || ncols == 0 {
        return;
    }
    const T: usize = 16;
    let dst_ptr = dst.as_mut_ptr() as usize;
    let do_row_strip = |r0: usize, r1: usize| {
        let mut c0 = 0usize;
        while c0 < ncols {
            let c1 = (c0 + T).min(ncols);
            for r in r0..r1 {
                // SAFETY: distinct `r` strips own disjoint columns `r` of `dst`.
                let dst_col = unsafe { (dst_ptr as *mut f32).add(r * ld_dst) };
                for c in c0..c1 {
                    unsafe {
                        *dst_col.add(c) = src[r + c * ld_src];
                    }
                }
            }
            c0 = c1;
        }
    };
    if let Some(pool) = pool.filter(|p| p.n_workers > 1 && nrows >= 64 && nrows * ncols >= 32_768) {
        let n_tiles = nrows.div_ceil(T);
        let tiles_per = n_tiles.div_ceil(pool.n_workers * 2).max(1);
        let tasks = n_tiles.div_ceil(tiles_per);
        pool.parallel_for(tasks, |ti| {
            let r0 = ti * tiles_per * T;
            let r1 = (r0 + tiles_per * T).min(nrows);
            let mut rb = r0;
            while rb < r1 {
                let re = (rb + T).min(r1);
                do_row_strip(rb, re);
                rb = re;
            }
        });
    } else {
        let mut r0 = 0usize;
        while r0 < nrows {
            let r1 = (r0 + T).min(nrows);
            do_row_strip(r0, r1);
            r0 = r1;
        }
    }
}

/// Cache-blocked (`16 x 16`) multi-core lower-to-upper mirror of square submatrix
/// `mat[0..m, 0..m]` (`ld = ld_mat`): `mat[c + r * ld_mat] = mat[r + c * ld_mat]` for `r > c`.
pub(crate) fn mirror_lower_to_upper_cpu_f32(
    mat: &mut [f32],
    m: usize,
    ld_mat: usize,
    pool: Option<&StedcPool>,
) {
    if m <= 1 {
        return;
    }
    const T: usize = 16;
    let nt = m.div_ceil(T);
    let mat_ptr = mat.as_mut_ptr() as usize;
    let do_tile = |tc: usize, tr: usize| {
        let c0 = tc * T;
        let c1 = (c0 + T).min(m);
        let r0 = tr * T;
        let r1 = (r0 + T).min(m);
        let ptr = mat_ptr as *mut f32;
        if tr == tc {
            for c in c0..c1 {
                for r in (c + 1)..r1 {
                    unsafe {
                        *ptr.add(c + r * ld_mat) = *ptr.add(r + c * ld_mat);
                    }
                }
            }
        } else {
            for c in c0..c1 {
                for r in r0..r1 {
                    unsafe {
                        *ptr.add(c + r * ld_mat) = *ptr.add(r + c * ld_mat);
                    }
                }
            }
        }
    };

    if let Some(pool) = pool.filter(|p| p.n_workers > 1 && m >= 128) {
        // Assign disjoint upper/lower tile pairs `(tc, tr)` (`tr >= tc`) in column-tile strips.
        let total_tiles = nt * (nt + 1) / 2;
        let tiles_per = total_tiles.div_ceil(pool.n_workers * 2).max(1);
        let tasks = total_tiles.div_ceil(tiles_per);
        pool.parallel_for(tasks, |ti| {
            let t_start = ti * tiles_per;
            let t_end = (t_start + tiles_per).min(total_tiles);
            // Map linear upper-triangular tile index `idx` -> `(tc, tr)` with `0 <= tc <= tr < nt`.
            let mut idx = t_start;
            let mut tc = 0usize;
            let mut acc = 0usize;
            while tc < nt {
                let cnt = nt - tc;
                if idx < acc + cnt {
                    break;
                }
                acc += cnt;
                tc += 1;
            }
            let mut tr = tc + (idx - acc);
            while idx < t_end {
                do_tile(tc, tr);
                idx += 1;
                tr += 1;
                if tr == nt {
                    tc += 1;
                    tr = tc;
                }
            }
        });
    } else {
        for tc in 0..nt {
            for tr in tc..nt {
                do_tile(tc, tr);
            }
        }
    }
}

/// Cache-blocked (`16 x 16`) multi-core exact symmetrization `mat <- 0.5 * (mat + mat^T)`
/// for square `m x m` (`ld = ld_mat`) column-major `f32` matrix.
pub(crate) fn symmetrize_cpu_f32(
    mat: &mut [f32],
    m: usize,
    ld_mat: usize,
    pool: Option<&StedcPool>,
) {
    if m <= 1 {
        return;
    }
    const T: usize = 16;
    let nt = m.div_ceil(T);
    let mat_ptr = mat.as_mut_ptr() as usize;
    let do_tile = |tc: usize, tr: usize| {
        let c0 = tc * T;
        let c1 = (c0 + T).min(m);
        let r0 = tr * T;
        let r1 = (r0 + T).min(m);
        let ptr = mat_ptr as *mut f32;
        if tr == tc {
            for c in c0..c1 {
                for r in (c + 1)..r1 {
                    unsafe {
                        let a = *ptr.add(r + c * ld_mat);
                        let b = *ptr.add(c + r * ld_mat);
                        let v = 0.5 * (a + b);
                        *ptr.add(r + c * ld_mat) = v;
                        *ptr.add(c + r * ld_mat) = v;
                    }
                }
            }
        } else {
            for c in c0..c1 {
                for r in r0..r1 {
                    unsafe {
                        let a = *ptr.add(r + c * ld_mat);
                        let b = *ptr.add(c + r * ld_mat);
                        let v = 0.5 * (a + b);
                        *ptr.add(r + c * ld_mat) = v;
                        *ptr.add(c + r * ld_mat) = v;
                    }
                }
            }
        }
    };

    if let Some(pool) = pool.filter(|p| p.n_workers > 1 && m >= 128) {
        let total_tiles = nt * (nt + 1) / 2;
        let tiles_per = total_tiles.div_ceil(pool.n_workers * 2).max(1);
        let tasks = total_tiles.div_ceil(tiles_per);
        pool.parallel_for(tasks, |ti| {
            let t_start = ti * tiles_per;
            let t_end = (t_start + tiles_per).min(total_tiles);
            let mut idx = t_start;
            let mut tc = 0usize;
            let mut acc = 0usize;
            while tc < nt {
                let cnt = nt - tc;
                if idx < acc + cnt {
                    break;
                }
                acc += cnt;
                tc += 1;
            }
            let mut tr = tc + (idx - acc);
            while idx < t_end {
                do_tile(tc, tr);
                idx += 1;
                tr += 1;
                if tr == nt {
                    tc += 1;
                    tr = tc;
                }
            }
        });
    } else {
        for tc in 0..nt {
            for tr in tc..nt {
                do_tile(tc, tr);
            }
        }
    }
}

/// Compact a padded column-major `n x n` matrix (`ld >= n`) into a contiguous `n x n` `Vec<f32>`.
fn compact_padded_col_major_f32(src: &[f32], n: usize, ld: usize, pool: &StedcPool) -> Vec<f32> {
    if ld == n {
        return src[..n * n].to_vec();
    }
    let mut dst = vec![0.0f32; n * n];
    if pool.n_workers > 1 && n >= 128 {
        let cols_per = n.div_ceil(pool.n_workers * 2).max(8);
        pool.parallel_chunks_mut(&mut dst, cols_per * n, |elem_start, chunk| {
            let c0 = elem_start / n;
            let cnt = chunk.len() / n;
            for lc in 0..cnt {
                let c = c0 + lc;
                chunk[lc * n..(lc + 1) * n].copy_from_slice(&src[c * ld..c * ld + n]);
            }
        });
    } else {
        for c in 0..n {
            dst[c * n..(c + 1) * n].copy_from_slice(&src[c * ld..c * ld + n]);
        }
    }
    dst
}

/// Build permuted block-diagonal `Q_p (n x n)` directly in GPU VRAM from child eigenvector
/// matrices `q1 (n1 x n1)` and `q2 (n2 x n2)` using column permutation `perm`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn stedc_build_qp_kernel<F: Float>(
    q1: &[F],
    q2: &[F],
    perm: &[u32],
    q_p: &mut [F],
    n_u32: u32,
    n1_u32: u32,
    n2_u32: u32,
) {
    let n = n_u32 as usize;
    let n1 = n1_u32 as usize;
    let n2 = n2_u32 as usize;
    let total = n * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let row = idx % n;
        let col = idx / n;
        let orig = perm[col] as usize;
        let val = if orig < n1 {
            if row < n1 {
                q1[row + orig * n1]
            } else {
                F::new(0.0_f32)
            }
        } else if row >= n1 {
            let j2 = orig - n1;
            q2[(row - n1) + j2 * n2]
        } else {
            F::new(0.0_f32)
        };
        q_p[row + col * n] = val;
        idx += stride;
    }
}

/// Apply sequential Givens deflation rotations `(col_a, col_b, c, s)` to `q_p (n x n)` in-place
/// in GPU VRAM (one thread per row, preserving exact chain ordering across rotations).
#[cube(launch_unchecked)]
fn stedc_apply_givens_kernel<F: Float>(
    q_p: &mut [F],
    rot_cols: &[u32],
    rot_cs: &[F],
    n_u32: u32,
    num_rot_u32: u32,
) {
    let n = n_u32 as usize;
    let num_rot = num_rot_u32 as usize;
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while row < n {
        let mut t = 0usize;
        while t < num_rot {
            let ca = rot_cols[t * 2] as usize;
            let cb = rot_cols[t * 2 + 1] as usize;
            let c = rot_cs[t * 2];
            let s = rot_cs[t * 2 + 1];
            let ia = row + ca * n;
            let ib = row + cb * n;
            let qp = q_p[ia];
            let qi = q_p[ib];
            q_p[ia] = c * qp + s * qi;
            q_p[ib] = (F::new(0.0_f32) - s) * qp + c * qi;
            t += 1;
        }
        row += stride;
    }
}

/// Gather `rows x k_half` active columns from `q_p[row_off..row_off+rows, cols[p]]` into dense
/// zero-padded `rows_pad x k_half_pad` column-major `q_half` directly in GPU VRAM so downstream
/// `f32` GEMMs achieve 100% `vec4` alignment regardless of deflation counts.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn stedc_gather_q_half_kernel<F: Float>(
    q_p: &[F],
    cols: &[u32],
    q_half: &mut [F],
    n_u32: u32,
    row_off_u32: u32,
    rows_u32: u32,
    k_half_u32: u32,
    rows_pad_u32: u32,
    k_half_pad_u32: u32,
) {
    let n = n_u32 as usize;
    let row_off = row_off_u32 as usize;
    let rows = rows_u32 as usize;
    let k_half = k_half_u32 as usize;
    let rows_pad = rows_pad_u32 as usize;
    let k_half_pad = k_half_pad_u32 as usize;
    let total = rows_pad * k_half_pad;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % rows_pad;
        let p = idx / rows_pad;
        let val = if r < rows && p < k_half {
            let src_col = cols[p] as usize;
            q_p[(row_off + r) + src_col * n]
        } else {
            F::new(0.0_f32)
        };
        q_half[r + p * rows_pad] = val;
        idx += stride;
    }
}

/// Compute `(d_j - d_orig) - tau_c` without allowing SPIR-V / Vulkan LICM passes to reassociate
/// loop-invariant `(d_orig + tau_c)` and destroy Gu–Eisenstat cancellation for close eigenvalues.
#[cube]
fn stedc_shifted_diff<F: Float>(d_j: F, d_orig: F, tau_c: F) -> F {
    let delta = d_j - d_orig;
    if delta == F::new(0.0_f32) {
        F::new(0.0_f32) - tau_c
    } else {
        let s = F::abs(delta) + F::abs(tau_c);
        let inv_s = F::new(1.0_f32) / s;
        s * (delta * inv_s - tau_c * inv_s)
    }
}

/// Build normalized Gu–Eisenstat eigenvector matrices `U_top (k_top x k)` and `U_bot (k_bot x k)`
/// directly in GPU VRAM from the packed `4*k` secular buffer `[d_act, z_tilde, root_d_orig,
/// root_tau]` and packed `[top_rows, bot_rows]` index buffer for `F = f64`, caching the
/// unnormalized column in SMEM when `cache_in_smem` is true to halve FP64 divisions.
///
/// Uses 4 storage buffers (`<= 8` WGSL limit). One 256-thread CTA per column `col = 0..k`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn stedc_build_u_kernel<F: Float>(
    secular: &[F],
    rows: &[u32],
    u_top: &mut [F],
    u_bot: &mut [F],
    k_u32: u32,
    k_out_u32: u32,
    k_top_u32: u32,
    k_bot_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] cache_in_smem: bool,
    #[comptime] smem_u_len: usize,
) {
    let col = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let k = k_u32 as usize;
    let k_out = k_out_u32 as usize;
    let k_top = k_top_u32 as usize;
    let k_bot = k_bot_u32 as usize;

    let mut s_u = Shared::<[F]>::new_slice(smem_u_len);
    let mut s_inv = Shared::<[F]>::new_slice(1usize);

    let d_orig = secular[2 * k + col];
    let tau_c = secular[2 * k + k_out + col];

    let mut local_sq = F::new(0.0_f32);
    let mut j = tid;
    while j < k {
        let diff = stedc_shifted_diff::<F>(secular[j], d_orig, tau_c);
        let val = if diff == F::new(0.0_f32) {
            F::new(1.0_f32)
        } else {
            secular[k + j] / diff
        };
        if comptime!(cache_in_smem) {
            s_u[j] = val;
        }
        local_sq += val * val;
        j += 256;
    }

    let norm_sq = block_reduce_sum::<F>(local_sq, 256usize, use_plane, num_warps);
    if tid == 0 {
        let nrm = F::sqrt(norm_sq);
        s_inv[0] = if nrm > F::new(0.0_f32) {
            F::new(1.0_f32) / nrm
        } else {
            F::new(1.0_f32)
        };
    }
    sync_cube();
    let inv_n = s_inv[0];

    let mut p = tid;
    while p < k_top {
        let jj = rows[p] as usize;
        let val = if comptime!(cache_in_smem) {
            s_u[jj]
        } else {
            let diff = stedc_shifted_diff::<F>(secular[jj], d_orig, tau_c);
            if diff == F::new(0.0_f32) {
                F::new(1.0_f32)
            } else {
                secular[k + jj] / diff
            }
        };
        u_top[p + col * k_top] = val * inv_n;
        p += 256;
    }

    let mut p2 = tid;
    while p2 < k_bot {
        let jj = rows[k_top + p2] as usize;
        let val = if comptime!(cache_in_smem) {
            s_u[jj]
        } else {
            let diff = stedc_shifted_diff::<F>(secular[jj], d_orig, tau_c);
            if diff == F::new(0.0_f32) {
                F::new(1.0_f32)
            } else {
                secular[k + jj] / diff
            }
        };
        u_bot[p2 + col * k_bot] = val * inv_n;
        p2 += 256;
    }
}

/// Build normalized Gu–Eisenstat eigenvector matrices in `f64` directly on GPU from packed
/// `secular` and `[top_rows, bot_rows]` buffers and store into 4-aligned zero-padded `f32`
/// matrices `U_top (k_top_pad x k_out_pad)` and `U_bot (k_bot_pad x k_out_pad)`.
///
/// Uses 4 storage buffers (`<= 8` WGSL limit). One 256-thread CTA per column `col = 0..k_out_pad`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn stedc_build_u_f64_to_f32_kernel(
    secular: &[f64],
    rows: &[u32],
    u_top: &mut [f32],
    u_bot: &mut [f32],
    k_u32: u32,
    k_out_u32: u32,
    k_top_u32: u32,
    k_bot_u32: u32,
    k_top_pad_u32: u32,
    k_bot_pad_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] cache_in_smem: bool,
    #[comptime] smem_u_len: usize,
) {
    let col = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let k = k_u32 as usize;
    let k_out = k_out_u32 as usize;
    let k_top = k_top_u32 as usize;
    let k_bot = k_bot_u32 as usize;
    let k_top_pad = k_top_pad_u32 as usize;
    let k_bot_pad = k_bot_pad_u32 as usize;

    let mut s_u = Shared::<[f64]>::new_slice(smem_u_len);
    let mut s_inv = Shared::<[f64]>::new_slice(1usize);

    if col >= k_out {
        let mut p = tid;
        while p < k_top_pad {
            u_top[p + col * k_top_pad] = 0.0_f32;
            p += 256;
        }
        let mut p2 = tid;
        while p2 < k_bot_pad {
            u_bot[p2 + col * k_bot_pad] = 0.0_f32;
            p2 += 256;
        }
    } else {
        let d_orig = secular[2 * k + col];
        let tau_c = secular[2 * k + k_out + col];

        let mut local_sq = 0.0_f64;
        let mut j = tid;
        while j < k {
            let diff = stedc_shifted_diff::<f64>(secular[j], d_orig, tau_c);
            let val = if diff == 0.0_f64 {
                1.0_f64
            } else {
                secular[k + j] / diff
            };
            if comptime!(cache_in_smem) {
                s_u[j] = val;
            }
            local_sq += val * val;
            j += 256;
        }

        let norm_sq = block_reduce_sum::<f64>(local_sq, 256usize, use_plane, num_warps);
        if tid == 0 {
            let nrm = f64::sqrt(norm_sq);
            s_inv[0] = if nrm > 0.0_f64 {
                1.0_f64 / nrm
            } else {
                1.0_f64
            };
        }
        sync_cube();
        let inv_n = s_inv[0];

        let mut p = tid;
        while p < k_top_pad {
            let out_val = if p < k_top {
                let jj = rows[p] as usize;
                let val = if comptime!(cache_in_smem) {
                    s_u[jj]
                } else {
                    let diff = stedc_shifted_diff::<f64>(secular[jj], d_orig, tau_c);
                    if diff == 0.0_f64 {
                        1.0_f64
                    } else {
                        secular[k + jj] / diff
                    }
                };
                f32::cast_from(val * inv_n)
            } else {
                0.0_f32
            };
            u_top[p + col * k_top_pad] = out_val;
            p += 256;
        }

        let mut p2 = tid;
        while p2 < k_bot_pad {
            let out_val = if p2 < k_bot {
                let jj = rows[k_top + p2] as usize;
                let val = if comptime!(cache_in_smem) {
                    s_u[jj]
                } else {
                    let diff = stedc_shifted_diff::<f64>(secular[jj], d_orig, tau_c);
                    if diff == 0.0_f64 {
                        1.0_f64
                    } else {
                        secular[k + jj] / diff
                    }
                };
                f32::cast_from(val * inv_n)
            } else {
                0.0_f32
            };
            u_bot[p2 + col * k_bot_pad] = out_val;
            p2 += 256;
        }
    }
}

/// Assemble merged `stedc` eigenvector matrix `Q_out (n x n_cols)` directly in GPU VRAM from GPU
/// GEMM outputs `q_new_top (ld_top x k_out_pad)` and `q_new_bot (ld_bot x k_out_pad)` plus
/// deflated columns directly from `q_p`.
///
/// `col_src[col] >= 0` selects active column `col_src[col]` from `(q_new_top, q_new_bot)`;
/// `col_src[col] < 0` selects deflated column `(-1 - col_src[col])` directly from `q_p`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn stedc_assemble_q_from_qp_kernel<F: Float>(
    q_new_top: &[F],
    q_new_bot: &[F],
    q_p: &[F],
    col_src: &[i32],
    q_out: &mut [F],
    n_u32: u32,
    n_cols_u32: u32,
    n1_u32: u32,
    ld_top_u32: u32,
    ld_bot_u32: u32,
    #[comptime] has_top: bool,
    #[comptime] has_bot: bool,
) {
    let n = n_u32 as usize;
    let n_cols = n_cols_u32 as usize;
    let n1 = n1_u32 as usize;
    let ld_top = ld_top_u32 as usize;
    let ld_bot = ld_bot_u32 as usize;
    let total = n * n_cols;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let row = idx % n;
        let col = idx / n;
        let src = col_src[col];
        let mut val = F::new(0.0_f32);
        if src < 0i32 {
            let d_col = (-1i32 - src) as usize;
            val = q_p[row + d_col * n];
        } else {
            let a_col = src as usize;
            if row < n1 {
                if comptime!(has_top) {
                    val = q_new_top[row + a_col * ld_top];
                }
            } else if comptime!(has_bot) {
                val = q_new_bot[(row - n1) + a_col * ld_bot];
            }
        }
        q_out[row + col * n] = val;
        idx += stride;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn compute_loewner_z_chunk_avx2(
    d_act: &[f64],
    z_act: &[f64],
    root_d_orig: &[f64],
    root_tau: &[f64],
    sigma_hat: f64,
    start: usize,
    out: &mut [f64],
) {
    use core::arch::x86_64::*;
    let k = d_act.len();
    let d_last = root_d_orig[k - 1];
    let t_last = root_tau[k - 1];
    let dp = d_act.as_ptr();
    let rdp = root_d_orig.as_ptr();
    let rtp = root_tau.as_ptr();
    let v_one = _mm256_set1_pd(1.0);

    for (local, slot) in out.iter_mut().enumerate() {
        let j = start + local;
        let dj = d_act[j];
        let v_dj = _mm256_set1_pd(dj);
        let mut prod = ((d_last - dj) + t_last) / sigma_hat;
        let mut v_prod = v_one;

        let mut r = 0usize;
        while r + 16 <= j {
            unsafe {
                let n0 = _mm256_add_pd(
                    _mm256_sub_pd(_mm256_loadu_pd(rdp.add(r)), v_dj),
                    _mm256_loadu_pd(rtp.add(r)),
                );
                let d0 = _mm256_sub_pd(_mm256_loadu_pd(dp.add(r)), v_dj);
                let n1 = _mm256_add_pd(
                    _mm256_sub_pd(_mm256_loadu_pd(rdp.add(r + 4)), v_dj),
                    _mm256_loadu_pd(rtp.add(r + 4)),
                );
                let d1 = _mm256_sub_pd(_mm256_loadu_pd(dp.add(r + 4)), v_dj);
                let n2 = _mm256_add_pd(
                    _mm256_sub_pd(_mm256_loadu_pd(rdp.add(r + 8)), v_dj),
                    _mm256_loadu_pd(rtp.add(r + 8)),
                );
                let d2 = _mm256_sub_pd(_mm256_loadu_pd(dp.add(r + 8)), v_dj);
                let n3 = _mm256_add_pd(
                    _mm256_sub_pd(_mm256_loadu_pd(rdp.add(r + 12)), v_dj),
                    _mm256_loadu_pd(rtp.add(r + 12)),
                );
                let d3 = _mm256_sub_pd(_mm256_loadu_pd(dp.add(r + 12)), v_dj);
                let num = _mm256_mul_pd(_mm256_mul_pd(n0, n1), _mm256_mul_pd(n2, n3));
                let den = _mm256_mul_pd(_mm256_mul_pd(d0, d1), _mm256_mul_pd(d2, d3));
                v_prod = _mm256_mul_pd(v_prod, _mm256_div_pd(num, den));
            }
            r += 16;
        }
        while r + 4 <= j {
            unsafe {
                let rd = _mm256_loadu_pd(rdp.add(r));
                let rt = _mm256_loadu_pd(rtp.add(r));
                let da = _mm256_loadu_pd(dp.add(r));
                let num = _mm256_add_pd(_mm256_sub_pd(rd, v_dj), rt);
                let den = _mm256_sub_pd(da, v_dj);
                v_prod = _mm256_mul_pd(v_prod, _mm256_div_pd(num, den));
            }
            r += 4;
        }
        while r < j {
            prod *= ((root_d_orig[r] - dj) + root_tau[r]) / (d_act[r] - dj);
            r += 1;
        }

        let mut r2 = j + 1;
        while r2 + 16 <= k {
            unsafe {
                let n0 = _mm256_add_pd(
                    _mm256_sub_pd(_mm256_loadu_pd(rdp.add(r2 - 1)), v_dj),
                    _mm256_loadu_pd(rtp.add(r2 - 1)),
                );
                let d0 = _mm256_sub_pd(_mm256_loadu_pd(dp.add(r2)), v_dj);
                let n1 = _mm256_add_pd(
                    _mm256_sub_pd(_mm256_loadu_pd(rdp.add(r2 + 3)), v_dj),
                    _mm256_loadu_pd(rtp.add(r2 + 3)),
                );
                let d1 = _mm256_sub_pd(_mm256_loadu_pd(dp.add(r2 + 4)), v_dj);
                let n2 = _mm256_add_pd(
                    _mm256_sub_pd(_mm256_loadu_pd(rdp.add(r2 + 7)), v_dj),
                    _mm256_loadu_pd(rtp.add(r2 + 7)),
                );
                let d2 = _mm256_sub_pd(_mm256_loadu_pd(dp.add(r2 + 8)), v_dj);
                let n3 = _mm256_add_pd(
                    _mm256_sub_pd(_mm256_loadu_pd(rdp.add(r2 + 11)), v_dj),
                    _mm256_loadu_pd(rtp.add(r2 + 11)),
                );
                let d3 = _mm256_sub_pd(_mm256_loadu_pd(dp.add(r2 + 12)), v_dj);
                let num = _mm256_mul_pd(_mm256_mul_pd(n0, n1), _mm256_mul_pd(n2, n3));
                let den = _mm256_mul_pd(_mm256_mul_pd(d0, d1), _mm256_mul_pd(d2, d3));
                v_prod = _mm256_mul_pd(v_prod, _mm256_div_pd(num, den));
            }
            r2 += 16;
        }
        while r2 + 4 <= k {
            unsafe {
                let rd = _mm256_loadu_pd(rdp.add(r2 - 1));
                let rt = _mm256_loadu_pd(rtp.add(r2 - 1));
                let da = _mm256_loadu_pd(dp.add(r2));
                let num = _mm256_add_pd(_mm256_sub_pd(rd, v_dj), rt);
                let den = _mm256_sub_pd(da, v_dj);
                v_prod = _mm256_mul_pd(v_prod, _mm256_div_pd(num, den));
            }
            r2 += 4;
        }
        while r2 < k {
            prod *= ((root_d_orig[r2 - 1] - dj) + root_tau[r2 - 1]) / (d_act[r2] - dj);
            r2 += 1;
        }

        let lo = _mm256_castpd256_pd128(v_prod);
        let hi = _mm256_extractf128_pd(v_prod, 1);
        let p2 = _mm_mul_pd(lo, hi);
        let p1 = _mm_mul_sd(p2, _mm_unpackhi_pd(p2, p2));
        prod *= _mm_cvtsd_f64(p1);
        *slot = prod.max(0.0).sqrt().copysign(z_act[j]);
    }
}

/// Compute Gu–Eisenstat Löwner weights `z_tilde[0..k]` with 4-wide AVX2 vectorization (falling
/// back to pairwise-batched scalar on non-AVX2 targets).
fn compute_loewner_z_tilde(
    d_act: &[f64],
    z_act: &[f64],
    root_d_orig: &[f64],
    root_tau: &[f64],
    sigma_hat: f64,
    pool: Option<&StedcPool>,
) -> Vec<f64> {
    let k = d_act.len();
    let mut z_tilde = vec![0.0f64; k];
    let use_avx2 = has_avx2_fma();
    let compute_z_chunk = |start: usize, out: &mut [f64]| {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 && k >= 16 {
            // SAFETY: runtime feature check verified AVX2 + FMA.
            unsafe {
                compute_loewner_z_chunk_avx2(
                    d_act,
                    z_act,
                    root_d_orig,
                    root_tau,
                    sigma_hat,
                    start,
                    out,
                );
            }
            return;
        }
        let _ = use_avx2;
        let d_last = root_d_orig[k - 1];
        let t_last = root_tau[k - 1];
        for (local, slot) in out.iter_mut().enumerate() {
            let j = start + local;
            let dj = d_act[j];
            let mut prod = ((d_last - dj) + t_last) / sigma_hat;
            let mut r = 0usize;
            while r + 2 <= j {
                let num = ((root_d_orig[r] - dj) + root_tau[r])
                    * ((root_d_orig[r + 1] - dj) + root_tau[r + 1]);
                let den = (d_act[r] - dj) * (d_act[r + 1] - dj);
                prod *= num / den;
                r += 2;
            }
            if r < j {
                prod *= ((root_d_orig[r] - dj) + root_tau[r]) / (d_act[r] - dj);
            }
            let mut r2 = j + 1;
            while r2 + 2 <= k {
                let num = ((root_d_orig[r2 - 1] - dj) + root_tau[r2 - 1])
                    * ((root_d_orig[r2] - dj) + root_tau[r2]);
                let den = (d_act[r2] - dj) * (d_act[r2 + 1] - dj);
                prod *= num / den;
                r2 += 2;
            }
            if r2 < k {
                prod *= ((root_d_orig[r2 - 1] - dj) + root_tau[r2 - 1]) / (d_act[r2] - dj);
            }
            *slot = prod.max(0.0).sqrt().copysign(z_act[j]);
        }
    };
    if let Some(pool) = pool.filter(|p| p.n_workers > 1 && k >= 64) {
        let chunk = k.div_ceil(pool.n_workers * 4).max(8);
        pool.parallel_chunks_mut(&mut z_tilde, chunk, compute_z_chunk);
    } else {
        compute_z_chunk(0, &mut z_tilde);
    }
    z_tilde
}

/// Binary split tree node for bottom-up flat level-parallel Cuppen Divide-and-Conquer (`dlaed0`).
struct CuppenNode {
    start: usize,
    len: usize,
    left: usize,
    right: usize,
    rho: f64,
}

fn build_cuppen_tree(
    start: usize,
    len: usize,
    e: &[f64],
    nodes: &mut Vec<CuppenNode>,
    levels: &mut Vec<Vec<usize>>,
) -> (usize, usize) {
    if len <= STEDC_LEAF_SIZE {
        let id = nodes.len();
        nodes.push(CuppenNode {
            start,
            len,
            left: usize::MAX,
            right: usize::MAX,
            rho: 0.0,
        });
        if levels.is_empty() {
            levels.push(Vec::new());
        }
        levels[0].push(id);
        return (id, 0);
    }

    let n1 = len / 2;
    let n2 = len - n1;
    let rho = e[start + n1 - 1];
    let (left, h_l) = build_cuppen_tree(start, n1, e, nodes, levels);
    let (right, h_r) = build_cuppen_tree(start + n1, n2, e, nodes, levels);
    let height = h_l.max(h_r) + 1;
    let id = nodes.len();
    nodes.push(CuppenNode {
        start,
        len,
        left,
        right,
        rho,
    });
    while levels.len() <= height {
        levels.push(Vec::new());
    }
    levels[height].push(id);
    (id, height)
}

/// Host CPU Cuppen merge for small subtrees (`n1 < stedc_gpu_gemm_threshold(client)`).
///
/// When `top_k_cfg = Some((top_k, min_pos_ratio))` is passed at the root merge and the `top_k`-th
/// largest eigenvalue satisfies `val > min_pos_ratio * |val_max| > 0`, only the top `top_k`
/// eigenvector columns (`n x top_k`) are formed (`cols_out = top_k`), halving CPU U-build and
/// AVX2 GEMM work for Jordan–Wielandt bidiagonal SVD on low-CU iGPUs.
///
/// When `emit_f32` is true (root merge of an `f32` solver), secular roots, Loewner `z_tilde`,
/// and `U` column normalization remain in `f64`, while `Q_new = Q_old * U` executes via L1-packed
/// AVX2 `f32` FMA and returns `SubtreeResult::HostF32` directly for in-place `ormsb_cpu_f32`.
#[allow(clippy::too_many_arguments)]
fn cuppen_merge_cpu(
    n1: usize,
    n2: usize,
    rho: f64,
    d1: &[f64],
    q1: &[f64],
    d2: &[f64],
    q2: &[f64],
    top_k_cfg: Option<(usize, f64)>,
    emit_f32: bool,
    allow_f32_defl: bool,
    pool: Option<&StedcPool>,
) -> SubtreeResult {
    let n = n1 + n2;

    if rho == 0.0 {
        let mut combined: Vec<(f64, bool, usize)> = Vec::with_capacity(n);
        for (i, &val) in d1.iter().enumerate() {
            combined.push((val, true, i));
        }
        for (i, &val) in d2.iter().enumerate() {
            combined.push((val, false, i));
        }
        combined.sort_by(|a, b| a.0.total_cmp(&b.0));

        let d_out: Vec<f64> = combined.iter().map(|&(val, _, _)| val).collect();
        let use_top_k = if let Some((top_k, min_pos_ratio)) = top_k_cfg
            && top_k > 0
            && top_k < n
        {
            let sigma_max = d_out[n - 1].abs();
            let sigma_min = d_out[n - top_k];
            sigma_max > 0.0 && sigma_min > min_pos_ratio * sigma_max
        } else {
            false
        };
        let (cols_out, sel_start) = if use_top_k {
            let top_k = top_k_cfg.unwrap().0;
            (top_k, n - top_k)
        } else {
            (n, 0)
        };

        if emit_f32 && (top_k_cfg.is_none() || use_top_k) {
            let mut q_out = vec![0.0f32; n * cols_out];
            for (col, &(_, is_first, src_col)) in combined[sel_start..].iter().enumerate() {
                if is_first {
                    let dst = &mut q_out[col * n..col * n + n1];
                    let src = &q1[src_col * n1..(src_col + 1) * n1];
                    for (d_slot, &v) in dst.iter_mut().zip(src.iter()) {
                        *d_slot = v as f32;
                    }
                } else {
                    let dst = &mut q_out[col * n + n1..(col + 1) * n];
                    let src = &q2[src_col * n2..(src_col + 1) * n2];
                    for (d_slot, &v) in dst.iter_mut().zip(src.iter()) {
                        *d_slot = v as f32;
                    }
                }
            }
            return SubtreeResult::HostF32 {
                d: d_out,
                q: q_out,
                cols_out,
            };
        }

        let mut q_out = vec![0.0f64; n * cols_out];
        for (col, &(_, is_first, src_col)) in combined[sel_start..].iter().enumerate() {
            if is_first {
                q_out[col * n..col * n + n1].copy_from_slice(&q1[src_col * n1..(src_col + 1) * n1]);
            } else {
                q_out[col * n + n1..(col + 1) * n]
                    .copy_from_slice(&q2[src_col * n2..(src_col + 1) * n2]);
            }
        }
        return SubtreeResult::Host {
            d: d_out,
            q: q_out,
            cols_out,
        };
    }

    let sigma_raw = rho.abs();
    let sign_rho = if rho >= 0.0 { 1.0f64 } else { -1.0f64 };

    let mut d_all = Vec::with_capacity(n);
    d_all.extend_from_slice(d1);
    d_all.extend_from_slice(d2);

    let mut z_all = Vec::with_capacity(n);
    for col in 0..n1 {
        z_all.push(q1[(n1 - 1) + col * n1]);
    }
    for col in 0..n2 {
        z_all.push(sign_rho * q2[col * n2]);
    }

    let mut perm: Vec<usize> = (0..n).collect();
    perm.sort_by(|&a, &b| d_all[a].total_cmp(&d_all[b]));

    let mut d_p: Vec<f64> = perm.iter().map(|&idx| d_all[idx]).collect();
    let mut z_p: Vec<f64> = perm.iter().map(|&idx| z_all[idx]).collect();

    let defl_eps = if allow_f32_defl {
        0.25 * (f32::EPSILON as f64)
    } else {
        f64::EPSILON
    };
    let root_eps = if allow_f32_defl { 1e-10 } else { f64::EPSILON };
    let use_avx2 = has_avx2_fma();
    let max_d = d_p.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let z_norm = z_p.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let scale = max_d.max(sigma_raw * z_norm * z_norm).max(1e-300);
    let tol = 8.0 * defl_eps * scale;

    let mut q_p = vec![0.0f64; n * n];
    let mut col_type: Vec<u8> = perm
        .iter()
        .map(|&orig_idx| if orig_idx < n1 { 0u8 } else { 1u8 })
        .collect();
    if let Some(pool) = pool.filter(|p| p.n_workers > 1 && n >= 256) {
        let perm_ref = &perm;
        let cols_per = n.div_ceil(pool.n_workers * 2).max(8);
        pool.parallel_chunks_mut(&mut q_p, cols_per * n, |elem_start, chunk| {
            let col_start = elem_start / n;
            let col_count = chunk.len() / n;
            for lc in 0..col_count {
                let orig_idx = perm_ref[col_start + lc];
                let dst = &mut chunk[lc * n..(lc + 1) * n];
                if orig_idx < n1 {
                    dst[..n1].copy_from_slice(&q1[orig_idx * n1..(orig_idx + 1) * n1]);
                } else {
                    let j2 = orig_idx - n1;
                    dst[n1..].copy_from_slice(&q2[j2 * n2..(j2 + 1) * n2]);
                }
            }
        });
    } else {
        for (new_col, &orig_idx) in perm.iter().enumerate() {
            if orig_idx < n1 {
                q_p[new_col * n..new_col * n + n1]
                    .copy_from_slice(&q1[orig_idx * n1..(orig_idx + 1) * n1]);
            } else {
                let j2 = orig_idx - n1;
                q_p[new_col * n + n1..(new_col + 1) * n]
                    .copy_from_slice(&q2[j2 * n2..(j2 + 1) * n2]);
            }
        }
    }

    let mut is_deflated = vec![false; n];
    let mut active: Vec<usize> = Vec::with_capacity(n);
    for i in 0..n {
        if (sigma_raw * z_p[i].abs()).abs() <= tol || z_p[i].abs() <= 8.0 * defl_eps * z_norm {
            is_deflated[i] = true;
            continue;
        }
        if let Some(&prev) = active.last()
            && (d_p[i] - d_p[prev]) <= tol
        {
            let r = z_p[prev].hypot(z_p[i]);
            let c = z_p[i] / r;
            let s = -z_p[prev] / r;
            let col_p = prev * n;
            let col_i = i * n;
            let (row_start, row_end) = if col_type[prev] == 0 && col_type[i] == 0 {
                (0, n1)
            } else if col_type[prev] == 1 && col_type[i] == 1 {
                (n1, n)
            } else {
                col_type[prev] = 2;
                col_type[i] = 2;
                (0, n)
            };
            for row in row_start..row_end {
                let qp = q_p[col_p + row];
                let qi = q_p[col_i + row];
                q_p[col_p + row] = c * qp + s * qi;
                q_p[col_i + row] = -s * qp + c * qi;
            }
            z_p[prev] = 0.0;
            z_p[i] = r;
            d_p[i] = 0.5 * (d_p[prev] + d_p[i]);
            is_deflated[prev] = true;
            active.pop();
        }
        active.push(i);
    }

    let k = active.len();
    if k == 0 {
        let use_top_k = if let Some((top_k, min_pos_ratio)) = top_k_cfg
            && top_k > 0
            && top_k < n
        {
            let sigma_max = d_p[n - 1].abs();
            let sigma_min = d_p[n - top_k];
            sigma_max > 0.0 && sigma_min > min_pos_ratio * sigma_max
        } else {
            false
        };
        let (cols_out, sel_start) = if use_top_k {
            let top_k = top_k_cfg.unwrap().0;
            (top_k, n - top_k)
        } else {
            (n, 0)
        };
        if emit_f32 {
            let q_f32: Vec<f32> = q_p[sel_start * n..].iter().map(|&v| v as f32).collect();
            return SubtreeResult::HostF32 {
                d: d_p,
                q: q_f32,
                cols_out,
            };
        }
        let q_out = if use_top_k {
            q_p[sel_start * n..].to_vec()
        } else {
            q_p
        };
        return SubtreeResult::Host {
            d: d_p,
            q: q_out,
            cols_out,
        };
    }

    let mut d_act = Vec::with_capacity(k);
    let mut z_act = Vec::with_capacity(k);
    let mut z_act_sq_sum = 0.0f64;
    for &idx in &active {
        d_act.push(d_p[idx] / scale);
        z_act.push(z_p[idx]);
        z_act_sq_sum += z_p[idx] * z_p[idx];
    }
    let z_act_norm = z_act_sq_sum.sqrt();
    let sigma_hat = (sigma_raw * z_act_sq_sum) / scale;
    let mut z2_hat = Vec::with_capacity(k);
    for z in &mut z_act {
        *z /= z_act_norm;
        z2_hat.push((*z) * (*z));
    }

    let mut roots = vec![(0usize, 0.0f64, 0.0f64); k];
    if let Some(pool) = pool.filter(|p| p.n_workers > 1 && k >= 64) {
        let chunk = k.div_ceil(pool.n_workers * 4).max(8);
        let d_ref = &d_act;
        let z2_ref = &z2_hat;
        pool.parallel_chunks_mut(&mut roots, chunk, |start, out| {
            for (local, slot) in out.iter_mut().enumerate() {
                let i = start + local;
                let (orig, tau) =
                    solve_secular_root(d_ref, z2_ref, sigma_hat, i, root_eps, use_avx2);
                *slot = (orig, tau, d_ref[orig] + tau);
            }
        });
    } else {
        for (i, slot) in roots.iter_mut().enumerate() {
            let (orig, tau) = solve_secular_root(&d_act, &z2_hat, sigma_hat, i, root_eps, use_avx2);
            *slot = (orig, tau, d_act[orig] + tau);
        }
    }

    let root_d_orig_all: Vec<f64> = roots.iter().map(|&(o, _, _)| d_act[o]).collect();
    let root_tau_all: Vec<f64> = roots.iter().map(|&(_, t, _)| t).collect();
    let z_tilde = compute_loewner_z_tilde(
        &d_act,
        &z_act,
        &root_d_orig_all,
        &root_tau_all,
        sigma_hat,
        pool,
    );

    // Combine deflated + active eigenvalues and sort ascending BEFORE building U_top/U_bot so
    // an optional root top-k filter halves both U-build and AVX2 GEMM work.
    let mut final_entries: Vec<(f64, bool, usize)> = Vec::with_capacity(n);
    for (i, &defl) in is_deflated.iter().enumerate() {
        if defl {
            final_entries.push((d_p[i], true, i));
        }
    }
    for (ac, &(_, _, lam)) in roots.iter().enumerate() {
        final_entries.push((lam * scale, false, ac));
    }
    final_entries.sort_by(|a, b| a.0.total_cmp(&b.0));

    let d_out: Vec<f64> = final_entries.iter().map(|&(val, _, _)| val).collect();
    let use_top_k = if let Some((top_k, min_pos_ratio)) = top_k_cfg
        && top_k > 0
        && top_k < n
    {
        let sigma_max = d_out[n - 1].abs();
        let sigma_min = d_out[n - top_k];
        sigma_max > 0.0 && sigma_min > min_pos_ratio * sigma_max
    } else {
        false
    };
    let (cols_out, sel_start) = if use_top_k {
        let top_k = top_k_cfg.unwrap().0;
        (top_k, n - top_k)
    } else {
        (n, 0)
    };

    let mut sel_entries: Vec<(bool, usize)> = Vec::with_capacity(cols_out);
    let (root_d_orig, root_tau, k_out) = if use_top_k {
        let mut rd = Vec::with_capacity(cols_out);
        let mut rt = Vec::with_capacity(cols_out);
        for &(_, is_defl, src) in &final_entries[sel_start..] {
            if is_defl {
                sel_entries.push((true, src));
            } else {
                let compact = rd.len();
                rd.push(root_d_orig_all[src]);
                rt.push(root_tau_all[src]);
                sel_entries.push((false, compact));
            }
        }
        let k_sel = rd.len();
        (rd, rt, k_sel)
    } else {
        for &(_, is_defl, src) in &final_entries {
            sel_entries.push((is_defl, src));
        }
        (root_d_orig_all, root_tau_all, k)
    };

    let mut top_rows: Vec<usize> = Vec::with_capacity(k);
    let mut bot_rows: Vec<usize> = Vec::with_capacity(k);
    for (j, &orig_col) in active.iter().enumerate() {
        let ct = col_type[orig_col];
        if ct != 1 {
            top_rows.push(j);
        }
        if ct != 0 {
            bot_rows.push(j);
        }
    }
    let k_top = top_rows.len();
    let k_bot = bot_rows.len();

    if emit_f32 && (top_k_cfg.is_none() || use_top_k) {
        let (q_new_top, q_new_bot) = if k_out > 0 {
            let mut u_top = vec![0.0f32; k_top * k_out];
            let mut u_bot = vec![0.0f32; k_bot * k_out];
            if let Some(pool) = pool.filter(|p| p.n_workers > 1 && k_out >= 64) {
                let d_ref = &d_act;
                let zt_ref = &z_tilde;
                let rd_ref = &root_d_orig;
                let rt_ref = &root_tau;
                let top_ref = &top_rows;
                let bot_ref = &bot_rows;
                let ut_ptr = u_top.as_mut_ptr() as usize;
                let ub_ptr = u_bot.as_mut_ptr() as usize;
                let n_chunks = (pool.n_workers * 4).min(k_out / 8).max(1);
                let cols_per = k_out.div_ceil(n_chunks);
                pool.parallel_for(k_out.div_ceil(cols_per), |ci| {
                    let col_start = ci * cols_per;
                    let col_end = (col_start + cols_per).min(k_out);
                    let mut col_buf = vec![0.0f64; k];
                    for col in col_start..col_end {
                        let d_orig = rd_ref[col];
                        let tau_c = rt_ref[col];
                        let norm_sq =
                            build_u_col_f64(d_ref, zt_ref, d_orig, tau_c, &mut col_buf, use_avx2);
                        let inv_n = 1.0 / norm_sq.sqrt().max(1e-300);
                        // SAFETY: distinct `col` slabs across chunks `ci`.
                        unsafe {
                            if k_top > 0 {
                                let dst = (ut_ptr as *mut f32).add(col * k_top);
                                for (p, &j) in top_ref.iter().enumerate() {
                                    *dst.add(p) = (col_buf[j] * inv_n) as f32;
                                }
                            }
                            if k_bot > 0 {
                                let dst = (ub_ptr as *mut f32).add(col * k_bot);
                                for (p, &j) in bot_ref.iter().enumerate() {
                                    *dst.add(p) = (col_buf[j] * inv_n) as f32;
                                }
                            }
                        }
                    }
                });
            } else {
                let mut col_buf = vec![0.0f64; k];
                for col in 0..k_out {
                    let d_orig = root_d_orig[col];
                    let tau_c = root_tau[col];
                    let norm_sq =
                        build_u_col_f64(&d_act, &z_tilde, d_orig, tau_c, &mut col_buf, use_avx2);
                    let inv_n = 1.0 / norm_sq.sqrt().max(1e-300);
                    let ut_base = col * k_top;
                    for (p, &j) in top_rows.iter().enumerate() {
                        u_top[ut_base + p] = (col_buf[j] * inv_n) as f32;
                    }
                    let ub_base = col * k_bot;
                    for (p, &j) in bot_rows.iter().enumerate() {
                        u_bot[ub_base + p] = (col_buf[j] * inv_n) as f32;
                    }
                }
            }

            let mut q_top = vec![0.0f32; n1 * k_top];
            let mut q_bot = vec![0.0f32; n2 * k_bot];
            if let Some(pool) = pool.filter(|p| p.n_workers > 1 && n >= 256) {
                let qp_ref = &q_p;
                let act_ref = &active;
                if k_top > 0 {
                    let top_ref = &top_rows;
                    let cols_per = k_top.div_ceil(pool.n_workers * 2).max(8);
                    pool.parallel_chunks_mut(&mut q_top, cols_per * n1, |elem_start, chunk| {
                        let p_start = elem_start / n1;
                        let p_cnt = chunk.len() / n1;
                        for lp in 0..p_cnt {
                            let orig_col = act_ref[top_ref[p_start + lp]];
                            let src = &qp_ref[orig_col * n..orig_col * n + n1];
                            let dst = &mut chunk[lp * n1..(lp + 1) * n1];
                            for (d_slot, &v) in dst.iter_mut().zip(src.iter()) {
                                *d_slot = v as f32;
                            }
                        }
                    });
                }
                if k_bot > 0 {
                    let bot_ref = &bot_rows;
                    let cols_per = k_bot.div_ceil(pool.n_workers * 2).max(8);
                    pool.parallel_chunks_mut(&mut q_bot, cols_per * n2, |elem_start, chunk| {
                        let p_start = elem_start / n2;
                        let p_cnt = chunk.len() / n2;
                        for lp in 0..p_cnt {
                            let orig_col = act_ref[bot_ref[p_start + lp]];
                            let src = &qp_ref[orig_col * n + n1..(orig_col + 1) * n];
                            let dst = &mut chunk[lp * n2..(lp + 1) * n2];
                            for (d_slot, &v) in dst.iter_mut().zip(src.iter()) {
                                *d_slot = v as f32;
                            }
                        }
                    });
                }
            } else {
                for (p, &j) in top_rows.iter().enumerate() {
                    let orig_col = active[j];
                    let src = &q_p[orig_col * n..orig_col * n + n1];
                    let dst = &mut q_top[p * n1..(p + 1) * n1];
                    for (d_slot, &v) in dst.iter_mut().zip(src.iter()) {
                        *d_slot = v as f32;
                    }
                }
                for (p, &j) in bot_rows.iter().enumerate() {
                    let orig_col = active[j];
                    let src = &q_p[orig_col * n + n1..(orig_col + 1) * n];
                    let dst = &mut q_bot[p * n2..(p + 1) * n2];
                    for (d_slot, &v) in dst.iter_mut().zip(src.iter()) {
                        *d_slot = v as f32;
                    }
                }
            }

            (
                matmul_cpu_f32(n1, k_out, k_top, &q_top, &u_top, pool),
                matmul_cpu_f32(n2, k_out, k_bot, &q_bot, &u_bot, pool),
            )
        } else {
            (Vec::new(), Vec::new())
        };

        let mut q_out = vec![0.0f32; n * cols_out];
        if let Some(pool) = pool.filter(|p| p.n_workers > 1 && n >= 256 && cols_out >= 16) {
            let entries_ref = &sel_entries;
            let qp_ref = &q_p;
            let qnt_ref = &q_new_top;
            let qnb_ref = &q_new_bot;
            let cols_per = cols_out.div_ceil(pool.n_workers * 2).max(8);
            pool.parallel_chunks_mut(&mut q_out, cols_per * n, |elem_start, chunk| {
                let col_start = elem_start / n;
                let col_count = chunk.len() / n;
                for lc in 0..col_count {
                    let col = col_start + lc;
                    let (is_defl, src) = entries_ref[col];
                    let dst = &mut chunk[lc * n..(lc + 1) * n];
                    if is_defl {
                        let s = &qp_ref[src * n..(src + 1) * n];
                        for (d_slot, &v) in dst.iter_mut().zip(s.iter()) {
                            *d_slot = v as f32;
                        }
                    } else {
                        dst[..n1].copy_from_slice(&qnt_ref[src * n1..(src + 1) * n1]);
                        dst[n1..].copy_from_slice(&qnb_ref[src * n2..(src + 1) * n2]);
                    }
                }
            });
        } else {
            for (col, &(is_defl, src)) in sel_entries.iter().enumerate() {
                let dst = &mut q_out[col * n..(col + 1) * n];
                if is_defl {
                    let s = &q_p[src * n..(src + 1) * n];
                    for (d_slot, &v) in dst.iter_mut().zip(s.iter()) {
                        *d_slot = v as f32;
                    }
                } else {
                    dst[..n1].copy_from_slice(&q_new_top[src * n1..(src + 1) * n1]);
                    dst[n1..].copy_from_slice(&q_new_bot[src * n2..(src + 1) * n2]);
                }
            }
        }
        return SubtreeResult::HostF32 {
            d: d_out,
            q: q_out,
            cols_out,
        };
    }

    let (q_new_top, q_new_bot) = if k_out > 0 {
        let mut u_top = vec![0.0f64; k_top * k_out];
        let mut u_bot = vec![0.0f64; k_bot * k_out];
        if let Some(pool) = pool.filter(|p| p.n_workers > 1 && k_out >= 64) {
            let d_ref = &d_act;
            let zt_ref = &z_tilde;
            let rd_ref = &root_d_orig;
            let rt_ref = &root_tau;
            let top_ref = &top_rows;
            let bot_ref = &bot_rows;
            let ut_ptr = u_top.as_mut_ptr() as usize;
            let ub_ptr = u_bot.as_mut_ptr() as usize;
            let n_chunks = (pool.n_workers * 4).min(k_out / 8).max(1);
            let cols_per = k_out.div_ceil(n_chunks);
            pool.parallel_for(k_out.div_ceil(cols_per), |ci| {
                let col_start = ci * cols_per;
                let col_end = (col_start + cols_per).min(k_out);
                let mut col_buf = vec![0.0f64; k];
                for col in col_start..col_end {
                    let d_orig = rd_ref[col];
                    let tau_c = rt_ref[col];
                    let norm_sq =
                        build_u_col_f64(d_ref, zt_ref, d_orig, tau_c, &mut col_buf, use_avx2);
                    let inv_n = 1.0 / norm_sq.sqrt().max(1e-300);
                    // SAFETY: distinct `col` slabs across chunks `ci`.
                    unsafe {
                        if k_top > 0 {
                            let dst = (ut_ptr as *mut f64).add(col * k_top);
                            for (p, &j) in top_ref.iter().enumerate() {
                                *dst.add(p) = col_buf[j] * inv_n;
                            }
                        }
                        if k_bot > 0 {
                            let dst = (ub_ptr as *mut f64).add(col * k_bot);
                            for (p, &j) in bot_ref.iter().enumerate() {
                                *dst.add(p) = col_buf[j] * inv_n;
                            }
                        }
                    }
                }
            });
        } else {
            let mut col_buf = vec![0.0f64; k];
            for col in 0..k_out {
                let d_orig = root_d_orig[col];
                let tau_c = root_tau[col];
                let norm_sq =
                    build_u_col_f64(&d_act, &z_tilde, d_orig, tau_c, &mut col_buf, use_avx2);
                let inv_n = 1.0 / norm_sq.sqrt().max(1e-300);
                let ut_base = col * k_top;
                for (p, &j) in top_rows.iter().enumerate() {
                    u_top[ut_base + p] = col_buf[j] * inv_n;
                }
                let ub_base = col * k_bot;
                for (p, &j) in bot_rows.iter().enumerate() {
                    u_bot[ub_base + p] = col_buf[j] * inv_n;
                }
            }
        }

        let mut q_top = vec![0.0f64; n1 * k_top];
        let mut q_bot = vec![0.0f64; n2 * k_bot];
        if let Some(pool) = pool.filter(|p| p.n_workers > 1 && n >= 256) {
            let qp_ref = &q_p;
            let act_ref = &active;
            if k_top > 0 {
                let top_ref = &top_rows;
                let cols_per = k_top.div_ceil(pool.n_workers * 2).max(8);
                pool.parallel_chunks_mut(&mut q_top, cols_per * n1, |elem_start, chunk| {
                    let p_start = elem_start / n1;
                    let p_cnt = chunk.len() / n1;
                    for lp in 0..p_cnt {
                        let orig_col = act_ref[top_ref[p_start + lp]];
                        chunk[lp * n1..(lp + 1) * n1]
                            .copy_from_slice(&qp_ref[orig_col * n..orig_col * n + n1]);
                    }
                });
            }
            if k_bot > 0 {
                let bot_ref = &bot_rows;
                let cols_per = k_bot.div_ceil(pool.n_workers * 2).max(8);
                pool.parallel_chunks_mut(&mut q_bot, cols_per * n2, |elem_start, chunk| {
                    let p_start = elem_start / n2;
                    let p_cnt = chunk.len() / n2;
                    for lp in 0..p_cnt {
                        let orig_col = act_ref[bot_ref[p_start + lp]];
                        chunk[lp * n2..(lp + 1) * n2]
                            .copy_from_slice(&qp_ref[orig_col * n + n1..(orig_col + 1) * n]);
                    }
                });
            }
        } else {
            for (p, &j) in top_rows.iter().enumerate() {
                let orig_col = active[j];
                q_top[p * n1..(p + 1) * n1].copy_from_slice(&q_p[orig_col * n..orig_col * n + n1]);
            }
            for (p, &j) in bot_rows.iter().enumerate() {
                let orig_col = active[j];
                q_bot[p * n2..(p + 1) * n2]
                    .copy_from_slice(&q_p[orig_col * n + n1..(orig_col + 1) * n]);
            }
        }

        (
            matmul_cpu(n1, k_out, k_top, &q_top, &u_top, pool),
            matmul_cpu(n2, k_out, k_bot, &q_bot, &u_bot, pool),
        )
    } else {
        (Vec::new(), Vec::new())
    };

    let mut q_out = vec![0.0f64; n * cols_out];
    if let Some(pool) = pool.filter(|p| p.n_workers > 1 && n >= 256 && cols_out >= 16) {
        let entries_ref = &sel_entries;
        let qp_ref = &q_p;
        let qnt_ref = &q_new_top;
        let qnb_ref = &q_new_bot;
        let cols_per = cols_out.div_ceil(pool.n_workers * 2).max(8);
        pool.parallel_chunks_mut(&mut q_out, cols_per * n, |elem_start, chunk| {
            let col_start = elem_start / n;
            let col_count = chunk.len() / n;
            for lc in 0..col_count {
                let col = col_start + lc;
                let (is_defl, src) = entries_ref[col];
                let dst = &mut chunk[lc * n..(lc + 1) * n];
                if is_defl {
                    dst.copy_from_slice(&qp_ref[src * n..(src + 1) * n]);
                } else {
                    dst[..n1].copy_from_slice(&qnt_ref[src * n1..(src + 1) * n1]);
                    dst[n1..].copy_from_slice(&qnb_ref[src * n2..(src + 1) * n2]);
                }
            }
        });
    } else {
        for (col, &(is_defl, src)) in sel_entries.iter().enumerate() {
            let dst = &mut q_out[col * n..(col + 1) * n];
            if is_defl {
                dst.copy_from_slice(&q_p[src * n..(src + 1) * n]);
            } else {
                dst[..n1].copy_from_slice(&q_new_top[src * n1..(src + 1) * n1]);
                dst[n1..].copy_from_slice(&q_new_bot[src * n2..(src + 1) * n2]);
            }
        }
    }
    SubtreeResult::Host {
        d: d_out,
        q: q_out,
        cols_out,
    }
}

/// Eigenvector representation for a Cuppen subtree node: host `f64` for internal subtrees and
/// `f64` roots, host `f32` for `f32` roots (`n < 2 * stedc_gpu_gemm_threshold(client)`), and
/// GPU-resident `Handle` + host boundary rows (`first_row`, `last_row` in `f64`) for large levels.
enum SubtreeResult {
    Host {
        d: Vec<f64>,
        q: Vec<f64>,
        cols_out: usize,
    },
    HostF32 {
        d: Vec<f64>,
        q: Vec<f32>,
        cols_out: usize,
    },
    Device {
        d: Vec<f64>,
        q: Handle,
        cols_out: usize,
        first_row: Vec<f64>,
        last_row: Vec<f64>,
    },
}

/// Lift a subtree result onto the GPU (zero-cost move if already `Device`; uploads once when
/// transitioning from CPU leaves/subtrees to the GPU-resident upper tree).
fn ensure_device_subtree<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    sub: SubtreeResult,
    n: usize,
    pool: &StedcPool,
) -> (Vec<f64>, Handle, Vec<f64>, Vec<f64>) {
    match sub {
        SubtreeResult::Device {
            d,
            q,
            first_row,
            last_row,
            ..
        } => (d, q, first_row, last_row),
        SubtreeResult::Host { d, q, .. } => {
            let mut first_row = Vec::with_capacity(n);
            let mut last_row = Vec::with_capacity(n);
            for col in 0..n {
                first_row.push(q[col * n]);
                last_row.push(q[(n - 1) + col * n]);
            }
            let q_h = upload_f64_as_handle::<F>(client, &q, Some(pool));
            (d, q_h, first_row, last_row)
        }
        SubtreeResult::HostF32 { .. } => {
            unreachable!("HostF32 is only emitted at the root merge")
        }
    }
}

/// GPU-resident Cuppen merge with zero host `n x n` eigenvector allocations and zero GPU-to-CPU
/// readbacks. Tracks `first_row` and `last_row` in full `f64` precision purely on CPU (`O(k^2)`
/// vector-matrix update when `need_boundary_rows` is true) while keeping all `Q` permutations,
/// Givens rotations, gathers, GEMMs, and assembly asynchronously in GPU VRAM.
///
/// When `top_k_cfg = Some((top_k, min_pos_ratio))` is passed at the root merge (`!need_boundary_rows`)
/// and the `top_k`-th largest eigenvalue satisfies `val > min_pos_ratio * |val_max| > 0`, only the
/// top `top_k` columns (`n x top_k`) are formed and returned (`cols_out = top_k`), halving root
/// eigenvector build and GEMM work for Jordan–Wielandt bidiagonal SVD.
#[allow(clippy::too_many_arguments)]
fn cuppen_merge_device<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    n1: usize,
    n2: usize,
    rho: f64,
    d1: &[f64],
    q1_h: &Handle,
    first1: &[f64],
    last1: &[f64],
    d2: &[f64],
    q2_h: &Handle,
    first2: &[f64],
    last2: &[f64],
    need_boundary_rows: bool,
    top_k_cfg: Option<(usize, f64)>,
    allow_f32_defl: bool,
    pool: &StedcPool,
) -> SubtreeResult {
    let n = n1 + n2;
    let elem_f = core::mem::size_of::<F>();

    // Exact zero off-diagonal: decoupled direct sum assembled purely in VRAM.
    if rho == 0.0 {
        let mut d_all = Vec::with_capacity(n);
        d_all.extend_from_slice(d1);
        d_all.extend_from_slice(d2);
        let mut perm: Vec<usize> = (0..n).collect();
        perm.sort_by(|&a, &b| d_all[a].total_cmp(&d_all[b]));

        let d_out: Vec<f64> = perm.iter().map(|&idx| d_all[idx]).collect();
        let (first_row, last_row) = if need_boundary_rows {
            let fr: Vec<f64> = perm
                .iter()
                .map(|&orig| if orig < n1 { first1[orig] } else { 0.0 })
                .collect();
            let lr: Vec<f64> = perm
                .iter()
                .map(|&orig| if orig >= n1 { last2[orig - n1] } else { 0.0 })
                .collect();
            (fr, lr)
        } else {
            (Vec::new(), Vec::new())
        };

        let perm_u32: Vec<u32> = perm.iter().map(|&p| p as u32).collect();
        let perm_h = client.create_from_slice(u32::as_bytes(&perm_u32));
        let q_out_h = client.empty((n * n).max(1) * elem_f);
        let (grid, dim) = launch_config_1d(n * n);
        unsafe {
            stedc_build_qp_kernel::launch_unchecked::<F>(
                client,
                grid,
                dim,
                RawBuf::new(q1_h, n1 * n1).as_arg(),
                RawBuf::new(q2_h, n2 * n2).as_arg(),
                RawBuf::new(&perm_h, n).as_arg(),
                RawBuf::new(&q_out_h, n * n).as_arg(),
                n as u32,
                n1 as u32,
                n2 as u32,
            );
        }
        return SubtreeResult::Device {
            d: d_out,
            q: q_out_h,
            cols_out: n,
            first_row,
            last_row,
        };
    }

    let sigma_raw = rho.abs();
    let sign_rho = if rho >= 0.0 { 1.0f64 } else { -1.0f64 };

    let mut d_all = Vec::with_capacity(n);
    d_all.extend_from_slice(d1);
    d_all.extend_from_slice(d2);

    let mut z_all = Vec::with_capacity(n);
    z_all.extend_from_slice(last1);
    for &v in first2 {
        z_all.push(sign_rho * v);
    }

    let mut perm: Vec<usize> = (0..n).collect();
    perm.sort_by(|&a, &b| d_all[a].total_cmp(&d_all[b]));

    let mut d_p: Vec<f64> = perm.iter().map(|&idx| d_all[idx]).collect();
    let mut z_p: Vec<f64> = perm.iter().map(|&idx| z_all[idx]).collect();
    let mut col_type: Vec<u8> = perm
        .iter()
        .map(|&orig| if orig < n1 { 0 } else { 1 })
        .collect();

    let mut first_p = if need_boundary_rows {
        perm.iter()
            .map(|&orig| if orig < n1 { first1[orig] } else { 0.0 })
            .collect::<Vec<f64>>()
    } else {
        Vec::new()
    };
    let mut last_p = if need_boundary_rows {
        perm.iter()
            .map(|&orig| if orig >= n1 { last2[orig - n1] } else { 0.0 })
            .collect::<Vec<f64>>()
    } else {
        Vec::new()
    };

    let is_f64 = core::any::TypeId::of::<F>() == core::any::TypeId::of::<f64>();
    let is_f32 = core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>();
    let defl_eps = if allow_f32_defl {
        0.25 * (f32::EPSILON as f64)
    } else {
        f64::EPSILON
    };
    let root_eps = if allow_f32_defl { 1e-10 } else { f64::EPSILON };
    let use_avx2 = has_avx2_fma();

    let max_d = d_p.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let z_norm = z_p.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let scale = max_d.max(sigma_raw * z_norm * z_norm).max(1e-300);
    let tol = 8.0 * defl_eps * scale;

    // Deflation pass recording Givens rotations `(col_a, col_b, c, s)` for GPU replay.
    let mut is_deflated = vec![false; n];
    let mut active: Vec<usize> = Vec::with_capacity(n);
    let mut rot_cols: Vec<u32> = Vec::new();
    let mut rot_cs: Vec<f64> = Vec::new();

    for i in 0..n {
        if (sigma_raw * z_p[i].abs()).abs() <= tol || z_p[i].abs() <= 8.0 * defl_eps * z_norm {
            is_deflated[i] = true;
            continue;
        }
        if let Some(&prev) = active.last()
            && (d_p[i] - d_p[prev]) <= tol
        {
            let r = z_p[prev].hypot(z_p[i]);
            let c = z_p[i] / r;
            let s = -z_p[prev] / r;
            if col_type[prev] != col_type[i] {
                col_type[prev] = 2;
                col_type[i] = 2;
            }
            rot_cols.push(prev as u32);
            rot_cols.push(i as u32);
            rot_cs.push(c);
            rot_cs.push(s);
            if need_boundary_rows {
                let fp = first_p[prev];
                let fi = first_p[i];
                first_p[prev] = c * fp + s * fi;
                first_p[i] = -s * fp + c * fi;
                let lp = last_p[prev];
                let li = last_p[i];
                last_p[prev] = c * lp + s * li;
                last_p[i] = -s * lp + c * li;
            }
            z_p[prev] = 0.0;
            z_p[i] = r;
            d_p[i] = 0.5 * (d_p[prev] + d_p[i]);
            is_deflated[prev] = true;
            active.pop();
        }
        active.push(i);
    }

    // Build Q_p directly in GPU VRAM and replay any Givens rotations (overlaps with CPU secular
    // solver immediately after submission!).
    let perm_u32: Vec<u32> = perm.iter().map(|&p| p as u32).collect();
    let perm_h = client.create_from_slice(u32::as_bytes(&perm_u32));
    let q_p_h = client.empty((n * n).max(1) * elem_f);
    let (grid_nn, dim_nn) = launch_config_1d(n * n);
    unsafe {
        stedc_build_qp_kernel::launch_unchecked::<F>(
            client,
            grid_nn,
            dim_nn,
            RawBuf::new(q1_h, n1 * n1).as_arg(),
            RawBuf::new(q2_h, n2 * n2).as_arg(),
            RawBuf::new(&perm_h, n).as_arg(),
            RawBuf::new(&q_p_h, n * n).as_arg(),
            n as u32,
            n1 as u32,
            n2 as u32,
        );
    }
    let num_rot = rot_cols.len() / 2;
    if num_rot > 0 {
        let rot_cols_h = client.create_from_slice(u32::as_bytes(&rot_cols));
        let rot_cs_h = upload_f64_as_handle::<F>(client, &rot_cs, None);
        let (grid_n, dim_n) = launch_config_1d(n);
        unsafe {
            stedc_apply_givens_kernel::launch_unchecked::<F>(
                client,
                grid_n,
                dim_n,
                RawBuf::new(&q_p_h, n * n).as_arg(),
                RawBuf::new(&rot_cols_h, num_rot * 2).as_arg(),
                RawBuf::new(&rot_cs_h, num_rot * 2).as_arg(),
                n as u32,
                num_rot as u32,
            );
        }
    }

    let k = active.len();
    if k == 0 {
        return SubtreeResult::Device {
            d: d_p,
            q: q_p_h,
            cols_out: n,
            first_row: first_p,
            last_row: last_p,
        };
    }

    // Partition active indices by block-diagonal support (`dlaed3`) and kick off VRAM gathers for
    // Q_top and Q_bot BEFORE the CPU secular solver runs (maximizing CPU-GPU overlap!).
    let mut top_rows: Vec<usize> = Vec::with_capacity(k);
    let mut bot_rows: Vec<usize> = Vec::with_capacity(k);
    let mut top_cols_u32: Vec<u32> = Vec::with_capacity(k);
    let mut bot_cols_u32: Vec<u32> = Vec::with_capacity(k);
    for (j, &orig_col) in active.iter().enumerate() {
        let ct = col_type[orig_col];
        if ct != 1 {
            top_rows.push(j);
            top_cols_u32.push(orig_col as u32);
        }
        if ct != 0 {
            bot_rows.push(j);
            bot_cols_u32.push(orig_col as u32);
        }
    }
    let k_top = top_rows.len();
    let k_bot = bot_rows.len();
    let pad4 = core::mem::size_of::<F>() == 4;
    let n1_pad = if pad4 { n1.next_multiple_of(4) } else { n1 };
    let n2_pad = if pad4 { n2.next_multiple_of(4) } else { n2 };
    let k_top_pad = if pad4 {
        k_top.next_multiple_of(4)
    } else {
        k_top
    };
    let k_bot_pad = if pad4 {
        k_bot.next_multiple_of(4)
    } else {
        k_bot
    };

    let q_top_h = if k_top > 0 {
        let cols_h = client.create_from_slice(u32::as_bytes(&top_cols_u32));
        let h = client.empty((n1_pad * k_top_pad).max(1) * elem_f);
        let (g, d) = launch_config_1d(n1_pad * k_top_pad);
        unsafe {
            stedc_gather_q_half_kernel::launch_unchecked::<F>(
                client,
                g,
                d,
                RawBuf::new(&q_p_h, n * n).as_arg(),
                RawBuf::new(&cols_h, k_top).as_arg(),
                RawBuf::new(&h, n1_pad * k_top_pad).as_arg(),
                n as u32,
                0u32,
                n1 as u32,
                k_top as u32,
                n1_pad as u32,
                k_top_pad as u32,
            );
        }
        Some(h)
    } else {
        None
    };

    let q_bot_h = if k_bot > 0 {
        let cols_h = client.create_from_slice(u32::as_bytes(&bot_cols_u32));
        let h = client.empty((n2_pad * k_bot_pad).max(1) * elem_f);
        let (g, d) = launch_config_1d(n2_pad * k_bot_pad);
        unsafe {
            stedc_gather_q_half_kernel::launch_unchecked::<F>(
                client,
                g,
                d,
                RawBuf::new(&q_p_h, n * n).as_arg(),
                RawBuf::new(&cols_h, k_bot).as_arg(),
                RawBuf::new(&h, n2_pad * k_bot_pad).as_arg(),
                n as u32,
                n1 as u32,
                n2 as u32,
                k_bot as u32,
                n2_pad as u32,
                k_bot_pad as u32,
            );
        }
        Some(h)
    } else {
        None
    };

    // Kick CUDA/HIP command stream now so `stedc_build_qp` + `stedc_gather_q_half` overlap with
    // host secular root-finding and Loewner `z_tilde` (avoid splitting Vulkan/WGSL command buffers).
    if crate::context::is_cuda_or_hip(client) {
        let _ = client.flush();
    }

    // Solve active scaled secular subproblem in f64 on host worker pool.
    let mut d_act = Vec::with_capacity(k);
    let mut z_act = Vec::with_capacity(k);
    let mut z_act_sq_sum = 0.0f64;
    for &idx in &active {
        d_act.push(d_p[idx] / scale);
        z_act.push(z_p[idx]);
        z_act_sq_sum += z_p[idx] * z_p[idx];
    }
    let z_act_norm = z_act_sq_sum.sqrt();
    let sigma_hat = (sigma_raw * z_act_sq_sum) / scale;
    let mut z2_hat = Vec::with_capacity(k);
    for z in &mut z_act {
        *z /= z_act_norm;
        z2_hat.push((*z) * (*z));
    }

    let mut roots = vec![(0usize, 0.0f64, 0.0f64); k];
    if pool.n_workers > 1 && k >= 64 {
        let chunk = k.div_ceil(pool.n_workers * 4).max(8);
        let d_ref = &d_act;
        let z2_ref = &z2_hat;
        pool.parallel_chunks_mut(&mut roots, chunk, |start, out| {
            for (local, slot) in out.iter_mut().enumerate() {
                let i = start + local;
                let (orig, tau) =
                    solve_secular_root(d_ref, z2_ref, sigma_hat, i, root_eps, use_avx2);
                *slot = (orig, tau, d_ref[orig] + tau);
            }
        });
    } else {
        for (i, slot) in roots.iter_mut().enumerate() {
            let (orig, tau) = solve_secular_root(&d_act, &z2_hat, sigma_hat, i, root_eps, use_avx2);
            *slot = (orig, tau, d_act[orig] + tau);
        }
    }

    let root_d_orig_all: Vec<f64> = roots.iter().map(|&(o, _, _)| d_act[o]).collect();
    let root_tau_all: Vec<f64> = roots.iter().map(|&(_, t, _)| t).collect();
    let z_tilde = compute_loewner_z_tilde(
        &d_act,
        &z_act,
        &root_d_orig_all,
        &root_tau_all,
        sigma_hat,
        Some(pool),
    );

    // Combine deflated + active eigenvalues and sort ascending BEFORE building U_top/U_bot so
    // an optional root top-k filter halves both U-build and root GEMM work!
    let mut final_entries: Vec<(f64, bool, usize)> = Vec::with_capacity(n);
    for (i, &defl) in is_deflated.iter().enumerate() {
        if defl {
            final_entries.push((d_p[i], true, i));
        }
    }
    for (ac, &(_, _, lam)) in roots.iter().enumerate() {
        final_entries.push((lam * scale, false, ac));
    }
    final_entries.sort_by(|a, b| a.0.total_cmp(&b.0));

    let d_out: Vec<f64> = final_entries.iter().map(|&(val, _, _)| val).collect();

    let use_top_k = if let Some((top_k, min_pos_ratio)) = top_k_cfg
        && !need_boundary_rows
        && top_k > 0
        && top_k < n
    {
        let sigma_max = d_out[n - 1].abs();
        let sigma_min = d_out[n - top_k];
        sigma_max > 0.0 && sigma_min > min_pos_ratio * sigma_max
    } else {
        false
    };

    let (cols_out, sel_start) = if use_top_k {
        let top_k = top_k_cfg.unwrap().0;
        (top_k, n - top_k)
    } else {
        (n, 0)
    };

    let mut col_src: Vec<i32> = Vec::with_capacity(cols_out);
    let (root_d_orig, root_tau, k_out) = if use_top_k {
        let mut rd = Vec::with_capacity(cols_out);
        let mut rt = Vec::with_capacity(cols_out);
        for &(_, is_defl, src) in &final_entries[sel_start..] {
            if is_defl {
                col_src.push(-1i32 - (src as i32));
            } else {
                let compact = rd.len();
                rd.push(root_d_orig_all[src]);
                rt.push(root_tau_all[src]);
                col_src.push(compact as i32);
            }
        }
        let k_sel = rd.len();
        (rd, rt, k_sel)
    } else {
        for &(_, is_defl, src) in &final_entries {
            if is_defl {
                col_src.push(-1i32 - (src as i32));
            } else {
                col_src.push(src as i32);
            }
        }
        (root_d_orig_all, root_tau_all, k)
    };
    let k_out_pad = if pad4 {
        k_out.next_multiple_of(4)
    } else {
        k_out
    };

    // Prepare active boundary rows (if non-root) and GPU handles for U_top (k_top x k_out) & U_bot (k_bot x k_out).
    let first_act_src: Vec<f64> = if need_boundary_rows {
        active.iter().map(|&orig| first_p[orig]).collect()
    } else {
        Vec::new()
    };
    let last_act_src: Vec<f64> = if need_boundary_rows {
        active.iter().map(|&orig| last_p[orig]).collect()
    } else {
        Vec::new()
    };
    let mut first_act_out = if need_boundary_rows {
        vec![0.0f64; k_out]
    } else {
        Vec::new()
    };
    let mut last_act_out = if need_boundary_rows {
        vec![0.0f64; k_out]
    } else {
        Vec::new()
    };

    let use_gpu_u_build =
        is_f64 || (is_f32 && crate::context::client_supports_float::<f64>(client));

    let (u_top_h, u_bot_h) = if k_out == 0 {
        (None, None)
    } else if use_gpu_u_build {
        // Build U_top and U_bot directly in GPU VRAM in f64 (casting to f32 on store when F=f32)
        // from O(k) secular vectors — zero O(k^2) host allocation or PCIe upload!
        let (use_plane, num_warps) = plane_reduce_params(client);
        let max_smem = client.properties().hardware.max_shared_memory_size;
        let smem_cap = if max_smem >= 36 * 1024 {
            4096usize
        } else {
            1920usize
        };
        let cache_in_smem = k <= smem_cap;
        let smem_u_len = if cache_in_smem { smem_cap } else { 1usize };

        let mut secular_vec = Vec::with_capacity(2 * k + 2 * k_out);
        secular_vec.extend_from_slice(&d_act);
        secular_vec.extend_from_slice(&z_tilde);
        secular_vec.extend_from_slice(&root_d_orig);
        secular_vec.extend_from_slice(&root_tau);
        let secular_h = client.create_from_slice(f64::as_bytes(&secular_vec));

        let mut rows_u32 = Vec::with_capacity((k_top + k_bot).max(1));
        for &v in &top_rows {
            rows_u32.push(v as u32);
        }
        for &v in &bot_rows {
            rows_u32.push(v as u32);
        }
        if rows_u32.is_empty() {
            rows_u32.push(0u32);
        }
        let rows_h = client.create_from_slice(u32::as_bytes(&rows_u32));
        let ut_h = client.empty((k_top_pad * k_out_pad).max(1) * elem_f);
        let ub_h = client.empty((k_bot_pad * k_out_pad).max(1) * elem_f);
        if is_f64 {
            unsafe {
                stedc_build_u_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(k_out as u32, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    RawBuf::new(&secular_h, secular_vec.len()).as_arg(),
                    RawBuf::new(&rows_h, rows_u32.len()).as_arg(),
                    RawBuf::new(&ut_h, (k_top * k_out).max(1)).as_arg(),
                    RawBuf::new(&ub_h, (k_bot * k_out).max(1)).as_arg(),
                    k as u32,
                    k_out as u32,
                    k_top as u32,
                    k_bot as u32,
                    use_plane,
                    num_warps,
                    cache_in_smem,
                    smem_u_len,
                );
            }
        } else {
            unsafe {
                stedc_build_u_f64_to_f32_kernel::launch_unchecked(
                    client,
                    CubeCount::Static(k_out_pad as u32, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    RawBuf::new(&secular_h, secular_vec.len()).as_arg(),
                    RawBuf::new(&rows_h, rows_u32.len()).as_arg(),
                    RawBuf::new(&ut_h, (k_top_pad * k_out_pad).max(1)).as_arg(),
                    RawBuf::new(&ub_h, (k_bot_pad * k_out_pad).max(1)).as_arg(),
                    k as u32,
                    k_out as u32,
                    k_top as u32,
                    k_bot as u32,
                    k_top_pad as u32,
                    k_bot_pad as u32,
                    use_plane,
                    num_warps,
                    cache_in_smem,
                    smem_u_len,
                );
            }
        }
        // Compute the two scalar boundary rows on CPU if non-root (overlaps with GPU U-build on CUDA/HIP).
        if need_boundary_rows {
            if crate::context::is_cuda_or_hip(client) {
                let _ = client.flush();
            }
            let d_ref = &d_act;
            let zt_ref = &z_tilde;
            let rd_ref = &root_d_orig;
            let rt_ref = &root_tau;
            let fa_ref = &first_act_src;
            let la_ref = &last_act_src;
            let fa_ptr = first_act_out.as_mut_ptr() as usize;
            let la_ptr = last_act_out.as_mut_ptr() as usize;
            let chunk = k_out.div_ceil(pool.n_workers * 4).max(8);
            pool.parallel_for(k_out.div_ceil(chunk), |ci| {
                let start = ci * chunk;
                let end = (start + chunk).min(k_out);
                let mut col_buf = vec![0.0f64; k];
                for col in start..end {
                    let d_orig = rd_ref[col];
                    let tau_c = rt_ref[col];
                    let norm_sq =
                        build_u_col_f64(d_ref, zt_ref, d_orig, tau_c, &mut col_buf, use_avx2);
                    let mut f_sum = 0.0f64;
                    let mut l_sum = 0.0f64;
                    for j in 0..k {
                        let val = col_buf[j];
                        f_sum += fa_ref[j] * val;
                        l_sum += la_ref[j] * val;
                    }
                    let inv_n = 1.0 / norm_sq.sqrt().max(1e-300);
                    // SAFETY: distinct `col` across disjoint chunks.
                    unsafe {
                        *(fa_ptr as *mut f64).add(col) = f_sum * inv_n;
                        *(la_ptr as *mut f64).add(col) = l_sum * inv_n;
                    }
                }
            });
        }
        (
            if k_top > 0 { Some(ut_h) } else { None },
            if k_bot > 0 { Some(ub_h) } else { None },
        )
    } else {
        // Multi-core 4-wide AVX2 FP64 U-column build into 4-aligned zero-padded f32 buffers.
        let mut u_top_f = vec![0.0f32; k_top_pad * k_out_pad];
        let mut u_bot_f = vec![0.0f32; k_bot_pad * k_out_pad];
        let d_ref = &d_act;
        let zt_ref = &z_tilde;
        let rd_ref = &root_d_orig;
        let rt_ref = &root_tau;
        let top_ref = &top_rows;
        let bot_ref = &bot_rows;
        let fa_ref = &first_act_src;
        let la_ref = &last_act_src;
        let ut_ptr = u_top_f.as_mut_ptr() as usize;
        let ub_ptr = u_bot_f.as_mut_ptr() as usize;
        let fa_ptr = first_act_out.as_mut_ptr() as usize;
        let la_ptr = last_act_out.as_mut_ptr() as usize;
        let n_chunks = (pool.n_workers * 4).min(k_out / 8).max(1);
        let cols_per = k_out.div_ceil(n_chunks);
        pool.parallel_for(k_out.div_ceil(cols_per), |ci| {
            let col_start = ci * cols_per;
            let col_count = (k_out - col_start).min(cols_per);
            let mut col_buf = vec![0.0f64; k];
            for lc in 0..col_count {
                let col = col_start + lc;
                let d_orig = rd_ref[col];
                let tau_c = rt_ref[col];
                let norm_sq = build_u_col_f64(d_ref, zt_ref, d_orig, tau_c, &mut col_buf, use_avx2);
                let inv_n = 1.0 / norm_sq.sqrt().max(1e-300);
                // SAFETY: distinct `col` slabs per chunk `ci`.
                unsafe {
                    if k_top > 0 {
                        let dst = (ut_ptr as *mut f32).add(col * k_top_pad);
                        for (p, &j) in top_ref.iter().enumerate() {
                            *dst.add(p) = (col_buf[j] * inv_n) as f32;
                        }
                    }
                    if k_bot > 0 {
                        let dst = (ub_ptr as *mut f32).add(col * k_bot_pad);
                        for (p, &j) in bot_ref.iter().enumerate() {
                            *dst.add(p) = (col_buf[j] * inv_n) as f32;
                        }
                    }
                    if need_boundary_rows {
                        let mut f_sum = 0.0f64;
                        let mut l_sum = 0.0f64;
                        for j in 0..k {
                            f_sum += fa_ref[j] * col_buf[j];
                            l_sum += la_ref[j] * col_buf[j];
                        }
                        *(fa_ptr as *mut f64).add(col) = f_sum * inv_n;
                        *(la_ptr as *mut f64).add(col) = l_sum * inv_n;
                    }
                }
            }
        });
        let ut_h = if k_top > 0 {
            if is_f32 {
                Some(client.create_from_slice(f32::as_bytes(&u_top_f)))
            } else {
                let tmp: Vec<F> = u_top_f
                    .iter()
                    .map(|&v| num_traits::NumCast::from(v).unwrap())
                    .collect();
                Some(client.create_from_slice(F::as_bytes(&tmp)))
            }
        } else {
            None
        };
        let ub_h = if k_bot > 0 {
            if is_f32 {
                Some(client.create_from_slice(f32::as_bytes(&u_bot_f)))
            } else {
                let tmp: Vec<F> = u_bot_f
                    .iter()
                    .map(|&v| num_traits::NumCast::from(v).unwrap())
                    .collect();
                Some(client.create_from_slice(F::as_bytes(&tmp)))
            }
        } else {
            None
        };
        (ut_h, ub_h)
    };

    // Launch GPU GEMMs: Q_new_top = Q_top * U_top and Q_new_bot = Q_bot * U_bot.
    // All dimensions/leading dimensions are padded to multiples of 4 in f32 for 100% vec4 hits.
    let top_res_h = if let (Some(qt_h), Some(ut_h)) = (&q_top_h, &u_top_h) {
        let ct_h = client.empty((n1_pad * k_out_pad).max(1) * elem_f);
        gemm_submatrix::<F>(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            n1_pad,
            k_out_pad,
            k_top_pad,
            F::new(1.0),
            RawBuf::new(qt_h, n1_pad * k_top_pad),
            0,
            n1_pad,
            RawBuf::new(ut_h, k_top_pad * k_out_pad),
            0,
            k_top_pad,
            F::new(0.0),
            RawBuf::new(&ct_h, n1_pad * k_out_pad),
            0,
            n1_pad,
        );
        Some(ct_h)
    } else {
        None
    };

    let bot_res_h = if let (Some(qb_h), Some(ub_h)) = (&q_bot_h, &u_bot_h) {
        let cb_h = client.empty((n2_pad * k_out_pad).max(1) * elem_f);
        gemm_submatrix::<F>(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            n2_pad,
            k_out_pad,
            k_bot_pad,
            F::new(1.0),
            RawBuf::new(qb_h, n2_pad * k_bot_pad),
            0,
            n2_pad,
            RawBuf::new(ub_h, k_bot_pad * k_out_pad),
            0,
            k_bot_pad,
            F::new(0.0),
            RawBuf::new(&cb_h, n2_pad * k_out_pad),
            0,
            n2_pad,
        );
        Some(cb_h)
    } else {
        None
    };

    let mut first_row = if need_boundary_rows {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };
    let mut last_row = if need_boundary_rows {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };
    if need_boundary_rows {
        for &(_, is_defl, src) in &final_entries {
            if is_defl {
                first_row.push(first_p[src]);
                last_row.push(last_p[src]);
            } else {
                first_row.push(first_act_out[src]);
                last_row.push(last_act_out[src]);
            }
        }
    }

    let has_top = top_res_h.is_some();
    let has_bot = bot_res_h.is_some();
    let dummy_top = if !has_top {
        Some(client.empty(elem_f))
    } else {
        None
    };
    let dummy_bot = if !has_bot {
        Some(client.empty(elem_f))
    } else {
        None
    };
    let top_ref = top_res_h.as_ref().or(dummy_top.as_ref()).unwrap();
    let bot_ref = bot_res_h.as_ref().or(dummy_bot.as_ref()).unwrap();
    let col_src_h = client.create_from_slice(i32::as_bytes(&col_src));

    let q_out_h = client.empty((n * cols_out).max(1) * elem_f);
    let (grid_out, dim_out) = launch_config_1d(n * cols_out);
    unsafe {
        stedc_assemble_q_from_qp_kernel::launch_unchecked::<F>(
            client,
            grid_out,
            dim_out,
            RawBuf::new(top_ref, if has_top { n1_pad * k_out_pad } else { 1 }).as_arg(),
            RawBuf::new(bot_ref, if has_bot { n2_pad * k_out_pad } else { 1 }).as_arg(),
            RawBuf::new(&q_p_h, n * n).as_arg(),
            RawBuf::new(&col_src_h, cols_out).as_arg(),
            RawBuf::new(&q_out_h, n * cols_out).as_arg(),
            n as u32,
            cols_out as u32,
            n1 as u32,
            n1_pad as u32,
            n2_pad as u32,
            has_top,
            has_bot,
        );
    }

    SubtreeResult::Device {
        d: d_out,
        q: q_out_h,
        cols_out,
        first_row,
        last_row,
    }
}

type CuppenResultSlot = std::sync::Mutex<Option<SubtreeResult>>;

/// Execute the full bottom-up flat level-parallel Cuppen tree, keeping all large levels
/// (`n1 >= stedc_gpu_gemm_threshold(client)`) 100% GPU-resident with zero intermediate PCIe downloads.
fn run_cuppen_tree<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    d: &[f64],
    e: &[f64],
    top_k_cfg: Option<(usize, f64)>,
    allow_root_f32: bool,
    pool: &StedcPool,
) -> SubtreeResult {
    let n = d.len();
    let mut nodes: Vec<CuppenNode> = Vec::new();
    let mut levels: Vec<Vec<usize>> = Vec::new();
    let (root_id, root_height) = build_cuppen_tree(0, n, e, &mut nodes, &mut levels);

    let mut d_work = d.to_vec();
    for node in &nodes {
        if node.left != usize::MAX && node.rho != 0.0 {
            let mid = node.start + node.len / 2;
            let sigma = node.rho.abs();
            d_work[mid - 1] -= sigma;
            d_work[mid] -= sigma;
        }
    }

    let results: Vec<CuppenResultSlot> = (0..nodes.len())
        .map(|_| std::sync::Mutex::new(None))
        .collect();

    // Level 0: solve all leaf subproblems in parallel via implicit QL (`tql2`).
    {
        let leaves = &levels[0];
        let nodes_ref = &nodes;
        let d_ref = &d_work;
        let res_ref = &results;
        pool.parallel_for(leaves.len(), |li| {
            let id = leaves[li];
            let node = &nodes_ref[id];
            let e_slice = if node.len > 1 {
                &e[node.start..node.start + node.len - 1]
            } else {
                &[]
            };
            let (dl, ql) = tridiag_ql(&d_ref[node.start..node.start + node.len], e_slice, true);
            *res_ref[id].lock().unwrap() = Some(SubtreeResult::Host {
                d: dl,
                q: ql,
                cols_out: node.len,
            });
        });
    }

    // Internal levels 1 ..= root_height.
    let gpu_gemm_threshold = stedc_gpu_gemm_threshold(client);
    let is_f32 = core::mem::size_of::<F>() == 4;
    // Enable f32-scaled deflation (`0.25 * f32::EPSILON`, 4x tighter than LAPACK `slaed2`) for
    // `syevd`/`sygvd`, while keeping full `f64::EPSILON` for `gesvd` Jordan-Wielandt (`top_k_cfg.is_some()`),
    // where tiny `+-sigma_k` pairs near `1e-6 * sigma_max` must never deflate together.
    let allow_f32_defl = is_f32 && top_k_cfg.is_none();
    for (lvl_idx, level_nodes) in levels.iter().enumerate().skip(1) {
        let is_root_level = lvl_idx == root_height;
        let max_n1 = level_nodes
            .iter()
            .map(|&id| nodes[id].len / 2)
            .max()
            .unwrap_or(0);
        if max_n1 < gpu_gemm_threshold {
            if level_nodes.len() >= 4 {
                // Coarse-grained node parallelism on CPU (zero nested parallelism, zero GPU syncs).
                let nodes_ref = &nodes;
                let res_ref = &results;
                pool.parallel_for(level_nodes.len(), |ni| {
                    let id = level_nodes[ni];
                    let node = &nodes_ref[id];
                    let n1 = node.len / 2;
                    let n2 = node.len - n1;
                    let left = res_ref[node.left].lock().unwrap().take().unwrap();
                    let right = res_ref[node.right].lock().unwrap().take().unwrap();
                    let (
                        SubtreeResult::Host { d: d1, q: q1, .. },
                        SubtreeResult::Host { d: d2, q: q2, .. },
                    ) = (left, right)
                    else {
                        unreachable!();
                    };
                    let merged = cuppen_merge_cpu(
                        n1,
                        n2,
                        node.rho,
                        &d1,
                        &q1,
                        &d2,
                        &q2,
                        None,
                        false,
                        allow_f32_defl,
                        None,
                    );
                    *res_ref[id].lock().unwrap() = Some(merged);
                });
            } else {
                // Fine-grained intra-node CPU parallelism.
                let root_top_k = if is_root_level { top_k_cfg } else { None };
                let emit_f32 = is_root_level && allow_root_f32 && is_f32;
                for &id in level_nodes {
                    let node = &nodes[id];
                    let n1 = node.len / 2;
                    let n2 = node.len - n1;
                    let left = results[node.left].lock().unwrap().take().unwrap();
                    let right = results[node.right].lock().unwrap().take().unwrap();
                    let (
                        SubtreeResult::Host { d: d1, q: q1, .. },
                        SubtreeResult::Host { d: d2, q: q2, .. },
                    ) = (left, right)
                    else {
                        unreachable!();
                    };
                    let merged = cuppen_merge_cpu(
                        n1,
                        n2,
                        node.rho,
                        &d1,
                        &q1,
                        &d2,
                        &q2,
                        root_top_k,
                        emit_f32,
                        allow_f32_defl,
                        Some(pool),
                    );
                    *results[id].lock().unwrap() = Some(merged);
                }
            }
        } else {
            // GPU-resident levels: Q stays in VRAM from first GPU level all the way to the root!
            for &id in level_nodes {
                let node = &nodes[id];
                let n1 = node.len / 2;
                let n2 = node.len - n1;
                let left = results[node.left].lock().unwrap().take().unwrap();
                let right = results[node.right].lock().unwrap().take().unwrap();
                let (d1, q1_h, first1, last1) = ensure_device_subtree::<F>(client, left, n1, pool);
                let (d2, q2_h, first2, last2) = ensure_device_subtree::<F>(client, right, n2, pool);
                let merged = cuppen_merge_device::<F>(
                    client,
                    n1,
                    n2,
                    node.rho,
                    &d1,
                    &q1_h,
                    &first1,
                    &last1,
                    &d2,
                    &q2_h,
                    &first2,
                    &last2,
                    !is_root_level,
                    if is_root_level { top_k_cfg } else { None },
                    allow_f32_defl,
                    pool,
                );
                *results[id].lock().unwrap() = Some(merged);
            }
        }
    }

    results[root_id].lock().unwrap().take().unwrap()
}

/// Cuppen Divide-and-Conquer symmetric tridiagonal eigensolver (`stedc`) with persistent worker
/// pool, bottom-up level-parallel merging, Gu–Eisenstat secular solver, and GPU-resident upper
/// tree merging.
///
/// Returns `(eigenvalues_ascending, Q_col_major)` in `f64`.
pub(crate) fn tridiag_stedc<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    d: &[f64],
    e: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = d.len();
    if n <= STEDC_LEAF_SIZE {
        return tridiag_ql(d, e, true);
    }
    let pool = stedc_pool();
    match run_cuppen_tree::<F>(client, d, e, None, false, pool) {
        SubtreeResult::Host { d, q, .. } => (d, q),
        SubtreeResult::HostF32 { .. } => {
            unreachable!("allow_root_f32 is false for tridiag_stedc")
        }
        SubtreeResult::Device { d, q, .. } => {
            let q_host = download_handle_as_f64::<F>(client, q, Some(pool));
            (d, q_host)
        }
    }
}

/// GPU-resident variant of [`tridiag_stedc`] that leaves the root eigenvector matrix `Q` directly
/// on device as a [`DenseMatrix`]`<R, F>`, eliminating all intermediate and root PCIe downloads.
pub(crate) fn tridiag_stedc_gpu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    d: &[f64],
    e: &[f64],
) -> (Vec<f64>, DenseMatrix<F>) {
    let n = d.len();
    if n <= STEDC_LEAF_SIZE {
        let (vals, q) = tridiag_ql(d, e, true);
        let q_h = upload_f64_as_handle::<F>(client, &q, None);
        return (vals, DenseMatrix::from_raw_handle(q_h, n, n));
    }
    let pool = stedc_pool();
    match run_cuppen_tree::<F>(client, d, e, None, true, pool) {
        SubtreeResult::Host { d, q, .. } => {
            let q_h = upload_f64_as_handle::<F>(client, &q, Some(pool));
            (d, DenseMatrix::from_raw_handle(q_h, n, n))
        }
        SubtreeResult::HostF32 { d, q, .. } => {
            let q_h = client.create_from_slice(f32::as_bytes(&q));
            (d, DenseMatrix::from_raw_handle(q_h, n, n))
        }
        SubtreeResult::Device { d, q, .. } => (d, DenseMatrix::from_raw_handle(q, n, n)),
    }
}

/// Result of [`tridiag_stedc_top_k_gpu`] for Jordan–Wielandt bidiagonal SVD.
pub(crate) enum StedcTopKResult {
    /// Well-separated positive spectrum on device: `q_dev` holds ONLY the top `top_k` columns
    /// (`n x top_k` column-major on device, corresponding to `vals[n - top_k .. n]` ascending).
    TopKDevice { vals: Vec<f64>, q_dev: Handle },
    /// Well-separated positive spectrum on host in `f32`: `q_host` holds ONLY the top `top_k`
    /// columns (`n x top_k` column-major on host), enabling fused CPU UV extraction + CPU `ormsb`.
    TopKHostF32 { vals: Vec<f64>, q_host: Vec<f32> },
    /// Well-separated positive spectrum on host in `f64`: `q_host` holds ONLY the top `top_k`
    /// columns (`n x top_k` column-major on host), enabling fused CPU UV extraction + CPU `ormsb`.
    TopKHostF64 { vals: Vec<f64>, q_host: Vec<f64> },
    /// Small or near-singular/rank-deficient fallback: full `n x n` `Q` on host for MGS completion.
    FullHost { vals: Vec<f64>, q_host: Vec<f64> },
}

/// GPU-resident half-spectrum variant of [`tridiag_stedc`] for Jordan–Wielandt bidiagonal SVD:
/// when the top `top_k` eigenvalues are strictly separated from zero
/// (`vals[n - top_k] > min_pos_ratio * |vals[n - 1]| > 0`), computes only the top `top_k`
/// eigenvector columns (2x less root U-build and GEMM work). Returns host-resident `q_host`
/// when `n / 2 < stedc_gpu_gemm_threshold(client)` so callers can fuse CPU UV extraction +
/// CPU `ormsb` before a single upload.
pub(crate) fn tridiag_stedc_top_k_gpu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    d: &[f64],
    e: &[f64],
    top_k: usize,
    min_pos_ratio: f64,
) -> StedcTopKResult {
    let n = d.len();
    if n <= STEDC_LEAF_SIZE {
        let (vals, q_host) = tridiag_ql(d, e, true);
        return StedcTopKResult::FullHost { vals, q_host };
    }
    let pool = stedc_pool();
    match run_cuppen_tree::<F>(client, d, e, Some((top_k, min_pos_ratio)), true, pool) {
        SubtreeResult::HostF32 { d, q, cols_out } => {
            if cols_out == top_k {
                StedcTopKResult::TopKHostF32 { vals: d, q_host: q }
            } else {
                let q_f64: Vec<f64> = q.iter().map(|&v| v as f64).collect();
                StedcTopKResult::FullHost {
                    vals: d,
                    q_host: q_f64,
                }
            }
        }
        SubtreeResult::Host { d, q, cols_out } => {
            if cols_out == top_k {
                StedcTopKResult::TopKHostF64 { vals: d, q_host: q }
            } else {
                StedcTopKResult::FullHost { vals: d, q_host: q }
            }
        }
        SubtreeResult::Device { d, q, cols_out, .. } => {
            if cols_out == top_k {
                StedcTopKResult::TopKDevice { vals: d, q_dev: q }
            } else {
                let q_host = download_handle_as_f64::<F>(client, q, Some(pool));
                StedcTopKResult::FullHost { vals: d, q_host }
            }
        }
    }
}

/// Pack `src[1..n, 0..n]` (`n x n`) into 4-aligned zero-padded `dst[0..m_pad, 0..cn_pad]`
/// (`m_pad x cn_pad`) so `ormqr_submatrix` achieves 100% `f32` `vec4` GEMM/SYRK alignment.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn pack_ormtr_c_kernel<F: Float>(
    src: &[F],
    dst: &mut [F],
    n_u32: u32,
    m_pad_u32: u32,
    cn_pad_u32: u32,
) {
    let n = n_u32 as usize;
    let m_pad = m_pad_u32 as usize;
    let cn_pad = cn_pad_u32 as usize;
    let m_real = n - 1;
    let total = m_pad * cn_pad;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % m_pad;
        let c = idx / m_pad;
        dst[r + c * m_pad] = if r < m_real && c < n {
            src[(1 + r) + c * n]
        } else {
            F::new(0.0_f32)
        };
        idx += stride;
    }
}

/// Unpack `src[0..n-1, 0..n]` (`m_pad x cn_pad`) back into `dst[1..n, 0..n]` (`n x n`).
#[cube(launch_unchecked)]
fn unpack_ormtr_c_kernel<F: Float>(src: &[F], dst: &mut [F], n_u32: u32, m_pad_u32: u32) {
    let n = n_u32 as usize;
    let m_pad = m_pad_u32 as usize;
    let m_real = n - 1;
    let total = m_real * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % m_real;
        let c = idx / m_real;
        dst[(1 + r) + c * n] = src[r + c * m_pad];
        idx += stride;
    }
}

/// Compute all eigenvalues (and optionally orthonormal eigenvectors) of a real symmetric `n × n`
/// dense matrix `a` (`syevd`), solving `A V = V Λ` (equivalently `A = V diag(λ) Vᵀ` with
/// `Vᵀ V = I`).
///
/// Only the triangle selected by `uplo` (`Uplo::Lower` or `Uplo::Upper`) is read; the opposite
/// triangle is never referenced.
///
/// # Algorithm
/// 1. **Tridiagonal reduction (`sytrd`)**: GPU blocked Householder tridiagonalization (panel width
///    32) reduces `A = Q_T T Q_Tᵀ` using lower-triangle-only 2D tiled `symv` + panel dot products
///    and BLAS-3 lower-triangular rank-2k updates (`gemm_tri_submatrix`).
/// 2. **Tridiagonal eigensolve**: The `2n` tridiagonal scalars `(d, e)` are solved in `f64` via
///    implicit QL (`tql1`) when [`EigJob::ValuesOnly`] is requested or `n ≤ 32`, and via
///    bottom-up level-parallel Cuppen Divide-and-Conquer (`stedc`) with Gu–Eisenstat secular
///    equation solver and GPU-resident GEMM merging for large [`EigJob::ValuesAndVectors`]
///    problems.
/// 3. **Back-transformation (`ormtr`)**: When eigenvectors are requested, GPU two-level blocked
///    compact-WY Householder multiplication forms `V ← Q_T Z`.
///
/// # Parameters
/// - `client`: CubeCL compute client used to allocate buffers and launch GPU kernels.
/// - `job`: Whether to compute eigenvalues only ([`EigJob::ValuesOnly`]) or both eigenvalues and
///   orthonormal eigenvectors ([`EigJob::ValuesAndVectors`]).
/// - `uplo`: Which triangle of `a` stores the symmetric matrix (`Uplo::Lower` or `Uplo::Upper`).
/// - `a`: Real symmetric `n × n` column-major [`DenseMatrix`] on device (not modified).
///
/// # Returns
/// An [`EigenResult`] containing ascending eigenvalues (`λ₀ ≤ λ₁ ≤ … ≤ λₙ₋₁`) in `eigenvalues`
/// and, when `job == EigJob::ValuesAndVectors`, the `n × n` orthonormal eigenvector matrix `V`
/// in `eigenvectors` (`Vᵀ V = I`). Empty (`0 × 0`) and `1 × 1` matrices are handled directly.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`] if `a` is not square (`a.nrows() != a.ncols()`).
///
/// # References
/// - Cuppen, J. J. M. (1981). A divide and conquer method for the symmetric tridiagonal
///   eigenproblem. *Numerische Mathematik*, 36(2), 177–195.
/// - Gu, M., & Eisenstat, S. C. (1995). A divide-and-conquer algorithm for the symmetric
///   tridiagonal eigenproblem. *SIAM Journal on Matrix Analysis and Applications*, 16(1), 172–191.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §8.3–§8.5. Johns
///   Hopkins University Press.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `dsyevd`/`ssyevd`. SIAM.
pub fn syevd<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    job: EigJob,
    uplo: Uplo,
    a: &DenseMatrix<F>,
) -> Result<EigenResult<F>> {
    syevd_impl(client, job, uplo, a, None)
}

/// Shared Stage-2 (`sb2st`) + `stedc` + `ormsb` + `ormqr` tail for host-resident multi-core AVX2
/// `f32` symmetric eigensolvers (`n <= 512`). When `job == EigJob::ValuesAndVectors`, returns
/// eigenvectors with column stride `out_ld` (`>= n`).
#[allow(clippy::too_many_arguments)]
fn syevd_cpu_f32_finish<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    job: EigJob,
    band_host: &[f32],
    panels: &[crate::two_stage::CpuSy2sbPanel],
    n: usize,
    out_ld: usize,
    prof: bool,
    t_sy2sb: f64,
) -> Result<(Vec<f64>, Option<Vec<f32>>)> {
    let b = crate::two_stage::TWO_STAGE_BAND;
    let t_sb2st_0 = std::time::Instant::now();
    let (d_f64, e_f64, bt) =
        crate::two_stage::sb2st_cpu(band_host, n, b, job == EigJob::ValuesAndVectors);
    let t_sb2st = if prof {
        t_sb2st_0.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };

    match job {
        EigJob::ValuesOnly => {
            let (vals, _) = tridiag_ql(&d_f64, &e_f64, false);
            Ok((vals, None))
        }
        EigJob::ValuesAndVectors => {
            let t_stedc_0 = std::time::Instant::now();
            let pool = stedc_pool();
            let stedc_out = run_cuppen_tree::<F>(client, &d_f64, &e_f64, None, true, pool);
            let t_stedc = if prof {
                t_stedc_0.elapsed().as_secs_f64() * 1e3
            } else {
                0.0
            };

            let (vals, mut q_f32) = match stedc_out {
                SubtreeResult::HostF32 { d, q, .. } => (d, q),
                SubtreeResult::Host { d, q, .. } => {
                    (d, q.iter().map(|&v| v as f32).collect::<Vec<f32>>())
                }
                SubtreeResult::Device { d, q, .. } => {
                    let bytes = client
                        .read_one(q)
                        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
                    (d, f32::from_bytes(&bytes).to_vec())
                }
            };

            let t_ormsb_0 = std::time::Instant::now();
            let mut q_out = if out_ld > n {
                let mut q_pad = vec![0.0f32; out_ld * n];
                if let Some(ref back) = bt {
                    crate::two_stage::ormsb_cpu_f32_to_padded(
                        back, &q_f32, n, &mut q_pad, out_ld, n,
                    );
                } else {
                    for c in 0..n {
                        q_pad[c * out_ld..c * out_ld + n]
                            .copy_from_slice(&q_f32[c * n..(c + 1) * n]);
                    }
                }
                q_pad
            } else {
                if let Some(ref back) = bt {
                    crate::two_stage::ormsb_cpu_f32(back, &mut q_f32, n, n);
                }
                q_f32
            };
            let t_ormsb = if prof {
                t_ormsb_0.elapsed().as_secs_f64() * 1e3
            } else {
                0.0
            };

            let t_ormqr_0 = std::time::Instant::now();
            crate::two_stage::ormqr_cpu_f32(panels, &mut q_out, n, out_ld);
            if prof {
                let t_ormqr = t_ormqr_0.elapsed().as_secs_f64() * 1e3;
                let tot = t_sy2sb + t_sb2st + t_stedc + t_ormsb + t_ormqr;
                println!(
                    "[SPECTRAL_PROFILE] syevd_cpu_f32_host(n={n}): sum={tot:.3}ms | sy2sb={t_sy2sb:.3} sb2st={t_sb2st:.3} stedc={t_stedc:.3} ormsb={t_ormsb:.3} ormqr={t_ormqr:.3}",
                );
            }
            Ok((vals, Some(q_out)))
        }
    }
}

/// Host-resident multi-core AVX2 two-stage symmetric eigensolver (`f32`, `n <= 512`), reading
/// triangle `uplo` of `a_host_f32` (`ld_a x n`).
fn syevd_cpu_f32_host<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    job: EigJob,
    uplo: Uplo,
    a_host_f32: &[f32],
    ld_a: usize,
    n: usize,
    out_ld: usize,
) -> Result<(Vec<f64>, Option<Vec<f32>>)> {
    let prof = crate::two_stage::spectral_profile_on();
    let t_sy2sb_0 = std::time::Instant::now();
    let (band_host, panels) = crate::two_stage::sy2sb_cpu_f32(a_host_f32, ld_a, n, uplo);
    let t_sy2sb = if prof {
        t_sy2sb_0.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };
    syevd_cpu_f32_finish::<F>(client, job, &band_host, &panels, n, out_ld, prof, t_sy2sb)
}

/// Host-resident multi-core AVX2 two-stage symmetric eigensolver (`f32`, `n <= 512`) operating
/// in-place on an already-symmetrized `work` matrix (`ld x n`).
fn syevd_cpu_f32_host_in_place<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    job: EigJob,
    work: &mut [f32],
    n: usize,
    ld: usize,
    out_ld: usize,
) -> Result<(Vec<f64>, Option<Vec<f32>>)> {
    let prof = crate::two_stage::spectral_profile_on();
    let t_sy2sb_0 = std::time::Instant::now();
    let (band_host, panels) = crate::two_stage::sy2sb_cpu_f32_in_place(work, n, ld);
    let t_sy2sb = if prof {
        t_sy2sb_0.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };
    syevd_cpu_f32_finish::<F>(client, job, &band_host, &panels, n, out_ld, prof, t_sy2sb)
}

fn syevd_impl<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    job: EigJob,
    uplo: Uplo,
    a: &DenseMatrix<F>,
    deferred_potrf_check: Option<&CholeskyStatus>,
) -> Result<EigenResult<F>> {
    crate::context::require_float_support::<F>(client, "syevd")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "syevd requires a square matrix, got {}x{}",
            a.nrows(),
            a.ncols()
        )));
    }
    if n == 0 {
        if let Some(status) = deferred_potrf_check {
            status.check(client)?;
        }
        return Ok(EigenResult {
            eigenvalues: DeviceVec::zeros(client, 0),
            eigenvectors: match job {
                EigJob::ValuesOnly => None,
                EigJob::ValuesAndVectors => Some(DenseMatrix::zeros(client, 0, 0)),
            },
        });
    }
    if n == 1 {
        if let Some(status) = deferred_potrf_check {
            status.check(client)?;
        }
        let a_host = a.to_col_major_vec(client)?;
        let eigenvalues = DeviceVec::from_slice(client, &a_host[..1]);
        let eigenvectors = match job {
            EigJob::ValuesOnly => None,
            EigJob::ValuesAndVectors => Some(DenseMatrix::identity(client, 1)),
        };
        return Ok(EigenResult {
            eigenvalues,
            eigenvectors,
        });
    }

    let (vals_f64, eigenvectors) = if n >= crate::two_stage::SY2SB_MIN_N
        && n <= 512
        && is_low_cu_igpu(client)
        && core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>()
    {
        // Hybrid low-CU iGPU path for small-to-medium f32 symmetric eigensolvers (n <= 512):
        // Avoids 90+ slow Vulkan/WGSL command dispatches on 8-32 EU integrated GPUs by running
        // multi-core L1-packed AVX2 Stage-1 sy2sb, Stage-2 sb2st, Cuppen stedc, ormsb, and ormqr
        // in L2/L3 cache with a single 1 MB download and a single 1 MB upload.
        let prof = crate::two_stage::spectral_profile_on();
        if prof {
            let _ = crate::context::sync_device(client);
        }
        let t_all = std::time::Instant::now();
        let a_bytes = client
            .read_one(a.handle().clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        if let Some(status) = deferred_potrf_check {
            status.check(client)?;
        }
        let ld_a = a.ld();
        let a_host_f32 = f32::from_bytes(&a_bytes);
        let t_d2h = if prof {
            t_all.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };

        let ldq = padded_ld_f32(n);
        let (vals, q_opt) = syevd_cpu_f32_host::<F>(client, job, uplo, a_host_f32, ld_a, n, ldq)?;
        let t_h2d_0 = std::time::Instant::now();
        let pool = stedc_pool();
        let q_dev = q_opt.map(|q_f32| {
            let q_h = if ldq == n {
                client.create_from_slice(f32::as_bytes(&q_f32))
            } else {
                let compact = compact_padded_col_major_f32(&q_f32, n, ldq, pool);
                client.create_from_slice(f32::as_bytes(&compact))
            };
            DenseMatrix::from_raw_handle(q_h, n, n)
        });
        if prof {
            let _ = crate::context::sync_device(client);
            let t_h2d = t_h2d_0.elapsed().as_secs_f64() * 1e3;
            let tot = t_all.elapsed().as_secs_f64() * 1e3;
            println!(
                "[SPECTRAL_PROFILE] syevd_igpu_cpu(f32, n={n}): total={tot:.3}ms | d2h={t_d2h:.3} h2d={t_h2d:.3}",
            );
        }
        (vals, q_dev)
    } else if n >= crate::two_stage::SY2SB_MIN_N {
        let prof = crate::two_stage::spectral_profile_on();
        if prof {
            let _ = crate::context::sync_device(client);
        }
        let t_sy2sb_0 = std::time::Instant::now();
        // Two-stage BLAS-3 symmetric tridiagonalization:
        // Stage 1 (GPU BLAS-3): A -> lower band B of half-bandwidth b = 32.
        let out = crate::two_stage::sy2sb_gpu(client, uplo, a)?;
        if let Some(status) = deferred_potrf_check {
            status.check(client)?;
        }
        let t_sy2sb = if prof {
            let _ = crate::context::sync_device(client);
            t_sy2sb_0.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };
        // Stage 2 (CPU pipelined AVX2 bulge-chasing): B -> tridiagonal (d, e).
        let t_d2h_0 = std::time::Instant::now();
        let band_host = out.band_dev.to_vec(client)?;
        let t_d2h = if prof {
            t_d2h_0.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };
        let b = crate::two_stage::TWO_STAGE_BAND;
        let m_sub = n - b;
        let k_orm = if m_sub.is_multiple_of(4) && n.is_multiple_of(4) {
            m_sub
        } else {
            out.n_ref
        };
        // Overlap GPU Stage-1 `ormqr` panel prep (`extract_y` + `syrk` + `larft`) with CPU Stage-2
        // bulge-chasing and `stedc` so the GPU is never idle while the CPU computes `(d, e, Q)`.
        let t_prep_0 = std::time::Instant::now();
        let prepared_ormqr = if job == EigJob::ValuesAndVectors && k_orm > 0 {
            let work_buf = RawBuf::new(out.work.handle(), out.work.len());
            let tau_buf = RawBuf::new(out.tau_dev.handle(), k_orm);
            let p = prepare_ormqr_wide_panels::<F>(
                client,
                m_sub,
                k_orm,
                n,
                work_buf,
                b,
                out.ld_work,
                tau_buf,
            );
            if p.is_some() {
                let _ = client.flush();
            }
            p
        } else {
            None
        };
        let t_prep = if prof {
            let _ = crate::context::sync_device(client);
            t_prep_0.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };
        let t_sb2st_0 = std::time::Instant::now();
        let (d_f64, e_f64, bt) =
            crate::two_stage::sb2st_cpu(&band_host, n, b, job == EigJob::ValuesAndVectors);
        let t_sb2st = if prof {
            t_sb2st_0.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };
        match job {
            EigJob::ValuesOnly => {
                let (vals, _) = tridiag_ql(&d_f64, &e_f64, false);
                (vals, None)
            }
            EigJob::ValuesAndVectors => {
                let will_use_gpu_stedc = n / 2 >= stedc_gpu_gemm_threshold(client);
                let uploaded_bt = if will_use_gpu_stedc {
                    bt.as_ref().map(|back| {
                        let up = crate::two_stage::upload_band_back_transform::<F>(client, back);
                        let _ = client.flush();
                        up
                    })
                } else {
                    None
                };
                let t_stedc_0 = std::time::Instant::now();
                let pool = stedc_pool();
                let stedc_out = run_cuppen_tree::<F>(client, &d_f64, &e_f64, None, true, pool);
                let t_stedc = if prof {
                    if matches!(stedc_out, SubtreeResult::Device { .. }) {
                        let _ = crate::context::sync_device(client);
                    }
                    t_stedc_0.elapsed().as_secs_f64() * 1e3
                } else {
                    0.0
                };
                // Stage 2 back-transform: Q <- Q_2 * Q. When `stedc` completed on host, apply
                // AVX2 CPU `ormsb` directly on L3-resident `Q` and upload ONCE to device!
                let t_ormsb_0 = std::time::Instant::now();
                let (vals, q_dev) = match stedc_out {
                    SubtreeResult::HostF32 { d, mut q, .. } => {
                        if let Some(ref back) = bt {
                            crate::two_stage::ormsb_cpu_f32(back, &mut q, n, n);
                        }
                        let q_h = client.create_from_slice(f32::as_bytes(&q));
                        (d, DenseMatrix::from_raw_handle(q_h, n, n))
                    }
                    SubtreeResult::Host { d, mut q, .. } => {
                        if core::mem::size_of::<F>() == 4 {
                            let mut q_f32: Vec<f32> = q.iter().map(|&v| v as f32).collect();
                            if let Some(ref back) = bt {
                                crate::two_stage::ormsb_cpu_f32(back, &mut q_f32, n, n);
                            }
                            let q_h = client.create_from_slice(f32::as_bytes(&q_f32));
                            (d, DenseMatrix::from_raw_handle(q_h, n, n))
                        } else {
                            if let Some(ref back) = bt {
                                crate::two_stage::ormsb_cpu_f64(back, &mut q, n, n);
                            }
                            let q_h = upload_f64_as_handle::<F>(client, &q, Some(pool));
                            (d, DenseMatrix::from_raw_handle(q_h, n, n))
                        }
                    }
                    SubtreeResult::Device { d, q, .. } => {
                        let q_dev = DenseMatrix::from_raw_handle(q, n, n);
                        if let Some(ref uploaded) = uploaded_bt {
                            crate::two_stage::ormsb_uploaded_gpu::<F>(
                                client,
                                uploaded,
                                q_dev.raw_buf(),
                                n,
                                n,
                            );
                        } else if let Some(ref back) = bt {
                            let up =
                                crate::two_stage::upload_band_back_transform::<F>(client, back);
                            crate::two_stage::ormsb_uploaded_gpu::<F>(
                                client,
                                &up,
                                q_dev.raw_buf(),
                                n,
                                n,
                            );
                        }
                        (d, q_dev)
                    }
                };
                let t_ormsb = if prof {
                    let _ = crate::context::sync_device(client);
                    t_ormsb_0.elapsed().as_secs_f64() * 1e3
                } else {
                    0.0
                };
                // Stage 1 back-transform: Q[b..n, :] <- Q_1 * Q[b..n, :] (4-aligned wide ormqr).
                let t_ormqr_0 = std::time::Instant::now();
                if let Some(ref prep) = prepared_ormqr {
                    prep.apply(client, Transpose::NoTrans, q_dev.raw_buf(), b, n, n);
                } else if k_orm > 0 {
                    let work_buf = RawBuf::new(out.work.handle(), out.work.len());
                    let tau_buf = RawBuf::new(out.tau_dev.handle(), k_orm);
                    ormqr_submatrix::<F>(
                        client,
                        Transpose::NoTrans,
                        m_sub,
                        k_orm,
                        n,
                        work_buf,
                        b,
                        out.ld_work,
                        tau_buf,
                        q_dev.raw_buf(),
                        b,
                        n,
                    );
                }
                if prof {
                    let _ = crate::context::sync_device(client);
                    let t_ormqr = t_ormqr_0.elapsed().as_secs_f64() * 1e3;
                    let tot = t_sy2sb + t_d2h + t_prep + t_sb2st + t_stedc + t_ormsb + t_ormqr;
                    let prec = if core::mem::size_of::<F>() == 4 {
                        "f32"
                    } else {
                        "f64"
                    };
                    println!(
                        "[SPECTRAL_PROFILE] syevd({prec}, n={n}, prep={}): sum={tot:.3}ms | sy2sb={t_sy2sb:.3} d2h={t_d2h:.3} ormqr_prep={t_prep:.3} sb2st={t_sb2st:.3} stedc={t_stedc:.3} ormsb={t_ormsb:.3} ormqr_apply={t_ormqr:.3}",
                        prepared_ormqr.is_some(),
                    );
                }
                (vals, Some(q_dev))
            }
        }
    } else {
        // Small-n single-stage path (single-CTA L2-resident `sytrd_l2_kernel`).
        let (work, ld_work, de_dev, tau_dev) = sytrd_gpu(client, uplo, a)?;
        if let Some(status) = deferred_potrf_check {
            status.check(client)?;
        }

        let de_host_f = de_dev.to_vec(client)?;
        let d_f64: Vec<f64> = de_host_f[..n]
            .iter()
            .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap())
            .collect();
        let e_f64: Vec<f64> = de_host_f[n..2 * n - 1]
            .iter()
            .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap())
            .collect();

        match job {
            EigJob::ValuesOnly => {
                let (vals, _) = tridiag_ql(&d_f64, &e_f64, false);
                (vals, None)
            }
            EigJob::ValuesAndVectors => {
                let (vals, q_dev) = tridiag_stedc_gpu::<F>(client, &d_f64, &e_f64);

                let work_buf = RawBuf::new(work.handle(), work.len());
                let m_pad = (n - 1).next_multiple_of(4);
                let cn_pad = n.next_multiple_of(4);
                let use_padded_ormtr = core::mem::size_of::<F>() == 4 && n >= 64 && ld_work > m_pad;
                if use_padded_ormtr {
                    let k_ormtr = if m_pad <= n { m_pad } else { n - 1 };
                    let q_pad = DeviceVec::<F>::uninit(client, m_pad * cn_pad);
                    let (gp, dp) = launch_config_1d(m_pad * cn_pad);
                    unsafe {
                        pack_ormtr_c_kernel::launch_unchecked::<F>(
                            client,
                            gp,
                            dp,
                            q_dev.as_array_arg(),
                            q_pad.as_array_arg(),
                            n as u32,
                            m_pad as u32,
                            cn_pad as u32,
                        );
                    }
                    let tau_buf = RawBuf::new(tau_dev.handle(), k_ormtr);
                    let q_pad_buf = RawBuf::new(q_pad.handle(), q_pad.len());
                    ormqr_submatrix::<F>(
                        client,
                        Transpose::NoTrans,
                        m_pad,
                        k_ormtr,
                        cn_pad,
                        work_buf,
                        1,
                        ld_work,
                        tau_buf,
                        q_pad_buf,
                        0,
                        m_pad,
                    );
                    let (gu, du) = launch_config_1d((n - 1) * n);
                    unsafe {
                        unpack_ormtr_c_kernel::launch_unchecked::<F>(
                            client,
                            gu,
                            du,
                            q_pad.as_array_arg(),
                            q_dev.as_array_arg(),
                            n as u32,
                            m_pad as u32,
                        );
                    }
                } else {
                    let tau_buf = RawBuf::new(tau_dev.handle(), n - 1);
                    ormqr_submatrix::<F>(
                        client,
                        Transpose::NoTrans,
                        n - 1,
                        n - 1,
                        n,
                        work_buf,
                        1,
                        ld_work,
                        tau_buf,
                        q_dev.raw_buf(),
                        1,
                        n,
                    );
                }
                (vals, Some(q_dev))
            }
        }
    };

    let vals_f: Vec<F> = vals_f64
        .iter()
        .map(|&v| num_traits::NumCast::from(v).unwrap())
        .collect();
    let eigenvalues = DeviceVec::from_slice(client, &vals_f);

    Ok(EigenResult {
        eigenvalues,
        eigenvectors,
    })
}

/// Problem form for the generalized symmetric-definite eigensolver [`sygvd`]
/// (matching LAPACK `ITYPE` and cuSOLVER `CUSOLVER_EIG_TYPE_*`).
///
/// Specifies how symmetric `A` and symmetric positive-definite `B` enter the generalized
/// eigenproblem and determines the resulting eigenvector orthonormality relation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GenEigType {
    /// Standard generalized pencil `A X = B X Λ` with `B`-orthonormal eigenvectors
    /// (`Xᵀ B X = I`), matching `ITYPE = 1`. Standard form for structural vibration / modal
    /// analysis (`K φ = ω² M φ`), finite-element buckling, and generalized Rayleigh quotients.
    AxEqLambdaBx,
    /// Product pencil `A B X = X Λ` with `B`-orthonormal eigenvectors (`Xᵀ B X = I`),
    /// matching `ITYPE = 2`.
    AbxEqLambdaX,
    /// Reverse product pencil `B A X = X Λ` with `B⁻¹`-orthonormal eigenvectors
    /// (`Xᵀ B⁻¹ X = I`), matching `ITYPE = 3`.
    BaxEqLambdaX,
}

/// Extract triangle `uplo` of `src` (`n x n`, leading dimension `ld_src`) into dense `n x n`
/// column-major `dst` (`ld_dst = n`), zeroing the strict opposite triangle.
#[cube(launch_unchecked)]
fn copy_triangle_zero_other_kernel<F: Float>(
    src: &[F],
    dst: &mut [F],
    n_u32: u32,
    ld_src_u32: u32,
    #[comptime] is_lower: bool,
) {
    let n = n_u32 as usize;
    let ld_src = ld_src_u32 as usize;
    let total = n * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % n;
        let c = idx / n;
        let keep = if comptime!(is_lower) { r >= c } else { r <= c };
        dst[r + c * n] = if keep {
            src[r + c * ld_src]
        } else {
            F::new(0.0_f32)
        };
        idx += stride;
    }
}

/// Symmetrize `mat` (`n x n`, `ld = n`) into `dst` (`n x n`, `ld = n`) as `0.5 * (mat + mat^T)` so
/// tiny floating-point asymmetry after two-sided triangular reduction does not bias `syevd`.
#[cube(launch_unchecked)]
fn symmetrize_average_kernel<F: Float>(src: &[F], dst: &mut [F], n_u32: u32) {
    let n = n_u32 as usize;
    let total = n * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let half = F::new(0.5_f32);
    while idx < total {
        let r = idx % n;
        let c = idx / n;
        dst[r + c * n] = half * (src[r + c * n] + src[c + r * n]);
        idx += stride;
    }
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct F32x8Align([f32; 8]);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn potrf_right_trsm_16rows_avx2(
    l_ptr: *mut f32,
    ld: usize,
    r_base: usize,
    k: usize,
    jb: usize,
    l11_rm: &[f32],
    inv_diag: &[f32],
    l21_t_ptr: *mut f32,
    r0: usize,
) {
    use core::arch::x86_64::*;
    let mut tmp0 = [F32x8Align([0.0f32; 8]); 64];
    let mut tmp1 = [F32x8Align([0.0f32; 8]); 64];
    for j in 0..jb {
        unsafe {
            let dst = l_ptr.add(r_base + (k + j) * ld);
            let mut a0 = _mm256_loadu_ps(dst);
            let mut a1 = _mm256_loadu_ps(dst.add(8));
            let row_off = j * jb;
            for p in 0..j {
                let ljp = _mm256_broadcast_ss(&*l11_rm.as_ptr().add(row_off + p));
                a0 = _mm256_fnmadd_ps(ljp, _mm256_load_ps(tmp0[p].0.as_ptr()), a0);
                a1 = _mm256_fnmadd_ps(ljp, _mm256_load_ps(tmp1[p].0.as_ptr()), a1);
            }
            let inv = _mm256_broadcast_ss(&*inv_diag.as_ptr().add(j));
            a0 = _mm256_mul_ps(a0, inv);
            a1 = _mm256_mul_ps(a1, inv);
            _mm256_storeu_ps(dst, a0);
            _mm256_storeu_ps(dst.add(8), a1);
            _mm256_store_ps(tmp0[j].0.as_mut_ptr(), a0);
            _mm256_store_ps(tmp1[j].0.as_mut_ptr(), a1);
        }
    }
    for dr in 0..8 {
        unsafe {
            let col_dst = l21_t_ptr.add((r0 + dr) * jb);
            for j in 0..jb {
                *col_dst.add(j) = tmp0[j].0[dr];
            }
        }
    }
    for dr in 0..8 {
        unsafe {
            let col_dst = l21_t_ptr.add((r0 + 8 + dr) * jb);
            for j in 0..jb {
                *col_dst.add(j) = tmp1[j].0[dr];
            }
        }
    }
}

/// Blocked multi-core AVX2 in-place lower Cholesky factorization `B = L L^T` (`f32`, column-major,
/// `n x n`, `ld >= n`), zeroing the strict upper triangle on exit.
fn potrf_lower_cpu_f32(l: &mut [f32], n: usize, ld: usize, pool: &StedcPool) -> Result<()> {
    const NB: usize = 64;
    let mut l21_t = vec![0.0f32; NB * n];
    let mut p_f64 = [0.0f64; NB * NB];
    let mut l11_rm = [0.0f32; NB * NB];
    let mut inv_diag = [0.0f32; NB];
    let use_avx2 = has_avx2_fma();

    let mut k = 0usize;
    while k < n {
        let jb = (n - k).min(NB);

        // 1. Panel Cholesky on L[k..k+jb, k..k+jb] in contiguous stack buffer (`f64` accuracy).
        for j in 0..jb {
            let col_off = (k + j) * ld + k;
            for i in j..jb {
                p_f64[i + j * jb] = l[col_off + i] as f64;
            }
        }
        for j in 0..jb {
            let mut sum = p_f64[j + j * jb];
            for p in 0..j {
                let v = p_f64[j + p * jb];
                sum -= v * v;
            }
            if sum <= 0.0 || sum.is_nan() {
                return Err(LibreSparseError::NotPositiveDefinite { pivot: k + j + 1 });
            }
            let diag = sum.sqrt();
            let inv_d = 1.0 / diag;
            p_f64[j + j * jb] = diag;
            inv_diag[j] = inv_d as f32;
            l11_rm[j * jb + j] = diag as f32;
            for p in 0..j {
                l11_rm[j * jb + p] = p_f64[j + p * jb] as f32;
            }
            for i in (j + 1)..jb {
                let mut s = p_f64[i + j * jb];
                for p in 0..j {
                    s -= p_f64[i + p * jb] * p_f64[j + p * jb];
                }
                p_f64[i + j * jb] = s * inv_d;
            }
        }
        for j in 0..jb {
            let col_off = (k + j) * ld + k;
            for i in j..jb {
                l[col_off + i] = p_f64[i + j * jb] as f32;
            }
        }

        let next_k = k + jb;
        if next_k < n {
            let m_rem = n - next_k;
            // 2. Parallel AVX2 row-strip right TRSM: L21 <- L21 * L11^{-T}, fused with l21_t pack.
            let l_ptr = l.as_mut_ptr() as usize;
            let l21_t_ptr = l21_t.as_mut_ptr() as usize;
            let l11_ref = &l11_rm[..jb * jb];
            let inv_ref = &inv_diag[..jb];
            let do_rows = |r_start: usize, r_end: usize| {
                let lp = l_ptr as *mut f32;
                let tp = l21_t_ptr as *mut f32;
                let mut r0 = r_start;
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    while r0 + 16 <= r_end {
                        // SAFETY: distinct row strips `[r_start..r_end]` own disjoint rows of
                        // `L[next_k.., k..k+jb]` and disjoint columns of `l21_t`.
                        unsafe {
                            potrf_right_trsm_16rows_avx2(
                                lp,
                                ld,
                                next_k + r0,
                                k,
                                jb,
                                l11_ref,
                                inv_ref,
                                tp,
                                r0,
                            );
                        }
                        r0 += 16;
                    }
                }
                let _ = use_avx2;
                for r in r0..r_end {
                    let mut row_tmp = [0.0f32; NB];
                    for j in 0..jb {
                        let mut sum = unsafe { *lp.add(next_k + r + (k + j) * ld) };
                        let row_off = j * jb;
                        for p in 0..j {
                            sum -= l11_ref[row_off + p] * row_tmp[p];
                        }
                        let val = sum * inv_ref[j];
                        row_tmp[j] = val;
                        unsafe {
                            *lp.add(next_k + r + (k + j) * ld) = val;
                            *tp.add(r * jb + j) = val;
                        }
                    }
                }
            };
            if pool.n_workers > 1 && m_rem >= 64 {
                let rows_per = m_rem.div_ceil(pool.n_workers).next_multiple_of(16).max(16);
                let tasks = m_rem.div_ceil(rows_per);
                pool.parallel_for(tasks, |ti| {
                    let r_start = ti * rows_per;
                    let r_end = (r_start + rows_per).min(m_rem);
                    do_rows(r_start, r_end);
                });
            } else {
                do_rows(0, m_rem);
            }

            // 3. Trailing lower-triangle SYRK: L22 <- L22 - L21 * L21^T.
            let (l_left, l_right) = l.split_at_mut(next_k * ld);
            gemm_cpu_f32_lower(
                m_rem,
                jb,
                -1.0,
                &l_left[next_k + k * ld..],
                ld,
                &l21_t[..jb * m_rem],
                jb,
                1.0,
                &mut l_right[next_k..],
                ld,
                Some(pool),
            );
        }

        k = next_k;
    }

    // Zero strict upper triangle so `l` can be multiplied directly as a dense factor (`ITYPE = 2, 3`).
    for c in 1..n {
        l[c * ld..c * ld + c].fill(0.0);
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn trsm_diag_notrans_16cols_avx2(
    l11_rm: &[f32],
    inv_diag: &[f32],
    jb: usize,
    b_ptr: *mut f32,
    ld_b: usize,
    k: usize,
    bt_ptr: *mut f32,
    j0: usize,
) {
    use core::arch::x86_64::*;
    let mut b0 = [F32x8Align([0.0f32; 8]); 64];
    let mut b1 = [F32x8Align([0.0f32; 8]); 64];
    for lane in 0..8 {
        unsafe {
            let col0 = b_ptr.add((j0 + lane) * ld_b + k);
            let col1 = b_ptr.add((j0 + 8 + lane) * ld_b + k);
            for i in 0..jb {
                b0[i].0[lane] = *col0.add(i);
                b1[i].0[lane] = *col1.add(i);
            }
        }
    }
    for i in 0..jb {
        unsafe {
            let mut s0 = _mm256_load_ps(b0[i].0.as_ptr());
            let mut s1 = _mm256_load_ps(b1[i].0.as_ptr());
            let row_off = i * jb;
            for p in 0..i {
                let lip = _mm256_broadcast_ss(&*l11_rm.as_ptr().add(row_off + p));
                s0 = _mm256_fnmadd_ps(lip, _mm256_load_ps(b0[p].0.as_ptr()), s0);
                s1 = _mm256_fnmadd_ps(lip, _mm256_load_ps(b1[p].0.as_ptr()), s1);
            }
            let inv = _mm256_broadcast_ss(&*inv_diag.as_ptr().add(i));
            _mm256_store_ps(b0[i].0.as_mut_ptr(), _mm256_mul_ps(s0, inv));
            _mm256_store_ps(b1[i].0.as_mut_ptr(), _mm256_mul_ps(s1, inv));
        }
    }
    for lane in 0..8 {
        unsafe {
            let col0 = b_ptr.add((j0 + lane) * ld_b + k);
            let col1 = b_ptr.add((j0 + 8 + lane) * ld_b + k);
            let bt0 = bt_ptr.add((j0 + lane) * jb);
            let bt1 = bt_ptr.add((j0 + 8 + lane) * jb);
            for i in 0..jb {
                let v0 = b0[i].0[lane];
                let v1 = b1[i].0[lane];
                *col0.add(i) = v0;
                *bt0.add(i) = v0;
                *col1.add(i) = v1;
                *bt1.add(i) = v1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn trsm_diag_trans_16cols_avx2(
    l11_trm: &[f32],
    inv_diag: &[f32],
    jb: usize,
    b_ptr: *mut f32,
    ld_b: usize,
    k: usize,
    bb_ptr: *mut f32,
    j0: usize,
) {
    use core::arch::x86_64::*;
    let mut b0 = [F32x8Align([0.0f32; 8]); 64];
    let mut b1 = [F32x8Align([0.0f32; 8]); 64];
    for lane in 0..8 {
        unsafe {
            let col0 = b_ptr.add((j0 + lane) * ld_b + k);
            let col1 = b_ptr.add((j0 + 8 + lane) * ld_b + k);
            for i in 0..jb {
                b0[i].0[lane] = *col0.add(i);
                b1[i].0[lane] = *col1.add(i);
            }
        }
    }
    for i in (0..jb).rev() {
        unsafe {
            let mut s0 = _mm256_load_ps(b0[i].0.as_ptr());
            let mut s1 = _mm256_load_ps(b1[i].0.as_ptr());
            let row_off = i * jb;
            for p in (i + 1)..jb {
                let lpi = _mm256_broadcast_ss(&*l11_trm.as_ptr().add(row_off + p));
                s0 = _mm256_fnmadd_ps(lpi, _mm256_load_ps(b0[p].0.as_ptr()), s0);
                s1 = _mm256_fnmadd_ps(lpi, _mm256_load_ps(b1[p].0.as_ptr()), s1);
            }
            let inv = _mm256_broadcast_ss(&*inv_diag.as_ptr().add(i));
            _mm256_store_ps(b0[i].0.as_mut_ptr(), _mm256_mul_ps(s0, inv));
            _mm256_store_ps(b1[i].0.as_mut_ptr(), _mm256_mul_ps(s1, inv));
        }
    }
    for lane in 0..8 {
        unsafe {
            let col0 = b_ptr.add((j0 + lane) * ld_b + k);
            let col1 = b_ptr.add((j0 + 8 + lane) * ld_b + k);
            let bb0 = bb_ptr.add((j0 + lane) * jb);
            let bb1 = bb_ptr.add((j0 + 8 + lane) * jb);
            for i in 0..jb {
                let v0 = b0[i].0[lane];
                let v1 = b1[i].0[lane];
                *col0.add(i) = v0;
                *bb0.add(i) = v0;
                *col1.add(i) = v1;
                *bb1.add(i) = v1;
            }
        }
    }
}

/// Blocked multi-core AVX2 in-place triangular solve `L X = B` (`Side::Left`, `Uplo::Lower`,
/// `Transpose::NoTrans`, `f32`, column-major `n x n`, `ld_l >= n`, `ld_b >= n`).
fn trsm_left_lower_notrans_cpu_f32(
    l: &[f32],
    ld_l: usize,
    b: &mut [f32],
    ld_b: usize,
    n: usize,
    pool: &StedcPool,
) {
    const NB: usize = 64;
    let mut b_top = vec![0.0f32; NB * n];
    let mut l11_rm = [0.0f32; NB * NB];
    let mut inv_diag = [0.0f32; NB];
    let use_avx2 = has_avx2_fma();

    let mut k = 0usize;
    while k < n {
        let jb = (n - k).min(NB);
        for i in 0..jb {
            let row_off = i * jb;
            for p in 0..=i {
                l11_rm[row_off + p] = l[(k + i) + (k + p) * ld_l];
            }
            inv_diag[i] = 1.0 / l11_rm[row_off + i];
        }

        // Solve diagonal block L[k..k+jb, k..k+jb] * B[k..k+jb, :] = B[k..k+jb, :] and pack b_top.
        let b_ptr = b.as_mut_ptr() as usize;
        let bt_ptr = b_top.as_mut_ptr() as usize;
        let l11_ref = &l11_rm[..jb * jb];
        let inv_ref = &inv_diag[..jb];
        let cols_per = n.div_ceil(pool.n_workers).next_multiple_of(16).max(16);
        let tasks = n.div_ceil(cols_per);
        pool.parallel_for(tasks, |ti| {
            let c0 = ti * cols_per;
            let c1 = (c0 + cols_per).min(n);
            let bp = b_ptr as *mut f32;
            let btp = bt_ptr as *mut f32;
            let mut j = c0;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                while j + 16 <= c1 {
                    // SAFETY: distinct column slabs `[c0..c1]` across tasks `ti`.
                    unsafe {
                        trsm_diag_notrans_16cols_avx2(l11_ref, inv_ref, jb, bp, ld_b, k, btp, j);
                    }
                    j += 16;
                }
            }
            let _ = use_avx2;
            while j < c1 {
                unsafe {
                    let b_col = bp.add(j * ld_b + k);
                    let bt_col = btp.add(j * jb);
                    for i in 0..jb {
                        let mut sum = *b_col.add(i);
                        let row_off = i * jb;
                        for p in 0..i {
                            sum -= l11_ref[row_off + p] * *bt_col.add(p);
                        }
                        let val = sum * inv_ref[i];
                        *b_col.add(i) = val;
                        *bt_col.add(i) = val;
                    }
                }
                j += 1;
            }
        });

        let next_k = k + jb;
        if next_k < n {
            let m_rem = n - next_k;
            gemm_cpu_f32(
                Transpose::NoTrans,
                Transpose::NoTrans,
                m_rem,
                n,
                jb,
                -1.0,
                &l[next_k + k * ld_l..],
                ld_l,
                &b_top[..jb * n],
                jb,
                1.0,
                &mut b[next_k..],
                ld_b,
                Some(pool),
            );
        }
        k = next_k;
    }
}

/// Blocked multi-core AVX2 in-place triangular solve `L^T X = B` (`Side::Left`, `Uplo::Lower`,
/// `Transpose::Trans`, `f32`, column-major `n x n`, `ld_l >= n`, `ld_b >= n`).
fn trsm_left_lower_trans_cpu_f32(
    l: &[f32],
    ld_l: usize,
    b: &mut [f32],
    ld_b: usize,
    n: usize,
    pool: &StedcPool,
) {
    const NB: usize = 64;
    let mut b_bot = vec![0.0f32; NB * n];
    let mut lt_panel = vec![0.0f32; n * NB];
    let mut l11_trm = [0.0f32; NB * NB];
    let mut inv_diag = [0.0f32; NB];
    let use_avx2 = has_avx2_fma();

    let mut k = n;
    while k > 0 {
        let jb = k.min(NB);
        k -= jb;

        for i in 0..jb {
            let col_off = (k + i) * ld_l + k;
            let row_off = i * jb;
            l11_trm[row_off + i..row_off + jb].copy_from_slice(&l[col_off + i..col_off + jb]);
            inv_diag[i] = 1.0 / l11_trm[row_off + i];
        }

        // Solve diagonal block L[k..k+jb, k..k+jb]^T * B[k..k+jb, :] = B[k..k+jb, :] and pack b_bot.
        let b_ptr = b.as_mut_ptr() as usize;
        let bb_ptr = b_bot.as_mut_ptr() as usize;
        let l11_ref = &l11_trm[..jb * jb];
        let inv_ref = &inv_diag[..jb];
        let cols_per = n.div_ceil(pool.n_workers).next_multiple_of(16).max(16);
        let tasks = n.div_ceil(cols_per);
        pool.parallel_for(tasks, |ti| {
            let c0 = ti * cols_per;
            let c1 = (c0 + cols_per).min(n);
            let bp = b_ptr as *mut f32;
            let bbp = bb_ptr as *mut f32;
            let mut j = c0;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                while j + 16 <= c1 {
                    // SAFETY: distinct column slabs `[c0..c1]` across tasks `ti`.
                    unsafe {
                        trsm_diag_trans_16cols_avx2(l11_ref, inv_ref, jb, bp, ld_b, k, bbp, j);
                    }
                    j += 16;
                }
            }
            let _ = use_avx2;
            while j < c1 {
                unsafe {
                    let b_col = bp.add(j * ld_b + k);
                    let bb_col = bbp.add(j * jb);
                    for i in (0..jb).rev() {
                        let mut sum = *b_col.add(i);
                        let row_off = i * jb;
                        for p in (i + 1)..jb {
                            sum -= l11_ref[row_off + p] * *bb_col.add(p);
                        }
                        let val = sum * inv_ref[i];
                        *b_col.add(i) = val;
                        *bb_col.add(i) = val;
                    }
                }
                j += 1;
            }
        });

        if k > 0 {
            // Parallel blocked transpose of L[k..k+jb, 0..k] (jb x k) into contiguous lt_panel (k x jb).
            transpose_cpu_f32(&l[k..], ld_l, &mut lt_panel[..k * jb], k, jb, k, Some(pool));
            gemm_cpu_f32(
                Transpose::NoTrans,
                Transpose::NoTrans,
                k,
                n,
                jb,
                -1.0,
                &lt_panel[..k * jb],
                k,
                &b_bot[..jb * n],
                jb,
                1.0,
                b,
                ld_b,
                Some(pool),
            );
        }
    }
}

/// Generalized symmetric-definite eigensolver (`sygvd`): computes all eigenvalues and optionally
/// eigenvectors of a real symmetric-definite generalized eigenproblem involving symmetric `A` and
/// symmetric positive-definite `B`:
///
/// - [`GenEigType::AxEqLambdaBx`]: `A X = B X Λ`, normalized so `Xᵀ B X = I` (`ITYPE = 1`).
/// - [`GenEigType::AbxEqLambdaX`]: `A B X = X Λ`, normalized so `Xᵀ B X = I` (`ITYPE = 2`).
/// - [`GenEigType::BaxEqLambdaX`]: `B A X = X Λ`, normalized so `Xᵀ B⁻¹ X = I` (`ITYPE = 3`).
///
/// Reads only the triangle specified by `uplo` (`Uplo::Lower` or `Uplo::Upper`) of both `a` and
/// `b`.
///
/// # Algorithm
/// 1. **Cholesky factorization (`potrf_uplo`)**: Factorizes `B = L Lᵀ` (`Uplo::Lower`) or
///    `B = Uᵀ U` (`Uplo::Upper`) on GPU.
/// 2. **Reduction to standard symmetric form**: Transforms the pencil to an equivalent standard
///    symmetric problem `C Y = Y Λ` via GPU BLAS-3 triangular solves (`trsm`) or masked triangular
///    `gemm`, followed by exact symmetrization `C ← ½ (C + Cᵀ)`.
/// 3. **Standard eigensolve**: Solves `C Y = Y Λ` via [`syevd`].
/// 4. **Back-transformation**: Recovers `X` on GPU (`X = L⁻ᵀ Y` or `X = U⁻¹ Y` via `trsm` for
///    `ITYPE = 1, 2`; `X = L Y` or `X = Uᵀ Y` via `gemm` for `ITYPE = 3`).
///
/// # Parameters
/// - `client`: CubeCL compute client used to allocate buffers and launch GPU kernels.
/// - `itype`: Generalized eigenproblem formulation ([`GenEigType`]).
/// - `job`: Whether to compute eigenvalues only ([`EigJob::ValuesOnly`]) or both eigenvalues and
///   eigenvectors ([`EigJob::ValuesAndVectors`]).
/// - `uplo`: Which triangle of `a` and `b` holds the symmetric data (`Uplo::Lower` or
///   `Uplo::Upper`).
/// - `a`: Real symmetric `n × n` column-major [`DenseMatrix`] on device (not modified).
/// - `b`: Real symmetric positive-definite `n × n` column-major [`DenseMatrix`] on device (not
///   modified).
///
/// # Returns
/// An [`EigenResult`] with eigenvalues in ascending algebraic order (`λ₀ ≤ λ₁ ≤ … ≤ λₙ₋₁`) and,
/// when `job == EigJob::ValuesAndVectors`, the `n × n` generalized eigenvector matrix `X`
/// normalized according to `itype`.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`] if `a` is not square.
/// - [`LibreSparseError::DimensionMismatch`] if `b` does not have the same `n × n` dimensions as
///   `a`.
/// - [`LibreSparseError::NotPositiveDefinite`] if `b` is not symmetric positive definite during
///   Cholesky factorization (or if `b[0, 0] ≤ 0` or `NaN` for `n = 1`).
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §8.7.1. Johns
///   Hopkins University Press.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `dsygvd`/`ssygvd`. SIAM.
pub fn sygvd<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    itype: GenEigType,
    job: EigJob,
    uplo: Uplo,
    a: &DenseMatrix<F>,
    b: &DenseMatrix<F>,
) -> Result<EigenResult<F>> {
    crate::context::require_float_support::<F>(client, "sygvd")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "sygvd requires square matrix A, got {}x{}",
            a.nrows(),
            a.ncols()
        )));
    }
    if b.nrows() != n || b.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "sygvd: matrix B must match square matrix A dimensions",
            expected: n,
            actual: if b.nrows() != n { b.nrows() } else { b.ncols() },
        });
    }
    if n == 0 {
        return Ok(EigenResult {
            eigenvalues: DeviceVec::zeros(client, 0),
            eigenvectors: match job {
                EigJob::ValuesOnly => None,
                EigJob::ValuesAndVectors => Some(DenseMatrix::zeros(client, 0, 0)),
            },
        });
    }
    if n == 1 {
        let a_host = a.to_col_major_vec(client)?;
        let b_host = b.to_col_major_vec(client)?;
        let a0 = num_traits::ToPrimitive::to_f64(&a_host[0]).unwrap();
        let b0 = num_traits::ToPrimitive::to_f64(&b_host[0]).unwrap();
        if b0 <= 0.0 || b0.is_nan() {
            return Err(LibreSparseError::NotPositiveDefinite { pivot: 1 });
        }
        let sqrt_b = b0.sqrt();
        let (lam, x0) = match itype {
            GenEigType::AxEqLambdaBx => (a0 / b0, 1.0 / sqrt_b),
            GenEigType::AbxEqLambdaX => (a0 * b0, 1.0 / sqrt_b),
            GenEigType::BaxEqLambdaX => (a0 * b0, sqrt_b),
        };
        let lam_f: F = num_traits::NumCast::from(lam).unwrap();
        let x0_f: F = num_traits::NumCast::from(x0).unwrap();
        let eigenvalues = DeviceVec::from_slice(client, &[lam_f]);
        let eigenvectors = match job {
            EigJob::ValuesOnly => None,
            EigJob::ValuesAndVectors => Some(DenseMatrix::from_col_major(client, 1, 1, &[x0_f])?),
        };
        return Ok(EigenResult {
            eigenvalues,
            eigenvectors,
        });
    }

    if n >= crate::two_stage::SY2SB_MIN_N
        && n <= 512
        && is_low_cu_igpu(client)
        && core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>()
    {
        // Hybrid low-CU iGPU path for small-to-medium f32 generalized eigensolvers (n <= 512):
        // Batched D2H download of (A, B), cache-padded NB=64 AVX2 potrf + trsm reduction +
        // in-place syevd_cpu_f32_host_in_place + AVX2 back-transform + single upload of X.
        let prof = crate::two_stage::spectral_profile_on();
        if prof {
            let _ = crate::context::sync_device(client);
        }
        let t_all = std::time::Instant::now();
        let bufs = client
            .read(vec![a.handle().clone(), b.handle().clone()])
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let ld_a = a.ld();
        let ld_b = b.ld();
        let a_in = f32::from_bytes(&bufs[0]);
        let b_in = f32::from_bytes(&bufs[1]);
        let t_d2h = if prof {
            t_all.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };

        let t_potrf_0 = std::time::Instant::now();
        let pool = stedc_pool();
        let ld = padded_ld_f32(n);
        let mut a_sym = vec![0.0f32; ld * n];
        let mut b_low = vec![0.0f32; ld * n];
        if uplo == Uplo::Lower {
            if pool.n_workers > 1 && n >= 128 {
                let a_ptr = a_sym.as_mut_ptr() as usize;
                let b_ptr = b_low.as_mut_ptr() as usize;
                let cols_per = n.div_ceil(pool.n_workers * 2).max(8);
                let tasks = n.div_ceil(cols_per);
                pool.parallel_for(tasks, |ti| {
                    let c0 = ti * cols_per;
                    let c1 = (c0 + cols_per).min(n);
                    for c in c0..c1 {
                        let len = n - c;
                        // SAFETY: distinct columns `c` across tasks `ti`.
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                a_in.as_ptr().add(c + c * ld_a),
                                (a_ptr as *mut f32).add(c + c * ld),
                                len,
                            );
                            core::ptr::copy_nonoverlapping(
                                b_in.as_ptr().add(c + c * ld_b),
                                (b_ptr as *mut f32).add(c + c * ld),
                                len,
                            );
                        }
                    }
                });
            } else {
                for c in 0..n {
                    a_sym[c + c * ld..n + c * ld]
                        .copy_from_slice(&a_in[c + c * ld_a..n + c * ld_a]);
                    b_low[c + c * ld..n + c * ld]
                        .copy_from_slice(&b_in[c + c * ld_b..n + c * ld_b]);
                }
            }
            mirror_lower_to_upper_cpu_f32(&mut a_sym, n, ld, Some(pool));
        } else {
            const T: usize = 16;
            let nt = n.div_ceil(T);
            let a_ptr = a_sym.as_mut_ptr() as usize;
            let b_ptr = b_low.as_mut_ptr() as usize;
            let do_upper_tile = |tc: usize, tr: usize| {
                let c0 = tc * T;
                let c1 = (c0 + T).min(n);
                let r0 = tr * T;
                let r1 = (r0 + T).min(n);
                let ap = a_ptr as *mut f32;
                let bp = b_ptr as *mut f32;
                if tr == tc {
                    for c in c0..c1 {
                        unsafe {
                            *ap.add(c + c * ld) = a_in[c + c * ld_a];
                            *bp.add(c + c * ld) = b_in[c + c * ld_b];
                        }
                        for r in r0..c {
                            let av = a_in[r + c * ld_a];
                            unsafe {
                                *ap.add(r + c * ld) = av;
                                *ap.add(c + r * ld) = av;
                                // Transpose upper triangle of symmetric B into lower (`L = U^T`).
                                *bp.add(c + r * ld) = b_in[r + c * ld_b];
                            }
                        }
                    }
                } else {
                    for c in c0..c1 {
                        for r in r0..r1 {
                            let av = a_in[r + c * ld_a];
                            unsafe {
                                *ap.add(r + c * ld) = av;
                                *ap.add(c + r * ld) = av;
                                *bp.add(c + r * ld) = b_in[r + c * ld_b];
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

        potrf_lower_cpu_f32(&mut b_low, n, ld, pool)?;
        let t_potrf = if prof {
            t_potrf_0.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };

        let t_red_0 = std::time::Instant::now();
        let mut c_mat = vec![0.0f32; ld * n];
        match itype {
            GenEigType::AxEqLambdaBx => {
                // C = L^{-1} A L^{-T} (identical to U^{-T} A U^{-1} since L = U^T).
                trsm_left_lower_notrans_cpu_f32(&b_low, ld, &mut a_sym, ld, n, pool);
                transpose_cpu_f32(&a_sym, ld, &mut c_mat, ld, n, n, Some(pool));
                trsm_left_lower_notrans_cpu_f32(&b_low, ld, &mut c_mat, ld, n, pool);
            }
            GenEigType::AbxEqLambdaX | GenEigType::BaxEqLambdaX => {
                // C = L^T A L (identical to U A U^T since L = U^T).
                let mut tmp = vec![0.0f32; ld * n];
                gemm_cpu_f32(
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    n,
                    n,
                    n,
                    1.0,
                    &a_sym,
                    ld,
                    &b_low,
                    ld,
                    0.0,
                    &mut tmp,
                    ld,
                    Some(pool),
                );
                let mut lt = vec![0.0f32; ld * n];
                transpose_cpu_f32(&b_low, ld, &mut lt, ld, n, n, Some(pool));
                gemm_cpu_f32(
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    n,
                    n,
                    n,
                    1.0,
                    &lt,
                    ld,
                    &tmp,
                    ld,
                    0.0,
                    &mut c_mat,
                    ld,
                    Some(pool),
                );
            }
        }
        // Symmetrize C <- 0.5 * (C + C^T) to eliminate floating-point asymmetry.
        symmetrize_cpu_f32(&mut c_mat, n, ld, Some(pool));
        let t_red = if prof {
            t_red_0.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };

        let t_syevd_0 = std::time::Instant::now();
        let (vals_f64, y_opt) =
            syevd_cpu_f32_host_in_place::<F>(client, job, &mut c_mat, n, ld, ld)?;
        let t_syevd = if prof {
            t_syevd_0.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };

        let t_back_0 = std::time::Instant::now();
        let eigenvectors = y_opt.map(|mut y_f32| {
            let x_f32 = match itype {
                GenEigType::AxEqLambdaBx | GenEigType::AbxEqLambdaX => {
                    // X = L^{-T} Y (identical to U^{-1} Y since L = U^T).
                    trsm_left_lower_trans_cpu_f32(&b_low, ld, &mut y_f32, ld, n, pool);
                    if ld == n {
                        y_f32
                    } else {
                        compact_padded_col_major_f32(&y_f32, n, ld, pool)
                    }
                }
                GenEigType::BaxEqLambdaX => {
                    // X = L Y (identical to U^T Y since L = U^T).
                    let mut x_out = vec![0.0f32; n * n];
                    gemm_cpu_f32(
                        Transpose::NoTrans,
                        Transpose::NoTrans,
                        n,
                        n,
                        n,
                        1.0,
                        &b_low,
                        ld,
                        &y_f32,
                        ld,
                        0.0,
                        &mut x_out,
                        n,
                        Some(pool),
                    );
                    x_out
                }
            };
            let x_h = client.create_from_slice(f32::as_bytes(&x_f32));
            DenseMatrix::from_raw_handle(x_h, n, n)
        });
        let vals_f: Vec<F> = vals_f64
            .iter()
            .map(|&v| num_traits::NumCast::from(v).unwrap())
            .collect();
        let eigenvalues = DeviceVec::from_slice(client, &vals_f);
        if prof {
            let _ = crate::context::sync_device(client);
            let t_back = t_back_0.elapsed().as_secs_f64() * 1e3;
            let tot = t_all.elapsed().as_secs_f64() * 1e3;
            println!(
                "[SPECTRAL_PROFILE] sygvd_igpu_cpu(f32, n={n}): total={tot:.3}ms | d2h={t_d2h:.3} potrf={t_potrf:.3} reduce={t_red:.3} syevd={t_syevd:.3} back+h2d={t_back:.3}",
            );
        }
        return Ok(EigenResult {
            eigenvalues,
            eigenvectors,
        });
    }

    let prof = crate::two_stage::spectral_profile_on();
    if prof {
        let _ = crate::context::sync_device(client);
    }
    let t_potrf_0 = std::time::Instant::now();
    // 1. Cholesky factorize B: B = L L^T (Lower) or B = U^T U (Upper), deferring the host
    //    definiteness check until the sy2sb/sytrd readback sync so potrf + reduction + sy2sb
    //    execute in one uninterrupted GPU submission with zero mid-pipeline stalls.
    let mut b_fac = b.clone_device(client);
    let potrf_status = potrf_uplo_device_status(client, uplo, &mut b_fac)?;
    let t_potrf = if prof {
        let _ = crate::context::sync_device(client);
        t_potrf_0.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };

    let is_lower = uplo == Uplo::Lower;

    // Build full symmetric copy of A from triangle `uplo`.
    let t_inv_0 = std::time::Instant::now();
    let mut c_mat = DenseMatrix::<F>::uninit(client, n, n);
    let total = n * n;
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        symmetrize_copy_kernel::launch_unchecked::<F>(
            client,
            cc.clone(),
            cd,
            a.as_array_arg(),
            c_mat.as_array_arg(),
            n as u32,
            a.ld() as u32,
            n as u32,
            is_lower,
        );
    }

    // Pre-invert diagonal blocks of `b_fac` ONCE and reuse across all triangular solves
    // (3 solves for ITYPE = 1 with vectors, 1 solve for ITYPE = 2 with vectors).
    let need_tri_inv = match itype {
        GenEigType::AxEqLambdaBx => true,
        GenEigType::AbxEqLambdaX => job == EigJob::ValuesAndVectors,
        GenEigType::BaxEqLambdaX => false,
    };
    let tri_inv = if need_tri_inv {
        build_tri_diag_inverses(client, uplo, &b_fac)
    } else {
        None
    };
    let t_inv = if prof {
        let _ = crate::context::sync_device(client);
        t_inv_0.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };

    // Optional masked triangular factor (L or U) needed for ITYPE = 2, 3.
    let mut tri_factor: Option<DenseMatrix<F>> = None;
    let mut tmp_opt: Option<DenseMatrix<F>> = None;

    // 2. Reduce pencil to standard symmetric form C Y = Y Lambda.
    let t_red_0 = std::time::Instant::now();
    match itype {
        GenEigType::AxEqLambdaBx => {
            let (t_left, t_right) = if is_lower {
                // C = L^{-1} A L^{-T}
                (Transpose::NoTrans, Transpose::Trans)
            } else {
                // C = U^{-T} A U^{-1}
                (Transpose::Trans, Transpose::NoTrans)
            };
            if let Some(ref inv) = tri_inv {
                let tmp = DenseMatrix::<F>::uninit(client, n, n);
                trsm_left_with_inverses(
                    client,
                    uplo,
                    t_left,
                    &b_fac,
                    inv,
                    c_mat.raw_buf(),
                    n,
                    tmp.raw_buf(),
                    n,
                    n,
                );
                trsm_right_with_inverses(
                    client,
                    uplo,
                    t_right,
                    &b_fac,
                    inv,
                    tmp.raw_buf(),
                    n,
                    c_mat.raw_buf(),
                    n,
                    n,
                );
                tmp_opt = Some(tmp);
            } else {
                trsm(
                    client,
                    Side::Left,
                    uplo,
                    t_left,
                    Diag::NonUnit,
                    F::new(1.0),
                    &b_fac,
                    &mut c_mat,
                )?;
                trsm(
                    client,
                    Side::Right,
                    uplo,
                    t_right,
                    Diag::NonUnit,
                    F::new(1.0),
                    &b_fac,
                    &mut c_mat,
                )?;
            }
        }
        GenEigType::AbxEqLambdaX | GenEigType::BaxEqLambdaX => {
            let tri = DenseMatrix::<F>::uninit(client, n, n);
            unsafe {
                copy_triangle_zero_other_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    b_fac.as_array_arg(),
                    tri.as_array_arg(),
                    n as u32,
                    b_fac.ld() as u32,
                    is_lower,
                );
            }
            let mut tmp = DenseMatrix::<F>::uninit(client, n, n);
            if is_lower {
                // C = L^T A L
                gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    F::new(1.0),
                    &c_mat,
                    &tri,
                    F::new(0.0),
                    &mut tmp,
                )?;
                gemm(
                    client,
                    Transpose::Trans,
                    Transpose::NoTrans,
                    F::new(1.0),
                    &tri,
                    &tmp,
                    F::new(0.0),
                    &mut c_mat,
                )?;
            } else {
                // C = U A U^T
                gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::Trans,
                    F::new(1.0),
                    &c_mat,
                    &tri,
                    F::new(0.0),
                    &mut tmp,
                )?;
                gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    F::new(1.0),
                    &tri,
                    &tmp,
                    F::new(0.0),
                    &mut c_mat,
                )?;
            }
            tri_factor = Some(tri);
            tmp_opt = Some(tmp);
        }
    }

    // Symmetrize C <- 0.5 * (C + C^T) to eliminate floating-point asymmetry (reusing `tmp` if
    // already allocated to save an `n x n` GPU buffer allocation).
    let c_sym = tmp_opt.unwrap_or_else(|| DenseMatrix::<F>::uninit(client, n, n));
    unsafe {
        symmetrize_average_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            c_mat.as_array_arg(),
            c_sym.as_array_arg(),
            n as u32,
        );
    }
    let t_red = if prof {
        let _ = crate::context::sync_device(client);
        t_red_0.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };

    // 3. Solve standard symmetric eigensystem C Y = Y Lambda (validating `potrf_status` before
    //    Stage 2 / tridiagonal eigensolve).
    let t_syevd_0 = std::time::Instant::now();
    let mut res = syevd_impl(client, job, uplo, &c_sym, Some(&potrf_status))?;
    drop(c_sym);
    let t_syevd = if prof {
        let _ = crate::context::sync_device(client);
        t_syevd_0.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };

    // 4. Back-transform eigenvectors if requested.
    let t_back_0 = std::time::Instant::now();
    if let Some(ref mut vecs) = res.eigenvectors {
        match itype {
            GenEigType::AxEqLambdaBx | GenEigType::AbxEqLambdaX => {
                let t_back = if is_lower {
                    // X = L^{-T} Y
                    Transpose::Trans
                } else {
                    // X = U^{-1} Y
                    Transpose::NoTrans
                };
                if let Some(ref inv) = tri_inv {
                    trsm_left_with_inverses(
                        client,
                        uplo,
                        t_back,
                        &b_fac,
                        inv,
                        vecs.raw_buf(),
                        vecs.ld(),
                        c_mat.raw_buf(),
                        n,
                        n,
                    );
                    *vecs = c_mat;
                } else {
                    trsm(
                        client,
                        Side::Left,
                        uplo,
                        t_back,
                        Diag::NonUnit,
                        F::new(1.0),
                        &b_fac,
                        vecs,
                    )?;
                }
            }
            GenEigType::BaxEqLambdaX => {
                let tri = tri_factor.as_ref().expect("tri_factor built for ITYPE=3");
                if is_lower {
                    // X = L Y
                    gemm(
                        client,
                        Transpose::NoTrans,
                        Transpose::NoTrans,
                        F::new(1.0),
                        tri,
                        vecs,
                        F::new(0.0),
                        &mut c_mat,
                    )?;
                } else {
                    // X = U^T Y
                    gemm(
                        client,
                        Transpose::Trans,
                        Transpose::NoTrans,
                        F::new(1.0),
                        tri,
                        vecs,
                        F::new(0.0),
                        &mut c_mat,
                    )?;
                }
                *vecs = c_mat;
            }
        }
    }
    if prof {
        let _ = crate::context::sync_device(client);
        let t_back = t_back_0.elapsed().as_secs_f64() * 1e3;
        let tot = t_potrf + t_inv + t_red + t_syevd + t_back;
        let prec = if core::mem::size_of::<F>() == 4 {
            "f32"
        } else {
            "f64"
        };
        println!(
            "[SPECTRAL_PROFILE] sygvd({prec}, n={n}): sum={tot:.3}ms | potrf={t_potrf:.3} sym+tri_inv={t_inv:.3} reduce_trsm={t_red:.3} syevd={t_syevd:.3} back_trsm={t_back:.3}"
        );
    }

    Ok(res)
}
