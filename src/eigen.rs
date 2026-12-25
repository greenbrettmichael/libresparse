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
use crate::blas2::gemv_submatrix;
use crate::blas3::{gemm, gemm_submatrix, trsm};
use crate::cholesky::potrf_uplo;
use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::{Diag, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::qr::ormqr_submatrix;
use crate::types::{DeviceVec, launch_config_1d};

/// Panel width for blocked Householder tridiagonalization (`sytrd` / `latrd`).
const SYTRD_BLOCK_SIZE: usize = 32;
/// Minimum half-matrix dimension (`n1 >= threshold`) for GPU GEMM offloading inside `stedc`.
/// Subtrees below this run in parallel across CPU threads with zero PCIe round-trips.
const STEDC_GPU_GEMM_THRESHOLD: usize = 256;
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

/// Copy triangle `uplo` of `src` (`n x n`, leading dimension `ld_src`) into a full symmetric
/// `n x n` matrix `dst` with padded leading dimension `ld_dst` (breaking power-of-two L1/L2 set
/// conflicts).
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
/// runs as a single `K = 2 * nb` symmetric update (`A_trail -= [V, W] * [W, V]^T`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn latrd_col0_householder_kernel<F: Float>(
    a: &mut [F],
    vw_panel: &mut [F],
    wv_panel: &mut [F],
    d_out: &mut [F],
    e_out: &mut [F],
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
        d_out[j0] = a[j0 + j0 * lda];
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
                e_out[j0] = F::new(0.0_f32);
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
                    e_out[j0] = alpha;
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
                    e_out[j0] = beta;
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

/// Fused multi-column symmetric GEMV + panel dot-product kernel for `latrd` (32-lane plane
/// backends: CUDA & Vulkan SPIR-V).
///
/// Launched with `grid_x = grid_a + c`, `CubeDim::new_2d(32, 4)` (128 threads = 4 warps):
/// - Blocks `0..grid_a`: each warp computes 2 columns of `y = A[j+1..n, j+1..n]^T * v_c` (8 cols
///   per CTA), reusing every `v_c[r]` register across 2 columns and 2x unrolled coalesced loads
///   with zero shared-memory barriers.
/// - Blocks `grid_a..grid_a + c`: block `grid_a + k` computes `u1[k] = W[:, k]^T * v_c` and
///   `u2[k] = V[:, k]^T * v_c` across all 128 threads in parallel, removing the sequential `u1/u2`
///   loop from the single-CTA `latrd_finish_w_and_next_col_kernel`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn sytrd_symv_u_kernel<F: Float>(
    a: &[F],
    vw_panel: &[F],
    wv_panel: &mut [F],
    u12_out: &mut [F],
    a_off_u32: u32,
    lda_u32: u32,
    m_rem_u32: u32,
    pm_u32: u32,
    c_u32: u32,
    grid_a_u32: u32,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let bx = CUBE_POS_X as usize;
    let grid_a = grid_a_u32 as usize;
    let m_rem = m_rem_u32 as usize;
    let pm = pm_u32 as usize;
    let c = c_u32 as usize;
    let v_off = (c + 1) + c * pm;

    let mut sw = Shared::<[F]>::new_slice(8usize);

    if bx < grid_a {
        let a_off = a_off_u32 as usize;
        let lda = lda_u32 as usize;
        let col0 = bx * 8 + warp * 2;
        let col1 = col0 + 1;
        if col1 < m_rem {
            let base0 = a_off + col0 * lda;
            let base1 = a_off + col1 * lda;
            let mut acc0 = F::new(0.0_f32);
            let mut acc1 = F::new(0.0_f32);
            let mut r = lane;
            while r + 32 < m_rem {
                let x0 = vw_panel[v_off + r];
                let x1 = vw_panel[v_off + r + 32];
                acc0 += a[base0 + r] * x0 + a[base0 + r + 32] * x1;
                acc1 += a[base1 + r] * x0 + a[base1 + r + 32] * x1;
                r += 64;
            }
            while r < m_rem {
                let x0 = vw_panel[v_off + r];
                acc0 += a[base0 + r] * x0;
                acc1 += a[base1 + r] * x0;
                r += 32;
            }
            let s0 = plane_sum(acc0);
            let s1 = plane_sum(acc1);
            if lane == 0 {
                wv_panel[v_off + col0] = s0;
                wv_panel[v_off + col1] = s1;
            }
        } else if col0 < m_rem {
            let base0 = a_off + col0 * lda;
            let mut acc0 = F::new(0.0_f32);
            let mut r = lane;
            while r + 32 < m_rem {
                acc0 += a[base0 + r] * vw_panel[v_off + r]
                    + a[base0 + r + 32] * vw_panel[v_off + r + 32];
                r += 64;
            }
            while r < m_rem {
                acc0 += a[base0 + r] * vw_panel[v_off + r];
                r += 32;
            }
            let s0 = plane_sum(acc0);
            if lane == 0 {
                wv_panel[v_off + col0] = s0;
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
        let d1 = plane_sum(acc1);
        let d2 = plane_sum(acc2);
        if lane == 0 {
            sw[warp] = d1;
            sw[4 + warp] = d2;
        }
        sync_cube();
        if warp == 0 && lane == 0 {
            u12_out[k] = sw[0] + sw[1] + sw[2] + sw[3];
            u12_out[SYTRD_BLOCK_SIZE + k] = sw[4] + sw[5] + sw[6] + sw[7];
        }
    }
}

/// Fused `latrd` step:
/// 1. Finalize `w_c = p - 0.5 * tau_c * (p^T v_c) * v_c` in both `wv_panel[:, c]` and
///    `vw_panel[:, nb + c]`.
/// 2. If `do_next` (`c + 1 < nb`), immediately update column `j_next = j0 + c + 1` of `A`, record
///    `d_out[j_next]`, and compute Householder reflector `v_{c+1}` into both `vw_panel[:, c + 1]`
///    and `wv_panel[:, nb + c + 1]` inside the same CTA.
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
    u12_in: &[F],
    d_out: &mut [F],
    e_out: &mut [F],
    tau_out: &mut [F],
    n_u32: u32,
    lda_u32: u32,
    j0_u32: u32,
    nb_u32: u32,
    c_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] sred_len: usize,
    #[comptime] precomputed_u: bool,
    #[comptime] do_next: bool,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let j0 = j0_u32 as usize;
    let nb = nb_u32 as usize;
    let c = c_u32 as usize;
    let pm = n - j0;
    let j = j0 + c;
    let tau_c = tau_out[j];

    let mut s_u1 = Shared::<[F]>::new_slice(SYTRD_BLOCK_SIZE);
    let mut s_u2 = Shared::<[F]>::new_slice(SYTRD_BLOCK_SIZE);
    let mut s_scalar = Shared::<[F]>::new_slice(4usize);
    let mut sred = Shared::<[F]>::new_slice(sred_len);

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
        // 1. Load precomputed u1/u2 (from sytrd_symv_u_kernel) or compute them on-the-fly.
        if c > 0 {
            if comptime!(precomputed_u) {
                if tid < c {
                    s_u1[tid] = u12_in[tid];
                    s_u2[tid] = u12_in[SYTRD_BLOCK_SIZE + tid];
                }
            } else {
                let iters = (c + num_warps - 1) / num_warps;
                let mut step = 0usize;
                while step < iters {
                    let k = warp + step * num_warps;
                    let mut acc1 = F::new(0.0_f32);
                    let mut acc2 = F::new(0.0_f32);
                    if k < c {
                        let k_base = k * pm;
                        let mut r = c + 1 + lane;
                        while r < pm {
                            let vc = vw_panel[v_col_base + r];
                            acc1 += wv_panel[k_base + r] * vc;
                            acc2 += vw_panel[k_base + r] * vc;
                            r += 32;
                        }
                    }
                    let d1 = warp_reduce_sum::<F>(acc1, lane, warp, &mut sred, use_plane);
                    let d2 = warp_reduce_sum::<F>(acc2, lane, warp, &mut sred, use_plane);
                    if k < c && lane == 0 {
                        s_u1[k] = d1;
                        s_u2[k] = d2;
                    }
                    step += 1;
                }
            }
        }
        sync_cube();

        // 2. Subtract V*u1 + W*u2 (4x unrolled), scale by tau_c, and accumulate dot(p, v_c).
        let mut local_pv = F::new(0.0_f32);
        let mut r = c + 1 + tid;
        while r < pm {
            let mut y = wv_panel[w_col_base + r];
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

        // Apply accumulated rank-2*cn update to column `jn` in rows `jn..n` (4x unrolled).
        let col_base = jn * lda;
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
            r += block_size;
        }
        sync_cube();

        if tid == 0 {
            d_out[jn] = a[jn + col_base];
        }

        if jn + 1 < n {
            let mut local_max = F::new(0.0_f32);
            let mut r_m = cn + 1 + tid;
            while r_m < pm {
                let v = F::abs(a[(j0 + r_m) + col_base]);
                if v > local_max {
                    local_max = v;
                }
                r_m += block_size;
            }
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
                    e_out[jn] = F::new(0.0_f32);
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
                        e_out[jn] = alpha;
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
                        e_out[jn] = beta;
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

/// Symmetric lower-triangular rank-2k trailing update (`A_trail -= [V, W] * [W, V]^T`) that
/// mirrors strictly-lower outputs to the upper triangle so `A_trail` remains bit-for-bit symmetric
/// while performing 50% fewer FLOPs and CTAs than full square `gemm_submatrix`.
///
/// Uses `64 x 64` output tiles (`16 x 16` threads, `4 x 4` register blocking, `BK = 16`, padded
/// SMEM stride 65: `8.3 KB` in `f32`, `16.6 KB` in `f64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn sytrd_syr2k_sym_kernel<F: Float>(
    vw_panel: &[F],
    wv_panel: &[F],
    a: &mut [F],
    trail_u32: u32,
    k_dim_u32: u32,
    v_off_u32: u32,
    pm_u32: u32,
    a_off_u32: u32,
    lda_u32: u32,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;
    let idx = CUBE_POS_X as usize;

    // Decode lower-triangular block coordinates (bi >= bj) from 1D index idx.
    let disc = (8u32 * (idx as u32) + 1u32) as f32;
    let bi_init = ((f32::sqrt(disc) - 1.0f32) * 0.5f32) as u32;
    let mut bi = bi_init as usize;
    while (bi + 1) * (bi + 2) / 2 <= idx {
        bi += 1;
    }
    while bi * (bi + 1) / 2 > idx {
        bi -= 1;
    }
    let bj = idx - bi * (bi + 1) / 2;

    let trail = trail_u32 as usize;
    let k_dim = k_dim_u32 as usize;
    let v_off = v_off_u32 as usize;
    let pm = pm_u32 as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;

    let row0 = bi * 64;
    let col0 = bj * 64;

    let mut sa = Shared::<[F]>::new_slice(16usize * 65usize);
    let mut sb = Shared::<[F]>::new_slice(16usize * 65usize);

    let mut acc00 = F::new(0.0_f32);
    let mut acc01 = F::new(0.0_f32);
    let mut acc02 = F::new(0.0_f32);
    let mut acc03 = F::new(0.0_f32);
    let mut acc10 = F::new(0.0_f32);
    let mut acc11 = F::new(0.0_f32);
    let mut acc12 = F::new(0.0_f32);
    let mut acc13 = F::new(0.0_f32);
    let mut acc20 = F::new(0.0_f32);
    let mut acc21 = F::new(0.0_f32);
    let mut acc22 = F::new(0.0_f32);
    let mut acc23 = F::new(0.0_f32);
    let mut acc30 = F::new(0.0_f32);
    let mut acc31 = F::new(0.0_f32);
    let mut acc32 = F::new(0.0_f32);
    let mut acc33 = F::new(0.0_f32);

    // 256 threads load 64 x 16 = 1024 elements (4 elements/thread, coalesced along row/col).
    let l_row = tid & 63usize;
    let l_k0 = tid >> 6usize;

    let mut k0 = 0usize;
    while k0 < k_dim {
        #[unroll]
        for s in 0usize..4usize {
            let lk = l_k0 + s * 4;
            let gk = k0 + lk;
            let gr = row0 + l_row;
            let gc = col0 + l_row;
            sa[lk * 65 + l_row] = if gr < trail && gk < k_dim {
                vw_panel[v_off + gr + gk * pm]
            } else {
                F::new(0.0_f32)
            };
            sb[lk * 65 + l_row] = if gc < trail && gk < k_dim {
                wv_panel[v_off + gc + gk * pm]
            } else {
                F::new(0.0_f32)
            };
        }
        sync_cube();

        #[unroll]
        for p in 0usize..16usize {
            let base = p * 65;
            let a0 = sa[base + tx];
            let a1 = sa[base + tx + 16];
            let a2 = sa[base + tx + 32];
            let a3 = sa[base + tx + 48];
            let b0 = sb[base + ty];
            let b1 = sb[base + ty + 16];
            let b2 = sb[base + ty + 32];
            let b3 = sb[base + ty + 48];

            acc00 += a0 * b0;
            acc01 += a0 * b1;
            acc02 += a0 * b2;
            acc03 += a0 * b3;
            acc10 += a1 * b0;
            acc11 += a1 * b1;
            acc12 += a1 * b2;
            acc13 += a1 * b3;
            acc20 += a2 * b0;
            acc21 += a2 * b1;
            acc22 += a2 * b2;
            acc23 += a2 * b3;
            acc30 += a3 * b0;
            acc31 += a3 * b1;
            acc32 += a3 * b2;
            acc33 += a3 * b3;
        }
        sync_cube();
        k0 += 16;
    }

    let r0 = row0 + tx;
    let r1 = r0 + 16;
    let r2 = r0 + 32;
    let r3 = r0 + 48;
    let c0 = col0 + ty;
    let c1 = c0 + 16;
    let c2 = c0 + 32;
    let c3 = c0 + 48;

    if bi > bj {
        if r0 < trail && c0 < trail {
            let v = a[a_off + r0 + c0 * lda] - acc00;
            a[a_off + r0 + c0 * lda] = v;
            a[a_off + c0 + r0 * lda] = v;
        }
        if r0 < trail && c1 < trail {
            let v = a[a_off + r0 + c1 * lda] - acc01;
            a[a_off + r0 + c1 * lda] = v;
            a[a_off + c1 + r0 * lda] = v;
        }
        if r0 < trail && c2 < trail {
            let v = a[a_off + r0 + c2 * lda] - acc02;
            a[a_off + r0 + c2 * lda] = v;
            a[a_off + c2 + r0 * lda] = v;
        }
        if r0 < trail && c3 < trail {
            let v = a[a_off + r0 + c3 * lda] - acc03;
            a[a_off + r0 + c3 * lda] = v;
            a[a_off + c3 + r0 * lda] = v;
        }
        if r1 < trail && c0 < trail {
            let v = a[a_off + r1 + c0 * lda] - acc10;
            a[a_off + r1 + c0 * lda] = v;
            a[a_off + c0 + r1 * lda] = v;
        }
        if r1 < trail && c1 < trail {
            let v = a[a_off + r1 + c1 * lda] - acc11;
            a[a_off + r1 + c1 * lda] = v;
            a[a_off + c1 + r1 * lda] = v;
        }
        if r1 < trail && c2 < trail {
            let v = a[a_off + r1 + c2 * lda] - acc12;
            a[a_off + r1 + c2 * lda] = v;
            a[a_off + c2 + r1 * lda] = v;
        }
        if r1 < trail && c3 < trail {
            let v = a[a_off + r1 + c3 * lda] - acc13;
            a[a_off + r1 + c3 * lda] = v;
            a[a_off + c3 + r1 * lda] = v;
        }
        if r2 < trail && c0 < trail {
            let v = a[a_off + r2 + c0 * lda] - acc20;
            a[a_off + r2 + c0 * lda] = v;
            a[a_off + c0 + r2 * lda] = v;
        }
        if r2 < trail && c1 < trail {
            let v = a[a_off + r2 + c1 * lda] - acc21;
            a[a_off + r2 + c1 * lda] = v;
            a[a_off + c1 + r2 * lda] = v;
        }
        if r2 < trail && c2 < trail {
            let v = a[a_off + r2 + c2 * lda] - acc22;
            a[a_off + r2 + c2 * lda] = v;
            a[a_off + c2 + r2 * lda] = v;
        }
        if r2 < trail && c3 < trail {
            let v = a[a_off + r2 + c3 * lda] - acc23;
            a[a_off + r2 + c3 * lda] = v;
            a[a_off + c3 + r2 * lda] = v;
        }
        if r3 < trail && c0 < trail {
            let v = a[a_off + r3 + c0 * lda] - acc30;
            a[a_off + r3 + c0 * lda] = v;
            a[a_off + c0 + r3 * lda] = v;
        }
        if r3 < trail && c1 < trail {
            let v = a[a_off + r3 + c1 * lda] - acc31;
            a[a_off + r3 + c1 * lda] = v;
            a[a_off + c1 + r3 * lda] = v;
        }
        if r3 < trail && c2 < trail {
            let v = a[a_off + r3 + c2 * lda] - acc32;
            a[a_off + r3 + c2 * lda] = v;
            a[a_off + c2 + r3 * lda] = v;
        }
        if r3 < trail && c3 < trail {
            let v = a[a_off + r3 + c3 * lda] - acc33;
            a[a_off + r3 + c3 * lda] = v;
            a[a_off + c3 + r3 * lda] = v;
        }
    } else {
        // Diagonal tile (bi == bj): write lower triangle + diagonal and mirror to upper triangle.
        if r0 < trail && c0 < trail && r0 >= c0 {
            let v = a[a_off + r0 + c0 * lda] - acc00;
            a[a_off + r0 + c0 * lda] = v;
            if r0 > c0 {
                a[a_off + c0 + r0 * lda] = v;
            }
        }
        if r0 < trail && c1 < trail && r0 >= c1 {
            let v = a[a_off + r0 + c1 * lda] - acc01;
            a[a_off + r0 + c1 * lda] = v;
            if r0 > c1 {
                a[a_off + c1 + r0 * lda] = v;
            }
        }
        if r0 < trail && c2 < trail && r0 >= c2 {
            let v = a[a_off + r0 + c2 * lda] - acc02;
            a[a_off + r0 + c2 * lda] = v;
            if r0 > c2 {
                a[a_off + c2 + r0 * lda] = v;
            }
        }
        if r0 < trail && c3 < trail && r0 >= c3 {
            let v = a[a_off + r0 + c3 * lda] - acc03;
            a[a_off + r0 + c3 * lda] = v;
            if r0 > c3 {
                a[a_off + c3 + r0 * lda] = v;
            }
        }
        if r1 < trail && c0 < trail && r1 >= c0 {
            let v = a[a_off + r1 + c0 * lda] - acc10;
            a[a_off + r1 + c0 * lda] = v;
            if r1 > c0 {
                a[a_off + c0 + r1 * lda] = v;
            }
        }
        if r1 < trail && c1 < trail && r1 >= c1 {
            let v = a[a_off + r1 + c1 * lda] - acc11;
            a[a_off + r1 + c1 * lda] = v;
            if r1 > c1 {
                a[a_off + c1 + r1 * lda] = v;
            }
        }
        if r1 < trail && c2 < trail && r1 >= c2 {
            let v = a[a_off + r1 + c2 * lda] - acc12;
            a[a_off + r1 + c2 * lda] = v;
            if r1 > c2 {
                a[a_off + c2 + r1 * lda] = v;
            }
        }
        if r1 < trail && c3 < trail && r1 >= c3 {
            let v = a[a_off + r1 + c3 * lda] - acc13;
            a[a_off + r1 + c3 * lda] = v;
            if r1 > c3 {
                a[a_off + c3 + r1 * lda] = v;
            }
        }
        if r2 < trail && c0 < trail && r2 >= c0 {
            let v = a[a_off + r2 + c0 * lda] - acc20;
            a[a_off + r2 + c0 * lda] = v;
            if r2 > c0 {
                a[a_off + c0 + r2 * lda] = v;
            }
        }
        if r2 < trail && c1 < trail && r2 >= c1 {
            let v = a[a_off + r2 + c1 * lda] - acc21;
            a[a_off + r2 + c1 * lda] = v;
            if r2 > c1 {
                a[a_off + c1 + r2 * lda] = v;
            }
        }
        if r2 < trail && c2 < trail && r2 >= c2 {
            let v = a[a_off + r2 + c2 * lda] - acc22;
            a[a_off + r2 + c2 * lda] = v;
            if r2 > c2 {
                a[a_off + c2 + r2 * lda] = v;
            }
        }
        if r2 < trail && c3 < trail && r2 >= c3 {
            let v = a[a_off + r2 + c3 * lda] - acc23;
            a[a_off + r2 + c3 * lda] = v;
            if r2 > c3 {
                a[a_off + c3 + r2 * lda] = v;
            }
        }
        if r3 < trail && c0 < trail && r3 >= c0 {
            let v = a[a_off + r3 + c0 * lda] - acc30;
            a[a_off + r3 + c0 * lda] = v;
            if r3 > c0 {
                a[a_off + c0 + r3 * lda] = v;
            }
        }
        if r3 < trail && c1 < trail && r3 >= c1 {
            let v = a[a_off + r3 + c1 * lda] - acc31;
            a[a_off + r3 + c1 * lda] = v;
            if r3 > c1 {
                a[a_off + c1 + r3 * lda] = v;
            }
        }
        if r3 < trail && c2 < trail && r3 >= c2 {
            let v = a[a_off + r3 + c2 * lda] - acc32;
            a[a_off + r3 + c2 * lda] = v;
            if r3 > c2 {
                a[a_off + c2 + r3 * lda] = v;
            }
        }
        if r3 < trail && c3 < trail && r3 >= c3 {
            let v = a[a_off + r3 + c3 * lda] - acc33;
            a[a_off + r3 + c3 * lda] = v;
            if r3 > c3 {
                a[a_off + c3 + r3 * lda] = v;
            }
        }
    }
}

type SytrdOutput<F> = (
    DeviceVec<F>,
    usize,
    DeviceVec<F>,
    DeviceVec<F>,
    DeviceVec<F>,
);

/// GPU blocked Householder symmetric tridiagonalization (`sytrd`).
///
/// Symmetrizes `a` (reading `uplo`) into a padded `ld_work x n` working buffer `work`, reduces
/// `work` to tridiagonal `(d, e)`, and leaves the Householder reflectors `v_j` in
/// `work[j+2..n, j]` (leading dimension `ld_work`) with scalars `tau[0..n-1]`.
fn sytrd_gpu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    a: &DenseMatrix<F>,
) -> Result<SytrdOutput<F>> {
    let n = a.nrows();
    // Pad power-of-two leading dimensions by 8 elements (64 B in f64) to eliminate L1/L2 set conflicts.
    let ld_work = if n >= 256 && n.is_multiple_of(16) {
        n + 8
    } else {
        n
    };
    let work = DeviceVec::<F>::uninit(client, (ld_work * n).max(1));
    let d_dev = DeviceVec::<F>::uninit(client, n);
    let e_dev = DeviceVec::<F>::uninit(client, n.saturating_sub(1).max(1));
    let tau_dev = DeviceVec::<F>::uninit(client, n.saturating_sub(1).max(1));

    if n == 0 {
        return Ok((work, ld_work, d_dev, e_dev, tau_dev));
    }

    // 1. Copy and symmetrize into `work` (leading dimension `ld_work`).
    let (grid, dim) = launch_config_1d(n * n);
    unsafe {
        symmetrize_copy_kernel::launch_unchecked::<F>(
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
        let d_out = DeviceVec::from_slice(client, &a_host[..1]);
        return Ok((work, ld_work, d_out, e_dev, tau_dev));
    }

    let (use_plane, num_warps) = plane_reduce_params(client);
    let use_fast_symv = use_plane && num_warps == 8;
    let sred_len = if use_plane { 1usize } else { 256usize };

    // Double-width panel buffers for fused K = 2*nb trailing symmetric rank-2k update:
    // vw_panel = [V, W], wv_panel = [W, V].
    let vw_panel = DeviceVec::<F>::uninit(client, n * 2 * SYTRD_BLOCK_SIZE);
    let wv_panel = DeviceVec::<F>::uninit(client, n * 2 * SYTRD_BLOCK_SIZE);
    let u12_panel = DeviceVec::<F>::uninit(client, 2 * SYTRD_BLOCK_SIZE);

    let a_buf = RawBuf::new(work.handle(), work.len());
    let vw_buf = RawBuf::new(vw_panel.handle(), vw_panel.len());
    let wv_buf = RawBuf::new(wv_panel.handle(), wv_panel.len());
    let u12_buf = RawBuf::new(u12_panel.handle(), u12_panel.len());
    let d_buf = RawBuf::new(d_dev.handle(), d_dev.len());
    let e_buf = RawBuf::new(e_dev.handle(), e_dev.len());
    let tau_buf = RawBuf::new(tau_dev.handle(), tau_dev.len());

    let one = F::new(1.0);
    let zero = F::new(0.0);

    let mut j0 = 0usize;
    while j0 < n {
        let pm = n - j0;
        let nb = SYTRD_BLOCK_SIZE.min(pm);
        let (panel_threads, panel_warps) = if use_fast_symv && pm >= 512 {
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
                d_buf.as_arg(),
                e_buf.as_arg(),
                tau_buf.as_arg(),
                n as u32,
                ld_work as u32,
                j0 as u32,
                nb as u32,
                panel_threads as usize,
                use_plane,
                panel_warps,
            );
        }

        for c in 0..nb {
            let j = j0 + c;
            let m_rem = n - (j + 1);
            if m_rem > 0 {
                // Step 2: y = A[j+1..n, j+1..n]^T * v_c (and u1/u2 dot products in parallel!).
                if use_fast_symv {
                    let grid_a = m_rem.div_ceil(8);
                    let grid_total = (grid_a + c) as u32;
                    unsafe {
                        sytrd_symv_u_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(grid_total, 1, 1),
                            CubeDim::new_2d(32, 4),
                            a_buf.as_arg(),
                            vw_buf.as_arg(),
                            wv_buf.as_arg(),
                            u12_buf.as_arg(),
                            ((j + 1) + (j + 1) * ld_work) as u32,
                            ld_work as u32,
                            m_rem as u32,
                            pm as u32,
                            c as u32,
                            grid_a as u32,
                        );
                    }
                } else {
                    gemv_submatrix(
                        client,
                        Transpose::Trans,
                        m_rem,
                        m_rem,
                        one,
                        a_buf,
                        (j + 1) + (j + 1) * ld_work,
                        ld_work,
                        vw_buf,
                        (c + 1) + c * pm,
                        zero,
                        wv_buf,
                        (c + 1) + c * pm,
                    );
                }

                // Step 3 (fused): finish w_c + update & Householder next column (c + 1 < nb).
                let do_next = c + 1 < nb;
                unsafe {
                    latrd_finish_w_and_next_col_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(panel_threads),
                        a_buf.as_arg(),
                        vw_buf.as_arg(),
                        wv_buf.as_arg(),
                        u12_buf.as_arg(),
                        d_buf.as_arg(),
                        e_buf.as_arg(),
                        tau_buf.as_arg(),
                        n as u32,
                        ld_work as u32,
                        j0 as u32,
                        nb as u32,
                        c as u32,
                        panel_threads as usize,
                        use_plane,
                        panel_warps,
                        sred_len,
                        use_fast_symv,
                        do_next,
                    );
                }
            }
        }

        // Symmetric lower-triangle trailing rank-2k update (50% FLOPs of full GEMM, mirrors to
        // upper triangle so A_trail stays bit-for-bit symmetric).
        let trail = n - (j0 + nb);
        if trail > 0 {
            let trail_off = (j0 + nb) + (j0 + nb) * ld_work;
            let nt = trail.div_ceil(64);
            let num_tri = (nt * (nt + 1)) / 2;
            unsafe {
                sytrd_syr2k_sym_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(num_tri as u32, 1, 1),
                    CubeDim::new_2d(16, 16),
                    vw_buf.as_arg(),
                    wv_buf.as_arg(),
                    a_buf.as_arg(),
                    trail as u32,
                    (2 * nb) as u32,
                    nb as u32,
                    pm as u32,
                    trail_off as u32,
                    ld_work as u32,
                );
            }
        }

        j0 += nb;
    }

    Ok((work, ld_work, d_dev, e_dev, tau_dev))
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
fn solve_secular_root(d: &[f64], z2: &[f64], sigma: f64, i: usize) -> (usize, f64) {
    let k = d.len();
    let eps = f64::EPSILON;

    if i + 1 < k {
        // Interior root in (d[i], d[i+1]).
        let mid = 0.5 * (d[i] + d[i + 1]);
        let mut f_mid = 1.0f64;
        for j in 0..k {
            f_mid += sigma * z2[j] / (d[j] - mid);
        }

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
            // Shift relative to d[i+1]: u = lambda - d[i+1] in (-gap/2, 0).
            // c + sigma*z2[i]/(-gap - u) + sigma*z2[i+1]/(-u) = 0
            // => c*u*(gap + u) - sigma*z2[i]*u - sigma*z2[i+1]*(gap + u) = 0
            // => c*u^2 + (c*gap - sigma*(z2[i] + z2[i+1]))*u - sigma*z2[i+1]*gap = 0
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

        for _ in 0..80 {
            let mut psi = 0.0f64;
            let mut dpsi = 0.0f64;
            for j in 0..=i {
                let inv = 1.0 / ((d[j] - d_orig) - tau);
                let t = z2[j] * inv;
                psi += t;
                dpsi += t * inv;
            }
            psi *= sigma;
            dpsi *= sigma;

            let mut phi = 0.0f64;
            let mut dphi = 0.0f64;
            for j in (i + 1)..k {
                let inv = 1.0 / ((d[j] - d_orig) - tau);
                let t = z2[j] * inv;
                phi += t;
                dphi += t * inv;
            }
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

            let qb = c_rat * (d0 + d1) + a_rat + b_rat; // quadratic: c_rat * eta^2 - qb * eta + qc = 0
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
        // Ensure lo is strictly valid if z2[origin] == 1.0 (k == 1).
        if k == 1 {
            return (origin, sigma);
        }

        // Initial guess from 2-pole model using d[k-2] and d[k-1] if k >= 2.
        let mut tau = 0.5 * (lo + hi);
        let gap = d[k - 1] - d[k - 2];
        // 1 - sigma*z2[k-1]/u - sigma*(1-z2[k-1])/(u + gap) = 0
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
            let mut psi = 0.0f64;
            let mut dpsi = 0.0f64;
            for j in 0..k {
                let inv = 1.0 / ((d[j] - d_orig) - tau);
                let t = z2[j] * inv;
                psi += t;
                dpsi += t * inv;
            }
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

struct SendCtx(*const ());
// SAFETY: only accessed by pool workers while the calling thread is blocked waiting for all
// workers to complete the current generation before returning and dropping referenced stack data.
unsafe impl Send for SendCtx {}
unsafe impl Sync for SendCtx {}

struct PoolState {
    generation: u64,
    active_bg: usize,
    finished_bg: usize,
    trampoline: fn(*const (), usize),
    ctx: SendCtx,
    n_tasks: usize,
}

struct PoolShared {
    state: std::sync::Mutex<PoolState>,
    work_cvar: std::sync::Condvar,
    done_cvar: std::sync::Condvar,
    next_task: std::sync::atomic::AtomicUsize,
}

struct StedcPool {
    busy: std::sync::Mutex<()>,
    shared: std::sync::Arc<PoolShared>,
    n_workers: usize,
}

fn noop_trampoline(_: *const (), _: usize) {}

impl StedcPool {
    fn new() -> Self {
        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 16);
        let shared = std::sync::Arc::new(PoolShared {
            state: std::sync::Mutex::new(PoolState {
                generation: 0,
                active_bg: 0,
                finished_bg: 0,
                trampoline: noop_trampoline,
                ctx: SendCtx(core::ptr::null()),
                n_tasks: 0,
            }),
            work_cvar: std::sync::Condvar::new(),
            done_cvar: std::sync::Condvar::new(),
            next_task: std::sync::atomic::AtomicUsize::new(0),
        });

        let bg = n_workers.saturating_sub(1);
        for tid in 0..bg {
            let shared_bg = std::sync::Arc::clone(&shared);
            let _ = std::thread::Builder::new()
                .name(format!("libresparse-stedc-{tid}"))
                .spawn(move || {
                    use std::sync::atomic::Ordering;
                    let mut my_gen = 0u64;
                    loop {
                        let (trampoline, ctx, n_tasks) = {
                            let mut st = shared_bg.state.lock().unwrap();
                            while st.generation == my_gen {
                                st = shared_bg.work_cvar.wait(st).unwrap();
                            }
                            my_gen = st.generation;
                            if tid >= st.active_bg {
                                continue;
                            }
                            (st.trampoline, st.ctx.0, st.n_tasks)
                        };

                        struct BgFinishGuard<'a>(&'a PoolShared);
                        impl Drop for BgFinishGuard<'_> {
                            fn drop(&mut self) {
                                let mut st = self.0.state.lock().unwrap();
                                st.finished_bg += 1;
                                if st.finished_bg == st.active_bg {
                                    self.0.done_cvar.notify_one();
                                }
                            }
                        }
                        let _finish = BgFinishGuard(&shared_bg);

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

    fn parallel_for<FnTask: Fn(usize) + Sync>(&self, n_tasks: usize, f: FnTask) {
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

        let active_bg = (n_tasks - 1).min(self.n_workers - 1);

        fn trampoline<FnTask: Fn(usize) + Sync>(ctx: *const (), idx: usize) {
            // SAFETY: `ctx` points to `f` on the calling thread's stack, which remains live until
            // all `active_bg` background workers finish and signal `done_cvar`.
            let f = unsafe { &*(ctx as *const FnTask) };
            f(idx);
        }

        self.shared.next_task.store(0, Ordering::Release);
        {
            let mut st = self.shared.state.lock().unwrap();
            st.active_bg = active_bg;
            st.finished_bg = 0;
            st.trampoline = trampoline::<FnTask>;
            st.ctx = SendCtx(&f as *const FnTask as *const ());
            st.n_tasks = n_tasks;
            st.generation = st.generation.wrapping_add(1);
        }
        self.shared.work_cvar.notify_all();

        struct MainWaitGuard<'a> {
            shared: &'a PoolShared,
            active_bg: usize,
        }
        impl Drop for MainWaitGuard<'_> {
            fn drop(&mut self) {
                let mut st = self.shared.state.lock().unwrap();
                while st.finished_bg < self.active_bg {
                    st = self.shared.done_cvar.wait(st).unwrap();
                }
                st.ctx = SendCtx(core::ptr::null());
            }
        }
        let _wait = MainWaitGuard {
            shared: &self.shared,
            active_bg,
        };

        loop {
            let idx = self.shared.next_task.fetch_add(1, Ordering::Relaxed);
            if idx >= n_tasks {
                break;
            }
            f(idx);
        }
    }

    fn parallel_chunks_mut<T: Send, FnChunk: Fn(usize, &mut [T]) + Sync>(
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

fn stedc_pool() -> &'static StedcPool {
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
/// column-major `q_half` directly in GPU VRAM.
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
) {
    let n = n_u32 as usize;
    let row_off = row_off_u32 as usize;
    let rows = rows_u32 as usize;
    let k_half = k_half_u32 as usize;
    let total = rows * k_half;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % rows;
        let p = idx / rows;
        let src_col = cols[p] as usize;
        q_half[r + p * rows] = q_p[(row_off + r) + src_col * n];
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
        s * (delta / s - tau_c / s)
    }
}

/// Build normalized Gu–Eisenstat eigenvector matrices `U_top (k_top x k)` and `U_bot (k_bot x k)`
/// directly in GPU VRAM from the `O(k)` secular outputs `(d_act, z_tilde, root_d_orig, root_tau)`
/// for `F = f64`, eliminating host allocation and `O(k^2)` PCIe uploads.
///
/// Uses 8 storage buffers (`<= 8` WGSL limit). One 256-thread CTA per column `col = 0..k`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn stedc_build_u_kernel<F: Float>(
    d_act: &[F],
    z_tilde: &[F],
    root_d_orig: &[F],
    root_tau: &[F],
    top_rows: &[u32],
    bot_rows: &[u32],
    u_top: &mut [F],
    u_bot: &mut [F],
    k_u32: u32,
    k_top_u32: u32,
    k_bot_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let col = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let k = k_u32 as usize;
    let k_top = k_top_u32 as usize;
    let k_bot = k_bot_u32 as usize;

    let d_orig = root_d_orig[col];
    let tau_c = root_tau[col];

    let mut local_sq = F::new(0.0_f32);
    let mut j = tid;
    while j < k {
        let diff = stedc_shifted_diff::<F>(d_act[j], d_orig, tau_c);
        let val = if diff == F::new(0.0_f32) {
            F::new(1.0_f32)
        } else {
            z_tilde[j] / diff
        };
        local_sq += val * val;
        j += 256;
    }

    let norm_sq = block_reduce_sum::<F>(local_sq, 256usize, use_plane, num_warps);
    let mut s_inv = Shared::<[F]>::new_slice(1usize);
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
        let jj = top_rows[p] as usize;
        let diff = stedc_shifted_diff::<F>(d_act[jj], d_orig, tau_c);
        let val = if diff == F::new(0.0_f32) {
            F::new(1.0_f32)
        } else {
            z_tilde[jj] / diff
        };
        u_top[p + col * k_top] = val * inv_n;
        p += 256;
    }

    let mut p2 = tid;
    while p2 < k_bot {
        let jj = bot_rows[p2] as usize;
        let diff = stedc_shifted_diff::<F>(d_act[jj], d_orig, tau_c);
        let val = if diff == F::new(0.0_f32) {
            F::new(1.0_f32)
        } else {
            z_tilde[jj] / diff
        };
        u_bot[p2 + col * k_bot] = val * inv_n;
        p2 += 256;
    }
}

/// Assemble merged `stedc` eigenvector matrix `Q_out (n x n)` directly in GPU VRAM from GPU GEMM
/// outputs `q_new_top (n1 x k)` and `q_new_bot (n2 x k)` plus deflated columns directly from `q_p`.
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
    n1_u32: u32,
    n2_u32: u32,
    #[comptime] has_top: bool,
    #[comptime] has_bot: bool,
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
        let src = col_src[col];
        let mut val = F::new(0.0_f32);
        if src < 0i32 {
            let d_col = (-1i32 - src) as usize;
            val = q_p[row + d_col * n];
        } else {
            let a_col = src as usize;
            if row < n1 {
                if comptime!(has_top) {
                    val = q_new_top[row + a_col * n1];
                }
            } else if comptime!(has_bot) {
                val = q_new_bot[(row - n1) + a_col * n2];
            }
        }
        q_out[row + col * n] = val;
        idx += stride;
    }
}

/// Compute Gu–Eisenstat Löwner weights `z_tilde[0..k]` with contiguous shifted-root arrays and
/// pairwise numerator/denominator batching (2x fewer FP64 divisions, zero indirect lookups).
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
    let compute_z_chunk = |start: usize, out: &mut [f64]| {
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

/// Host CPU Cuppen merge for small subtrees (`n1 < STEDC_GPU_GEMM_THRESHOLD`).
#[allow(clippy::too_many_arguments)]
fn cuppen_merge_cpu(
    n1: usize,
    n2: usize,
    rho: f64,
    d1: &[f64],
    q1: &[f64],
    d2: &[f64],
    q2: &[f64],
    pool: Option<&StedcPool>,
) -> (Vec<f64>, Vec<f64>) {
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

        let mut d_out = Vec::with_capacity(n);
        let mut q_out = vec![0.0f64; n * n];
        for (col, &(val, is_first, src_col)) in combined.iter().enumerate() {
            d_out.push(val);
            if is_first {
                q_out[col * n..col * n + n1].copy_from_slice(&q1[src_col * n1..(src_col + 1) * n1]);
            } else {
                q_out[col * n + n1..(col + 1) * n]
                    .copy_from_slice(&q2[src_col * n2..(src_col + 1) * n2]);
            }
        }
        return (d_out, q_out);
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

    let max_d = d_p.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let z_norm = z_p.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let scale = max_d.max(sigma_raw * z_norm * z_norm).max(1e-300);
    let tol = 8.0 * f64::EPSILON * scale;

    let mut q_p = vec![0.0f64; n * n];
    let mut col_type = vec![0u8; n];
    for (new_col, &orig_idx) in perm.iter().enumerate() {
        if orig_idx < n1 {
            col_type[new_col] = 0;
            q_p[new_col * n..new_col * n + n1]
                .copy_from_slice(&q1[orig_idx * n1..(orig_idx + 1) * n1]);
        } else {
            col_type[new_col] = 1;
            let j2 = orig_idx - n1;
            q_p[new_col * n + n1..(new_col + 1) * n].copy_from_slice(&q2[j2 * n2..(j2 + 1) * n2]);
        }
    }

    let mut is_deflated = vec![false; n];
    let mut active: Vec<usize> = Vec::with_capacity(n);
    for i in 0..n {
        if (sigma_raw * z_p[i].abs()).abs() <= tol || z_p[i].abs() <= 8.0 * f64::EPSILON * z_norm {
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
        return (d_p, q_p);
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
                let (orig, tau) = solve_secular_root(d_ref, z2_ref, sigma_hat, i);
                *slot = (orig, tau, d_ref[orig] + tau);
            }
        });
    } else {
        for (i, slot) in roots.iter_mut().enumerate() {
            let (orig, tau) = solve_secular_root(&d_act, &z2_hat, sigma_hat, i);
            *slot = (orig, tau, d_act[orig] + tau);
        }
    }

    let root_d_orig: Vec<f64> = roots.iter().map(|&(o, _, _)| d_act[o]).collect();
    let root_tau: Vec<f64> = roots.iter().map(|&(_, t, _)| t).collect();
    let z_tilde = compute_loewner_z_tilde(&d_act, &z_act, &root_d_orig, &root_tau, sigma_hat, pool);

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

    let mut u_top = vec![0.0f64; k_top * k];
    let mut u_bot = vec![0.0f64; k_bot * k];
    {
        let mut col_buf = vec![0.0f64; k];
        for col in 0..k {
            let d_orig = root_d_orig[col];
            let tau_c = root_tau[col];
            let mut norm_sq = 0.0f64;
            for j in 0..k {
                let diff = (d_act[j] - d_orig) - tau_c;
                let val = if diff == 0.0 { 1.0 } else { z_tilde[j] / diff };
                col_buf[j] = val;
                norm_sq += val * val;
            }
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
    for (p, &j) in top_rows.iter().enumerate() {
        let orig_col = active[j];
        q_top[p * n1..(p + 1) * n1].copy_from_slice(&q_p[orig_col * n..orig_col * n + n1]);
    }
    let mut q_bot = vec![0.0f64; n2 * k_bot];
    for (p, &j) in bot_rows.iter().enumerate() {
        let orig_col = active[j];
        q_bot[p * n2..(p + 1) * n2].copy_from_slice(&q_p[orig_col * n + n1..(orig_col + 1) * n]);
    }

    let q_new_top = matmul_cpu(n1, k, k_top, &q_top, &u_top, pool);
    let q_new_bot = matmul_cpu(n2, k, k_bot, &q_bot, &u_bot, pool);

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
    let mut q_out = vec![0.0f64; n * n];
    for (col, &(_, is_defl, src)) in final_entries.iter().enumerate() {
        let dst = &mut q_out[col * n..(col + 1) * n];
        if is_defl {
            dst.copy_from_slice(&q_p[src * n..(src + 1) * n]);
        } else {
            dst[..n1].copy_from_slice(&q_new_top[src * n1..(src + 1) * n1]);
            dst[n1..].copy_from_slice(&q_new_bot[src * n2..(src + 1) * n2]);
        }
    }
    (d_out, q_out)
}

/// Eigenvector representation for a Cuppen subtree node: host `f64` for small subtrees
/// (`n < 2 * STEDC_GPU_GEMM_THRESHOLD`), and GPU-resident `Handle` + host boundary rows
/// (`first_row`, `last_row` in `f64`) for all large levels so `Q` never crosses PCIe again.
enum SubtreeResult {
    Host {
        d: Vec<f64>,
        q: Vec<f64>,
    },
    Device {
        d: Vec<f64>,
        q: Handle,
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
        } => (d, q, first_row, last_row),
        SubtreeResult::Host { d, q } => {
            let mut first_row = Vec::with_capacity(n);
            let mut last_row = Vec::with_capacity(n);
            for col in 0..n {
                first_row.push(q[col * n]);
                last_row.push(q[(n - 1) + col * n]);
            }
            let q_h = upload_f64_as_handle::<F>(client, &q, Some(pool));
            (d, q_h, first_row, last_row)
        }
    }
}

/// GPU-resident Cuppen merge with zero host `n x n` eigenvector allocations and zero GPU-to-CPU
/// readbacks. Tracks `first_row` and `last_row` in full `f64` precision purely on CPU (`O(k^2)`
/// vector-matrix update when `need_boundary_rows` is true) while keeping all `Q` permutations,
/// Givens rotations, gathers, GEMMs, and assembly asynchronously in GPU VRAM.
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

    let max_d = d_p.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let z_norm = z_p.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let scale = max_d.max(sigma_raw * z_norm * z_norm).max(1e-300);
    let tol = 8.0 * f64::EPSILON * scale;

    // Deflation pass recording Givens rotations `(col_a, col_b, c, s)` for GPU replay.
    let mut is_deflated = vec![false; n];
    let mut active: Vec<usize> = Vec::with_capacity(n);
    let mut rot_cols: Vec<u32> = Vec::new();
    let mut rot_cs: Vec<f64> = Vec::new();

    for i in 0..n {
        if (sigma_raw * z_p[i].abs()).abs() <= tol || z_p[i].abs() <= 8.0 * f64::EPSILON * z_norm {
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
            grid_nn.clone(),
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

    let q_top_h = if k_top > 0 {
        let cols_h = client.create_from_slice(u32::as_bytes(&top_cols_u32));
        let h = client.empty((n1 * k_top).max(1) * elem_f);
        let (g, d) = launch_config_1d(n1 * k_top);
        unsafe {
            stedc_gather_q_half_kernel::launch_unchecked::<F>(
                client,
                g,
                d,
                RawBuf::new(&q_p_h, n * n).as_arg(),
                RawBuf::new(&cols_h, k_top).as_arg(),
                RawBuf::new(&h, n1 * k_top).as_arg(),
                n as u32,
                0u32,
                n1 as u32,
                k_top as u32,
            );
        }
        Some(h)
    } else {
        None
    };

    let q_bot_h = if k_bot > 0 {
        let cols_h = client.create_from_slice(u32::as_bytes(&bot_cols_u32));
        let h = client.empty((n2 * k_bot).max(1) * elem_f);
        let (g, d) = launch_config_1d(n2 * k_bot);
        unsafe {
            stedc_gather_q_half_kernel::launch_unchecked::<F>(
                client,
                g,
                d,
                RawBuf::new(&q_p_h, n * n).as_arg(),
                RawBuf::new(&cols_h, k_bot).as_arg(),
                RawBuf::new(&h, n2 * k_bot).as_arg(),
                n as u32,
                n1 as u32,
                n2 as u32,
                k_bot as u32,
            );
        }
        Some(h)
    } else {
        None
    };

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
                let (orig, tau) = solve_secular_root(d_ref, z2_ref, sigma_hat, i);
                *slot = (orig, tau, d_ref[orig] + tau);
            }
        });
    } else {
        for (i, slot) in roots.iter_mut().enumerate() {
            let (orig, tau) = solve_secular_root(&d_act, &z2_hat, sigma_hat, i);
            *slot = (orig, tau, d_act[orig] + tau);
        }
    }

    let root_d_orig: Vec<f64> = roots.iter().map(|&(o, _, _)| d_act[o]).collect();
    let root_tau: Vec<f64> = roots.iter().map(|&(_, t, _)| t).collect();
    let z_tilde = compute_loewner_z_tilde(
        &d_act,
        &z_act,
        &root_d_orig,
        &root_tau,
        sigma_hat,
        Some(pool),
    );

    // Prepare active boundary rows (if non-root) and GPU handles for U_top (k_top x k) & U_bot (k_bot x k).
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
        vec![0.0f64; k]
    } else {
        Vec::new()
    };
    let mut last_act_out = if need_boundary_rows {
        vec![0.0f64; k]
    } else {
        Vec::new()
    };

    let (u_top_h, u_bot_h) = if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f64>() {
        // F = f64: build U_top and U_bot directly in GPU VRAM from O(k) secular vectors (zero
        // O(k^2) host allocation or PCIe upload!).
        let (use_plane, num_warps) = plane_reduce_params(client);
        let d_act_h = upload_f64_as_handle::<F>(client, &d_act, None);
        let z_tilde_h = upload_f64_as_handle::<F>(client, &z_tilde, None);
        let rd_h = upload_f64_as_handle::<F>(client, &root_d_orig, None);
        let rt_h = upload_f64_as_handle::<F>(client, &root_tau, None);
        let top_u32: Vec<u32> = if k_top > 0 {
            top_rows.iter().map(|&v| v as u32).collect()
        } else {
            vec![0u32]
        };
        let bot_u32: Vec<u32> = if k_bot > 0 {
            bot_rows.iter().map(|&v| v as u32).collect()
        } else {
            vec![0u32]
        };
        let top_rows_h = client.create_from_slice(u32::as_bytes(&top_u32));
        let bot_rows_h = client.create_from_slice(u32::as_bytes(&bot_u32));
        let ut_h = client.empty((k_top * k).max(1) * elem_f);
        let ub_h = client.empty((k_bot * k).max(1) * elem_f);
        unsafe {
            stedc_build_u_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(k as u32, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                RawBuf::new(&d_act_h, k).as_arg(),
                RawBuf::new(&z_tilde_h, k).as_arg(),
                RawBuf::new(&rd_h, k).as_arg(),
                RawBuf::new(&rt_h, k).as_arg(),
                RawBuf::new(&top_rows_h, top_u32.len()).as_arg(),
                RawBuf::new(&bot_rows_h, bot_u32.len()).as_arg(),
                RawBuf::new(&ut_h, (k_top * k).max(1)).as_arg(),
                RawBuf::new(&ub_h, (k_bot * k).max(1)).as_arg(),
                k as u32,
                k_top as u32,
                k_bot as u32,
                use_plane,
                num_warps,
            );
        }
        // While GPU builds U_top/U_bot, compute the two scalar boundary rows on CPU if non-root.
        if need_boundary_rows {
            let d_ref = &d_act;
            let zt_ref = &z_tilde;
            let rd_ref = &root_d_orig;
            let rt_ref = &root_tau;
            let fa_ref = &first_act_src;
            let la_ref = &last_act_src;
            let fa_ptr = first_act_out.as_mut_ptr() as usize;
            let la_ptr = last_act_out.as_mut_ptr() as usize;
            let chunk = k.div_ceil(pool.n_workers * 4).max(8);
            pool.parallel_for(k.div_ceil(chunk), |ci| {
                let start = ci * chunk;
                let end = (start + chunk).min(k);
                for col in start..end {
                    let d_orig = rd_ref[col];
                    let tau_c = rt_ref[col];
                    let mut norm_sq = 0.0f64;
                    let mut f_sum = 0.0f64;
                    let mut l_sum = 0.0f64;
                    for j in 0..k {
                        let diff = (d_ref[j] - d_orig) - tau_c;
                        let val = if diff == 0.0 { 1.0 } else { zt_ref[j] / diff };
                        norm_sq += val * val;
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
        // F = f32 (or other): compute normalized U columns in f64 on host pool and store directly
        // into compact f32 buffers (plus boundary rows in one pass — zero f64 U allocation!).
        let mut u_top_f = vec![0.0f32; k_top * k];
        let mut u_bot_f = vec![0.0f32; k_bot * k];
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
        let n_chunks = (pool.n_workers * 4).min(k / 8).max(1);
        let cols_per = k.div_ceil(n_chunks);
        pool.parallel_for(k.div_ceil(cols_per), |ci| {
            let col_start = ci * cols_per;
            let col_count = (k - col_start).min(cols_per);
            let mut col_buf = vec![0.0f64; k];
            for lc in 0..col_count {
                let col = col_start + lc;
                let d_orig = rd_ref[col];
                let tau_c = rt_ref[col];
                let mut norm_sq = 0.0f64;
                for j in 0..k {
                    let diff = (d_ref[j] - d_orig) - tau_c;
                    let val = if diff == 0.0 { 1.0 } else { zt_ref[j] / diff };
                    col_buf[j] = val;
                    norm_sq += val * val;
                }
                let inv_n = 1.0 / norm_sq.sqrt().max(1e-300);
                // SAFETY: distinct `col` slabs per chunk `ci`.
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
            if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>() {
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
            if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>() {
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
    let top_res_h = if let (Some(qt_h), Some(ut_h)) = (&q_top_h, &u_top_h) {
        let ct_h = client.empty((n1 * k).max(1) * elem_f);
        gemm_submatrix::<F>(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            n1,
            k,
            k_top,
            F::new(1.0),
            RawBuf::new(qt_h, n1 * k_top),
            0,
            n1,
            RawBuf::new(ut_h, k_top * k),
            0,
            k_top,
            F::new(0.0),
            RawBuf::new(&ct_h, n1 * k),
            0,
            n1,
        );
        Some(ct_h)
    } else {
        None
    };

    let bot_res_h = if let (Some(qb_h), Some(ub_h)) = (&q_bot_h, &u_bot_h) {
        let cb_h = client.empty((n2 * k).max(1) * elem_f);
        gemm_submatrix::<F>(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            n2,
            k,
            k_bot,
            F::new(1.0),
            RawBuf::new(qb_h, n2 * k_bot),
            0,
            n2,
            RawBuf::new(ub_h, k_bot * k),
            0,
            k_bot,
            F::new(0.0),
            RawBuf::new(&cb_h, n2 * k),
            0,
            n2,
        );
        Some(cb_h)
    } else {
        None
    };

    // Combine deflated + active eigenvalues and sort ascending.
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
    let mut col_src: Vec<i32> = Vec::with_capacity(n);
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
    for &(_, is_defl, src) in &final_entries {
        if is_defl {
            col_src.push(-1i32 - (src as i32));
            if need_boundary_rows {
                first_row.push(first_p[src]);
                last_row.push(last_p[src]);
            }
        } else {
            col_src.push(src as i32);
            if need_boundary_rows {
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

    let q_out_h = client.empty((n * n).max(1) * elem_f);
    unsafe {
        stedc_assemble_q_from_qp_kernel::launch_unchecked::<F>(
            client,
            grid_nn,
            dim_nn,
            RawBuf::new(top_ref, if has_top { n1 * k } else { 1 }).as_arg(),
            RawBuf::new(bot_ref, if has_bot { n2 * k } else { 1 }).as_arg(),
            RawBuf::new(&q_p_h, n * n).as_arg(),
            RawBuf::new(&col_src_h, n).as_arg(),
            RawBuf::new(&q_out_h, n * n).as_arg(),
            n as u32,
            n1 as u32,
            n2 as u32,
            has_top,
            has_bot,
        );
    }

    SubtreeResult::Device {
        d: d_out,
        q: q_out_h,
        first_row,
        last_row,
    }
}

type CuppenResultSlot = std::sync::Mutex<Option<SubtreeResult>>;

/// Execute the full bottom-up flat level-parallel Cuppen tree, keeping all large levels
/// (`n1 >= STEDC_GPU_GEMM_THRESHOLD`) 100% GPU-resident with zero intermediate PCIe downloads.
fn run_cuppen_tree<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    d: &[f64],
    e: &[f64],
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
            *res_ref[id].lock().unwrap() = Some(SubtreeResult::Host { d: dl, q: ql });
        });
    }

    // Internal levels 1 ..= root_height.
    for (lvl_idx, level_nodes) in levels.iter().enumerate().skip(1) {
        let is_root_level = lvl_idx == root_height;
        let max_n1 = level_nodes
            .iter()
            .map(|&id| nodes[id].len / 2)
            .max()
            .unwrap_or(0);
        if max_n1 < STEDC_GPU_GEMM_THRESHOLD {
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
                        SubtreeResult::Host { d: d1, q: q1 },
                        SubtreeResult::Host { d: d2, q: q2 },
                    ) = (left, right)
                    else {
                        unreachable!();
                    };
                    let (d_out, q_out) =
                        cuppen_merge_cpu(n1, n2, node.rho, &d1, &q1, &d2, &q2, None);
                    *res_ref[id].lock().unwrap() = Some(SubtreeResult::Host { d: d_out, q: q_out });
                });
            } else {
                // Fine-grained intra-node CPU parallelism.
                for &id in level_nodes {
                    let node = &nodes[id];
                    let n1 = node.len / 2;
                    let n2 = node.len - n1;
                    let left = results[node.left].lock().unwrap().take().unwrap();
                    let right = results[node.right].lock().unwrap().take().unwrap();
                    let (
                        SubtreeResult::Host { d: d1, q: q1 },
                        SubtreeResult::Host { d: d2, q: q2 },
                    ) = (left, right)
                    else {
                        unreachable!();
                    };
                    let (d_out, q_out) =
                        cuppen_merge_cpu(n1, n2, node.rho, &d1, &q1, &d2, &q2, Some(pool));
                    *results[id].lock().unwrap() = Some(SubtreeResult::Host { d: d_out, q: q_out });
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
    match run_cuppen_tree::<F>(client, d, e, pool) {
        SubtreeResult::Host { d, q } => (d, q),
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
    match run_cuppen_tree::<F>(client, d, e, pool) {
        SubtreeResult::Host { d, q } => {
            let q_h = upload_f64_as_handle::<F>(client, &q, Some(pool));
            (d, DenseMatrix::from_raw_handle(q_h, n, n))
        }
        SubtreeResult::Device { d, q, .. } => (d, DenseMatrix::from_raw_handle(q, n, n)),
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
///    32) reduces `A = Q_T T Q_Tᵀ` using fused multi-column `symv` + panel dot products and
///    symmetric lower-triangle rank-2k updates (`syr2k`).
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

    // 1. GPU blocked Householder tridiagonalization.
    let (work, ld_work, d_dev, e_dev, tau_dev) = sytrd_gpu(client, uplo, a)?;

    // 2. Read tridiagonal (d, e) to host (2n scalars) and solve in f64.
    let d_host_f = d_dev.to_vec(client)?;
    let e_host_f = e_dev.to_vec(client)?;
    let d_f64: Vec<f64> = d_host_f
        .iter()
        .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap())
        .collect();
    let e_f64: Vec<f64> = e_host_f[..n - 1]
        .iter()
        .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap())
        .collect();

    let (vals_f64, eigenvectors) = match job {
        EigJob::ValuesOnly => {
            let (vals, _) = tridiag_ql(&d_f64, &e_f64, false);
            (vals, None)
        }
        EigJob::ValuesAndVectors => {
            let (vals, q_dev) = tridiag_stedc_gpu::<F>(client, &d_f64, &e_f64);

            // 3. GPU blocked compact-WY back-transformation: Q <- Q_trid * Q.
            // Reflectors v_j (0 <= j < n - 1) live in work[1..n, 0..n-1] (offset = 1, ld = ld_work)
            // and act on rows 1..n of q_dev (c_base_offset = 1, ld = n).
            let work_buf = RawBuf::new(work.handle(), work.len());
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
            (vals, Some(q_dev))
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
/// 2. **Reduction to standard symmetric form (`sygst`)**: Transforms the pencil to an equivalent
///    standard symmetric problem `C Y = Y Λ` via GPU BLAS-3 triangular solves (`trsm`:
///    `C = L⁻¹ A L⁻ᵀ` or `C = U⁻ᵀ A U⁻¹` for `ITYPE = 1`) or masked triangular `gemm`
///    (`C = Lᵀ A L` or `C = U A Uᵀ` for `ITYPE = 2, 3`), followed by explicit symmetrization
///    `C ← 0.5 (C + Cᵀ)` to eliminate floating-point asymmetry.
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

    // 1. Cholesky factorize B: B = L L^T (Lower) or B = U^T U (Upper).
    let mut b_fac = b.clone_device(client);
    potrf_uplo(client, uplo, &mut b_fac)?;

    // 2. Build full symmetric copy of A from triangle `uplo`.
    let mut c_mat = DenseMatrix::<F>::uninit(client, n, n);
    let total = n * n;
    let (cc, cd) = launch_config_1d(total);
    let is_lower = uplo == Uplo::Lower;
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

    // Optional masked triangular factor (L or U) needed for ITYPE = 2, 3.
    let mut tri_factor: Option<DenseMatrix<F>> = None;

    match itype {
        GenEigType::AxEqLambdaBx => {
            if is_lower {
                // C = L^{-1} A L^{-T}
                trsm(
                    client,
                    Side::Left,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    Diag::NonUnit,
                    F::new(1.0),
                    &b_fac,
                    &mut c_mat,
                )?;
                trsm(
                    client,
                    Side::Right,
                    Uplo::Lower,
                    Transpose::Trans,
                    Diag::NonUnit,
                    F::new(1.0),
                    &b_fac,
                    &mut c_mat,
                )?;
            } else {
                // C = U^{-T} A U^{-1}
                trsm(
                    client,
                    Side::Left,
                    Uplo::Upper,
                    Transpose::Trans,
                    Diag::NonUnit,
                    F::new(1.0),
                    &b_fac,
                    &mut c_mat,
                )?;
                trsm(
                    client,
                    Side::Right,
                    Uplo::Upper,
                    Transpose::NoTrans,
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
        }
    }

    // Symmetrize C <- 0.5 * (C + C^T) to eliminate floating-point asymmetry.
    let c_sym = DenseMatrix::<F>::uninit(client, n, n);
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

    // 3. Solve standard symmetric eigensystem C Y = Y Lambda.
    let mut res = syevd(client, job, uplo, &c_sym)?;

    // 4. Back-transform eigenvectors if requested.
    if let Some(ref mut vecs) = res.eigenvectors {
        match itype {
            GenEigType::AxEqLambdaBx | GenEigType::AbxEqLambdaX => {
                if is_lower {
                    // X = L^{-T} Y
                    trsm(
                        client,
                        Side::Left,
                        Uplo::Lower,
                        Transpose::Trans,
                        Diag::NonUnit,
                        F::new(1.0),
                        &b_fac,
                        vecs,
                    )?;
                } else {
                    // X = U^{-1} Y
                    trsm(
                        client,
                        Side::Left,
                        Uplo::Upper,
                        Transpose::NoTrans,
                        Diag::NonUnit,
                        F::new(1.0),
                        &b_fac,
                        vecs,
                    )?;
                }
            }
            GenEigType::BaxEqLambdaX => {
                let tri = tri_factor.as_ref().expect("tri_factor built for ITYPE=3");
                let mut x_out = DenseMatrix::<F>::uninit(client, n, n);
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
                        &mut x_out,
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
                        &mut x_out,
                    )?;
                }
                *vecs = x_out;
            }
        }
    }

    Ok(res)
}
