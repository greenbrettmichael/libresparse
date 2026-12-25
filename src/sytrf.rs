//! Blocked dense symmetric indefinite factorization ([`sytrf`], [`sytrs`], [`sytrs_vec`],
//! [`sytrf_solve`], [`sytrf_solve_mat`]) with Bunch–Kaufman `1 × 1` / `2 × 2` partial pivoting,
//! exact Sylvester [`Inertia`] reporting, and the stateful [`DenseLdlt`] direct solver.
//!
//! Conventions match LAPACK (`dsytrf`/`ssytrf`, `dsytrs`/`ssytrs`) and NVIDIA cuSOLVER
//! (`cusolverDn{D,S}sytrf`, `cusolverDnXsytrs`):
//! - For [`Uplo::Lower`], factors `P A Pᵀ = L D Lᵀ` in place in the lower triangle of `a`.
//! - For [`Uplo::Upper`], factors `P A Pᵀ = U D Uᵀ` in place in the upper triangle of `a`.
//! - The 1-based LAPACK pivot array `ipiv` encodes symmetric interchanges and block sizes:
//!   - `ipiv[k] > 0`: `1 × 1` diagonal block at `k`; row/col `k` swapped with `ipiv[k] - 1`.
//!   - `ipiv[k] < 0`: `2 × 2` diagonal block at `(k, k + 1)` for [`Uplo::Lower`] (with
//!     `ipiv[k] == ipiv[k + 1]`, row/col `k + 1` swapped with `-ipiv[k] - 1`), or at
//!     `(k - 1, k)` for [`Uplo::Upper`] (with `ipiv[k] == ipiv[k - 1]`, row/col `k - 1`
//!     swapped with `-ipiv[k] - 1`).
//!
//! # Algorithm
//! Uses a blocked right-looking Bunch–Kaufman (`lasyf`) factorization with pivoting threshold
//! `α = (1 + √17) / 8 ≈ 0.6404`:
//! - Single-CTA zero-host-sync GPU Bunch–Kaufman panel kernels (`nb = 64`) build up to 64
//!   columns of `L` and `W = L D` while choosing `1 × 1` or `2 × 2` symmetric pivots.
//! - Trailing Schur-complement updates (`A₂₂ ← A₂₂ - L₂₁ W₂₁ᵀ`) execute via compact triangular
//!   GPU BLAS-3 `GEMM`.
//! - Upper-triangle factorization reduces identically to the lower-triangle path via the
//!   exchange-matrix similarity `B = J A J` (`J_{i, n-1-i} = 1`).
//!
//! # High-Level vs Low-Level API
//! - Use [`DenseLdlt`] for reusable indefinite solver handles (ideal for KKT / saddle-point
//!   systems, interior-point optimization, and inertia checking) implementing [`DirectSolver`].
//! - Use [`sytrf`] / [`sytrs`] / [`sytrs_vec`] for in-place LAPACK-style factor/solve control.
//!
//! # References
//! - Bunch, J. R., & Kaufman, L. (1977). *Some Stable Methods for Calculating Inertia and
//!   Solving Symmetric Linear Systems*. Mathematics of Computation 31(137), 163–179.
//! - Ashcraft, C., Grimes, R. G., & Lewis, J. G. (1998). *Accurate Symmetric Indefinite Linear
//!   Equation Solvers*. SIAM J. Matrix Anal. Appl. 20(2), 513–561.
//! - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
//!   `xSYTRF` / `xSYTRS`. SIAM.

use cubecl::prelude::*;

use crate::blas1::{REDUCE_BLOCK_SIZE, block_reduce_max, plane_reduce_params};
use crate::blas2::gemv_submatrix;
use crate::blas3::{gemm_submatrix, gemm_tri_submatrix};
use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::{Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::sparse_ldlt::Inertia;
use crate::traits::DirectSolver;
use crate::types::{DeviceVec, launch_config_1d};

/// Panel width for blocked GPU Bunch–Kaufman factorization (`dlasyf`).
const SYTRF_BLOCK_SIZE: usize = 64;
/// Panel width for blocked GPU `sytrs` forward/backward solves.
const SYTRS_BLOCK_SIZE: usize = 64;
/// Optimal Bunch–Kaufman pivoting constant `α = (1 + √17) / 8`.
const BK_ALPHA: f64 = 0.640_388_203_202_207_6;

/// Bunch–Kaufman pivot record and exact Sylvester [`Inertia`] returned by [`sytrf`].
///
/// Stores the 1-based LAPACK `ipiv` permutation/block-structure array, the triangle selector
/// [`Uplo`], exact eigenvalue sign counts (`positive`, `negative`, `zero` via Sylvester's Law
/// of Inertia on the block-diagonal `D`), and the 1-based index of the first exact zero pivot.
/// Commonly passed to [`sytrs`] / [`sytrs_vec`] for solving `A X = B`, or inspected in
/// nonlinear optimization and interior-point methods (e.g., checking whether a KKT matrix has
/// the required `(n_primal, n_dual, 0)` inertia).
#[derive(Debug, Clone)]
pub struct SytrfPivots {
    /// 1-based LAPACK `ipiv` array of length `n`.
    ipiv: Vec<i32>,
    /// Exact inertia (counts of positive, negative, and zero eigenvalues of `D`).
    inertia: Inertia,
    /// Matrix triangle used during factorization.
    uplo: Uplo,
    /// 1-based index of the first exact zero pivot (`0` if nonsingular).
    first_zero_pivot: usize,
}

impl SytrfPivots {
    /// Borrow the 1-based LAPACK `ipiv` pivot slice of length `n`.
    ///
    /// Positive entries denote `1 × 1` pivots (`ipiv[k] - 1` is the 0-based swap partner);
    /// negative pairs denote `2 × 2` pivots (`-ipiv[k] - 1` is the 0-based swap partner).
    ///
    /// # Returns
    /// Slice of 1-based LAPACK pivot indices.
    #[inline]
    pub fn ipiv(&self) -> &[i32] {
        &self.ipiv
    }

    /// Return the exact Sylvester [`Inertia`] `(positive, negative, zero)` of the factorized
    /// symmetric matrix `A`.
    ///
    /// Computed from the eigenvalues of the `1 × 1` and `2 × 2` blocks of `D`, which by
    /// Sylvester's Law of Inertia share the exact eigenvalue signs of `A`.
    ///
    /// # Returns
    /// The [`Inertia`] struct of eigenvalue sign counts.
    #[inline]
    pub fn inertia(&self) -> Inertia {
        self.inertia
    }

    /// Return the triangle ([`Uplo::Lower`] or [`Uplo::Upper`]) used to produce these pivots.
    ///
    /// # Returns
    /// The [`Uplo`] triangle selector passed to [`sytrf`].
    #[inline]
    pub fn uplo(&self) -> Uplo {
        self.uplo
    }

    /// Return the order `n` of the factorized `n × n` symmetric matrix.
    ///
    /// # Returns
    /// Matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.ipiv.len()
    }

    /// Return `true` if any exact zero eigenvalue was encountered in the block diagonal `D`.
    ///
    /// # Returns
    /// `true` when `self.inertia().zero > 0`.
    #[inline]
    pub fn is_singular(&self) -> bool {
        self.inertia.zero > 0
    }

    /// Return the 1-based index of the first exact zero pivot (`0` if nonsingular), matching
    /// LAPACK `xSYTRF` `INFO` semantics.
    ///
    /// # Returns
    /// `0` for a nonsingular factorization, or a 1-based index `1..=n` of the first zero pivot.
    #[inline]
    pub fn first_zero_pivot(&self) -> usize {
        self.first_zero_pivot
    }
}

// ============================================================================
// GPU Kernels for Blocked Bunch-Kaufman Factorization (`sytrf`)
// ============================================================================

/// Reverse-order symmetric triangle flip ($B = J A J$, where $J_{i, n-1-i} = 1$), copying the
/// upper triangle of `src` into the lower triangle of `dst` (`upper_to_lower = true`) or the
/// lower triangle of `src` into the upper triangle of `dst` (`upper_to_lower = false`).
#[cube(launch_unchecked)]
fn flip_sym_triangle_kernel<F: Float>(
    src: &[F],
    dst: &mut [F],
    n_u32: u32,
    ld_src_u32: u32,
    ld_dst_u32: u32,
    #[comptime] upper_to_lower: bool,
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
        if comptime!(upper_to_lower) {
            if r >= c {
                // Destination (r, c) in lower triangle <- source (n-1-r, n-1-c) in upper triangle.
                let sr = n - 1 - r;
                let sc = n - 1 - c;
                dst[r + c * ld_dst] = src[sr + sc * ld_src];
            }
        } else if r <= c {
            // Destination (r, c) in upper triangle <- source (n-1-r, n-1-c) in lower triangle.
            let sr = n - 1 - r;
            let sc = n - 1 - c;
            dst[r + c * ld_dst] = src[sr + sc * ld_src];
        }
        idx += stride;
    }
}

/// WGSL-uniform block reduction returning the `(max_val, argmax_idx)` across `block_size` threads.
/// Ties break toward the smaller index for deterministic pivoting.
#[cube]
fn block_reduce_argmax<F: Float>(val: F, idx: u32, #[comptime] block_size: usize) -> (F, u32) {
    let tid = UNIT_POS_X as usize;
    let mut s_val = Shared::<[F]>::new_slice(block_size);
    let mut s_idx = Shared::<[u32]>::new_slice(block_size);
    s_val[tid] = val;
    s_idx[tid] = idx;
    sync_cube();

    #[unroll]
    for shift in 0..10usize {
        let step = comptime!(block_size >> (shift + 1));
        if comptime!(step > 0) {
            if tid < step {
                let v_other = s_val[tid + step];
                let i_other = s_idx[tid + step];
                let v_self = s_val[tid];
                let i_self = s_idx[tid];
                if v_other > v_self || (v_other == v_self && i_other < i_self) {
                    s_val[tid] = v_other;
                    s_idx[tid] = i_other;
                }
            }
            sync_cube();
        }
    }
    (s_val[0], s_idx[0])
}

/// Single-CTA zero-host-sync GPU Bunch–Kaufman lower-triangular panel factorization (`dlasyf`).
///
/// Factors up to `nb` columns starting at global offset `k0` (`m = n - k0` local rows):
/// - Updates columns on-the-fly using `L` (in `a[:, k0..k0+j]`) and `W` (padded with `k_pad`
///   leading rows and 4-aligned stride `ldw` so trailing `f32` `gemm_tri_submatrix` updates
///   always stay 128-bit `vec4`-aligned even after `2x2` pivots).
/// - Performs exact Bunch–Kaufman $1{\times}1$ / $2{\times}2$ pivoting with threshold $\alpha$.
/// - Applies symmetric swaps inside columns `k0..n` of `a` and inside `W`, recording `(gp, gq)`
///   pairs into `swaps_out` so a subsequent multi-CTA kernel applies them to columns `0..k0`.
/// - Writes 1-based `ipiv_out[k0..k0+kb]`, accumulates device `inertia_out[0..3]`, and stores
///   the realized panel width `kb` into `panel_info_out[0]` (and first zero pivot into `[1]`).
///
/// All `sync_cube()` barriers execute inside a uniform `while iter < nb` loop (100% WGSL-safe).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn sytrf_lower_panel_cta_kernel<F: Float + CubeElement>(
    a: &mut [F],
    w_buf: &mut [F],
    ipiv_out: &mut [i32],
    swaps_out: &mut [u32],
    inertia_out: &mut [u32],
    panel_info_out: &mut [u32],
    n_u32: u32,
    lda_u32: u32,
    k0_u32: u32,
    nb_u32: u32,
    k_pad_u32: u32,
    ldw_u32: u32,
    alpha_f: InputScalar,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let alpha_f = alpha_f.get::<F>();
    let tid = UNIT_POS_X as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let k0 = k0_u32 as usize;
    let nb = nb_u32 as usize;
    let k_pad = k_pad_u32 as usize;
    let ldw = ldw_u32 as usize;
    let m = n - k0;

    // Small shared scratch (< 2 KB even in f64).
    let mut s_wrow = Shared::<[F]>::new_slice(SYTRF_BLOCK_SIZE + 2usize);
    let mut s_fmeta = Shared::<[F]>::new_slice(16usize);
    let mut s_imeta = Shared::<[u32]>::new_slice(16usize);
    // s_imeta layout:
    // [0]: j (current local column in 0..nb)
    // [1]: done (0 or 1)
    // [2]: imax (local row > j)
    // [3]: need_imax (0 or 1)
    // [4]: step (1 or 2)
    // [5]: kp (local pivot row)
    // [6]: num_swaps
    // [7]: pos_cnt, [8]: neg_cnt, [9]: zero_cnt, [10]: first_zero (1-based or 0)

    if tid < 16 {
        s_imeta[tid] = 0u32;
        s_fmeta[tid] = F::new(0.0_f32);
    }
    sync_cube();

    let mut iter = 0usize;
    while iter < nb {
        let j = s_imeta[0] as usize;
        let done = s_imeta[1];
        let active = done == 0u32 && j < nb && (k0 + j) < n;

        // ------------------------------------------------------------------
        // Step A: Load row `j` of W[:, 0..j] into SMEM and update W[j..m, j].
        // ------------------------------------------------------------------
        if active {
            if tid < j {
                s_wrow[tid] = w_buf[k_pad + j + tid * ldw];
            }
        }
        sync_cube();

        let mut local_max = F::new(-1.0_f32);
        let mut local_idx = 0xffff_ffffu32;
        if active {
            let col_g = k0 + j;
            let mut r = j + tid;
            while r < m {
                let gr = k0 + r;
                let mut val = a[gr + col_g * lda];
                let mut p = 0usize;
                let mut a_ptr = gr + k0 * lda;
                while p + 4usize <= j {
                    val -= a[a_ptr] * s_wrow[p];
                    val -= a[a_ptr + lda] * s_wrow[p + 1usize];
                    val -= a[a_ptr + 2usize * lda] * s_wrow[p + 2usize];
                    val -= a[a_ptr + 3usize * lda] * s_wrow[p + 3usize];
                    a_ptr += 4usize * lda;
                    p += 4usize;
                }
                while p < j {
                    val -= a[a_ptr] * s_wrow[p];
                    a_ptr += lda;
                    p += 1usize;
                }
                w_buf[k_pad + r + j * ldw] = val;
                if r > j {
                    let av = F::abs(val);
                    if av > local_max {
                        local_max = av;
                        local_idx = r as u32;
                    }
                }
                r += block_size;
            }
        }
        sync_cube();

        let (colmax_raw, imax_raw) = block_reduce_argmax::<F>(local_max, local_idx, block_size);

        if tid == 0 {
            if active {
                let absakk = F::abs(w_buf[k_pad + j + j * ldw]);
                let colmax = if colmax_raw < F::new(0.0_f32) {
                    F::new(0.0_f32)
                } else {
                    colmax_raw
                };
                s_fmeta[0] = absakk;
                s_fmeta[1] = colmax;
                s_imeta[2] = imax_raw;

                let max_val = if absakk > colmax { absakk } else { colmax };
                if max_val == F::new(0.0_f32) {
                    // Exact singular 1x1 pivot.
                    s_imeta[3] = 0u32; // need_imax
                    s_imeta[4] = 1u32; // step
                    s_imeta[5] = j as u32; // kp
                } else if absakk >= alpha_f * colmax {
                    // Accept 1x1 pivot at j without swap.
                    s_imeta[3] = 0u32;
                    s_imeta[4] = 1u32;
                    s_imeta[5] = j as u32;
                } else {
                    // Need column `imax` to evaluate Bunch-Kaufman 1x1 vs 2x2 decision.
                    s_imeta[3] = 1u32;
                }
            } else {
                s_imeta[3] = 0u32;
            }
        }
        sync_cube();

        // ------------------------------------------------------------------
        // Step B: If `need_imax == 1`, update column `imax` into W[:, j+1] and
        //         compute `rowmax` (off-diagonal max of updated column `imax`).
        // ------------------------------------------------------------------
        let need_imax = s_imeta[3] != 0u32;
        let imax = s_imeta[2] as usize;
        if active && need_imax {
            if tid < j {
                s_wrow[tid] = w_buf[k_pad + imax + tid * ldw];
            }
        }
        sync_cube();

        let mut local_rmax = F::new(0.0_f32);
        if active && need_imax {
            let g_imax = k0 + imax;
            let mut r = j + tid;
            while r < m {
                let gr = k0 + r;
                // Read symmetric entry (r, imax) from lower triangle of A:
                // if r <= imax -> A[g_imax, gr]; else -> A[gr, g_imax].
                let mut val = if r <= imax {
                    a[g_imax + gr * lda]
                } else {
                    a[gr + g_imax * lda]
                };
                let mut p = 0usize;
                let mut a_ptr = gr + k0 * lda;
                while p + 4usize <= j {
                    val -= a[a_ptr] * s_wrow[p];
                    val -= a[a_ptr + lda] * s_wrow[p + 1usize];
                    val -= a[a_ptr + 2usize * lda] * s_wrow[p + 2usize];
                    val -= a[a_ptr + 3usize * lda] * s_wrow[p + 3usize];
                    a_ptr += 4usize * lda;
                    p += 4usize;
                }
                while p < j {
                    val -= a[a_ptr] * s_wrow[p];
                    a_ptr += lda;
                    p += 1usize;
                }
                w_buf[k_pad + r + (j + 1) * ldw] = val;
                if r != imax {
                    let av = F::abs(val);
                    if av > local_rmax {
                        local_rmax = av;
                    }
                }
                r += block_size;
            }
        }
        sync_cube();

        let rowmax = block_reduce_max::<F>(local_rmax, block_size, use_plane, num_warps);

        if tid == 0 {
            if active && need_imax {
                let absakk = s_fmeta[0];
                let colmax = s_fmeta[1];
                let a_imax_imax = F::abs(w_buf[k_pad + imax + (j + 1) * ldw]);

                // Bunch-Kaufman partial pivoting decision (matching LAPACK `dlasyf`).
                if absakk * rowmax >= alpha_f * colmax * colmax {
                    // Accept 1x1 pivot at j (no swap).
                    s_imeta[4] = 1u32;
                    s_imeta[5] = j as u32;
                } else if a_imax_imax >= alpha_f * rowmax {
                    // Swap j and imax; accept 1x1 pivot!
                    s_imeta[4] = 1u32;
                    s_imeta[5] = imax as u32;
                } else if j + 1 >= nb && (k0 + j + 1) < n {
                    // 2x2 pivot requested at the very last column of this panel:
                    // finish this panel at `kb = j` and handle column `j` in the next panel!
                    s_imeta[1] = 1u32;
                } else {
                    // Swap j+1 and imax; accept 2x2 pivot at (j, j+1)!
                    s_imeta[4] = 2u32;
                    s_imeta[5] = imax as u32;
                }
            }
        }
        sync_cube();

        let still_active = s_imeta[1] == 0u32 && j < nb && (k0 + j) < n;
        let step = s_imeta[4] as usize;
        let kp = s_imeta[5] as usize;
        let swap_p = if step == 2 { j + 1 } else { j };
        let do_swap = still_active && kp != swap_p;

        // ------------------------------------------------------------------
        // Step C: Apply symmetric swap `(swap_p, kp)` to A[:, k0..n] and W.
        // ------------------------------------------------------------------
        if do_swap {
            let gp = k0 + swap_p;
            let gq = k0 + kp;

            // 1. Diagonal swap.
            if tid == 0 {
                let tmp = a[gp + gp * lda];
                a[gp + gp * lda] = a[gq + gq * lda];
                a[gq + gq * lda] = tmp;

                // Record swap for deferred application to columns 0..k0.
                let s_idx = s_imeta[6] as usize;
                swaps_out[2 * s_idx] = gp as u32;
                swaps_out[2 * s_idx + 1] = gq as u32;
                s_imeta[6] = (s_idx + 1) as u32;
            }

            // 2. Previous columns inside current panel: cols k0 .. k0+j -> swap rows gp and gq,
            //    and swap rows swap_p and kp in W[:, 0..j].
            let mut pc = tid;
            while pc < j {
                let t_a = a[gp + (k0 + pc) * lda];
                a[gp + (k0 + pc) * lda] = a[gq + (k0 + pc) * lda];
                a[gq + (k0 + pc) * lda] = t_a;

                let t_w = w_buf[k_pad + swap_p + pc * ldw];
                w_buf[k_pad + swap_p + pc * ldw] = w_buf[k_pad + kp + pc * ldw];
                w_buf[k_pad + kp + pc * ldw] = t_w;
                pc += block_size;
            }

            // 3. Trailing rows below gq (`r in (gq+1)..n`): swap cols gp and gq.
            let mut r_bel = gq + 1 + tid;
            while r_bel < n {
                let tmp = a[r_bel + gp * lda];
                a[r_bel + gp * lda] = a[r_bel + gq * lda];
                a[r_bel + gq * lda] = tmp;
                r_bel += block_size;
            }

            // 4. Intermediate segment (`t in (gp+1)..gq`): swap A[t, gp] with A[gq, t].
            let mut t_mid = gp + 1 + tid;
            while t_mid < gq {
                let tmp = a[t_mid + gp * lda];
                a[t_mid + gp * lda] = a[gq + t_mid * lda];
                a[gq + t_mid * lda] = tmp;
                t_mid += block_size;
            }

            // 5. Update current W columns for the swap.
            if tid == 0 {
                if step == 1 {
                    // W[:, j+1] holds updated column `kp`. Swap entries `j` and `kp` in W[:, j+1],
                    // then below we copy W[j..m, j+1] -> W[j..m, j].
                    let tmp = w_buf[k_pad + j + (j + 1) * ldw];
                    w_buf[k_pad + j + (j + 1) * ldw] = w_buf[k_pad + kp + (j + 1) * ldw];
                    w_buf[k_pad + kp + (j + 1) * ldw] = tmp;
                } else {
                    // 2x2 pivot: swap rows `j+1` and `kp` in both W[:, j] and W[:, j+1].
                    let t0 = w_buf[k_pad + (j + 1) + j * ldw];
                    w_buf[k_pad + (j + 1) + j * ldw] = w_buf[k_pad + kp + j * ldw];
                    w_buf[k_pad + kp + j * ldw] = t0;

                    let t1 = w_buf[k_pad + (j + 1) + (j + 1) * ldw];
                    w_buf[k_pad + (j + 1) + (j + 1) * ldw] = w_buf[k_pad + kp + (j + 1) * ldw];
                    w_buf[k_pad + kp + (j + 1) * ldw] = t1;
                }
            }
        }
        sync_cube();

        // For a 1x1 swapped pivot, copy W[j..m, j+1] into W[j..m, j].
        if do_swap && step == 1 {
            let mut r_cp = j + tid;
            while r_cp < m {
                w_buf[k_pad + r_cp + j * ldw] = w_buf[k_pad + r_cp + (j + 1) * ldw];
                r_cp += block_size;
            }
        }
        sync_cube();

        // ------------------------------------------------------------------
        // Step D: Write D block, scale L column(s) by D^{-1}, record ipiv & inertia.
        // ------------------------------------------------------------------
        if still_active {
            if step == 1 {
                if tid == 0 {
                    let d11 = w_buf[k_pad + j + j * ldw];
                    a[(k0 + j) + (k0 + j) * lda] = d11;
                    s_fmeta[2] = d11;
                    if d11 == F::new(0.0_f32) {
                        s_imeta[9] = s_imeta[9] + 1u32;
                        if s_imeta[10] == 0u32 {
                            s_imeta[10] = (k0 + j + 1) as u32;
                        }
                        s_fmeta[3] = F::new(0.0_f32);
                    } else {
                        if d11 > F::new(0.0_f32) {
                            s_imeta[7] = s_imeta[7] + 1u32;
                        } else {
                            s_imeta[8] = s_imeta[8] + 1u32;
                        }
                        s_fmeta[3] = F::new(1.0_f32) / d11;
                    }
                    ipiv_out[k0 + j] = (k0 + kp + 1) as i32;
                }
            } else {
                // 2x2 pivot at (j, j+1).
                if tid == 0 {
                    let d11 = w_buf[k_pad + j + j * ldw];
                    let d21 = w_buf[k_pad + (j + 1) + j * ldw];
                    let d22 = w_buf[k_pad + (j + 1) + (j + 1) * ldw];
                    a[(k0 + j) + (k0 + j) * lda] = d11;
                    a[(k0 + j + 1) + (k0 + j) * lda] = d21;
                    a[(k0 + j + 1) + (k0 + j + 1) * lda] = d22;

                    // Overflow-safe 2x2 inverse parameters (LAPACK dlasyf):
                    // t = 1 / ((d11/d21)*(d22/d21) - 1), d21_inv = 1 / d21.
                    let d21_inv = F::new(1.0_f32) / d21;
                    let d11_s = d11 * d21_inv;
                    let d22_s = d22 * d21_inv;
                    let denom = d11_s * d22_s - F::new(1.0_f32);
                    let t_val = F::new(1.0_f32) / denom;
                    s_fmeta[2] = d11_s;
                    s_fmeta[3] = d22_s;
                    s_fmeta[4] = t_val * d21_inv;

                    // Exact inertia of 2x2 symmetric block [[d11, d21], [d21, d22]]:
                    // sign(det) == sign(denom) since det = d21^2 * denom and d21 != 0.
                    if denom < F::new(0.0_f32) {
                        s_imeta[7] = s_imeta[7] + 1u32;
                        s_imeta[8] = s_imeta[8] + 1u32;
                    } else if denom > F::new(0.0_f32) {
                        if d11 + d22 > F::new(0.0_f32) {
                            s_imeta[7] = s_imeta[7] + 2u32;
                        } else {
                            s_imeta[8] = s_imeta[8] + 2u32;
                        }
                    } else {
                        // Singular 2x2 (extremely rare): one zero, one with sign of trace.
                        s_imeta[9] = s_imeta[9] + 1u32;
                        if s_imeta[10] == 0u32 {
                            s_imeta[10] = (k0 + j + 1) as u32;
                        }
                        if d11 + d22 > F::new(0.0_f32) {
                            s_imeta[7] = s_imeta[7] + 1u32;
                        } else if d11 + d22 < F::new(0.0_f32) {
                            s_imeta[8] = s_imeta[8] + 1u32;
                        } else {
                            s_imeta[9] = s_imeta[9] + 1u32;
                        }
                    }

                    let piv_enc = -((k0 + kp + 1) as i32);
                    ipiv_out[k0 + j] = piv_enc;
                    ipiv_out[k0 + j + 1] = piv_enc;
                }
            }
        }
        sync_cube();

        if still_active {
            if step == 1 {
                let inv_d = s_fmeta[3];
                let mut r_sc = j + 1 + tid;
                while r_sc < m {
                    let wv = w_buf[k_pad + r_sc + j * ldw];
                    if inv_d == F::new(0.0_f32) {
                        a[(k0 + r_sc) + (k0 + j) * lda] = F::new(0.0_f32);
                        w_buf[k_pad + r_sc + j * ldw] = F::new(0.0_f32);
                    } else {
                        a[(k0 + r_sc) + (k0 + j) * lda] = wv * inv_d;
                    }
                    r_sc += block_size;
                }
            } else {
                let d11_s = s_fmeta[2];
                let d22_s = s_fmeta[3];
                let td = s_fmeta[4];
                let mut r_sc = j + 2 + tid;
                while r_sc < m {
                    let w0 = w_buf[k_pad + r_sc + j * ldw];
                    let w1 = w_buf[k_pad + r_sc + (j + 1) * ldw];
                    a[(k0 + r_sc) + (k0 + j) * lda] = (d22_s * w0 - w1) * td;
                    a[(k0 + r_sc) + (k0 + j + 1) * lda] = (d11_s * w1 - w0) * td;
                    r_sc += block_size;
                }
            }
        }
        sync_cube();

        if tid == 0 && still_active {
            s_imeta[0] = (j + step) as u32;
        }
        sync_cube();

        iter += 1;
    }

    // Export panel metadata & accumulate inertia.
    if tid == 0 {
        panel_info_out[0] = s_imeta[0]; // kb
        panel_info_out[1] = s_imeta[6]; // num_swaps
        panel_info_out[2] = s_imeta[10]; // first_zero (if any)
        inertia_out[0] = inertia_out[0] + s_imeta[7];
        inertia_out[1] = inertia_out[1] + s_imeta[8];
        inertia_out[2] = inertia_out[2] + s_imeta[9];
    }
}

/// Apply the recorded row swaps `(gp, gq)` from the just-completed panel to all previous columns
/// `0..k0` of `A` in parallel across columns.
#[cube(launch_unchecked)]
fn sytrf_swap_prev_cols_kernel<F: Float>(
    a: &mut [F],
    swaps: &[u32],
    k0_u32: u32,
    lda_u32: u32,
    num_swaps_u32: u32,
) {
    let k0 = k0_u32 as usize;
    let lda = lda_u32 as usize;
    let num_swaps = num_swaps_u32 as usize;
    let mut col = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while col < k0 {
        let mut s = 0usize;
        while s < num_swaps {
            let gp = swaps[2 * s] as usize;
            let gq = swaps[2 * s + 1] as usize;
            let tmp = a[gp + col * lda];
            a[gp + col * lda] = a[gq + col * lda];
            a[gq + col * lda] = tmp;
            s += 1;
        }
        col += stride;
    }
}

// ============================================================================
// GPU Kernels for Blocked `sytrs` Solve
// ============================================================================

/// Parallel row-gather permutation: `dst[r, c] = src[perm[r], c]` for all `r in 0..n, c in 0..nrhs`.
#[cube(launch_unchecked)]
fn sytrs_gather_rows_kernel<F: Float>(
    src: &[F],
    perm: &[u32],
    dst: &mut [F],
    n_u32: u32,
    nrhs_u32: u32,
    ld_src_u32: u32,
    ld_dst_u32: u32,
) {
    let n = n_u32 as usize;
    let nrhs = nrhs_u32 as usize;
    let total = n * nrhs;
    let ld_src = ld_src_u32 as usize;
    let ld_dst = ld_dst_u32 as usize;

    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % n;
        let c = idx / n;
        let src_r = perm[r] as usize;
        dst[r + c * ld_dst] = src[src_r + c * ld_src];
        idx += stride;
    }
}

/// Forward panel solve for `Uplo::Lower` (`L Y = (P B)`) on panel rows `k0..k1`
/// (with unit diagonal / $2{\times}2$ identity blocks encoded by the sign of `ipiv`).
#[cube(launch_unchecked)]
fn sytrs_lower_fwd_panel_kernel<F: Float>(
    l_mat: &[F],
    ipiv: &[i32],
    b: &mut [F],
    lda_u32: u32,
    ldb_u32: u32,
    nrhs_u32: u32,
    k0_u32: u32,
    k1_u32: u32,
) {
    let c = ABSOLUTE_POS;
    let nrhs = nrhs_u32 as usize;
    if c >= nrhs {
        terminate!();
    }
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let k0 = k0_u32 as usize;
    let k1 = k1_u32 as usize;
    let b_col = c * ldb;

    let mut k = k0;
    while k < k1 {
        let k_safe = if k < ipiv.len() { k } else { 0usize };
        let p = ipiv[k_safe];
        if p > 0 {
            let bk = b[k_safe + b_col];
            let mut r = k_safe + 1;
            while r < k1 {
                b[r + b_col] -= l_mat[r + k_safe * lda] * bk;
                r += 1;
            }
            k += 1;
        } else {
            let k1_safe = if k_safe + 1 < ipiv.len() {
                k_safe + 1
            } else {
                0usize
            };
            let b0 = b[k_safe + b_col];
            let b1 = b[k1_safe + b_col];
            let mut r = k_safe + 2;
            while r < k1 {
                b[r + b_col] -= l_mat[r + k_safe * lda] * b0 + l_mat[r + k1_safe * lda] * b1;
                r += 1;
            }
            k += 2;
        }
    }
}

/// Backward panel solve for `Uplo::Lower` (`L^T W = Z`) on `k0..k1`.
#[cube(launch_unchecked)]
fn sytrs_lower_bwd_panel_kernel<F: Float>(
    l_mat: &[F],
    ipiv: &[i32],
    b: &mut [F],
    lda_u32: u32,
    ldb_u32: u32,
    nrhs_u32: u32,
    k0_u32: u32,
    k1_u32: u32,
) {
    let c = ABSOLUTE_POS;
    let nrhs = nrhs_u32 as usize;
    if c >= nrhs {
        terminate!();
    }
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let k0 = k0_u32 as usize;
    let k1 = k1_u32 as usize;
    let b_col = c * ldb;

    let mut k = k1;
    while k > k0 {
        let idx_raw = k - 1;
        let idx = if idx_raw < ipiv.len() {
            idx_raw
        } else {
            0usize
        };
        let p = ipiv[idx];
        if p > 0 {
            let mut acc = b[idx + b_col];
            let mut r = idx + 1;
            while r < k1 {
                acc -= l_mat[r + idx * lda] * b[r + b_col];
                r += 1;
            }
            b[idx + b_col] = acc;
            k -= 1;
        } else {
            let i0_raw = k - 2;
            let i0 = if i0_raw < ipiv.len() { i0_raw } else { 0usize };
            let i1 = idx;
            let mut acc0 = b[i0 + b_col];
            let mut acc1 = b[i1 + b_col];
            let mut r = k;
            while r < k1 {
                let br = b[r + b_col];
                acc0 -= l_mat[r + i0 * lda] * br;
                acc1 -= l_mat[r + i1 * lda] * br;
                r += 1;
            }
            b[i0 + b_col] = acc0;
            b[i1 + b_col] = acc1;
            k -= 2;
        }
    }
}

/// Backward panel solve for `Uplo::Upper` (`U Y = (P B)`) on `k0..k1` (processing `k1 - 1` down to `k0`).
#[cube(launch_unchecked)]
fn sytrs_upper_fwd_panel_kernel<F: Float>(
    u_mat: &[F],
    ipiv: &[i32],
    b: &mut [F],
    lda_u32: u32,
    ldb_u32: u32,
    nrhs_u32: u32,
    k0_u32: u32,
    k1_u32: u32,
) {
    let c = ABSOLUTE_POS;
    let nrhs = nrhs_u32 as usize;
    if c >= nrhs {
        terminate!();
    }
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let k0 = k0_u32 as usize;
    let k1 = k1_u32 as usize;
    let b_col = c * ldb;

    let mut k = k1;
    while k > k0 {
        let idx_raw = k - 1;
        let idx = if idx_raw < ipiv.len() {
            idx_raw
        } else {
            0usize
        };
        let p = ipiv[idx];
        if p > 0 {
            let bk = b[idx + b_col];
            let mut r = k0;
            while r < idx {
                b[r + b_col] -= u_mat[r + idx * lda] * bk;
                r += 1;
            }
            k -= 1;
        } else {
            let i0_raw = k - 2;
            let i0 = if i0_raw < ipiv.len() { i0_raw } else { 0usize };
            let i1 = idx;
            let b0 = b[i0 + b_col];
            let b1 = b[i1 + b_col];
            let mut r = k0;
            while r < i0 {
                b[r + b_col] -= u_mat[r + i0 * lda] * b0 + u_mat[r + i1 * lda] * b1;
                r += 1;
            }
            k -= 2;
        }
    }
}

/// Forward panel solve for `Uplo::Upper` (`U^T W = Z`) on `k0..k1`.
#[cube(launch_unchecked)]
fn sytrs_upper_bwd_panel_kernel<F: Float>(
    u_mat: &[F],
    ipiv: &[i32],
    b: &mut [F],
    lda_u32: u32,
    ldb_u32: u32,
    nrhs_u32: u32,
    k0_u32: u32,
    k1_u32: u32,
) {
    let c = ABSOLUTE_POS;
    let nrhs = nrhs_u32 as usize;
    if c >= nrhs {
        terminate!();
    }
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let k0 = k0_u32 as usize;
    let k1 = k1_u32 as usize;
    let b_col = c * ldb;

    let mut k = k0;
    while k < k1 {
        let k_safe = if k < ipiv.len() { k } else { 0usize };
        let p = ipiv[k_safe];
        if p > 0 {
            let mut acc = b[k_safe + b_col];
            let mut r = k0;
            while r < k_safe {
                acc -= u_mat[r + k_safe * lda] * b[r + b_col];
                r += 1;
            }
            b[k_safe + b_col] = acc;
            k += 1;
        } else {
            let i0 = k_safe;
            let i1 = if k_safe + 1 < ipiv.len() {
                k_safe + 1
            } else {
                0usize
            };
            let mut acc0 = b[i0 + b_col];
            let mut acc1 = b[i1 + b_col];
            let mut r = k0;
            while r < i0 {
                let br = b[r + b_col];
                acc0 -= u_mat[r + i0 * lda] * br;
                acc1 -= u_mat[r + i1 * lda] * br;
                r += 1;
            }
            b[i0 + b_col] = acc0;
            b[i1 + b_col] = acc1;
            k += 2;
        }
    }
}

/// Fully parallel block-diagonal solve $D Z = Y$ handling all $1{\times}1$ and $2{\times}2$
/// diagonal blocks across all `nrhs` columns simultaneously.
///
/// `block_starts` contains the starting row index of each diagonal block, and `block_sizes`
/// contains `1` or `2`.
#[cube(launch_unchecked)]
fn sytrs_diag_solve_kernel<F: Float>(
    factor: &[F],
    block_starts: &[u32],
    block_sizes: &[u32],
    b: &mut [F],
    lda_u32: u32,
    ldb_u32: u32,
    num_blocks_u32: u32,
    nrhs_u32: u32,
    #[comptime] is_lower: bool,
) {
    let num_blocks = num_blocks_u32 as usize;
    let nrhs = nrhs_u32 as usize;
    let total = num_blocks * nrhs;
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;

    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let blk = idx % num_blocks;
        let col = idx / num_blocks;
        let k = block_starts[blk] as usize;
        let bs = block_sizes[blk];
        let b_col = col * ldb;

        if bs == 1u32 {
            let d = factor[k + k * lda];
            if d != F::new(0.0_f32) {
                b[k + b_col] = b[k + b_col] / d;
            } else {
                b[k + b_col] = F::new(0.0_f32);
            }
        } else {
            let d11 = factor[k + k * lda];
            let d22 = factor[(k + 1) + (k + 1) * lda];
            let d21 = if comptime!(is_lower) {
                factor[(k + 1) + k * lda]
            } else {
                factor[k + (k + 1) * lda]
            };
            let y0 = b[k + b_col];
            let y1 = b[(k + 1) + b_col];
            let d21_inv = F::new(1.0_f32) / d21;
            let ak = d11 * d21_inv;
            let akp1 = d22 * d21_inv;
            let bk = y0 * d21_inv;
            let bkp1 = y1 * d21_inv;
            let denom = ak * akp1 - F::new(1.0_f32);
            b[k + b_col] = (akp1 * bk - bkp1) / denom;
            b[(k + 1) + b_col] = (ak * bkp1 - bk) / denom;
        }
        idx += stride;
    }
}

// ============================================================================
// Public `sytrf` / `sytrs` / `DenseLdlt` Entry Points
// ============================================================================

/// Blocked GPU Bunch–Kaufman factorization (`dsytrf` / `ssytrf`) for `Uplo::Lower`.
fn sytrf_lower_in_place<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &mut DenseMatrix<F>,
) -> Result<SytrfPivots> {
    let n = a.nrows();
    if n == 0 {
        return Ok(SytrfPivots {
            ipiv: Vec::new(),
            inertia: Inertia::default(),
            uplo: Uplo::Lower,
            first_zero_pivot: 0,
        });
    }

    let nb_max = SYTRF_BLOCK_SIZE.min(n);
    // W needs `nb_max + 1` columns (column `j+1` holds candidate column `imax` during panel step),
    // padded with up to 3 leading rows (`k_pad = k & 3`) and 4-aligned stride `ldw` so trailing
    // `f32` `gemm_tri_submatrix` updates always stay 128-bit `vec4`-aligned even after 2x2 pivots.
    let w_ld_max = (n + 6) & !3;
    let w_buf = DeviceVec::<F>::uninit(client, w_ld_max * (nb_max + 1));
    let ipiv_dev = DeviceVec::<i32>::zeros(client, n);
    let swaps_dev = DeviceVec::<u32>::zeros(client, 2 * (nb_max + 1));
    let inertia_dev = DeviceVec::<u32>::zeros(client, 3);
    let panel_info_dev = DeviceVec::<u32>::zeros(client, 4);

    let a_raw = RawBuf::new(a.handle(), a.storage_len());
    let w_raw = RawBuf::new(w_buf.handle(), w_buf.len());
    let lda = a.ld();
    let alpha = F::from(BK_ALPHA).unwrap_or_else(|| F::new(BK_ALPHA as f32));
    let one = F::new(1.0);
    let neg_one = F::new(-1.0);
    let (use_plane, num_warps_256) = plane_reduce_params(client);
    let hw = &client.properties().hardware;
    let use_512 = use_plane
        && hw.max_units_per_cube >= 512
        && hw.max_cube_dim.0 >= 512
        && num_warps_256 * 2 <= 32
        && hw.max_shared_memory_size >= 16_384;
    let panel_bs: u32 = if use_512 { 512 } else { REDUCE_BLOCK_SIZE };
    let panel_warps: usize = if use_512 {
        num_warps_256 * 2
    } else {
        num_warps_256
    };

    let mut first_zero = 0usize;
    let mut k = 0usize;
    while k < n {
        let nb = nb_max.min(n - k);
        let m = n - k;
        let k_pad = k & 3;
        let ldw = (m + k_pad + 3) & !3;

        unsafe {
            sytrf_lower_panel_cta_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(panel_bs),
                a.as_array_arg(),
                w_buf.as_array_arg(),
                ipiv_dev.as_array_arg(),
                swaps_dev.as_array_arg(),
                inertia_dev.as_array_arg(),
                panel_info_dev.as_array_arg(),
                n as u32,
                lda as u32,
                k as u32,
                nb as u32,
                k_pad as u32,
                ldw as u32,
                InputScalar::new(alpha, F::elem_type_native()),
                panel_bs as usize,
                use_plane,
                panel_warps,
            );
        }

        // Single tiny 16-byte host readback per panel to retrieve realized `kb` and `num_swaps`.
        let info = panel_info_dev.to_vec(client)?;
        let kb = (info[0] as usize).max(1);
        let num_swaps = info[1] as usize;
        if first_zero == 0 && info[2] > 0 {
            first_zero = info[2] as usize;
        }

        // Apply panel swaps to already-factorized columns `0..k`.
        if k > 0 && num_swaps > 0 {
            let (cc, cd) = launch_config_1d(k);
            unsafe {
                sytrf_swap_prev_cols_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    a.as_array_arg(),
                    swaps_dev.as_array_arg(),
                    k as u32,
                    lda as u32,
                    num_swaps as u32,
                );
            }
        }

        // Trailing lower-triangular update:
        // A[k_end..n, k_end..n]_lower -= L[k_end..n, k..k_end] * W[k_pad+kb..k_pad+m, 0..kb]^T.
        let k_end = k + kb;
        if k_end < n {
            // Split off 0..3 unaligned prefix columns so the main lower triangle starts at
            // `c_align % 4 == 0` with `b_offset = c_align - (k & !3)` also 4-aligned for `vec4`.
            let c_align = ((k_end + 3) & !3).min(n);
            let cw_pre = c_align - k_end;
            let n_rem = n - c_align;
            if cw_pre > 0 {
                gemm_tri_submatrix::<F>(
                    client,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    cw_pre,
                    kb,
                    neg_one,
                    a_raw,
                    k_end + k * lda,
                    lda,
                    w_raw,
                    k_pad + kb,
                    ldw,
                    one,
                    a_raw,
                    k_end + k_end * lda,
                    lda,
                );
                if n_rem > 0 {
                    gemm_submatrix::<F>(
                        client,
                        Transpose::NoTrans,
                        Transpose::Trans,
                        n_rem,
                        cw_pre,
                        kb,
                        neg_one,
                        a_raw,
                        c_align + k * lda,
                        lda,
                        w_raw,
                        k_pad + kb,
                        ldw,
                        one,
                        a_raw,
                        c_align + k_end * lda,
                        lda,
                    );
                }
            }
            if n_rem > 0 {
                gemm_tri_submatrix::<F>(
                    client,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    n_rem,
                    kb,
                    neg_one,
                    a_raw,
                    c_align + k * lda,
                    lda,
                    w_raw,
                    c_align - (k & !3),
                    ldw,
                    one,
                    a_raw,
                    c_align + c_align * lda,
                    lda,
                );
            }
        }

        k = k_end;
    }

    let ipiv = ipiv_dev.to_vec(client)?;
    let in_raw = inertia_dev.to_vec(client)?;
    let inertia = Inertia {
        positive: in_raw[0] as usize,
        negative: in_raw[1] as usize,
        zero: in_raw[2] as usize,
    };

    Ok(SytrfPivots {
        ipiv,
        inertia,
        uplo: Uplo::Lower,
        first_zero_pivot: first_zero,
    })
}

/// Blocked dense Bunch–Kaufman symmetric indefinite factorization (`P A Pᵀ = L D Lᵀ` or
/// `P A Pᵀ = U D Uᵀ`, LAPACK `SYTRF`).
///
/// Overwrites the triangle of `a` selected by `uplo` in place with unit-triangular `L` (or `U`)
/// and symmetric block-diagonal `D` (`1 × 1` and `2 × 2` diagonal blocks), returning
/// [`SytrfPivots`] containing the 1-based LAPACK `ipiv` array and exact Sylvester [`Inertia`].
/// The opposite strict triangle of `a` is not read.
///
/// # Algorithm
/// Uses blocked right-looking Bunch–Kaufman diagonal pivoting (`lasyf`, panel width `nb = 64`,
/// threshold `α = (1 + √17) / 8`):
/// - Each panel runs in a single GPU CTA without mid-panel host synchronization, selecting
///   either a `1 × 1` or `2 × 2` symmetric pivot to bound element growth while maintaining
///   symmetry.
/// - Trailing Schur complements (`A₂₂ ← A₂₂ - L₂₁ W₂₁ᵀ`) are updated via compact triangular
///   GPU BLAS-3 `GEMM`.
/// - For [`Uplo::Upper`], maps `B = J A J` (anti-diagonal reversal), factors the lower
///   triangle, and transforms `L`, `D`, and `ipiv` back to exact LAPACK upper-triangle format.
///
/// Exact zero pivots are recorded in [`SytrfPivots::inertia`] (`inertia.zero > 0`) and
/// [`SytrfPivots::first_zero_pivot`] without aborting factorization (matching LAPACK `xSYTRF`);
/// subsequent calls to [`sytrs`] will return [`LibreSparseError::SingularMatrix`].
///
/// # Parameters
/// - `client`: CubeCL compute client on which the factorization kernels are executed.
/// - `uplo`: Which triangle of `a` holds the symmetric matrix and receives the factor
///   ([`Uplo::Lower`] for `L D Lᵀ`, [`Uplo::Upper`] for `U D Uᵀ`).
/// - `a`: Square `n × n` column-major [`DenseMatrix`] overwritten in place on the `uplo`
///   triangle.
///
/// # Returns
/// A [`SytrfPivots`] record holding the 1-based LAPACK `ipiv` array, [`Inertia`], and
/// singularity metadata.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`] if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::DeviceError`] if device-to-host transfer of the pivot array fails.
///
/// # References
/// - Bunch, J. R., & Kaufman, L. (1977). *Some Stable Methods for Calculating Inertia and
///   Solving Symmetric Linear Systems*. Mathematics of Computation 31(137), 163–179.
/// - Ashcraft, C., Grimes, R. G., & Lewis, J. G. (1998). *Accurate Symmetric Indefinite Linear
///   Equation Solvers*. SIAM J. Matrix Anal. Appl. 20(2), 513–561.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `xSYTRF`. SIAM.
pub fn sytrf<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    a: &mut DenseMatrix<F>,
) -> Result<SytrfPivots> {
    crate::context::require_float_support::<F>(client, "sytrf")?;
    let n = a.nrows();
    if n != a.ncols() {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "sytrf requires a square matrix, got {}x{}",
            a.nrows(),
            a.ncols()
        )));
    }
    if n == 0 {
        return Ok(SytrfPivots {
            ipiv: Vec::new(),
            inertia: Inertia::default(),
            uplo,
            first_zero_pivot: 0,
        });
    }

    match uplo {
        Uplo::Lower => sytrf_lower_in_place(client, a),
        Uplo::Upper => {
            // Reversed-order identity: B = J A J has A's upper triangle in B's lower triangle.
            // Factor B = P_L L D L^T P_L^T, then U = J L J, D' = J D J, P_U = J P_L J!
            let mut b = DenseMatrix::<F>::uninit(client, n, n);
            let (cc, cd) = launch_config_1d(n * n);
            unsafe {
                flip_sym_triangle_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    a.as_array_arg(),
                    b.as_array_arg(),
                    n as u32,
                    a.ld() as u32,
                    b.ld() as u32,
                    true,
                );
            }
            let piv_low = sytrf_lower_in_place(client, &mut b)?;
            unsafe {
                flip_sym_triangle_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    b.as_array_arg(),
                    a.as_array_arg(),
                    n as u32,
                    b.ld() as u32,
                    a.ld() as u32,
                    false,
                );
            }
            // Map 1-based lower ipiv to exact LAPACK 1-based upper ipiv.
            let n_i32 = n as i32;
            let mut ipiv_up = vec![0i32; n];
            for k in 0..n {
                let p = piv_low.ipiv[k];
                ipiv_up[n - 1 - k] = if p > 0 {
                    n_i32 + 1 - p
                } else {
                    -(n_i32 + 1 + p)
                };
            }
            let first_zero = if piv_low.first_zero_pivot > 0 {
                n + 1 - piv_low.first_zero_pivot
            } else {
                0
            };
            Ok(SytrfPivots {
                ipiv: ipiv_up,
                inertia: piv_low.inertia,
                uplo: Uplo::Upper,
                first_zero_pivot: first_zero,
            })
        }
    }
}

/// Partition `0..n` into contiguous panels of width up to `SYTRS_BLOCK_SIZE` without splitting
/// any `2 × 2` diagonal block in `ipiv`.
fn build_sytrs_panels(ipiv: &[i32], uplo: Uplo) -> (Vec<(usize, usize)>, Vec<u32>, Vec<u32>) {
    let n = ipiv.len();
    let mut block_starts = Vec::with_capacity(n);
    let mut block_sizes = Vec::with_capacity(n);
    let mut panels = Vec::new();

    match uplo {
        Uplo::Lower => {
            let mut k = 0usize;
            while k < n {
                let p_start = k;
                while k < n {
                    let bs = if ipiv[k] > 0 { 1 } else { 2 };
                    if k > p_start && (k + bs - p_start) > SYTRS_BLOCK_SIZE {
                        break;
                    }
                    block_starts.push(k as u32);
                    block_sizes.push(bs as u32);
                    k += bs;
                }
                panels.push((p_start, k));
            }
        }
        Uplo::Upper => {
            let mut k = n;
            while k > 0 {
                let p_end = k;
                while k > 0 {
                    let bs = if ipiv[k - 1] > 0 { 1 } else { 2 };
                    if k < p_end && (p_end - (k - bs)) > SYTRS_BLOCK_SIZE {
                        break;
                    }
                    k -= bs;
                    block_starts.push(k as u32);
                    block_sizes.push(bs as u32);
                }
                panels.push((k, p_end));
            }
            // Panels stored from top (`k1 = n`) down to `0` for backward sweep; reverse for forward.
        }
    }

    (panels, block_starts, block_sizes)
}

/// Solve `A X = B` in place for multiple column-major right-hand sides `b` (`n × nrhs`) using
/// a Bunch–Kaufman factorization produced by [`sytrf`] (LAPACK `SYTRS`).
///
/// # Algorithm
/// Composes the global symmetric permutation `P` from `pivots.ipiv()`, partitions the diagonal
/// into panels of width up to 64 without splitting any `2 × 2` block, and executes a blocked
/// three-stage GPU solve:
/// 1. Permute `B ← P B`, then apply blocked forward (or backward for [`Uplo::Upper`])
///    unit-triangular solves (`L Y = P B` or `U Y = P B`) using BLAS-3 `GEMM` / `GEMV` updates.
/// 2. Solve the block-diagonal `1 × 1` and `2 × 2` system `D Z = Y` in parallel across all
///    blocks and right-hand sides.
/// 3. Apply the transposed triangular solve (`Lᵀ W = Z` or `Uᵀ W = Z`) and inverse permutation
///    `X ← Pᵀ W`.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the solve kernels are enqueued.
/// - `uplo`: Triangle used during [`sytrf`] (must match `pivots.uplo()`).
/// - `factor`: Square `n × n` column-major [`DenseMatrix`] containing the Bunch–Kaufman
///   factors from [`sytrf`].
/// - `pivots`: [`SytrfPivots`] returned by the matching [`sytrf`] call.
/// - `b`: Column-major `n × nrhs` [`DenseMatrix`] containing `B` on entry and overwritten in
///   place with `X` on exit.
///
/// # Returns
/// `Ok(())` once all solve stages are enqueued.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`] if `factor` is not square.
/// - [`LibreSparseError::DimensionMismatch`] if `pivots.dim() != n` or `b.nrows() != n`.
/// - [`LibreSparseError::InvalidConfig`] if `pivots.uplo() != uplo`.
/// - [`LibreSparseError::SingularMatrix`] if `pivots.is_singular()` is `true`.
///
/// # References
/// - Bunch, J. R., & Kaufman, L. (1977). *Some Stable Methods for Calculating Inertia and
///   Solving Symmetric Linear Systems*. Mathematics of Computation 31(137), 163–179.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `xSYTRS`. SIAM.
pub fn sytrs<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    factor: &DenseMatrix<F>,
    pivots: &SytrfPivots,
    b: &mut DenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "sytrs")?;
    let n = factor.nrows();
    if n != factor.ncols() {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "sytrs requires a square factor, got {}x{}",
            factor.nrows(),
            factor.ncols()
        )));
    }
    if pivots.dim() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "sytrs (pivots.dim)",
            expected: n,
            actual: pivots.dim(),
        });
    }
    if pivots.uplo() != uplo {
        return Err(LibreSparseError::InvalidConfig(format!(
            "sytrs uplo mismatch: factorized with {:?}, called with {:?}",
            pivots.uplo(),
            uplo
        )));
    }
    if b.nrows() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "sytrs (b.nrows)",
            expected: n,
            actual: b.nrows(),
        });
    }
    if pivots.is_singular() {
        return Err(LibreSparseError::SingularMatrix {
            pivot: pivots.first_zero_pivot(),
        });
    }
    let nrhs = b.ncols();
    if n == 0 || nrhs == 0 {
        return Ok(());
    }

    let (panels, block_starts_h, block_sizes_h) = build_sytrs_panels(pivots.ipiv(), uplo);
    let ipiv = pivots.ipiv();

    // Compose the global row permutation P = P_last ... P_1 P_0 from `ipiv`:
    // `(P B)[r, c] = B[perm_fwd[r], c]`, `(P^T W)[r, c] = W[perm_inv[r], c]`.
    let mut perm_fwd: Vec<u32> = (0..n as u32).collect();
    let mut has_swaps = false;
    match uplo {
        Uplo::Lower => {
            let mut k = 0usize;
            while k < n {
                let p = ipiv[k];
                if p > 0 {
                    let kp = (p - 1) as usize;
                    if kp != k {
                        perm_fwd.swap(k, kp);
                        has_swaps = true;
                    }
                    k += 1;
                } else {
                    let kp = (-p - 1) as usize;
                    if kp != k + 1 {
                        perm_fwd.swap(k + 1, kp);
                        has_swaps = true;
                    }
                    k += 2;
                }
            }
        }
        Uplo::Upper => {
            let mut k = n;
            while k > 0 {
                let p = ipiv[k - 1];
                if p > 0 {
                    let kp = (p - 1) as usize;
                    if kp != k - 1 {
                        perm_fwd.swap(k - 1, kp);
                        has_swaps = true;
                    }
                    k -= 1;
                } else {
                    let kp = (-p - 1) as usize;
                    if kp != k - 2 {
                        perm_fwd.swap(k - 2, kp);
                        has_swaps = true;
                    }
                    k -= 2;
                }
            }
        }
    }

    let mut work_opt: Option<DenseMatrix<F>> = None;
    let mut perm_inv_dev_opt: Option<DeviceVec<u32>> = None;
    if has_swaps {
        let mut perm_inv = vec![0u32; n];
        for (i, &src_i) in perm_fwd.iter().enumerate() {
            perm_inv[src_i as usize] = i as u32;
        }
        let perm_fwd_dev = DeviceVec::from_slice(client, &perm_fwd);
        let perm_inv_dev = DeviceVec::from_slice(client, &perm_inv);
        let work = DenseMatrix::<F>::uninit(client, n, nrhs);
        let (p_cc, p_cd) = launch_config_1d(n * nrhs);
        unsafe {
            sytrs_gather_rows_kernel::launch_unchecked::<F>(
                client,
                p_cc,
                p_cd,
                b.as_array_arg(),
                perm_fwd_dev.as_array_arg(),
                work.as_array_arg(),
                n as u32,
                nrhs as u32,
                b.ld() as u32,
                work.ld() as u32,
            );
        }
        work_opt = Some(work);
        perm_inv_dev_opt = Some(perm_inv_dev);
    }

    let rhs: &mut DenseMatrix<F> = match work_opt.as_mut() {
        Some(w) => w,
        None => b,
    };

    let ipiv_dev = DeviceVec::from_slice(client, ipiv);
    let bs_dev = DeviceVec::from_slice(client, &block_starts_h);
    let bsz_dev = DeviceVec::from_slice(client, &block_sizes_h);
    let num_blocks = block_starts_h.len();

    let f_raw = RawBuf::new(factor.handle(), factor.storage_len());
    let rhs_raw = RawBuf::new(rhs.handle(), rhs.storage_len());
    let lda = factor.ld();
    let ldr = rhs.ld();
    let one = F::new(1.0);
    let neg_one = F::new(-1.0);
    let (rhs_cc, rhs_cd) = launch_config_1d(nrhs);

    match uplo {
        Uplo::Lower => {
            // 1. Forward solve: L Y = (P B).
            for &(k0, k1) in &panels {
                unsafe {
                    sytrs_lower_fwd_panel_kernel::launch_unchecked::<F>(
                        client,
                        rhs_cc.clone(),
                        rhs_cd,
                        factor.as_array_arg(),
                        ipiv_dev.as_array_arg(),
                        rhs.as_array_arg(),
                        lda as u32,
                        ldr as u32,
                        nrhs as u32,
                        k0 as u32,
                        k1 as u32,
                    );
                }
                if k1 < n {
                    let kb = k1 - k0;
                    if nrhs == 1 {
                        gemv_submatrix::<F>(
                            client,
                            Transpose::NoTrans,
                            n - k1,
                            kb,
                            neg_one,
                            f_raw,
                            k1 + k0 * lda,
                            lda,
                            rhs_raw,
                            k0,
                            one,
                            rhs_raw,
                            k1,
                        );
                    } else {
                        gemm_submatrix::<F>(
                            client,
                            Transpose::NoTrans,
                            Transpose::NoTrans,
                            n - k1,
                            nrhs,
                            kb,
                            neg_one,
                            f_raw,
                            k1 + k0 * lda,
                            lda,
                            rhs_raw,
                            k0,
                            ldr,
                            one,
                            rhs_raw,
                            k1,
                            ldr,
                        );
                    }
                }
            }

            // 2. Parallel block-diagonal solve: D Z = Y.
            let (d_cc, d_cd) = launch_config_1d(num_blocks * nrhs);
            unsafe {
                sytrs_diag_solve_kernel::launch_unchecked::<F>(
                    client,
                    d_cc,
                    d_cd,
                    factor.as_array_arg(),
                    bs_dev.as_array_arg(),
                    bsz_dev.as_array_arg(),
                    rhs.as_array_arg(),
                    lda as u32,
                    ldr as u32,
                    num_blocks as u32,
                    nrhs as u32,
                    true,
                );
            }

            // 3. Backward solve: L^T W = Z.
            for &(k0, k1) in panels.iter().rev() {
                if k1 < n {
                    let kb = k1 - k0;
                    if nrhs == 1 {
                        gemv_submatrix::<F>(
                            client,
                            Transpose::Trans,
                            n - k1,
                            kb,
                            neg_one,
                            f_raw,
                            k1 + k0 * lda,
                            lda,
                            rhs_raw,
                            k1,
                            one,
                            rhs_raw,
                            k0,
                        );
                    } else {
                        gemm_submatrix::<F>(
                            client,
                            Transpose::Trans,
                            Transpose::NoTrans,
                            kb,
                            nrhs,
                            n - k1,
                            neg_one,
                            f_raw,
                            k1 + k0 * lda,
                            lda,
                            rhs_raw,
                            k1,
                            ldr,
                            one,
                            rhs_raw,
                            k0,
                            ldr,
                        );
                    }
                }
                unsafe {
                    sytrs_lower_bwd_panel_kernel::launch_unchecked::<F>(
                        client,
                        rhs_cc.clone(),
                        rhs_cd,
                        factor.as_array_arg(),
                        ipiv_dev.as_array_arg(),
                        rhs.as_array_arg(),
                        lda as u32,
                        ldr as u32,
                        nrhs as u32,
                        k0 as u32,
                        k1 as u32,
                    );
                }
            }
        }
        Uplo::Upper => {
            // 1. Solve U Y = (P B) walking panels from bottom (`k1 = n`) up to `0`.
            for &(k0, k1) in &panels {
                unsafe {
                    sytrs_upper_fwd_panel_kernel::launch_unchecked::<F>(
                        client,
                        rhs_cc.clone(),
                        rhs_cd,
                        factor.as_array_arg(),
                        ipiv_dev.as_array_arg(),
                        rhs.as_array_arg(),
                        lda as u32,
                        ldr as u32,
                        nrhs as u32,
                        k0 as u32,
                        k1 as u32,
                    );
                }
                if k0 > 0 {
                    let kb = k1 - k0;
                    if nrhs == 1 {
                        gemv_submatrix::<F>(
                            client,
                            Transpose::NoTrans,
                            k0,
                            kb,
                            neg_one,
                            f_raw,
                            k0 * lda,
                            lda,
                            rhs_raw,
                            k0,
                            one,
                            rhs_raw,
                            0,
                        );
                    } else {
                        gemm_submatrix::<F>(
                            client,
                            Transpose::NoTrans,
                            Transpose::NoTrans,
                            k0,
                            nrhs,
                            kb,
                            neg_one,
                            f_raw,
                            k0 * lda,
                            lda,
                            rhs_raw,
                            k0,
                            ldr,
                            one,
                            rhs_raw,
                            0,
                            ldr,
                        );
                    }
                }
            }

            // 2. Parallel block-diagonal solve: D Z = Y.
            let (d_cc, d_cd) = launch_config_1d(num_blocks * nrhs);
            unsafe {
                sytrs_diag_solve_kernel::launch_unchecked::<F>(
                    client,
                    d_cc,
                    d_cd,
                    factor.as_array_arg(),
                    bs_dev.as_array_arg(),
                    bsz_dev.as_array_arg(),
                    rhs.as_array_arg(),
                    lda as u32,
                    ldr as u32,
                    num_blocks as u32,
                    nrhs as u32,
                    false,
                );
            }

            // 3. Solve U^T W = Z walking panels from `0` down to `n`.
            for &(k0, k1) in panels.iter().rev() {
                if k0 > 0 {
                    let kb = k1 - k0;
                    if nrhs == 1 {
                        gemv_submatrix::<F>(
                            client,
                            Transpose::Trans,
                            k0,
                            kb,
                            neg_one,
                            f_raw,
                            k0 * lda,
                            lda,
                            rhs_raw,
                            0,
                            one,
                            rhs_raw,
                            k0,
                        );
                    } else {
                        gemm_submatrix::<F>(
                            client,
                            Transpose::Trans,
                            Transpose::NoTrans,
                            kb,
                            nrhs,
                            k0,
                            neg_one,
                            f_raw,
                            k0 * lda,
                            lda,
                            rhs_raw,
                            0,
                            ldr,
                            one,
                            rhs_raw,
                            k0,
                            ldr,
                        );
                    }
                }
                unsafe {
                    sytrs_upper_bwd_panel_kernel::launch_unchecked::<F>(
                        client,
                        rhs_cc.clone(),
                        rhs_cd,
                        factor.as_array_arg(),
                        ipiv_dev.as_array_arg(),
                        rhs.as_array_arg(),
                        lda as u32,
                        ldr as u32,
                        nrhs as u32,
                        k0 as u32,
                        k1 as u32,
                    );
                }
            }
        }
    }

    // 4. Scatter back X = P^T W into `b` if any row swaps occurred.
    if let (Some(work), Some(perm_inv_dev)) = (work_opt, perm_inv_dev_opt) {
        let (p_cc, p_cd) = launch_config_1d(n * nrhs);
        unsafe {
            sytrs_gather_rows_kernel::launch_unchecked::<F>(
                client,
                p_cc,
                p_cd,
                work.as_array_arg(),
                perm_inv_dev.as_array_arg(),
                b.as_array_arg(),
                n as u32,
                nrhs as u32,
                work.ld() as u32,
                b.ld() as u32,
            );
        }
    }

    Ok(())
}

/// Solve `A x = b` in place for a single right-hand side vector `b` using a Bunch–Kaufman
/// factorization produced by [`sytrf`].
///
/// Wraps `b` as a zero-copy `n × 1` [`DenseMatrix`] and delegates to [`sytrs`].
///
/// # Parameters
/// - `client`: CubeCL compute client on which the solve kernels are enqueued.
/// - `uplo`: Triangle used during [`sytrf`] (must match `pivots.uplo()`).
/// - `factor`: Square `n × n` column-major [`DenseMatrix`] from [`sytrf`].
/// - `pivots`: [`SytrfPivots`] returned by the matching [`sytrf`] call.
/// - `b`: Length-`n` [`DeviceVec`] containing `b` on entry and overwritten in place with `x`.
///
/// # Returns
/// `Ok(())` once the solve kernels are enqueued.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`] if `factor` is not square.
/// - [`LibreSparseError::DimensionMismatch`] if `pivots.dim() != n` or `b.len() != n`.
/// - [`LibreSparseError::InvalidConfig`] if `pivots.uplo() != uplo`.
/// - [`LibreSparseError::SingularMatrix`] if `pivots.is_singular()` is `true`.
///
/// # References
/// - Bunch, J. R., & Kaufman, L. (1977). *Some Stable Methods for Calculating Inertia and
///   Solving Symmetric Linear Systems*. Mathematics of Computation 31(137), 163–179.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `xSYTRS`. SIAM.
pub fn sytrs_vec<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    factor: &DenseMatrix<F>,
    pivots: &SytrfPivots,
    b: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "sytrs_vec")?;
    let n = b.len();
    let mut b_mat = DenseMatrix::from_raw_handle(b.handle().clone(), n, 1);
    sytrs(client, uplo, factor, pivots, &mut b_mat)
}

/// Out-of-place convenience solver for a symmetric indefinite linear system `A x = b` via
/// Bunch–Kaufman factorization, returning `(x, inertia)`.
///
/// Clones `a` and `b` on the device, factors the copy via [`sytrf`], solves via [`sytrs_vec`],
/// and returns both the solution vector and exact Sylvester [`Inertia`]. Neither `a` nor `b`
/// is modified.
///
/// # Parameters
/// - `client`: CubeCL compute client used for cloning, factorization, and solve.
/// - `uplo`: Which triangle of `a` stores the symmetric matrix ([`Uplo::Lower`] or
///   [`Uplo::Upper`]).
/// - `a`: Square `n × n` column-major symmetric [`DenseMatrix`] (left unmodified).
/// - `b`: Right-hand side [`DeviceVec`] of length `n` (left unmodified).
///
/// # Returns
/// A tuple `(x, inertia)` containing the solution [`DeviceVec`] and exact [`Inertia`] of `A`.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`] if `a` is not square.
/// - [`LibreSparseError::DimensionMismatch`] if `b.len() != a.nrows()`.
/// - [`LibreSparseError::SingularMatrix`] if `a` has a zero eigenvalue in `D`.
/// - [`LibreSparseError::DeviceError`] if reading pivot metadata fails.
///
/// # References
/// - Bunch, J. R., & Kaufman, L. (1977). *Some Stable Methods for Calculating Inertia and
///   Solving Symmetric Linear Systems*. Mathematics of Computation 31(137), 163–179.
pub fn sytrf_solve<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    a: &DenseMatrix<F>,
    b: &DeviceVec<F>,
) -> Result<(DeviceVec<F>, Inertia)> {
    crate::context::require_float_support::<F>(client, "sytrf_solve")?;
    let mut a_copy = a.clone_device(client);
    let piv = sytrf(client, uplo, &mut a_copy)?;
    let mut x = b.clone_device(client);
    sytrs_vec(client, uplo, &a_copy, &piv, &mut x)?;
    Ok((x, piv.inertia()))
}

/// Out-of-place convenience solver for a multi-RHS symmetric indefinite linear system
/// `A X = B` via Bunch–Kaufman factorization, returning `(X, inertia)`.
///
/// Clones `a` and `b` on the device, factors the copy via [`sytrf`], solves via [`sytrs`],
/// and returns both the solution matrix and exact Sylvester [`Inertia`]. Neither `a` nor `b`
/// is modified.
///
/// # Parameters
/// - `client`: CubeCL compute client used for cloning, factorization, and solve.
/// - `uplo`: Which triangle of `a` stores the symmetric matrix ([`Uplo::Lower`] or
///   [`Uplo::Upper`]).
/// - `a`: Square `n × n` column-major symmetric [`DenseMatrix`] (left unmodified).
/// - `b`: Column-major `n × nrhs` right-hand side [`DenseMatrix`] (left unmodified).
///
/// # Returns
/// A tuple `(x, inertia)` containing the `n × nrhs` solution [`DenseMatrix`] and exact
/// [`Inertia`] of `A`.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`] if `a` is not square.
/// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != a.nrows()`.
/// - [`LibreSparseError::SingularMatrix`] if `a` has a zero eigenvalue in `D`.
/// - [`LibreSparseError::DeviceError`] if reading pivot metadata fails.
///
/// # References
/// - Bunch, J. R., & Kaufman, L. (1977). *Some Stable Methods for Calculating Inertia and
///   Solving Symmetric Linear Systems*. Mathematics of Computation 31(137), 163–179.
pub fn sytrf_solve_mat<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    a: &DenseMatrix<F>,
    b: &DenseMatrix<F>,
) -> Result<(DenseMatrix<F>, Inertia)> {
    crate::context::require_float_support::<F>(client, "sytrf_solve_mat")?;
    let mut a_copy = a.clone_device(client);
    let piv = sytrf(client, uplo, &mut a_copy)?;
    let mut x = b.clone_device(client);
    sytrs(client, uplo, &a_copy, &piv, &mut x)?;
    Ok((x, piv.inertia()))
}

/// Reusable stateful dense symmetric indefinite direct solver (`P A Pᵀ = L D Lᵀ` or
/// `P A Pᵀ = U D Uᵀ` with Bunch–Kaufman pivoting), implementing [`DirectSolver`] alongside
/// [`DenseCholesky`](crate::DenseCholesky) and [`DenseLu`](crate::DenseLu).
///
/// Commonly used for symmetric indefinite systems such as KKT / saddle-point matrices in
/// constrained optimization (SQP, interior-point methods), indefinite Hessians with inertia
/// monitoring, and mixed finite-element formulations. Stores both the packed triangular/block-
/// diagonal factor matrix and [`SytrfPivots`] (including exact Sylvester [`Inertia`]) for
/// repeated out-of-place solves via [`DirectSolver::solve`] and [`DirectSolver::solve_mat`].
pub struct DenseLdlt<F: Float> {
    uplo: Uplo,
    factor: Option<DenseMatrix<F>>,
    pivots: Option<SytrfPivots>,
}

impl<F: Float + CubeElement + num_traits::Float> DenseLdlt<F> {
    /// Create an empty, unfactorized [`DenseLdlt`] solver targeting triangle `uplo`.
    ///
    /// # Parameters
    /// - `uplo`: Which triangle ([`Uplo::Lower`] for `L D Lᵀ`, [`Uplo::Upper`] for `U D Uᵀ`)
    ///   will be read during factorization.
    ///
    /// # Returns
    /// An unfactorized [`DenseLdlt`] handle.
    pub fn new(uplo: Uplo) -> Self {
        Self {
            uplo,
            factor: None,
            pivots: None,
        }
    }

    /// Convenience constructor that clones `a` on the device and immediately computes its
    /// Bunch–Kaufman `L D Lᵀ` / `U D Uᵀ` factorization.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used for cloning and factorization.
    /// - `uplo`: Which triangle of `a` stores the symmetric matrix.
    /// - `a`: Square `n × n` column-major symmetric [`DenseMatrix`] (left unmodified).
    ///
    /// # Returns
    /// A factorized [`DenseLdlt`] ready for solves and inertia inspection.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidMatrix`] if `a` is not square.
    /// - [`LibreSparseError::DeviceError`] if reading pivot metadata fails.
    ///
    /// # References
    /// - Bunch, J. R., & Kaufman, L. (1977). *Some Stable Methods for Calculating Inertia and
    ///   Solving Symmetric Linear Systems*. Mathematics of Computation 31(137), 163–179.
    pub fn factorize_new(client: &Client, uplo: Uplo, a: &DenseMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "factorize_new")?;
        let mut solver = Self::new(uplo);
        solver.factorize(client, a)?;
        Ok(solver)
    }

    /// Clone `a` on the device and compute its Bunch–Kaufman factorization via [`sytrf`],
    /// replacing any previously stored factors.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used for cloning and factorization.
    /// - `a`: Square `n × n` column-major symmetric [`DenseMatrix`] (left unmodified).
    ///
    /// # Returns
    /// `Ok(())` once the factorization and inertia have been stored.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidMatrix`] if `a` is not square.
    /// - [`LibreSparseError::DeviceError`] if reading pivot metadata fails.
    ///
    /// # References
    /// - Bunch, J. R., & Kaufman, L. (1977). *Some Stable Methods for Calculating Inertia and
    ///   Solving Symmetric Linear Systems*. Mathematics of Computation 31(137), 163–179.
    pub fn factorize(&mut self, client: &Client, a: &DenseMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        let a_copy = a.clone_device(client);
        self.factorize_in_place(client, a_copy)
    }

    /// Factorize `a` in place via [`sytrf`] without an extra device copy, taking ownership of
    /// its GPU buffer.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used for factorization.
    /// - `a`: Owned square `n × n` column-major symmetric [`DenseMatrix`] consumed and
    ///   overwritten in place on its `self.uplo()` triangle.
    ///
    /// # Returns
    /// `Ok(())` once the factorization and [`SytrfPivots`] are stored.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidMatrix`] if `a` is not square.
    /// - [`LibreSparseError::DeviceError`] if reading pivot metadata fails.
    ///
    /// # References
    /// - Bunch, J. R., & Kaufman, L. (1977). *Some Stable Methods for Calculating Inertia and
    ///   Solving Symmetric Linear Systems*. Mathematics of Computation 31(137), 163–179.
    pub fn factorize_in_place(&mut self, client: &Client, mut a: DenseMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize_in_place")?;
        let piv = sytrf(client, self.uplo, &mut a)?;
        self.factor = Some(a);
        self.pivots = Some(piv);
        Ok(())
    }

    /// Return the triangle ([`Uplo::Lower`] or [`Uplo::Upper`]) configured for this solver.
    ///
    /// # Returns
    /// The configured [`Uplo`] selector.
    #[inline]
    pub fn uplo(&self) -> Uplo {
        self.uplo
    }

    /// Borrow the packed factorized matrix (`L`/`D` or `U`/`D`) if a factorization is stored.
    ///
    /// # Returns
    /// `Some(&DenseMatrix)` if factorized, or `None` if unfactorized.
    #[inline]
    pub fn factor(&self) -> Option<&DenseMatrix<F>> {
        self.factor.as_ref()
    }

    /// Borrow the Bunch–Kaufman [`SytrfPivots`] (pivot array and inertia) if factorized.
    ///
    /// # Returns
    /// `Some(&SytrfPivots)` if factorized, or `None` if unfactorized.
    #[inline]
    pub fn pivots(&self) -> Option<&SytrfPivots> {
        self.pivots.as_ref()
    }

    /// Return the exact Sylvester [`Inertia`] of the most recent factorization, or all-zero
    /// counts if unfactorized.
    ///
    /// # Returns
    /// The [`Inertia`] of the factorized symmetric matrix.
    #[inline]
    pub fn inertia(&self) -> Inertia {
        self.pivots
            .as_ref()
            .map(SytrfPivots::inertia)
            .unwrap_or_default()
    }
}

impl<F: Float + CubeElement + num_traits::Float> DirectSolver<F> for DenseLdlt<F> {
    fn dim(&self) -> usize {
        self.factor.as_ref().map_or(0, DenseMatrix::nrows)
    }

    fn is_factorized(&self) -> bool {
        self.factor.is_some() && self.pivots.is_some()
    }

    fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        let (factor, pivots) = match (&self.factor, &self.pivots) {
            (Some(f), Some(p)) => (f, p),
            _ => return Err(LibreSparseError::NotFactorized("DenseLdlt::solve")),
        };
        if b.len() != factor.nrows() || x.len() != factor.nrows() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseLdlt::solve",
                expected: factor.nrows(),
                actual: if b.len() != factor.nrows() {
                    b.len()
                } else {
                    x.len()
                },
            });
        }
        x.copy_from(client, b)?;
        sytrs_vec(client, self.uplo, factor, pivots, x)
    }

    fn solve_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        let (factor, pivots) = match (&self.factor, &self.pivots) {
            (Some(f), Some(p)) => (f, p),
            _ => return Err(LibreSparseError::NotFactorized("DenseLdlt::solve_mat")),
        };
        if b.nrows() != factor.nrows() || x.nrows() != factor.nrows() || x.ncols() != b.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseLdlt::solve_mat",
                expected: factor.nrows() * b.ncols(),
                actual: x.nrows() * x.ncols(),
            });
        }
        x.copy_from(client, b)?;
        sytrs(client, self.uplo, factor, pivots, x)
    }
}
