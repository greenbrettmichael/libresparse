//! GPU-accelerated complex sparse direct solvers.
//!
//! All four solvers reuse `libresparse`'s fill-reducing orderings ([`Ordering::Amd`],
//! [`Ordering::NestedDissection`], [`Ordering::Natural`], etc.) and symbolic analyzers
//! ([`SymbolicCholesky`], [`SymbolicLu`], [`SymbolicQr`]), enabling an **analyze-once,
//! factorize-many** workflow ideal for frequency sweeps, shift-and-invert eigensolvers, and
//! nonlinear Newton iterations with a fixed sparsity pattern.
//!
//! Choosing the right complex sparse direct solver depends on the algebraic structure of `A`:
//!
//! - **[`ComplexSparseCholesky`]** — **Hermitian Positive Definite (`A = Aᴴ ≻ 0`)**:
//!   supernodal multifrontal `P A Pᵀ = L Lᴴ` with real positive diagonal pivots. Fastest and
//!   most compact solver when `A` is Hermitian positive definite (e.g., regularized quantum
//!   Hamiltonians, Hermitian SPD finite-element operators, complex covariance matrices).
//! - **[`ComplexSparseLdlt`]** — **Hermitian Indefinite (`A = Aᴴ`) AND Complex-Symmetric
//!   (`A = Aᵀ ≠ Aᴴ`)**: GPU-resident supernodal multifrontal Bunch–Kaufman solver with `1 × 1`
//!   and `2 × 2` pivots supporting two distinct symmetry modes via [`ComplexSymmetry`]:
//!   - [`ComplexSymmetry::Hermitian`]: `P A Pᵀ = L D Lᴴ` with exact [`Inertia`] (`positive`,
//!     `negative`, `zero` eigenvalue counts) for shifted Hermitian Hamiltonians `(H − σ I)`,
//!     quantum/DFT shift-and-invert, and Hermitian saddle-point systems.
//!   - [`ComplexSymmetry::Symmetric`]: `P A Pᵀ = L D Lᵀ` (unconjugated transpose) for
//!     non-Hermitian complex-symmetric systems in frequency-domain Maxwell equations,
//!     Helmholtz/PML acoustics and photonics, RF/microwave finite elements, and damped harmonic
//!     structural dynamics.
//! - **[`ComplexSparseLu`]** — **General Unsymmetric / Non-Hermitian (`A ≠ Aᴴ`, `A ≠ Aᵀ`)**:
//!   supernodal multifrontal `P_r A P_c = L U` with static-envelope bipartite diagonal
//!   matching (Hopcroft–Karp or MC64 via [`SymbolicLu`]) and intra-supernode partial pivoting.
//!   Supports `NoTrans`, `Trans`, and `ConjTrans` solves via [`ComplexOp`].
//! - **[`ComplexSparseQr`]** — **General Square or Overdetermined Rectangular (`m ≥ n`)**:
//!   multifrontal Householder QR `A P_c = Q R` solving complex linear least-squares problems
//!   `min_x ‖A x − b‖₂` and rank-robust square systems with unconditional backward stability.

use core::marker::PhantomData;

use cubecl::prelude::*;

use crate::complex::{
    Complex, ComplexCsrMatrix, ComplexDenseMatrix, ComplexDeviceVec, ComplexOp, ComplexSymmetry,
    zgemm_submatrix, zherk_submatrix, ztrsm_submatrix,
};
use crate::complex_dense::{
    ZgeqrfWorkspace, zgeqrf_submatrix_with_ws, zgetrf_submatrix_device_status,
    zlaswp_submatrix_raw, zpotrf_submatrix_device_status, zunmqr_submatrix,
};
use crate::dense::RawBuf;
use crate::descriptors::{Diag, Side, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::ordering::Ordering;
use crate::sparse_ldlt::{Inertia, LdltConfig};
use crate::sparse_lu::{SparseLuConfig, SymbolicLu};
use crate::sparse_qr::SymbolicQr;
use crate::spectral_common::f64_to_scalar;
use crate::symbolic::{SupernodeConfig, SymbolicCholesky};
use crate::types::{DeviceVec, WORKGROUP_SIZE, launch_config_1d};

// ============================================================================
// Shared Complex Sparse Direct GPU Kernels
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn scatter_complex_a_to_l_kernel<F: Float>(
    val_re: &[F],
    val_im: &[F],
    src_idx: &[u32],
    dst_idx: &[u32],
    conj_flag: &[u32],
    l_re: &mut [F],
    l_im: &mut [F],
    count_u32: u32,
    #[comptime] apply_conj: bool,
) {
    let tid = ABSOLUTE_POS;
    if tid < count_u32 as usize {
        let s = src_idx[tid] as usize;
        let d = dst_idx[tid] as usize;
        l_re[d] = val_re[s];
        let mut im_v = val_im[s];
        if comptime!(apply_conj) && conj_flag[tid] != 0u32 {
            im_v = -im_v;
        }
        l_im[d] = im_v;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn scatter_complex_raw_kernel<F: Float>(
    val_re: &[F],
    val_im: &[F],
    src_idx: &[u32],
    dst_idx: &[u32],
    dst_re: &mut [F],
    dst_im: &mut [F],
    count_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    if tid < count_u32 as usize {
        let s = src_idx[tid] as usize;
        let d = dst_idx[tid] as usize;
        dst_re[d] = val_re[s];
        dst_im[d] = val_im[s];
    }
}

/// Permute rows of a column-major complex matrix (`n x nrhs`):
/// - `inverse == false`: `dst[i, col] = src[perm[i], col]`
/// - `inverse == true`:  `dst[perm[i], col] = src[i, col]`
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn permute_complex_rows_kernel<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
    perm: &[u32],
    n_u32: u32,
    nrhs_u32: u32,
    src_ld_u32: u32,
    dst_ld_u32: u32,
    #[comptime] inverse: bool,
) {
    let tid = ABSOLUTE_POS;
    let n = n_u32 as usize;
    let total = n * (nrhs_u32 as usize);
    if tid < total {
        let i = tid % n;
        let col = tid / n;
        let p = perm[i] as usize;
        let sld = src_ld_u32 as usize;
        let dld = dst_ld_u32 as usize;
        if comptime!(inverse) {
            dst_re[p + col * dld] = src_re[i + col * sld];
            dst_im[p + col * dld] = src_im[i + col * sld];
        } else {
            dst_re[i + col * dld] = src_re[p + col * sld];
            dst_im[i + col * dld] = src_im[p + col * sld];
        }
    }
}

/// Deterministic conflict-free level forward-solve subtraction:
/// `y[target_rows[t], col] -= sum_{p in row_ptr[t]..row_ptr[t+1]} fwd_work[src_indices[p] + col * work_ld]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn level_fwd_gather_sub_complex_kernel<F: Float>(
    target_rows: &[u32],
    row_ptr: &[u32],
    src_indices: &[u32],
    fwd_re: &[F],
    fwd_im: &[F],
    y_re: &mut [F],
    y_im: &mut [F],
    num_targets_u32: u32,
    nrhs_u32: u32,
    work_ld_u32: u32,
    y_ld_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let nt = num_targets_u32 as usize;
    if tid < nt * (nrhs_u32 as usize) {
        let t = tid % nt;
        let col = tid / nt;
        let row = target_rows[t] as usize;
        let start = row_ptr[t] as usize;
        let end = row_ptr[t + 1usize] as usize;
        let w_col = col * (work_ld_u32 as usize);
        let mut sum_r = F::new(0.0_f32);
        let mut sum_i = F::new(0.0_f32);
        let mut p = start;
        while p < end {
            let s_idx = src_indices[p] as usize + w_col;
            sum_r += fwd_re[s_idx];
            sum_i += fwd_im[s_idx];
            p += 1usize;
        }
        let y_idx = row + col * (y_ld_u32 as usize);
        y_re[y_idx] = y_re[y_idx] - sum_r;
        y_im[y_idx] = y_im[y_idx] - sum_i;
    }
}

/// Gather off-diagonal rows of `y` (`snode_rows[row_off..row_off+m_off]`) into a compact
/// `m_off x nrhs` slice `work[work_off + r + col * work_ld]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gather_snode_rows_complex_kernel<F: Float>(
    snode_rows: &[u32],
    y_re: &[F],
    y_im: &[F],
    work_re: &mut [F],
    work_im: &mut [F],
    row_off_u32: u32,
    m_off_u32: u32,
    nrhs_u32: u32,
    y_ld_u32: u32,
    work_off_u32: u32,
    work_ld_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let m_off = m_off_u32 as usize;
    if tid < m_off * (nrhs_u32 as usize) {
        let r = tid % m_off;
        let col = tid / m_off;
        let glob_row = snode_rows[row_off_u32 as usize + r] as usize;
        let y_idx = glob_row + col * (y_ld_u32 as usize);
        let w_idx = work_off_u32 as usize + r + col * (work_ld_u32 as usize);
        work_re[w_idx] = y_re[y_idx];
        work_im[w_idx] = y_im[y_idx];
    }
}

// ============================================================================
// Batched Supernode Kernels (Cholesky, LDLT & Shared)
// ============================================================================

const CHOL_META_STRIDE: usize = 8;
const SMALL_CHOL_FACTOR_K: usize = 24;
const SMALL_CHOL_FACTOR_MOFF: usize = 48;
const SMALL_CHOL_SMEM_STRIDE: usize = SMALL_CHOL_FACTOR_K + 1;
const SMALL_SOLVE_K: usize = 256;
const MAX_BATCH_GRID_X: usize = 65535;

/// Smith-safe real part of `1 / (ar + i ai)`.
#[cube]
fn zinv_re<F: Float>(ar: F, ai: F) -> F {
    let aa = F::abs(ar);
    let bb = F::abs(ai);
    if aa >= bb {
        let r = ai / ar;
        F::new(1.0_f32) / (ar + ai * r)
    } else {
        let r = ar / ai;
        r / (ai + ar * r)
    }
}

/// Smith-safe imaginary part of `1 / (ar + i ai)`.
#[cube]
fn zinv_im<F: Float>(ar: F, ai: F) -> F {
    let aa = F::abs(ar);
    let bb = F::abs(ai);
    if aa >= bb {
        let r = ai / ar;
        -r / (ar + ai * r)
    } else {
        let r = ar / ai;
        F::new(-1.0_f32) / (ai + ar * r)
    }
}

/// Batched zeroing of contribution blocks for all supernodes in a level (`1 CTA / snode`).
/// `snode_meta` layout (stride `meta_stride`): `[..., nrows at +2, ncols at +1, cb_offset at cb_off_field]`.
#[cube(launch_unchecked)]
fn batched_zero_complex_cb_kernel<F: Float>(
    cb_re: &mut [F],
    cb_im: &mut [F],
    snode_meta: &[u32],
    snode_ids: &[u32],
    base_idx_u32: u32,
    #[comptime] meta_stride: usize,
    #[comptime] cb_off_field: usize,
) {
    let s = snode_ids[base_idx_u32 as usize + CUBE_POS_X as usize] as usize;
    let m_base = s * comptime!(meta_stride);
    let k_s = snode_meta[m_base + 1usize] as usize;
    let nrows = snode_meta[m_base + 2usize] as usize;
    let cb_off = snode_meta[m_base + comptime!(cb_off_field)] as usize;
    let m_off = nrows - k_s;
    let cb_elems = m_off * m_off;
    let mut idx = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while idx < cb_elems {
        cb_re[cb_off + idx] = F::new(0.0_f32);
        cb_im[cb_off + idx] = F::new(0.0_f32);
        idx += stride;
    }
}

/// Batched conflict-free Hermitian / Complex-Symmetric extend-add (`1 CTA / (child, parent)` pair).
/// `snode_meta` stride 8: `[col_start, ncols, nrows, val_offset, cb_offset, row_offset, rel_map_offset, fwd_work_offset]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_extend_add_hermitian_cb_kernel<F: Float>(
    cb_re: &mut [F],
    cb_im: &mut [F],
    l_re: &mut [F],
    l_im: &mut [F],
    rel_maps: &[u32],
    snode_meta: &[u32],
    children: &[u32],
    parents: &[u32],
    base_idx_u32: u32,
    #[comptime] is_herm: bool,
) {
    let pair = base_idx_u32 as usize + CUBE_POS_X as usize;
    let c_id = children[pair] as usize;
    let p_id = parents[pair] as usize;
    let cm = c_id * 8usize;
    let pm = p_id * 8usize;

    let c_k = snode_meta[cm + 1usize] as usize;
    let c_nrows = snode_meta[cm + 2usize] as usize;
    let m_off = c_nrows - c_k;
    let c_cb_off = snode_meta[cm + 4usize] as usize;
    let c_rel_off = snode_meta[cm + 6usize] as usize;

    let p_ncols = snode_meta[pm + 1usize] as usize;
    let p_nrows = snode_meta[pm + 2usize] as usize;
    let p_l_off = snode_meta[pm + 3usize] as usize;
    let p_cb_off = snode_meta[pm + 4usize] as usize;
    let p_m_off = p_nrows - p_ncols;

    let total = m_off * m_off;
    let mut idx = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while idx < total {
        let r = idx % m_off;
        let c = idx / m_off;
        if r >= c {
            let pr = rel_maps[c_rel_off + r] as usize;
            let pc = rel_maps[c_rel_off + c] as usize;
            let c_idx = c_cb_off + r + c * m_off;
            let vr = cb_re[c_idx];
            let vi = cb_im[c_idx];
            if pc < p_ncols {
                let l_idx = p_l_off + pr + pc * p_nrows;
                l_re[l_idx] = l_re[l_idx] - vr;
                if comptime!(is_herm) && pr == pc {
                    l_im[l_idx] = F::new(0.0_f32);
                } else {
                    l_im[l_idx] = l_im[l_idx] - vi;
                }
            } else {
                let cb_idx = p_cb_off + (pr - p_ncols) + (pc - p_ncols) * p_m_off;
                cb_re[cb_idx] = cb_re[cb_idx] + vr;
                if comptime!(is_herm) && pr == pc {
                    cb_im[cb_idx] = F::new(0.0_f32);
                } else {
                    cb_im[cb_idx] = cb_im[cb_idx] + vi;
                }
            }
        }
        idx += stride;
    }
}

/// Batched small-supernode Hermitian Cholesky factorization (`k_s <= 24`, `1 CTA of 64 threads / snode`):
/// Runs `zpotrf(L_11)` in SMEM (`4.9 KB f32 / 9.8 KB f64`), `L_21 = F_21 * L_11^{-H}`,
/// and `CB_s += L_21 * L_21^H` in a single launch with zero host synchronization.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_small_snode_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    cb_re: &mut [F],
    cb_im: &mut [F],
    info: &mut [u32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    base_idx_u32: u32,
) {
    let s = snode_ids[base_idx_u32 as usize + CUBE_POS_X as usize] as usize;
    let m = s * 8usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let cb_off = snode_meta[m + 4usize] as usize;
    let m_off = nrows - k_s;

    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;

    // Padded 24x25 SMEM for L_11 + reciprocal real diagonal.
    let mut s_re = Shared::<[F]>::new_slice(SMALL_CHOL_FACTOR_K * SMALL_CHOL_SMEM_STRIDE);
    let mut s_im = Shared::<[F]>::new_slice(SMALL_CHOL_FACTOR_K * SMALL_CHOL_SMEM_STRIDE);
    let mut inv_d = Shared::<[F]>::new_slice(SMALL_CHOL_FACTOR_K);

    // 1. Load lower triangle of L_11 into SMEM.
    let kk = k_s * k_s;
    let mut idx = tid;
    while idx < kk {
        let r = idx % k_s;
        let c = idx / k_s;
        if r >= c {
            let g = val_off + r + c * nrows;
            s_re[r + c * SMALL_CHOL_SMEM_STRIDE] = l_re[g];
            s_im[r + c * SMALL_CHOL_SMEM_STRIDE] = l_im[g];
        }
        idx += stride;
    }
    sync_cube();

    // 2. Unblocked Hermitian Cholesky of L_11 in SMEM.
    let mut j = 0usize;
    while j < k_s {
        if tid == 0 {
            let d = s_re[j + j * SMALL_CHOL_SMEM_STRIDE];
            if d > F::new(0.0_f32) {
                let sq = F::sqrt(d);
                s_re[j + j * SMALL_CHOL_SMEM_STRIDE] = sq;
                s_im[j + j * SMALL_CHOL_SMEM_STRIDE] = F::new(0.0_f32);
                inv_d[j] = F::new(1.0_f32) / sq;
            } else {
                info[0] = (col_start + j + 1usize) as u32;
                s_re[j + j * SMALL_CHOL_SMEM_STRIDE] = F::new(1.0_f32);
                s_im[j + j * SMALL_CHOL_SMEM_STRIDE] = F::new(0.0_f32);
                inv_d[j] = F::new(1.0_f32);
            }
        }
        sync_cube();

        let inv_jj = inv_d[j];
        let rem = k_s - (j + 1usize);
        if tid < rem {
            let r = j + 1usize + tid;
            let pos = r + j * SMALL_CHOL_SMEM_STRIDE;
            s_re[pos] = s_re[pos] * inv_jj;
            s_im[pos] = s_im[pos] * inv_jj;
        }
        sync_cube();

        let rem2 = rem * rem;
        let mut t = tid;
        while t < rem2 {
            let dr = t % rem;
            let dc = t / rem;
            if dr >= dc {
                let r = j + 1usize + dr;
                let c = j + 1usize + dc;
                let lr = s_re[r + j * SMALL_CHOL_SMEM_STRIDE];
                let li = s_im[r + j * SMALL_CHOL_SMEM_STRIDE];
                let cr = s_re[c + j * SMALL_CHOL_SMEM_STRIDE];
                let ci = s_im[c + j * SMALL_CHOL_SMEM_STRIDE];
                let dst = r + c * SMALL_CHOL_SMEM_STRIDE;
                // L[r, c] -= L[r, j] * conj(L[c, j])
                s_re[dst] = s_re[dst] - (lr * cr + li * ci);
                if r == c {
                    s_im[dst] = F::new(0.0_f32);
                } else {
                    s_im[dst] = s_im[dst] - (li * cr - lr * ci);
                }
            }
            t += stride;
        }
        sync_cube();
        j += 1usize;
    }

    // 3. Write L_11 back to global memory.
    let mut widx = tid;
    while widx < kk {
        let r = widx % k_s;
        let c = widx / k_s;
        if r >= c {
            let g = val_off + r + c * nrows;
            l_re[g] = s_re[r + c * SMALL_CHOL_SMEM_STRIDE];
            l_im[g] = s_im[r + c * SMALL_CHOL_SMEM_STRIDE];
        }
        widx += stride;
    }

    // 4. Panel TRSM: L_21 = F_21 * L_11^{-H} (coalesced across rows r = tid).
    if m_off > 0usize {
        let mut r = tid;
        while r < m_off {
            let row_g = val_off + k_s + r;
            let mut c = 0usize;
            while c < k_s {
                let mut sum_r = l_re[row_g + c * nrows];
                let mut sum_i = l_im[row_g + c * nrows];
                let mut p = 0usize;
                while p < c {
                    let xr = l_re[row_g + p * nrows];
                    let xi = l_im[row_g + p * nrows];
                    // conj(L_11[c, p])
                    let lr = s_re[c + p * SMALL_CHOL_SMEM_STRIDE];
                    let li = s_im[c + p * SMALL_CHOL_SMEM_STRIDE];
                    sum_r -= xr * lr + xi * li;
                    sum_i -= xi * lr - xr * li;
                    p += 1usize;
                }
                let inv_cc = inv_d[c];
                l_re[row_g + c * nrows] = sum_r * inv_cc;
                l_im[row_g + c * nrows] = sum_i * inv_cc;
                c += 1usize;
            }
            r += stride;
        }
        sync_cube();

        // 5. HERK into CB_s: CB_s += L_21 * L_21^H (lower triangle r >= c).
        let cb_total = m_off * m_off;
        let mut cidx = tid;
        while cidx < cb_total {
            let r = cidx % m_off;
            let c = cidx / m_off;
            if r >= c {
                let mut acc_r = F::new(0.0_f32);
                let mut acc_i = F::new(0.0_f32);
                let mut p = 0usize;
                while p < k_s {
                    let base = val_off + k_s + p * nrows;
                    let ar = l_re[base + r];
                    let ai = l_im[base + r];
                    let br = l_re[base + c];
                    let bi = l_im[base + c];
                    // a * conj(b)
                    acc_r += ar * br + ai * bi;
                    acc_i += ai * br - ar * bi;
                    p += 1usize;
                }
                let dst = cb_off + r + c * m_off;
                cb_re[dst] = cb_re[dst] + acc_r;
                if r == c {
                    cb_im[dst] = F::new(0.0_f32);
                } else {
                    cb_im[dst] = cb_im[dst] + acc_i;
                }
            }
            cidx += stride;
        }
    }
}

/// Batched small-supernode Cholesky forward solve (`k_s <= 256`, grid `(num_small, nrhs, 1)`):
/// Solves `L_11 * y_s = y_s` in SMEM and computes `fwd_work[fwd_off..fwd_off+m_off, rhs] = L_21 * y_s`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_fwd_snode_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    y_re: &mut [F],
    y_im: &mut [F],
    fw_re: &mut [F],
    fw_im: &mut [F],
    snode_meta: &[u32],
    snode_ids: &[u32],
    base_idx_u32: u32,
    n_u32: u32,
    work_ld_u32: u32,
) {
    let s = snode_ids[base_idx_u32 as usize + CUBE_POS_X as usize] as usize;
    let rhs = CUBE_POS_Y as usize;
    let m = s * 8usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let fwd_off = snode_meta[m + 7usize] as usize;
    let m_off = nrows - k_s;

    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let y_base = col_start + rhs * (n_u32 as usize);

    let mut sy_re = Shared::<[F]>::new_slice(SMALL_SOLVE_K);
    let mut sy_im = Shared::<[F]>::new_slice(SMALL_SOLVE_K);

    if tid < k_s {
        sy_re[tid] = y_re[y_base + tid];
        sy_im[tid] = y_im[y_base + tid];
    }
    sync_cube();

    let mut c = 0usize;
    while c < k_s {
        if tid == 0 {
            let d = l_re[val_off + c + c * nrows];
            sy_re[c] = sy_re[c] / d;
            sy_im[c] = sy_im[c] / d;
        }
        sync_cube();
        let xcr = sy_re[c];
        let xci = sy_im[c];
        let r = c + 1usize + tid;
        if r < k_s {
            let g = val_off + r + c * nrows;
            let lr = l_re[g];
            let li = l_im[g];
            sy_re[r] = sy_re[r] - (lr * xcr - li * xci);
            sy_im[r] = sy_im[r] - (lr * xci + li * xcr);
        }
        sync_cube();
        c += 1usize;
    }

    if tid < k_s {
        y_re[y_base + tid] = sy_re[tid];
        y_im[y_base + tid] = sy_im[tid];
    }

    if m_off > 0usize {
        let fw_base = fwd_off + rhs * (work_ld_u32 as usize);
        let mut r = tid;
        while r < m_off {
            let mut acc_r = F::new(0.0_f32);
            let mut acc_i = F::new(0.0_f32);
            let mut p = 0usize;
            while p < k_s {
                let g = val_off + k_s + r + p * nrows;
                let lr = l_re[g];
                let li = l_im[g];
                let xr = sy_re[p];
                let xi = sy_im[p];
                acc_r += lr * xr - li * xi;
                acc_i += lr * xi + li * xr;
                p += 1usize;
            }
            fw_re[fw_base + r] = acc_r;
            fw_im[fw_base + r] = acc_i;
            r += stride;
        }
    }
}

/// Batched small-supernode Cholesky backward solve (`k_s <= 256`, grid `(num_small, nrhs, 1)`):
/// Directly subtracts `L_21^H * y[snode_rows[k_s..]]` (zero gather kernel) and solves `L_11^H * z = y` in SMEM.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_bwd_snode_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    snode_rows: &[u32],
    y_re: &mut [F],
    y_im: &mut [F],
    snode_meta: &[u32],
    snode_ids: &[u32],
    base_idx_u32: u32,
    n_u32: u32,
) {
    let s = snode_ids[base_idx_u32 as usize + CUBE_POS_X as usize] as usize;
    let rhs = CUBE_POS_Y as usize;
    let m = s * 8usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let row_off = snode_meta[m + 5usize] as usize;
    let m_off = nrows - k_s;

    let tid = UNIT_POS_X as usize;
    let y_col_off = rhs * (n_u32 as usize);
    let y_base = col_start + y_col_off;

    let mut sy_re = Shared::<[F]>::new_slice(SMALL_SOLVE_K);
    let mut sy_im = Shared::<[F]>::new_slice(SMALL_SOLVE_K);
    let mut s_re = Shared::<[F]>::new_slice(256usize);
    let mut s_im = Shared::<[F]>::new_slice(256usize);

    // 1. Subtract L_21^H * y_off directly (4 threads/col if k_s <= 64, 1 thread/col if 64 < k_s <= 256).
    let mut acc_r = F::new(0.0_f32);
    let mut acc_i = F::new(0.0_f32);
    if k_s <= 64usize {
        let c_idx = tid >> 2usize;
        let lane = tid & 3usize;
        if c_idx < k_s && m_off > 0usize {
            let l_col = val_off + k_s + c_idx * nrows;
            let mut r = lane;
            while r < m_off {
                let glob_r = snode_rows[row_off + k_s + r] as usize;
                let yr = y_re[y_col_off + glob_r];
                let yi = y_im[y_col_off + glob_r];
                let lr = l_re[l_col + r];
                let li = l_im[l_col + r];
                acc_r += lr * yr + li * yi;
                acc_i += lr * yi - li * yr;
                r += 4usize;
            }
        }
        s_re[tid] = acc_r;
        s_im[tid] = acc_i;
    } else if tid < k_s {
        if m_off > 0usize {
            let l_col = val_off + k_s + tid * nrows;
            let mut r = 0usize;
            while r < m_off {
                let glob_r = snode_rows[row_off + k_s + r] as usize;
                let yr = y_re[y_col_off + glob_r];
                let yi = y_im[y_col_off + glob_r];
                let lr = l_re[l_col + r];
                let li = l_im[l_col + r];
                acc_r += lr * yr + li * yi;
                acc_i += lr * yi - li * yr;
                r += 1usize;
            }
        }
        sy_re[tid] = y_re[y_base + tid] - acc_r;
        sy_im[tid] = y_im[y_base + tid] - acc_i;
    }
    sync_cube();

    if k_s <= 64usize && tid < k_s {
        let b = tid * 4usize;
        let sub_r = s_re[b] + s_re[b + 1usize] + s_re[b + 2usize] + s_re[b + 3usize];
        let sub_i = s_im[b] + s_im[b + 1usize] + s_im[b + 2usize] + s_im[b + 3usize];
        sy_re[tid] = y_re[y_base + tid] - sub_r;
        sy_im[tid] = y_im[y_base + tid] - sub_i;
    }
    sync_cube();

    // 2. Solve L_11^H * z = sy in SMEM (column-oriented backward substitution).
    let mut step = 0usize;
    while step < k_s {
        let col = k_s - 1usize - step;
        if tid == 0 {
            let d = l_re[val_off + col + col * nrows];
            sy_re[col] = sy_re[col] / d;
            sy_im[col] = sy_im[col] / d;
        }
        sync_cube();
        let xcr = sy_re[col];
        let xci = sy_im[col];
        if tid < col {
            // (L_11^H)[tid, col] = conj(L_11[col, tid])
            let g = val_off + col + tid * nrows;
            let lr = l_re[g];
            let li = l_im[g];
            sy_re[tid] = sy_re[tid] - (lr * xcr + li * xci);
            sy_im[tid] = sy_im[tid] - (lr * xci - li * xcr);
        }
        sync_cube();
        step += 1usize;
    }

    if tid < k_s {
        y_re[y_base + tid] = sy_re[tid];
        y_im[y_base + tid] = sy_im[tid];
    }
}

// ============================================================================
// 1. ComplexSparseCholesky (Hermitian SPD: P A P^T = L L^H)
// ============================================================================

/// GPU supernodal multifrontal **Hermitian positive-definite** sparse Cholesky solver
/// (`P A Pᵀ = L Lᴴ`).
///
/// Use `ComplexSparseCholesky` when `A` is Hermitian positive definite (`A = Aᴴ ≻ 0`), such as
/// regularized quantum-mechanical Hamiltonians, Hermitian SPD finite-element stiffness/mass
/// operators, or complex covariance/normal-equation matrices. Because `A = Aᴴ ≻ 0` requires no
/// numerical pivoting, Cholesky achieves roughly half the arithmetic and storage of LU and
/// guarantees strictly positive real diagonal pivots.
///
/// For Hermitian **indefinite** (`A = Aᴴ`) or **complex-symmetric** (`A = Aᵀ ≠ Aᴴ`) systems
/// (e.g., Helmholtz/Maxwell/RF finite elements), use [`ComplexSparseLdlt`]. For general
/// nonsymmetric systems use [`ComplexSparseLu`] or [`ComplexSparseQr`].
///
/// # Algorithm & GPU Execution
///
/// Reuses [`SymbolicCholesky`] across arbitrarily many numeric factorizations with the same
/// sparsity pattern (such as frequency sweeps or nonlinear iterations). Accepts full Hermitian
/// CSR, lower-triangular CSR, or upper-triangular CSR (reflected upper entries are
/// automatically conjugated during scatter into the lower factor `L`). Small supernodes
/// (`k_s ≤ 24`, `m_off ≤ 48`) are factored in a single batched shared-memory kernel per
/// elimination-tree level, while large supernodes dispatch to GPU BLAS-3 (`zpotrf`, `ztrsm`,
/// `zherk`) with conflict-free extend-add batches and only a single host synchronization at
/// the end to check positive definiteness.
///
/// # References
///
/// - J. W. H. Liu (1992), *The multifrontal method for sparse matrix solution: Theory and
///   practice*, SIAM Review 34(1), 82–109.
/// - Y. Chen, T. A. Davis, W. W. Hager, & S. Rajamanickam (2008), *Algorithm 887: CHOLMOD,
///   supernodal sparse Cholesky factorization and update/downdate*, ACM Trans. Math. Softw.
///   35(3), Article 22.
/// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
pub struct ComplexSparseCholesky<F: Float> {
    symbolic: SymbolicCholesky,
    pattern_id: Option<u64>,
    factorized: bool,

    // Numeric factor & contribution-block workspaces (SoA).
    l_re: DeviceVec<F>,
    l_im: DeviceVec<F>,
    cb_re: DeviceVec<F>,
    cb_im: DeviceVec<F>,
    info_dev: DeviceVec<u32>,

    // Static symbolic & level-batch tables on device.
    snode_meta_dev: DeviceVec<u32>,
    snode_rows_dev: DeviceVec<u32>,
    rel_maps_dev: DeviceVec<u32>,
    perm_dev: DeviceVec<u32>,
    a_to_l_src_dev: DeviceVec<u32>,
    a_to_l_dst_dev: DeviceVec<u32>,
    a_to_l_conj_dev: DeviceVec<u32>,
    level_gathers_dev: Vec<GatherTriple>,
    level_zero_cb_dev: Vec<(DeviceVec<u32>, usize)>,
    level_extend_dev: LevelExtendBatches,
    level_small_factor_dev: Vec<(DeviceVec<u32>, usize)>,
    level_large_factor: Vec<Vec<usize>>,
    level_small_solve_dev: Vec<(DeviceVec<u32>, usize)>,
    level_large_solve: Vec<Vec<usize>>,

    // Preallocated single-RHS solve scratch (zero allocations during solve()).
    solve_y_re: DeviceVec<F>,
    solve_y_im: DeviceVec<F>,
    solve_fw_re: DeviceVec<F>,
    solve_fw_im: DeviceVec<F>,
}

type GatherTriple = (DeviceVec<u32>, DeviceVec<u32>, DeviceVec<u32>);
type LevelExtendBatches = Vec<Vec<(DeviceVec<u32>, DeviceVec<u32>, usize)>>;

impl<F: Float + CubeElement + num_traits::Float> ComplexSparseCholesky<F> {
    /// Run symbolic Cholesky analysis on a square 0-based CSR sparsity pattern
    /// `(n, row_ptr, col_ind)` and preallocate all GPU workspaces.
    ///
    /// Computes the fill-reducing permutation `P` via `ordering`, builds the elimination tree
    /// and supernodal amalgamation plan ([`SymbolicCholesky`]), and uploads level-scheduled
    /// gather/extend-add tables to the GPU. Call [`factorize`](Self::factorize) next to
    /// compute numeric factors.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate and upload device tables.
    /// - `n`: matrix dimension (number of rows and columns).
    /// - `row_ptr`: 0-based CSR row pointer array of length `n + 1`.
    /// - `col_ind`: 0-based CSR column index array of length `row_ptr[n]`.
    /// - `ordering`: fill-reducing ordering strategy (e.g., [`Ordering::Amd`],
    ///   [`Ordering::NestedDissection`], or [`Ordering::Natural`]).
    ///
    /// # Returns
    ///
    /// An unfactorized [`ComplexSparseCholesky`] solver with preallocated GPU workspaces.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `(n, row_ptr, col_ind)` is not a valid CSR pattern.
    /// - [`LibreSparseError::InvalidConfig`] if `ordering` specifies an invalid custom
    ///   permutation.
    ///
    /// # References
    ///
    /// - J. W. H. Liu (1992), *The multifrontal method for sparse matrix solution: Theory and
    ///   practice*, SIAM Review 34(1), 82–109.
    /// - Y. Chen, T. A. Davis, W. W. Hager, & S. Rajamanickam (2008), *Algorithm 887: CHOLMOD*,
    ///   ACM Trans. Math. Softw. 35(3), Article 22.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn analyze(
        client: &Client,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze")?;
        let sym = SymbolicCholesky::analyze(n, row_ptr, col_ind, ordering)?;
        Ok(Self::from_symbolic(client, sym))
    }

    /// Run symbolic Cholesky analysis directly on a device-resident [`ComplexCsrMatrix`] and
    /// preallocate GPU workspaces.
    ///
    /// Reads the sparsity pattern of `a` to the host, delegates to [`analyze`](Self::analyze),
    /// and records `a.pattern_id()`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to read the pattern and allocate device buffers.
    /// - `a`: square `n × n` Hermitian [`ComplexCsrMatrix`] (full, lower, or upper triangle).
    /// - `ordering`: fill-reducing ordering strategy (e.g., [`Ordering::Amd`]).
    ///
    /// # Returns
    ///
    /// An unfactorized [`ComplexSparseCholesky`] solver ready for [`factorize`](Self::factorize).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::InvalidConfig`] if symbolic
    ///   analysis fails.
    /// - [`LibreSparseError::DeviceError`] if reading the sparsity pattern from the device fails.
    ///
    /// # References
    ///
    /// - Y. Chen, T. A. Davis, W. W. Hager, & S. Rajamanickam (2008), *Algorithm 887: CHOLMOD*,
    ///   ACM Trans. Math. Softw. 35(3), Article 22.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn analyze_csr(
        client: &Client,
        a: &ComplexCsrMatrix<F>,
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseCholesky::analyze_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let (rp, ci) = a.pattern_to_host(client)?;
        let mut solver = Self::analyze(client, a.nrows(), &rp, &ci, ordering)?;
        solver.pattern_id = Some(a.pattern_id());
        Ok(solver)
    }

    /// Construct a [`ComplexSparseCholesky`] solver from a precomputed [`SymbolicCholesky`]
    /// plan, allocating all numeric factor, contribution-block, and single-RHS solve workspaces
    /// on the GPU.
    ///
    /// Useful when sharing a precomputed symbolic analysis (or custom [`SupernodeConfig`]) across
    /// multiple numeric precisions or solver instances.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate and upload device buffers.
    /// - `symbolic`: precomputed [`SymbolicCholesky`] elimination-tree and supernode plan.
    ///
    /// # Returns
    ///
    /// An unfactorized [`ComplexSparseCholesky`] solver ready for [`factorize`](Self::factorize).
    pub fn from_symbolic(client: &Client, symbolic: SymbolicCholesky) -> Self {
        let l_len = symbolic.l_total_elems.max(1);
        let cb_len = symbolic.cb_workspace_elems.max(1);
        let l_re = DeviceVec::<F>::zeros(client, l_len);
        let l_im = DeviceVec::<F>::zeros(client, l_len);
        let cb_re = DeviceVec::<F>::zeros(client, cb_len);
        let cb_im = DeviceVec::<F>::zeros(client, cb_len);
        let info_dev = DeviceVec::<u32>::from_slice(client, &[0u32]);

        let mut snode_meta = Vec::with_capacity(symbolic.snodes.len() * CHOL_META_STRIDE);
        for m in &symbolic.snodes {
            snode_meta.push(m.col_start as u32);
            snode_meta.push(m.ncols as u32);
            snode_meta.push(m.nrows as u32);
            snode_meta.push(m.val_offset as u32);
            snode_meta.push(m.cb_offset as u32);
            snode_meta.push(m.row_offset as u32);
            snode_meta.push(m.rel_map_offset as u32);
            snode_meta.push(m.fwd_work_offset as u32);
        }
        if snode_meta.is_empty() {
            snode_meta.push(0);
        }
        let snode_meta_dev = DeviceVec::from_slice(client, &snode_meta);

        let perm_u32: Vec<u32> = symbolic.perm.iter().map(|&p| p as u32).collect();
        let snode_rows_dev = DeviceVec::from_slice(client, &symbolic.snode_rows_flat);
        let rel_maps_dev = DeviceVec::from_slice(client, &symbolic.child_rel_maps_flat);
        let perm_dev = DeviceVec::from_slice(client, &perm_u32);
        let a_to_l_src_dev = DeviceVec::from_slice(client, &symbolic.a_to_l_src);
        let a_to_l_dst_dev = DeviceVec::from_slice(client, &symbolic.a_to_l_dst);
        let a_to_l_conj_dev = DeviceVec::from_slice(client, &symbolic.a_to_l_conj);

        let level_gathers_dev = symbolic
            .level_fwd_gathers
            .iter()
            .map(|g| {
                (
                    DeviceVec::from_slice(client, &g.target_rows),
                    DeviceVec::from_slice(client, &g.row_ptr),
                    DeviceVec::from_slice(client, &g.src_indices),
                )
            })
            .collect();

        let num_levels = symbolic.level_snodes.len();
        let mut level_zero_cb_dev = Vec::with_capacity(num_levels);
        let mut level_extend_dev = Vec::with_capacity(num_levels);
        let mut level_small_factor_dev = Vec::with_capacity(num_levels);
        let mut level_large_factor = Vec::with_capacity(num_levels);
        let mut level_small_solve_dev = Vec::with_capacity(num_levels);
        let mut level_large_solve = Vec::with_capacity(num_levels);

        for (lvl, snodes_in_lvl) in symbolic.level_snodes.iter().enumerate() {
            let mut zcb = Vec::new();
            let mut sf = Vec::new();
            let mut lf = Vec::new();
            let mut ss = Vec::new();
            let mut ls = Vec::new();
            for &s in snodes_in_lvl {
                let meta = &symbolic.snodes[s];
                if meta.nrows > meta.ncols {
                    zcb.push(s as u32);
                }
                if meta.ncols <= SMALL_CHOL_FACTOR_K
                    && meta.nrows - meta.ncols <= SMALL_CHOL_FACTOR_MOFF
                {
                    sf.push(s as u32);
                } else {
                    lf.push(s);
                }
                if meta.ncols <= SMALL_SOLVE_K {
                    ss.push(s as u32);
                } else {
                    ls.push(s);
                }
            }
            let zcb_n = zcb.len();
            level_zero_cb_dev.push((DeviceVec::from_slice(client, &zcb), zcb_n));
            let sf_n = sf.len();
            level_small_factor_dev.push((DeviceVec::from_slice(client, &sf), sf_n));
            level_large_factor.push(lf);
            let ss_n = ss.len();
            level_small_solve_dev.push((DeviceVec::from_slice(client, &ss), ss_n));
            level_large_solve.push(ls);

            let mut ext_batches = Vec::new();
            for batch in &symbolic.level_extend_batches[lvl] {
                let mut cs = Vec::new();
                let mut ps = Vec::new();
                for (&c_u32, &p_u32) in batch.children.iter().zip(batch.parents.iter()) {
                    let c_meta = &symbolic.snodes[c_u32 as usize];
                    if c_meta.nrows > c_meta.ncols {
                        cs.push(c_u32);
                        ps.push(p_u32);
                    }
                }
                let cnt = cs.len();
                if cnt > 0 {
                    ext_batches.push((
                        DeviceVec::from_slice(client, &cs),
                        DeviceVec::from_slice(client, &ps),
                        cnt,
                    ));
                }
            }
            level_extend_dev.push(ext_batches);
        }

        let n_len = symbolic.n.max(1);
        let fw_len = symbolic.max_fwd_work_len.max(1);
        let solve_y_re = DeviceVec::<F>::zeros(client, n_len);
        let solve_y_im = DeviceVec::<F>::zeros(client, n_len);
        let solve_fw_re = DeviceVec::<F>::zeros(client, fw_len);
        let solve_fw_im = DeviceVec::<F>::zeros(client, fw_len);

        Self {
            symbolic,
            pattern_id: None,
            factorized: false,
            l_re,
            l_im,
            cb_re,
            cb_im,
            info_dev,
            snode_meta_dev,
            snode_rows_dev,
            rel_maps_dev,
            perm_dev,
            a_to_l_src_dev,
            a_to_l_dst_dev,
            a_to_l_conj_dev,
            level_gathers_dev,
            level_zero_cb_dev,
            level_extend_dev,
            level_small_factor_dev,
            level_large_factor,
            level_small_solve_dev,
            level_large_solve,
            solve_y_re,
            solve_y_im,
            solve_fw_re,
            solve_fw_im,
        }
    }

    /// One-shot symbolic analysis and numeric Hermitian Cholesky factorization
    /// (`P A Pᵀ = L Lᴴ`) of a Hermitian positive-definite [`ComplexCsrMatrix`].
    ///
    /// Equivalent to calling [`analyze_csr`](Self::analyze_csr) followed by
    /// [`factorize`](Self::factorize). For repeated factorizations on the same sparsity pattern
    /// (e.g., parameter/frequency sweeps), prefer analyzing once and calling
    /// [`factorize`](Self::factorize) repeatedly.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used for symbolic upload and GPU factorization.
    /// - `a`: square `n × n` Hermitian positive-definite [`ComplexCsrMatrix`].
    /// - `ordering`: fill-reducing ordering strategy (e.g., [`Ordering::Amd`]).
    ///
    /// # Returns
    ///
    /// A factorized [`ComplexSparseCholesky`] solver ready for [`solve`](Self::solve) and
    /// [`solve_mat`](Self::solve_mat).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::InvalidConfig`] if symbolic
    ///   analysis fails.
    /// - [`LibreSparseError::NotPositiveDefinite`] if `a` is not Hermitian positive definite.
    /// - [`LibreSparseError::DeviceError`] if GPU operations or readbacks fail.
    ///
    /// # References
    ///
    /// - Y. Chen, T. A. Davis, W. W. Hager, & S. Rajamanickam (2008), *Algorithm 887: CHOLMOD*,
    ///   ACM Trans. Math. Softw. 35(3), Article 22.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn factorize_csr(
        client: &Client,
        a: &ComplexCsrMatrix<F>,
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "factorize_csr")?;
        let mut solver = Self::analyze_csr(client, a, ordering)?;
        solver.factorize(client, a)?;
        Ok(solver)
    }

    /// Return a reference to the underlying [`SymbolicCholesky`] elimination-tree and supernode
    /// analysis plan.
    ///
    /// # Returns
    ///
    /// Shared reference to the [`SymbolicCholesky`] plan (including permutation `perm`, supernode
    /// descriptors, and factor non-zero counts).
    pub fn symbolic(&self) -> &SymbolicCholesky {
        &self.symbolic
    }

    /// Run GPU numeric supernodal multifrontal Hermitian Cholesky factorization
    /// (`P A Pᵀ = L Lᴴ`) for a matrix matching the analyzed sparsity pattern.
    ///
    /// # Algorithm
    ///
    /// 1. Clears the factor buffer `L` and scatters `a`'s values into `L`, conjugating any
    ///    entries reflected from the upper triangle into the lower triangle.
    /// 2. Sweeps bottom-up through elimination-tree levels with zero per-supernode host
    ///    synchronizations:
    ///    - Zeroes contribution blocks (`CB`) in a batched launch.
    ///    - Runs conflict-free batched child-to-parent extend-add kernels.
    ///    - Factors small supernodes (`k_s ≤ 24`, `m_off ≤ 48`) in a single shared-memory
    ///      batched kernel (`zpotrf(L₁₁)`, `L₂₁ = F₂₁ L₁₁⁻ᴴ`, `CB += L₂₁ L₂₁ᴴ`).
    ///    - Factors large supernodes via blocked GPU BLAS-3 (`zpotrf`, `ztrsm`, `zherk`).
    /// 3. Reads back a single 1-`u32` device status flag at the very end to detect any
    ///    non-positive pivot.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU kernels.
    /// - `a`: square `n × n` Hermitian positive-definite [`ComplexCsrMatrix`] having the same
    ///   sparsity pattern (and `nnz`) that was analyzed.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success, marking the solver as factorized and ready for
    /// [`solve`](Self::solve) / [`solve_mat`](Self::solve_mat).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() != n` or `a.ncols() != n`.
    /// - [`LibreSparseError::InvalidCsr`] if `a.nnz()` differs from the analyzed `nnz`.
    /// - [`LibreSparseError::NotPositiveDefinite`] if a non-positive diagonal pivot is
    ///   encountered (carrying the 1-based pivot index in `pivot`).
    /// - [`LibreSparseError::DeviceError`] if GPU operations or status readback fail.
    ///
    /// # References
    ///
    /// - J. W. H. Liu (1992), *The multifrontal method for sparse matrix solution: Theory and
    ///   practice*, SIAM Review 34(1), 82–109.
    /// - Y. Chen, T. A. Davis, W. W. Hager, & S. Rajamanickam (2008), *Algorithm 887: CHOLMOD*,
    ///   ACM Trans. Math. Softw. 35(3), Article 22.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn factorize(&mut self, client: &Client, a: &ComplexCsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        if a.nrows() != self.symbolic.n || a.ncols() != self.symbolic.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseCholesky::factorize",
                expected: self.symbolic.n,
                actual: a.nrows(),
            });
        }
        if a.nnz() != self.symbolic.nnz_a {
            return Err(LibreSparseError::InvalidCsr(format!(
                "ComplexSparseCholesky::factorize nnz mismatch: {} != {}",
                a.nnz(),
                self.symbolic.nnz_a
            )));
        }
        if self.symbolic.n == 0 {
            self.factorized = true;
            return Ok(());
        }

        // 1. Zero L & status, and scatter CSR values of A into L (conjugating reflected upper entries).
        self.l_re.fill_zero(client);
        self.l_im.fill_zero(client);
        self.info_dev.fill_zero(client);
        let map_len = self.symbolic.a_to_l_src.len();
        if map_len > 0 {
            let (cc, cd) = launch_config_1d(map_len);
            unsafe {
                scatter_complex_a_to_l_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    a.val_re_arg(),
                    a.val_im_arg(),
                    self.a_to_l_src_dev.as_arg(),
                    self.a_to_l_dst_dev.as_arg(),
                    self.a_to_l_conj_dev.as_arg(),
                    self.l_re.as_arg(),
                    self.l_im.as_arg(),
                    map_len as u32,
                    true,
                );
            }
        }

        let (l_re_buf, l_im_buf) = (
            RawBuf::new(self.l_re.handle(), self.l_re.len()),
            RawBuf::new(self.l_im.handle(), self.l_im.len()),
        );
        let (cb_re_buf, cb_im_buf) = (
            RawBuf::new(self.cb_re.handle(), self.cb_re.len()),
            RawBuf::new(self.cb_im.handle(), self.cb_im.len()),
        );
        let info_buf = RawBuf::new(self.info_dev.handle(), 1);
        let one = F::one();
        let c_one = Complex::<F>::one();

        // 2. Bottom-up level-by-level supernodal multifrontal factorization (zero per-supernode syncs).
        for lvl in 0..self.symbolic.level_snodes.len() {
            // 2a. Batched CB zeroing for all supernodes in this level.
            let (ref zcb_dev, zcb_n) = self.level_zero_cb_dev[lvl];
            let mut base = 0usize;
            while base < zcb_n {
                let chunk = (zcb_n - base).min(MAX_BATCH_GRID_X);
                unsafe {
                    batched_zero_complex_cb_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(chunk as u32, 1, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        self.cb_re.as_arg(),
                        self.cb_im.as_arg(),
                        self.snode_meta_dev.as_arg(),
                        zcb_dev.as_arg(),
                        base as u32,
                        CHOL_META_STRIDE,
                        4usize,
                    );
                }
                base += chunk;
            }

            // 2b. Batched conflict-free extend-add of child contribution blocks.
            for &(ref cs_dev, ref ps_dev, cnt) in &self.level_extend_dev[lvl] {
                let mut eb = 0usize;
                while eb < cnt {
                    let chunk = (cnt - eb).min(MAX_BATCH_GRID_X);
                    unsafe {
                        batched_extend_add_hermitian_cb_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(chunk as u32, 1, 1),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            self.cb_re.as_arg(),
                            self.cb_im.as_arg(),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            self.rel_maps_dev.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            cs_dev.as_arg(),
                            ps_dev.as_arg(),
                            eb as u32,
                            true,
                        );
                    }
                    eb += chunk;
                }
            }

            // 2c. Batched small-supernode factorization (k_s <= 24): 1 launch for entire level.
            let (ref sf_dev, sf_n) = self.level_small_factor_dev[lvl];
            let mut sb = 0usize;
            while sb < sf_n {
                let chunk = (sf_n - sb).min(MAX_BATCH_GRID_X);
                unsafe {
                    batched_zchol_small_snode_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(chunk as u32, 1, 1),
                        CubeDim::new_1d(64),
                        self.l_re.as_arg(),
                        self.l_im.as_arg(),
                        self.cb_re.as_arg(),
                        self.cb_im.as_arg(),
                        self.info_dev.as_arg(),
                        self.snode_meta_dev.as_arg(),
                        sf_dev.as_arg(),
                        sb as u32,
                    );
                }
                sb += chunk;
            }

            // 2d. Large supernodes (k_s > 24): zero-sync BLAS-3 path.
            for &s in &self.level_large_factor[lvl] {
                let meta = &self.symbolic.snodes[s];
                let k_s = meta.ncols;
                let nrows = meta.nrows;
                let m_off = nrows - k_s;

                zpotrf_submatrix_device_status::<F>(
                    client,
                    Uplo::Lower,
                    k_s,
                    l_re_buf,
                    l_im_buf,
                    meta.val_offset,
                    nrows,
                    info_buf,
                    meta.col_start,
                );

                if m_off > 0 {
                    ztrsm_submatrix(
                        client,
                        Side::Right,
                        Uplo::Lower,
                        ComplexOp::ConjTrans,
                        Diag::NonUnit,
                        m_off,
                        k_s,
                        c_one,
                        l_re_buf,
                        l_im_buf,
                        meta.val_offset,
                        nrows,
                        l_re_buf,
                        l_im_buf,
                        meta.val_offset + k_s,
                        nrows,
                    );
                    zherk_submatrix(
                        client,
                        Uplo::Lower,
                        ComplexOp::NoTrans,
                        m_off,
                        k_s,
                        one,
                        l_re_buf,
                        l_im_buf,
                        meta.val_offset + k_s,
                        nrows,
                        one,
                        cb_re_buf,
                        cb_im_buf,
                        meta.cb_offset,
                        m_off,
                    );
                }
            }
        }

        // Single host sync at the very end to check SPD status across all supernodes.
        let info_val = self.info_dev.to_vec(client)?[0] as usize;
        if info_val > 0 {
            return Err(LibreSparseError::NotPositiveDefinite { pivot: info_val });
        }

        self.factorized = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_raw(
        &self,
        client: &Client,
        nrhs: usize,
        b_re: RawBuf<'_>,
        b_im: RawBuf<'_>,
        ldb: usize,
        x_re: RawBuf<'_>,
        x_im: RawBuf<'_>,
        ldx: usize,
    ) -> Result<()> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized(
                "ComplexSparseCholesky::solve",
            ));
        }
        let n = self.symbolic.n;
        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        let work_ld = self.symbolic.max_fwd_work_len.max(1);
        let y_multi = if nrhs > 1 {
            Some(ComplexDenseMatrix::<F>::uninit(client, n, nrhs))
        } else {
            None
        };
        let fw_multi = if nrhs > 1 {
            Some(ComplexDenseMatrix::<F>::uninit(client, work_ld, nrhs))
        } else {
            None
        };
        let (y_re, y_im) = match y_multi.as_ref() {
            Some(m) => m.raw_bufs(),
            None => (
                RawBuf::new(self.solve_y_re.handle(), self.solve_y_re.len()),
                RawBuf::new(self.solve_y_im.handle(), self.solve_y_im.len()),
            ),
        };
        let (fw_re, fw_im) = match fw_multi.as_ref() {
            Some(m) => m.raw_bufs(),
            None => (
                RawBuf::new(self.solve_fw_re.handle(), self.solve_fw_re.len()),
                RawBuf::new(self.solve_fw_im.handle(), self.solve_fw_im.len()),
            ),
        };
        let (l_re_buf, l_im_buf) = (
            RawBuf::new(self.l_re.handle(), self.l_re.len()),
            RawBuf::new(self.l_im.handle(), self.l_im.len()),
        );
        let c_one = Complex::one();
        let c_zero = Complex::zero();
        let c_neg_one = Complex::from_real(-F::one());

        // 1. Permute y = P b.
        let (cc_p, cd_p) = launch_config_1d(n * nrhs);
        unsafe {
            permute_complex_rows_kernel::launch_unchecked::<F>(
                client,
                cc_p.clone(),
                cd_p,
                b_re.as_arg(),
                b_im.as_arg(),
                y_re.as_arg(),
                y_im.as_arg(),
                self.perm_dev.as_arg(),
                n as u32,
                nrhs as u32,
                ldb as u32,
                n as u32,
                false,
            );
        }

        // 2. Forward solve L y = P b (bottom-up, batched small supernodes + BLAS-3 large).
        for lvl in 0..self.symbolic.level_snodes.len() {
            let (ref ss_dev, ss_n) = self.level_small_solve_dev[lvl];
            let mut sb = 0usize;
            while sb < ss_n {
                let chunk = (ss_n - sb).min(MAX_BATCH_GRID_X);
                unsafe {
                    batched_zchol_fwd_snode_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(chunk as u32, nrhs as u32, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        self.l_re.as_arg(),
                        self.l_im.as_arg(),
                        y_re.as_arg(),
                        y_im.as_arg(),
                        fw_re.as_arg(),
                        fw_im.as_arg(),
                        self.snode_meta_dev.as_arg(),
                        ss_dev.as_arg(),
                        sb as u32,
                        n as u32,
                        work_ld as u32,
                    );
                }
                sb += chunk;
            }
            for &s in &self.level_large_solve[lvl] {
                let meta = &self.symbolic.snodes[s];
                let k_s = meta.ncols;
                let nrows = meta.nrows;
                let m_off = nrows - k_s;
                ztrsm_submatrix(
                    client,
                    Side::Left,
                    Uplo::Lower,
                    ComplexOp::NoTrans,
                    Diag::NonUnit,
                    k_s,
                    nrhs,
                    c_one,
                    l_re_buf,
                    l_im_buf,
                    meta.val_offset,
                    nrows,
                    y_re,
                    y_im,
                    meta.col_start,
                    n,
                );
                if m_off > 0 {
                    zgemm_submatrix(
                        client,
                        ComplexOp::NoTrans,
                        ComplexOp::NoTrans,
                        m_off,
                        nrhs,
                        k_s,
                        c_one,
                        l_re_buf,
                        l_im_buf,
                        meta.val_offset + k_s,
                        nrows,
                        y_re,
                        y_im,
                        meta.col_start,
                        n,
                        c_zero,
                        fw_re,
                        fw_im,
                        meta.fwd_work_offset,
                        work_ld,
                    );
                }
            }
            let nt = self.symbolic.level_fwd_gathers[lvl].target_rows.len();
            if nt > 0 {
                let (ref t_dev, ref rp_dev, ref src_dev) = self.level_gathers_dev[lvl];
                let (cc, cd) = launch_config_1d(nt * nrhs);
                unsafe {
                    level_fwd_gather_sub_complex_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        t_dev.as_arg(),
                        rp_dev.as_arg(),
                        src_dev.as_arg(),
                        fw_re.as_arg(),
                        fw_im.as_arg(),
                        y_re.as_arg(),
                        y_im.as_arg(),
                        nt as u32,
                        nrhs as u32,
                        work_ld as u32,
                        n as u32,
                    );
                }
            }
        }

        // 3. Backward solve L^H z = y (top-down, batched small supernodes + BLAS-3 large).
        for lvl in (0..self.symbolic.level_snodes.len()).rev() {
            let (ref ss_dev, ss_n) = self.level_small_solve_dev[lvl];
            let mut sb = 0usize;
            while sb < ss_n {
                let chunk = (ss_n - sb).min(MAX_BATCH_GRID_X);
                unsafe {
                    batched_zchol_bwd_snode_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(chunk as u32, nrhs as u32, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        self.l_re.as_arg(),
                        self.l_im.as_arg(),
                        self.snode_rows_dev.as_arg(),
                        y_re.as_arg(),
                        y_im.as_arg(),
                        self.snode_meta_dev.as_arg(),
                        ss_dev.as_arg(),
                        sb as u32,
                        n as u32,
                    );
                }
                sb += chunk;
            }
            for &s in &self.level_large_solve[lvl] {
                let meta = &self.symbolic.snodes[s];
                let k_s = meta.ncols;
                let nrows = meta.nrows;
                let m_off = nrows - k_s;
                if m_off > 0 {
                    let (cc, cd) = launch_config_1d(m_off * nrhs);
                    unsafe {
                        gather_snode_rows_complex_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            cd,
                            self.snode_rows_dev.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            fw_re.as_arg(),
                            fw_im.as_arg(),
                            (meta.row_offset + k_s) as u32,
                            m_off as u32,
                            nrhs as u32,
                            n as u32,
                            0u32,
                            work_ld as u32,
                        );
                    }
                    zgemm_submatrix(
                        client,
                        ComplexOp::ConjTrans,
                        ComplexOp::NoTrans,
                        k_s,
                        nrhs,
                        m_off,
                        c_neg_one,
                        l_re_buf,
                        l_im_buf,
                        meta.val_offset + k_s,
                        nrows,
                        fw_re,
                        fw_im,
                        0,
                        work_ld,
                        c_one,
                        y_re,
                        y_im,
                        meta.col_start,
                        n,
                    );
                }
                ztrsm_submatrix(
                    client,
                    Side::Left,
                    Uplo::Lower,
                    ComplexOp::ConjTrans,
                    Diag::NonUnit,
                    k_s,
                    nrhs,
                    c_one,
                    l_re_buf,
                    l_im_buf,
                    meta.val_offset,
                    nrows,
                    y_re,
                    y_im,
                    meta.col_start,
                    n,
                );
            }
        }

        // 4. Unpermute x = P^T z.
        unsafe {
            permute_complex_rows_kernel::launch_unchecked::<F>(
                client,
                cc_p,
                cd_p,
                y_re.as_arg(),
                y_im.as_arg(),
                x_re.as_arg(),
                x_im.as_arg(),
                self.perm_dev.as_arg(),
                n as u32,
                nrhs as u32,
                n as u32,
                ldx as u32,
                true,
            );
        }
        Ok(())
    }

    /// Solve the Hermitian positive-definite system `A x = b` for a single complex right-hand
    /// side vector using the previously computed Cholesky factor `P A Pᵀ = L Lᴴ`.
    ///
    /// Executes entirely on the GPU with zero workspace allocations: permutes `y = P b`, solves
    /// `L y ← y` bottom-up across elimination-tree levels (using batched shared-memory kernels
    /// for small supernodes and BLAS-3 `ztrsm`/`zgemm` for large supernodes), solves
    /// `Lᴴ z = y` top-down, and unpermutes `x = Pᵀ z`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU solve kernels.
    /// - `b`: right-hand side complex vector of length `n`.
    /// - `x`: output complex vector of length `n` receiving the solution `A⁻¹ b`.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`factorize`](Self::factorize) has not yet
    ///   succeeded on this solver.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != n` or `x.len() != n`.
    ///
    /// # References
    ///
    /// - Y. Chen, T. A. Davis, W. W. Hager, & S. Rajamanickam (2008), *Algorithm 887: CHOLMOD*,
    ///   ACM Trans. Math. Softw. 35(3), Article 22.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn solve(
        &self,
        client: &Client,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        if b.len() != self.symbolic.n || x.len() != self.symbolic.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseCholesky::solve",
                expected: self.symbolic.n,
                actual: b.len(),
            });
        }
        let (b_re, b_im) = b.raw_bufs();
        let (x_re, x_im) = x.raw_bufs();
        self.solve_raw(
            client,
            1,
            b_re,
            b_im,
            self.symbolic.n,
            x_re,
            x_im,
            self.symbolic.n,
        )
    }

    /// Solve the Hermitian positive-definite system `A X = B` for multiple complex right-hand
    /// sides simultaneously on the GPU using the factor `P A Pᵀ = L Lᴴ`.
    ///
    /// Batches all `nrhs = b.ncols()` columns through the forward (`L Y = P B`) and backward
    /// (`Lᴴ Z = Y`) supernodal sweeps to maximize BLAS-3 arithmetic intensity.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU solve kernels.
    /// - `b`: `n × nrhs` right-hand side [`ComplexDenseMatrix`].
    /// - `x`: `n × nrhs` output [`ComplexDenseMatrix`] receiving `A⁻¹ B`.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`factorize`](Self::factorize) has not yet
    ///   succeeded on this solver.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != n`, `x.nrows() != n`, or
    ///   `x.ncols() != b.ncols()`.
    ///
    /// # References
    ///
    /// - Y. Chen, T. A. Davis, W. W. Hager, & S. Rajamanickam (2008), *Algorithm 887: CHOLMOD*,
    ///   ACM Trans. Math. Softw. 35(3), Article 22.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn solve_mat(
        &self,
        client: &Client,
        b: &ComplexDenseMatrix<F>,
        x: &mut ComplexDenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        if b.nrows() != self.symbolic.n || x.nrows() != self.symbolic.n || x.ncols() != b.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseCholesky::solve_mat",
                expected: self.symbolic.n * b.ncols(),
                actual: x.nrows() * x.ncols(),
            });
        }
        let (b_re, b_im) = b.raw_bufs();
        let (x_re, x_im) = x.raw_bufs();
        self.solve_raw(client, b.ncols(), b_re, b_im, b.ld(), x_re, x_im, x.ld())
    }
}

// ============================================================================
// 2. ComplexSparseLdlt (Hermitian L D L^H & Complex-Symmetric L D L^T)
// ============================================================================

const SMALL_LDLT_FACTOR_K: usize = 16;
const SMALL_LDLT_FACTOR_MOFF: usize = 48;
const SMALL_LDLT_SMEM_STRIDE: usize = SMALL_LDLT_FACTOR_K + 1;

/// Symmetric / Hermitian swap of rows and columns `(a, b)` (`a < b`) in padded lower-triangular
/// SMEM `s[c * 17 + r]` (`r >= c`), preserving unit-lower already-factored columns `0..a`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn smem_z_sym_swap<F: Float>(
    s_re: &mut Shared<[F]>,
    s_im: &mut Shared<[F]>,
    s_perm: &mut Shared<[u32]>,
    a: usize,
    b: usize,
    k: usize,
    tid: usize,
    #[comptime] is_herm: bool,
) {
    if tid == 0 {
        let paa = a * SMALL_LDLT_SMEM_STRIDE + a;
        let pbb = b * SMALL_LDLT_SMEM_STRIDE + b;
        let dar = s_re[paa];
        let dai = s_im[paa];
        s_re[paa] = s_re[pbb];
        s_im[paa] = s_im[pbb];
        s_re[pbb] = dar;
        s_im[pbb] = dai;
        if comptime!(is_herm) {
            let pba = a * SMALL_LDLT_SMEM_STRIDE + b;
            s_im[pba] = -s_im[pba];
        }
        let pa = s_perm[a];
        s_perm[a] = s_perm[b];
        s_perm[b] = pa;
    }
    // Already-factored L rows a and b for columns 0..a (no conjugation).
    if tid < a {
        let pa = tid * SMALL_LDLT_SMEM_STRIDE + a;
        let pb = tid * SMALL_LDLT_SMEM_STRIDE + b;
        let tr = s_re[pa];
        let ti = s_im[pa];
        s_re[pa] = s_re[pb];
        s_im[pa] = s_im[pb];
        s_re[pb] = tr;
        s_im[pb] = ti;
    }
    // Between a+1..b: F[i, a] <-> F[b, i]* (conjugate both in Hermitian mode).
    if tid > a && tid < b {
        let pa = a * SMALL_LDLT_SMEM_STRIDE + tid;
        let pb = tid * SMALL_LDLT_SMEM_STRIDE + b;
        let var = s_re[pa];
        let mut vai = s_im[pa];
        let vbr = s_re[pb];
        let mut vbi = s_im[pb];
        if comptime!(is_herm) {
            vai = -vai;
            vbi = -vbi;
        }
        s_re[pa] = vbr;
        s_im[pa] = vbi;
        s_re[pb] = var;
        s_im[pb] = vai;
    }
    // Below b (b+1..k): F[r, a] <-> F[r, b] (no conjugation).
    if tid > b && tid < k {
        let pa = a * SMALL_LDLT_SMEM_STRIDE + tid;
        let pb = b * SMALL_LDLT_SMEM_STRIDE + tid;
        let tr = s_re[pa];
        let ti = s_im[pa];
        s_re[pa] = s_re[pb];
        s_im[pa] = s_im[pb];
        s_re[pb] = tr;
        s_im[pb] = ti;
    }
}

/// Global-memory symmetric / Hermitian swap of rows and columns `(a, b)` (`a < b`) in lower
/// triangle of `l_re/l_im` (`val_off`, stride `nrows`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn global_z_sym_swap<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    p_meta: &mut [u32],
    val_off: usize,
    nrows: usize,
    col_start: usize,
    a: usize,
    b: usize,
    k: usize,
    tid: usize,
    nthreads: usize,
    #[comptime] is_herm: bool,
) {
    if tid == 0 {
        let paa = val_off + a + a * nrows;
        let pbb = val_off + b + b * nrows;
        let dar = l_re[paa];
        let dai = l_im[paa];
        l_re[paa] = l_re[pbb];
        l_im[paa] = l_im[pbb];
        l_re[pbb] = dar;
        l_im[pbb] = dai;
        if comptime!(is_herm) {
            let pba = val_off + b + a * nrows;
            l_im[pba] = -l_im[pba];
        }
        let p0 = p_meta[(col_start + a) * 2usize + 1usize];
        let p1 = p_meta[(col_start + b) * 2usize + 1usize];
        p_meta[(col_start + a) * 2usize + 1usize] = p1;
        p_meta[(col_start + b) * 2usize + 1usize] = p0;
    }
    let mut c = tid;
    while c < a {
        let pa = val_off + a + c * nrows;
        let pb = val_off + b + c * nrows;
        let tr = l_re[pa];
        let ti = l_im[pa];
        l_re[pa] = l_re[pb];
        l_im[pa] = l_im[pb];
        l_re[pb] = tr;
        l_im[pb] = ti;
        c += nthreads;
    }
    let mut i = a + 1usize + tid;
    while i < b {
        let pa = val_off + i + a * nrows;
        let pb = val_off + b + i * nrows;
        let var = l_re[pa];
        let mut vai = l_im[pa];
        let vbr = l_re[pb];
        let mut vbi = l_im[pb];
        if comptime!(is_herm) {
            vai = -vai;
            vbi = -vbi;
        }
        l_re[pa] = vbr;
        l_im[pa] = vbi;
        l_re[pb] = var;
        l_im[pb] = vai;
        i += nthreads;
    }
    let mut r = b + 1usize + tid;
    while r < k {
        let pa = val_off + r + a * nrows;
        let pb = val_off + r + b * nrows;
        let tr = l_re[pa];
        let ti = l_im[pa];
        l_re[pa] = l_re[pb];
        l_im[pa] = l_im[pb];
        l_re[pb] = tr;
        l_im[pb] = ti;
        r += nthreads;
    }
}

/// Batched small-supernode complex Bunch–Kaufman factorization (`k_s <= 16`, 1 warp of 32 threads
/// per supernode, strictly `<= 8` storage buffers, `13.2 KB` SMEM in `f64` / `6.7 KB` in `f32`).
///
/// Fuses:
/// 1. Intra-supernode $1\times 1$ / $2\times 2$ Bunch–Kaufman $P_s F_{00} P_s^T = L_{11} D L_{11}^*$
/// 2. Zero-copy SMEM-buffered off-diagonal permutation + unit-TRSM + $D^{-1}$ scaling for $L_{21}$
/// 3. Direct Schur accumulation $CB_s \mathrel{+}= L_{21} D L_{21}^*$ (zero global `W` workspace).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zldlt_small_snode_kernel<F: Float + CubeElement>(
    l_re: &mut [F],
    l_im: &mut [F],
    cb_re: &mut [F],
    cb_im: &mut [F],
    d_data: &mut [F],            // [4*col + 0..4] = [d_re, d_im, sub_re, sub_im]
    p_meta: &mut [u32],          // [2*col + 0..2] = [d_type, local_perm]
    inertia: &mut [Atomic<u32>], // [pos, neg, zero]
    snode_plan: &[u32],          // [0..8*ns] = snode_meta, [ids_off..] = batch snode IDs
    ids_off_u32: u32,
    alpha: InputScalar,
    zero_tol: InputScalar,
    static_reg: InputScalar,
    #[comptime] is_herm: bool,
) {
    let alpha = alpha.get::<F>();
    let zero_tol = zero_tol.get::<F>();
    let static_reg = static_reg.get::<F>();
    let s = snode_plan[ids_off_u32 as usize + CUBE_POS_X as usize] as usize;
    let m = s * 8usize;
    let col_start = snode_plan[m] as usize;
    let k_s = snode_plan[m + 1usize] as usize;
    let nrows = snode_plan[m + 2usize] as usize;
    let val_off = snode_plan[m + 3usize] as usize;
    let cb_off = snode_plan[m + 4usize] as usize;
    let m_off = nrows - k_s;

    let tid = UNIT_POS_X as usize; // 0..32

    let mut s_re = Shared::<[F]>::new_slice(SMALL_LDLT_FACTOR_K * SMALL_LDLT_SMEM_STRIDE);
    let mut s_im = Shared::<[F]>::new_slice(SMALL_LDLT_FACTOR_K * SMALL_LDLT_SMEM_STRIDE);
    let mut s_row_re = Shared::<[F]>::new_slice(32usize * SMALL_LDLT_FACTOR_K);
    let mut s_row_im = Shared::<[F]>::new_slice(32usize * SMALL_LDLT_FACTOR_K);
    let mut s_d_re = Shared::<[F]>::new_slice(SMALL_LDLT_FACTOR_K);
    let mut s_d_im = Shared::<[F]>::new_slice(SMALL_LDLT_FACTOR_K);
    let mut s_sub_re = Shared::<[F]>::new_slice(SMALL_LDLT_FACTOR_K);
    let mut s_sub_im = Shared::<[F]>::new_slice(SMALL_LDLT_FACTOR_K);
    let mut s_perm = Shared::<[u32]>::new_slice(SMALL_LDLT_FACTOR_K);
    let mut s_dtype = Shared::<[u32]>::new_slice(SMALL_LDLT_FACTOR_K);
    // [0]=mode (0=zero, 1=1x1, 2=2x2), [1]=sw_a, [2]=sw_b, [3]=pos, [4]=neg, [5]=zero
    let mut s_ctrl = Shared::<[u32]>::new_slice(6usize);

    // 1. Load lower triangle of F_00 into padded 16x17 SMEM.
    if tid < k_s {
        s_perm[tid] = tid as u32;
        s_d_re[tid] = F::new(0.0_f32);
        s_d_im[tid] = F::new(0.0_f32);
        s_sub_re[tid] = F::new(0.0_f32);
        s_sub_im[tid] = F::new(0.0_f32);
        s_dtype[tid] = 0u32;
        let mut c = 0usize;
        while c <= tid {
            let g = val_off + tid + c * nrows;
            s_re[c * SMALL_LDLT_SMEM_STRIDE + tid] = l_re[g];
            if comptime!(is_herm) && c == tid {
                s_im[c * SMALL_LDLT_SMEM_STRIDE + tid] = F::new(0.0_f32);
            } else {
                s_im[c * SMALL_LDLT_SMEM_STRIDE + tid] = l_im[g];
            }
            c += 1usize;
        }
    }
    if tid < 6usize {
        s_ctrl[tid] = 0u32;
    }
    sync_cube();

    // 2. Intra-supernode Bunch-Kaufman factorization of F_00 in SMEM.
    let mut j = 0usize;
    while j < k_s {
        if tid == 0 {
            let djr = s_re[j * SMALL_LDLT_SMEM_STRIDE + j];
            let dji = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                s_im[j * SMALL_LDLT_SMEM_STRIDE + j]
            };
            let ajj = if comptime!(is_herm) {
                F::abs(djr)
            } else {
                F::sqrt(djr * djr + dji * dji)
            };

            let mut omega1 = F::new(0.0_f32);
            let mut r = j;
            let mut i = j + 1usize;
            while i < k_s {
                let vr = s_re[j * SMALL_LDLT_SMEM_STRIDE + i];
                let vi = s_im[j * SMALL_LDLT_SMEM_STRIDE + i];
                let v = F::sqrt(vr * vr + vi * vi);
                if v > omega1 {
                    omega1 = v;
                    r = i;
                }
                i += 1usize;
            }
            let max_col = if omega1 > ajj { omega1 } else { ajj };

            if max_col <= zero_tol {
                s_ctrl[0] = 0u32;
                s_ctrl[1] = j as u32;
                s_ctrl[2] = j as u32;
            } else if ajj >= alpha * omega1 && ajj > zero_tol {
                s_ctrl[0] = 1u32;
                s_ctrl[1] = j as u32;
                s_ctrl[2] = j as u32;
            } else {
                let drr = s_re[r * SMALL_LDLT_SMEM_STRIDE + r];
                let dri = if comptime!(is_herm) {
                    F::new(0.0_f32)
                } else {
                    s_im[r * SMALL_LDLT_SMEM_STRIDE + r]
                };
                let arr = if comptime!(is_herm) {
                    F::abs(drr)
                } else {
                    F::sqrt(drr * drr + dri * dri)
                };
                let mut omega_r = F::new(0.0_f32);
                let mut ii = j;
                while ii < k_s {
                    if ii != r {
                        let pos = if ii > r {
                            r * SMALL_LDLT_SMEM_STRIDE + ii
                        } else {
                            ii * SMALL_LDLT_SMEM_STRIDE + r
                        };
                        let vr = s_re[pos];
                        let vi = s_im[pos];
                        let v = F::sqrt(vr * vr + vi * vi);
                        if v > omega_r {
                            omega_r = v;
                        }
                    }
                    ii += 1usize;
                }
                if arr >= alpha * omega_r && arr > zero_tol {
                    s_ctrl[0] = 1u32;
                    s_ctrl[1] = j as u32;
                    s_ctrl[2] = r as u32;
                } else {
                    s_ctrl[0] = 2u32;
                    s_ctrl[1] = (j + 1usize) as u32;
                    s_ctrl[2] = r as u32;
                }
            }
        }
        sync_cube();

        let mode = s_ctrl[0];
        let sw_a = s_ctrl[1] as usize;
        let sw_b = s_ctrl[2] as usize;

        if sw_a != sw_b {
            smem_z_sym_swap(
                &mut s_re,
                &mut s_im,
                &mut s_perm,
                sw_a,
                sw_b,
                k_s,
                tid,
                is_herm,
            );
            sync_cube();
        }

        if mode == 0u32 {
            if tid == 0 {
                let orig_r = s_re[j * SMALL_LDLT_SMEM_STRIDE + j];
                if static_reg > F::new(0.0_f32) {
                    let reg = if orig_r < F::new(0.0_f32) {
                        F::new(0.0_f32) - static_reg
                    } else {
                        static_reg
                    };
                    s_d_re[j] = reg;
                    s_d_im[j] = F::new(0.0_f32);
                    s_sub_re[j] = F::new(0.0_f32);
                    s_sub_im[j] = F::new(0.0_f32);
                    s_dtype[j] = 1u32;
                    if comptime!(is_herm) {
                        if reg > F::new(0.0_f32) {
                            s_ctrl[3] += 1u32;
                        } else {
                            s_ctrl[4] += 1u32;
                        }
                    }
                } else {
                    s_d_re[j] = F::new(0.0_f32);
                    s_d_im[j] = F::new(0.0_f32);
                    s_sub_re[j] = F::new(0.0_f32);
                    s_sub_im[j] = F::new(0.0_f32);
                    s_dtype[j] = 0u32;
                    s_ctrl[5] += 1u32;
                }
                s_re[j * SMALL_LDLT_SMEM_STRIDE + j] = F::new(1.0_f32);
                s_im[j * SMALL_LDLT_SMEM_STRIDE + j] = F::new(0.0_f32);
            }
            if tid > j && tid < k_s {
                s_re[j * SMALL_LDLT_SMEM_STRIDE + tid] = F::new(0.0_f32);
                s_im[j * SMALL_LDLT_SMEM_STRIDE + tid] = F::new(0.0_f32);
            }
            sync_cube();
            j += 1usize;
        } else if mode == 1u32 {
            let dr = s_re[j * SMALL_LDLT_SMEM_STRIDE + j];
            let di = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                s_im[j * SMALL_LDLT_SMEM_STRIDE + j]
            };
            let inv_r = if comptime!(is_herm) {
                F::new(1.0_f32) / dr
            } else {
                zinv_re::<F>(dr, di)
            };
            let inv_i = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                zinv_im::<F>(dr, di)
            };
            if tid == 0 {
                s_d_re[j] = dr;
                s_d_im[j] = di;
                s_sub_re[j] = F::new(0.0_f32);
                s_sub_im[j] = F::new(0.0_f32);
                s_dtype[j] = 1u32;
                if comptime!(is_herm) {
                    if dr > F::new(0.0_f32) {
                        s_ctrl[3] += 1u32;
                    } else {
                        s_ctrl[4] += 1u32;
                    }
                }
            }
            if tid > j && tid < k_s {
                let pos = j * SMALL_LDLT_SMEM_STRIDE + tid;
                let wr = s_re[pos];
                let wi = s_im[pos];
                s_re[pos] = wr * inv_r - wi * inv_i;
                s_im[pos] = wr * inv_i + wi * inv_r;
            }
            sync_cube();
            if tid == 0 {
                s_re[j * SMALL_LDLT_SMEM_STRIDE + j] = F::new(1.0_f32);
                s_im[j * SMALL_LDLT_SMEM_STRIDE + j] = F::new(0.0_f32);
            }

            if tid > j && tid < k_s {
                let lr = s_re[j * SMALL_LDLT_SMEM_STRIDE + tid];
                let li = s_im[j * SMALL_LDLT_SMEM_STRIDE + tid];
                let wr = lr * dr - li * di;
                let wi = lr * di + li * dr;
                let mut c = j + 1usize;
                while c <= tid {
                    let lcr = s_re[j * SMALL_LDLT_SMEM_STRIDE + c];
                    let mut lci = s_im[j * SMALL_LDLT_SMEM_STRIDE + c];
                    if comptime!(is_herm) {
                        lci = -lci;
                    }
                    let pos = c * SMALL_LDLT_SMEM_STRIDE + tid;
                    s_re[pos] = s_re[pos] - (wr * lcr - wi * lci);
                    if comptime!(is_herm) && c == tid {
                        s_im[pos] = F::new(0.0_f32);
                    } else {
                        s_im[pos] = s_im[pos] - (wr * lci + wi * lcr);
                    }
                    c += 1usize;
                }
            }
            sync_cube();
            j += 1usize;
        } else {
            // 2x2 pivot block on (j, j+1).
            let d11r = s_re[j * SMALL_LDLT_SMEM_STRIDE + j];
            let d11i = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                s_im[j * SMALL_LDLT_SMEM_STRIDE + j]
            };
            let d21r = s_re[j * SMALL_LDLT_SMEM_STRIDE + (j + 1usize)];
            let d21i = s_im[j * SMALL_LDLT_SMEM_STRIDE + (j + 1usize)];
            let d12r = d21r;
            let d12i = if comptime!(is_herm) { -d21i } else { d21i };
            let d22r = s_re[(j + 1usize) * SMALL_LDLT_SMEM_STRIDE + (j + 1usize)];
            let d22i = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                s_im[(j + 1usize) * SMALL_LDLT_SMEM_STRIDE + (j + 1usize)]
            };

            let det_r = if comptime!(is_herm) {
                d11r * d22r - (d21r * d21r + d21i * d21i)
            } else {
                (d11r * d22r - d11i * d22i) - (d21r * d21r - d21i * d21i)
            };
            let det_i = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                (d11r * d22i + d11i * d22r) - F::new(2.0_f32) * d21r * d21i
            };
            let inv_det_r = if comptime!(is_herm) {
                F::new(1.0_f32) / det_r
            } else {
                zinv_re::<F>(det_r, det_i)
            };
            let inv_det_i = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                zinv_im::<F>(det_r, det_i)
            };

            if tid == 0 {
                s_d_re[j] = d11r;
                s_d_im[j] = d11i;
                s_sub_re[j] = d21r;
                s_sub_im[j] = d21i;
                s_dtype[j] = 2u32;
                s_d_re[j + 1usize] = d22r;
                s_d_im[j + 1usize] = d22i;
                s_sub_re[j + 1usize] = d21r;
                s_sub_im[j + 1usize] = d21i;
                s_dtype[j + 1usize] = 3u32;

                if comptime!(is_herm) {
                    if det_r < F::new(0.0_f32) {
                        s_ctrl[3] += 1u32;
                        s_ctrl[4] += 1u32;
                    } else if det_r > F::new(0.0_f32) {
                        if d11r + d22r > F::new(0.0_f32) {
                            s_ctrl[3] += 2u32;
                        } else {
                            s_ctrl[4] += 2u32;
                        }
                    } else if d11r + d22r > F::new(0.0_f32) {
                        s_ctrl[3] += 1u32;
                        s_ctrl[5] += 1u32;
                    } else if d11r + d22r < F::new(0.0_f32) {
                        s_ctrl[4] += 1u32;
                        s_ctrl[5] += 1u32;
                    } else {
                        s_ctrl[5] += 2u32;
                    }
                }
            }

            if tid > j + 1usize && tid < k_s {
                let p0 = j * SMALL_LDLT_SMEM_STRIDE + tid;
                let p1 = (j + 1usize) * SMALL_LDLT_SMEM_STRIDE + tid;
                let w0r = s_re[p0];
                let w0i = s_im[p0];
                let w1r = s_re[p1];
                let w1i = s_im[p1];
                // [l0, l1] = [w0, w1] * D^{-1}
                let n0r = (w0r * d22r - w0i * d22i) - (w1r * d21r - w1i * d21i);
                let n0i = (w0r * d22i + w0i * d22r) - (w1r * d21i + w1i * d21r);
                let n1r = (w1r * d11r - w1i * d11i) - (w0r * d12r - w0i * d12i);
                let n1i = (w1r * d11i + w1i * d11r) - (w0r * d12i + w0i * d12r);
                s_re[p0] = n0r * inv_det_r - n0i * inv_det_i;
                s_im[p0] = n0r * inv_det_i + n0i * inv_det_r;
                s_re[p1] = n1r * inv_det_r - n1i * inv_det_i;
                s_im[p1] = n1r * inv_det_i + n1i * inv_det_r;
            }
            sync_cube();
            if tid == 0 {
                s_re[j * SMALL_LDLT_SMEM_STRIDE + j] = F::new(1.0_f32);
                s_im[j * SMALL_LDLT_SMEM_STRIDE + j] = F::new(0.0_f32);
                s_re[j * SMALL_LDLT_SMEM_STRIDE + (j + 1usize)] = F::new(0.0_f32);
                s_im[j * SMALL_LDLT_SMEM_STRIDE + (j + 1usize)] = F::new(0.0_f32);
                s_re[(j + 1usize) * SMALL_LDLT_SMEM_STRIDE + (j + 1usize)] = F::new(1.0_f32);
                s_im[(j + 1usize) * SMALL_LDLT_SMEM_STRIDE + (j + 1usize)] = F::new(0.0_f32);
            }

            if tid > j + 1usize && tid < k_s {
                let p0 = j * SMALL_LDLT_SMEM_STRIDE + tid;
                let p1 = (j + 1usize) * SMALL_LDLT_SMEM_STRIDE + tid;
                let l0r = s_re[p0];
                let l0i = s_im[p0];
                let l1r = s_re[p1];
                let l1i = s_im[p1];
                // [u0, u1] = [l0, l1] * [[d11, d12], [d21, d22]]
                let u0r = (l0r * d11r - l0i * d11i) + (l1r * d21r - l1i * d21i);
                let u0i = (l0r * d11i + l0i * d11r) + (l1r * d21i + l1i * d21r);
                let u1r = (l0r * d12r - l0i * d12i) + (l1r * d22r - l1i * d22i);
                let u1i = (l0r * d12i + l0i * d12r) + (l1r * d22i + l1i * d22r);
                let mut col = j + 2usize;
                while col <= tid {
                    let lc0r = s_re[j * SMALL_LDLT_SMEM_STRIDE + col];
                    let mut lc0i = s_im[j * SMALL_LDLT_SMEM_STRIDE + col];
                    let lc1r = s_re[(j + 1usize) * SMALL_LDLT_SMEM_STRIDE + col];
                    let mut lc1i = s_im[(j + 1usize) * SMALL_LDLT_SMEM_STRIDE + col];
                    if comptime!(is_herm) {
                        lc0i = -lc0i;
                        lc1i = -lc1i;
                    }
                    let pos = col * SMALL_LDLT_SMEM_STRIDE + tid;
                    let ur = (u0r * lc0r - u0i * lc0i) + (u1r * lc1r - u1i * lc1i);
                    let ui = (u0r * lc0i + u0i * lc0r) + (u1r * lc1i + u1i * lc1r);
                    s_re[pos] = s_re[pos] - ur;
                    if comptime!(is_herm) && col == tid {
                        s_im[pos] = F::new(0.0_f32);
                    } else {
                        s_im[pos] = s_im[pos] - ui;
                    }
                    col += 1usize;
                }
            }
            sync_cube();
            j += 2usize;
        }
    }

    // 3. Write L_11, D, p_meta back to global memory and update inertia.
    if tid < k_s {
        let gcol = col_start + tid;
        d_data[gcol * 4usize] = s_d_re[tid];
        d_data[gcol * 4usize + 1usize] = s_d_im[tid];
        d_data[gcol * 4usize + 2usize] = s_sub_re[tid];
        d_data[gcol * 4usize + 3usize] = s_sub_im[tid];
        p_meta[gcol * 2usize] = s_dtype[tid];
        p_meta[gcol * 2usize + 1usize] = s_perm[tid];

        let mut c = 0usize;
        while c <= tid {
            let g = val_off + tid + c * nrows;
            l_re[g] = s_re[c * SMALL_LDLT_SMEM_STRIDE + tid];
            l_im[g] = s_im[c * SMALL_LDLT_SMEM_STRIDE + tid];
            c += 1usize;
        }
    }
    if tid == 0 {
        if comptime!(is_herm) {
            if s_ctrl[3] > 0u32 {
                inertia[0].fetch_add(s_ctrl[3]);
            }
            if s_ctrl[4] > 0u32 {
                inertia[1].fetch_add(s_ctrl[4]);
            }
        }
        if s_ctrl[5] > 0u32 {
            inertia[2].fetch_add(s_ctrl[5]);
        }
    }

    // 4. Off-diagonal panel L_21 = (F_21 P_s^T) L_11^{-*} D^{-1} via SMEM row buffer.
    if m_off > 0usize {
        let row_base = tid * SMALL_LDLT_FACTOR_K;
        let mut r = tid;
        while r < m_off {
            let row_g = val_off + k_s + r;
            // Load permuted row of F_21 into SMEM.
            let mut c = 0usize;
            while c < k_s {
                let src_c = s_perm[c] as usize;
                let g = row_g + src_c * nrows;
                s_row_re[row_base + c] = l_re[g];
                s_row_im[row_base + c] = l_im[g];
                c += 1usize;
            }
            // Solve W * L_11^* = F_perm in SMEM (unit-lower L_11).
            let mut c = 0usize;
            while c < k_s {
                let mut sum_r = s_row_re[row_base + c];
                let mut sum_i = s_row_im[row_base + c];
                let mut p = 0usize;
                while p < c {
                    let xr = s_row_re[row_base + p];
                    let xi = s_row_im[row_base + p];
                    let lr = s_re[p * SMALL_LDLT_SMEM_STRIDE + c];
                    let mut li = s_im[p * SMALL_LDLT_SMEM_STRIDE + c];
                    if comptime!(is_herm) {
                        li = -li;
                    }
                    sum_r -= xr * lr - xi * li;
                    sum_i -= xr * li + xi * lr;
                    p += 1usize;
                }
                s_row_re[row_base + c] = sum_r;
                s_row_im[row_base + c] = sum_i;
                c += 1usize;
            }
            // Apply D^{-1} and write L_21 back to global memory.
            let mut c = 0usize;
            while c < k_s {
                let dt = s_dtype[c];
                if dt == 1u32 {
                    let dr = s_d_re[c];
                    let di = s_d_im[c];
                    let inv_r = if comptime!(is_herm) {
                        F::new(1.0_f32) / dr
                    } else {
                        zinv_re::<F>(dr, di)
                    };
                    let inv_i = if comptime!(is_herm) {
                        F::new(0.0_f32)
                    } else {
                        zinv_im::<F>(dr, di)
                    };
                    let wr = s_row_re[row_base + c];
                    let wi = s_row_im[row_base + c];
                    l_re[row_g + c * nrows] = wr * inv_r - wi * inv_i;
                    l_im[row_g + c * nrows] = wr * inv_i + wi * inv_r;
                    c += 1usize;
                } else if dt == 2u32 {
                    let d11r = s_d_re[c];
                    let d11i = s_d_im[c];
                    let d21r = s_sub_re[c];
                    let d21i = s_sub_im[c];
                    let d12r = d21r;
                    let d12i = if comptime!(is_herm) { -d21i } else { d21i };
                    let d22r = s_d_re[c + 1usize];
                    let d22i = s_d_im[c + 1usize];
                    let det_r = if comptime!(is_herm) {
                        d11r * d22r - (d21r * d21r + d21i * d21i)
                    } else {
                        (d11r * d22r - d11i * d22i) - (d21r * d21r - d21i * d21i)
                    };
                    let det_i = if comptime!(is_herm) {
                        F::new(0.0_f32)
                    } else {
                        (d11r * d22i + d11i * d22r) - F::new(2.0_f32) * d21r * d21i
                    };
                    let inv_det_r = if comptime!(is_herm) {
                        F::new(1.0_f32) / det_r
                    } else {
                        zinv_re::<F>(det_r, det_i)
                    };
                    let inv_det_i = if comptime!(is_herm) {
                        F::new(0.0_f32)
                    } else {
                        zinv_im::<F>(det_r, det_i)
                    };
                    let w0r = s_row_re[row_base + c];
                    let w0i = s_row_im[row_base + c];
                    let w1r = s_row_re[row_base + c + 1usize];
                    let w1i = s_row_im[row_base + c + 1usize];
                    let n0r = (w0r * d22r - w0i * d22i) - (w1r * d21r - w1i * d21i);
                    let n0i = (w0r * d22i + w0i * d22r) - (w1r * d21i + w1i * d21r);
                    let n1r = (w1r * d11r - w1i * d11i) - (w0r * d12r - w0i * d12i);
                    let n1i = (w1r * d11i + w1i * d11r) - (w0r * d12i + w0i * d12r);
                    l_re[row_g + c * nrows] = n0r * inv_det_r - n0i * inv_det_i;
                    l_im[row_g + c * nrows] = n0r * inv_det_i + n0i * inv_det_r;
                    l_re[row_g + (c + 1usize) * nrows] = n1r * inv_det_r - n1i * inv_det_i;
                    l_im[row_g + (c + 1usize) * nrows] = n1r * inv_det_i + n1i * inv_det_r;
                    c += 2usize;
                } else {
                    l_re[row_g + c * nrows] = F::new(0.0_f32);
                    l_im[row_g + c * nrows] = F::new(0.0_f32);
                    c += 1usize;
                }
            }
            r += 32usize;
        }
        sync_cube();

        // 5. Accumulate CB_s += L_21 * D * L_21^* (lower triangle r >= c).
        let cb_total = m_off * m_off;
        let mut idx = tid;
        while idx < cb_total {
            let r = idx % m_off;
            let c = idx / m_off;
            if r >= c {
                let mut acc_r = F::new(0.0_f32);
                let mut acc_i = F::new(0.0_f32);
                let mut p = 0usize;
                while p < k_s {
                    let dt = s_dtype[p];
                    if dt == 1u32 {
                        let base = val_off + k_s + p * nrows;
                        let ar = l_re[base + r];
                        let ai = l_im[base + r];
                        let br = l_re[base + c];
                        let mut bi = l_im[base + c];
                        if comptime!(is_herm) {
                            bi = -bi;
                        }
                        let dr = s_d_re[p];
                        let di = s_d_im[p];
                        let wr = ar * dr - ai * di;
                        let wi = ar * di + ai * dr;
                        acc_r += wr * br - wi * bi;
                        acc_i += wr * bi + wi * br;
                        p += 1usize;
                    } else if dt == 2u32 {
                        let b0 = val_off + k_s + p * nrows;
                        let b1 = val_off + k_s + (p + 1usize) * nrows;
                        let a0r = l_re[b0 + r];
                        let a0i = l_im[b0 + r];
                        let a1r = l_re[b1 + r];
                        let a1i = l_im[b1 + r];
                        let c0r = l_re[b0 + c];
                        let mut c0i = l_im[b0 + c];
                        let c1r = l_re[b1 + c];
                        let mut c1i = l_im[b1 + c];
                        if comptime!(is_herm) {
                            c0i = -c0i;
                            c1i = -c1i;
                        }
                        let d11r = s_d_re[p];
                        let d11i = s_d_im[p];
                        let d21r = s_sub_re[p];
                        let d21i = s_sub_im[p];
                        let d12r = d21r;
                        let d12i = if comptime!(is_herm) { -d21i } else { d21i };
                        let d22r = s_d_re[p + 1usize];
                        let d22i = s_d_im[p + 1usize];
                        let u0r = (a0r * d11r - a0i * d11i) + (a1r * d21r - a1i * d21i);
                        let u0i = (a0r * d11i + a0i * d11r) + (a1r * d21i + a1i * d21r);
                        let u1r = (a0r * d12r - a0i * d12i) + (a1r * d22r - a1i * d22i);
                        let u1i = (a0r * d12i + a0i * d12r) + (a1r * d22i + a1i * d22r);
                        acc_r += (u0r * c0r - u0i * c0i) + (u1r * c1r - u1i * c1i);
                        acc_i += (u0r * c0i + u0i * c0r) + (u1r * c1i + u1i * c1r);
                        p += 2usize;
                    } else {
                        p += 1usize;
                    }
                }
                let dst = cb_off + r + c * m_off;
                cb_re[dst] = cb_re[dst] + acc_r;
                if comptime!(is_herm) && r == c {
                    cb_im[dst] = F::new(0.0_f32);
                } else {
                    cb_im[dst] = cb_im[dst] + acc_i;
                }
            }
            idx += 32usize;
        }
    }
}

/// Batched large-supernode complex Bunch–Kaufman diagonal block factorization (`k_s > 16`,
/// `1 CTA of 256 threads / supernode`, 6 storage buffers, `11.1 KB` SMEM in `f64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zldlt_large_diag_kernel<F: Float + CubeElement>(
    l_re: &mut [F],
    l_im: &mut [F],
    d_data: &mut [F],
    p_meta: &mut [u32],
    inertia: &mut [Atomic<u32>],
    snode_plan: &[u32],
    ids_off_u32: u32,
    alpha: InputScalar,
    zero_tol: InputScalar,
    static_reg: InputScalar,
    #[comptime] is_herm: bool,
) {
    let alpha = alpha.get::<F>();
    let zero_tol = zero_tol.get::<F>();
    let static_reg = static_reg.get::<F>();
    let s = snode_plan[ids_off_u32 as usize + CUBE_POS_X as usize] as usize;
    let m = s * 8usize;
    let col_start = snode_plan[m] as usize;
    let k_s = snode_plan[m + 1usize] as usize;
    let nrows = snode_plan[m + 2usize] as usize;
    let val_off = snode_plan[m + 3usize] as usize;

    let tid = UNIT_POS_X as usize;
    let nthreads = CUBE_DIM_X as usize; // 256
    let warp = tid >> 5usize; // 0..8
    let lane = tid & 31usize; // 0..32

    let mut s_max_val = Shared::<[F]>::new_slice(256usize);
    let mut s_max_idx = Shared::<[u32]>::new_slice(256usize);
    // [0]=mode, [1]=sw_a, [2]=sw_b, [3]=pos, [4]=neg, [5]=zero, [6]=need_r, [7]=r_idx
    let mut s_ctrl = Shared::<[u32]>::new_slice(8usize);
    // Pivot-column SMEM cache for rem <= 256 (8 KB f64, total 11.1 KB <= 16 KB WGSL limit).
    let mut s_l0_re = Shared::<[F]>::new_slice(256usize);
    let mut s_l0_im = Shared::<[F]>::new_slice(256usize);
    let mut s_l1_re = Shared::<[F]>::new_slice(256usize);
    let mut s_l1_im = Shared::<[F]>::new_slice(256usize);

    // Initialize local_perm[0..k_s] = 0..k_s and zero diag imag in Hermitian mode.
    let mut ii = tid;
    while ii < k_s {
        p_meta[(col_start + ii) * 2usize + 1usize] = ii as u32;
        if comptime!(is_herm) {
            l_im[val_off + ii + ii * nrows] = F::new(0.0_f32);
        }
        ii += nthreads;
    }
    if tid < 8usize {
        s_ctrl[tid] = 0u32;
    }
    sync_cube();

    let mut j = 0usize;
    while j < k_s {
        // 1. Parallel max-norm scan of column j (rows j+1..k_s).
        let mut best_v = F::new(-1.0_f32);
        let mut best_i = k_s as u32;
        let mut row = j + 1usize + tid;
        while row < k_s {
            let g = val_off + row + j * nrows;
            let vr = l_re[g];
            let vi = l_im[g];
            let v = F::sqrt(vr * vr + vi * vi);
            if v > best_v {
                best_v = v;
                best_i = row as u32;
            }
            row += nthreads;
        }
        s_max_val[tid] = best_v;
        s_max_idx[tid] = best_i;
        sync_cube();

        #[unroll]
        for step in 0..8usize {
            let st = 128usize >> step;
            if tid < st {
                let ov = s_max_val[tid + st];
                let oi = s_max_idx[tid + st];
                let cv = s_max_val[tid];
                let ci = s_max_idx[tid];
                if ov > cv || (ov == cv && oi < ci) {
                    s_max_val[tid] = ov;
                    s_max_idx[tid] = oi;
                }
            }
            sync_cube();
        }

        if tid == 0 {
            let djr = l_re[val_off + j + j * nrows];
            let dji = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                l_im[val_off + j + j * nrows]
            };
            let ajj = if comptime!(is_herm) {
                F::abs(djr)
            } else {
                F::sqrt(djr * djr + dji * dji)
            };
            let omega1 = if j + 1usize < k_s && s_max_val[0] > F::new(0.0_f32) {
                s_max_val[0]
            } else {
                F::new(0.0_f32)
            };
            let r_cand = if j + 1usize < k_s {
                s_max_idx[0]
            } else {
                j as u32
            };
            let max_col = if omega1 > ajj { omega1 } else { ajj };
            if max_col <= zero_tol {
                s_ctrl[0] = 0u32;
                s_ctrl[1] = j as u32;
                s_ctrl[2] = j as u32;
                s_ctrl[6] = 0u32;
            } else if ajj >= alpha * omega1 && ajj > zero_tol {
                s_ctrl[0] = 1u32;
                s_ctrl[1] = j as u32;
                s_ctrl[2] = j as u32;
                s_ctrl[6] = 0u32;
            } else {
                s_ctrl[6] = 1u32;
                s_ctrl[7] = r_cand;
            }
        }
        sync_cube();

        // 2. If needed (uniform across CTA), parallel max-norm scan of row/column r.
        let need_r = s_ctrl[6];
        if need_r != 0u32 {
            let r_idx = s_ctrl[7] as usize;
            let mut best_rv = F::new(0.0_f32);
            let mut idx = j + tid;
            while idx < k_s {
                if idx != r_idx {
                    let g = if idx > r_idx {
                        val_off + idx + r_idx * nrows
                    } else {
                        val_off + r_idx + idx * nrows
                    };
                    let vr = l_re[g];
                    let vi = l_im[g];
                    let v = F::sqrt(vr * vr + vi * vi);
                    if v > best_rv {
                        best_rv = v;
                    }
                }
                idx += nthreads;
            }
            s_max_val[tid] = best_rv;
            sync_cube();

            #[unroll]
            for step in 0..8usize {
                let st = 128usize >> step;
                if tid < st {
                    let ov = s_max_val[tid + st];
                    if ov > s_max_val[tid] {
                        s_max_val[tid] = ov;
                    }
                }
                sync_cube();
            }

            if tid == 0 {
                let drr = l_re[val_off + r_idx + r_idx * nrows];
                let dri = if comptime!(is_herm) {
                    F::new(0.0_f32)
                } else {
                    l_im[val_off + r_idx + r_idx * nrows]
                };
                let arr = if comptime!(is_herm) {
                    F::abs(drr)
                } else {
                    F::sqrt(drr * drr + dri * dri)
                };
                let omega_r = s_max_val[0];
                if arr >= alpha * omega_r && arr > zero_tol {
                    s_ctrl[0] = 1u32;
                    s_ctrl[1] = j as u32;
                    s_ctrl[2] = r_idx as u32;
                } else {
                    s_ctrl[0] = 2u32;
                    s_ctrl[1] = (j + 1usize) as u32;
                    s_ctrl[2] = r_idx as u32;
                }
            }
            sync_cube();
        }

        let mode = s_ctrl[0];
        let sw_a = s_ctrl[1] as usize;
        let sw_b = s_ctrl[2] as usize;

        if sw_a != sw_b {
            global_z_sym_swap(
                l_re, l_im, p_meta, val_off, nrows, col_start, sw_a, sw_b, k_s, tid, nthreads,
                is_herm,
            );
            sync_cube();
        }

        if mode == 0u32 {
            if tid == 0 {
                let gcol = col_start + j;
                let orig_r = l_re[val_off + j + j * nrows];
                if static_reg > F::new(0.0_f32) {
                    let reg = if orig_r < F::new(0.0_f32) {
                        F::new(0.0_f32) - static_reg
                    } else {
                        static_reg
                    };
                    d_data[gcol * 4usize] = reg;
                    d_data[gcol * 4usize + 1usize] = F::new(0.0_f32);
                    d_data[gcol * 4usize + 2usize] = F::new(0.0_f32);
                    d_data[gcol * 4usize + 3usize] = F::new(0.0_f32);
                    p_meta[gcol * 2usize] = 1u32;
                    if comptime!(is_herm) {
                        if reg > F::new(0.0_f32) {
                            s_ctrl[3] += 1u32;
                        } else {
                            s_ctrl[4] += 1u32;
                        }
                    }
                } else {
                    d_data[gcol * 4usize] = F::new(0.0_f32);
                    d_data[gcol * 4usize + 1usize] = F::new(0.0_f32);
                    d_data[gcol * 4usize + 2usize] = F::new(0.0_f32);
                    d_data[gcol * 4usize + 3usize] = F::new(0.0_f32);
                    p_meta[gcol * 2usize] = 0u32;
                    s_ctrl[5] += 1u32;
                }
                l_re[val_off + j + j * nrows] = F::new(1.0_f32);
                l_im[val_off + j + j * nrows] = F::new(0.0_f32);
            }
            let mut r = j + 1usize + tid;
            while r < k_s {
                l_re[val_off + r + j * nrows] = F::new(0.0_f32);
                l_im[val_off + r + j * nrows] = F::new(0.0_f32);
                r += nthreads;
            }
            sync_cube();
            j += 1usize;
        } else if mode == 1u32 {
            let dr = l_re[val_off + j + j * nrows];
            let di = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                l_im[val_off + j + j * nrows]
            };
            let inv_r = if comptime!(is_herm) {
                F::new(1.0_f32) / dr
            } else {
                zinv_re::<F>(dr, di)
            };
            let inv_i = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                zinv_im::<F>(dr, di)
            };
            if tid == 0 {
                let gcol = col_start + j;
                d_data[gcol * 4usize] = dr;
                d_data[gcol * 4usize + 1usize] = di;
                d_data[gcol * 4usize + 2usize] = F::new(0.0_f32);
                d_data[gcol * 4usize + 3usize] = F::new(0.0_f32);
                p_meta[gcol * 2usize] = 1u32;
                if comptime!(is_herm) {
                    if dr > F::new(0.0_f32) {
                        s_ctrl[3] += 1u32;
                    } else {
                        s_ctrl[4] += 1u32;
                    }
                }
            }
            let rem = k_s - (j + 1usize);
            let mut r = j + 1usize + tid;
            while r < k_s {
                let g = val_off + r + j * nrows;
                let wr = l_re[g];
                let wi = l_im[g];
                let lr = wr * inv_r - wi * inv_i;
                let li = wr * inv_i + wi * inv_r;
                l_re[g] = lr;
                l_im[g] = li;
                if rem <= 256usize {
                    let loc = r - (j + 1usize);
                    s_l0_re[loc] = lr;
                    s_l0_im[loc] = li;
                }
                r += nthreads;
            }
            sync_cube();
            if tid == 0 {
                l_re[val_off + j + j * nrows] = F::new(1.0_f32);
                l_im[val_off + j + j * nrows] = F::new(0.0_f32);
            }

            // Coalesced 1-warp-per-column lower-triangle rank-1 update:
            // A[gr, gc] -= L[gr, j] * (D_jj * L^*[gc, j]).
            if rem <= 256usize {
                let mut gc = j + 1usize + warp;
                while gc < k_s {
                    let cc = gc - (j + 1usize);
                    let lcr = s_l0_re[cc];
                    let mut lci = s_l0_im[cc];
                    if comptime!(is_herm) {
                        lci = -lci;
                    }
                    let vcr = dr * lcr - di * lci;
                    let vci = dr * lci + di * lcr;
                    let col_off = val_off + gc * nrows;
                    let mut gr = gc + lane;
                    while gr < k_s {
                        let rr = gr - (j + 1usize);
                        let lr = s_l0_re[rr];
                        let li = s_l0_im[rr];
                        let dst = col_off + gr;
                        l_re[dst] = l_re[dst] - (lr * vcr - li * vci);
                        if comptime!(is_herm) && gr == gc {
                            l_im[dst] = F::new(0.0_f32);
                        } else {
                            l_im[dst] = l_im[dst] - (lr * vci + li * vcr);
                        }
                        gr += 32usize;
                    }
                    gc += 8usize;
                }
            } else {
                let col_j = val_off + j * nrows;
                let mut gc = j + 1usize + warp;
                while gc < k_s {
                    let lcr = l_re[col_j + gc];
                    let mut lci = l_im[col_j + gc];
                    if comptime!(is_herm) {
                        lci = -lci;
                    }
                    let vcr = dr * lcr - di * lci;
                    let vci = dr * lci + di * lcr;
                    let col_off = val_off + gc * nrows;
                    let mut gr = gc + lane;
                    while gr < k_s {
                        let lr = l_re[col_j + gr];
                        let li = l_im[col_j + gr];
                        let dst = col_off + gr;
                        l_re[dst] = l_re[dst] - (lr * vcr - li * vci);
                        if comptime!(is_herm) && gr == gc {
                            l_im[dst] = F::new(0.0_f32);
                        } else {
                            l_im[dst] = l_im[dst] - (lr * vci + li * vcr);
                        }
                        gr += 32usize;
                    }
                    gc += 8usize;
                }
            }
            sync_cube();
            j += 1usize;
        } else {
            // 2x2 pivot on (j, j+1).
            let d11r = l_re[val_off + j + j * nrows];
            let d11i = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                l_im[val_off + j + j * nrows]
            };
            let d21r = l_re[val_off + (j + 1usize) + j * nrows];
            let d21i = l_im[val_off + (j + 1usize) + j * nrows];
            let d12r = d21r;
            let d12i = if comptime!(is_herm) { -d21i } else { d21i };
            let d22r = l_re[val_off + (j + 1usize) + (j + 1usize) * nrows];
            let d22i = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                l_im[val_off + (j + 1usize) + (j + 1usize) * nrows]
            };
            let det_r = if comptime!(is_herm) {
                d11r * d22r - (d21r * d21r + d21i * d21i)
            } else {
                (d11r * d22r - d11i * d22i) - (d21r * d21r - d21i * d21i)
            };
            let det_i = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                (d11r * d22i + d11i * d22r) - F::new(2.0_f32) * d21r * d21i
            };
            let inv_det_r = if comptime!(is_herm) {
                F::new(1.0_f32) / det_r
            } else {
                zinv_re::<F>(det_r, det_i)
            };
            let inv_det_i = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                zinv_im::<F>(det_r, det_i)
            };

            if tid == 0 {
                let g0 = col_start + j;
                let g1 = col_start + j + 1usize;
                d_data[g0 * 4usize] = d11r;
                d_data[g0 * 4usize + 1usize] = d11i;
                d_data[g0 * 4usize + 2usize] = d21r;
                d_data[g0 * 4usize + 3usize] = d21i;
                p_meta[g0 * 2usize] = 2u32;
                d_data[g1 * 4usize] = d22r;
                d_data[g1 * 4usize + 1usize] = d22i;
                d_data[g1 * 4usize + 2usize] = d21r;
                d_data[g1 * 4usize + 3usize] = d21i;
                p_meta[g1 * 2usize] = 3u32;
                if comptime!(is_herm) {
                    if det_r < F::new(0.0_f32) {
                        s_ctrl[3] += 1u32;
                        s_ctrl[4] += 1u32;
                    } else if det_r > F::new(0.0_f32) {
                        if d11r + d22r > F::new(0.0_f32) {
                            s_ctrl[3] += 2u32;
                        } else {
                            s_ctrl[4] += 2u32;
                        }
                    } else if d11r + d22r > F::new(0.0_f32) {
                        s_ctrl[3] += 1u32;
                        s_ctrl[5] += 1u32;
                    } else if d11r + d22r < F::new(0.0_f32) {
                        s_ctrl[4] += 1u32;
                        s_ctrl[5] += 1u32;
                    } else {
                        s_ctrl[5] += 2u32;
                    }
                }
            }

            let rem = k_s - (j + 2usize);
            let mut r = j + 2usize + tid;
            while r < k_s {
                let p0 = val_off + r + j * nrows;
                let p1 = val_off + r + (j + 1usize) * nrows;
                let w0r = l_re[p0];
                let w0i = l_im[p0];
                let w1r = l_re[p1];
                let w1i = l_im[p1];
                let n0r = (w0r * d22r - w0i * d22i) - (w1r * d21r - w1i * d21i);
                let n0i = (w0r * d22i + w0i * d22r) - (w1r * d21i + w1i * d21r);
                let n1r = (w1r * d11r - w1i * d11i) - (w0r * d12r - w0i * d12i);
                let n1i = (w1r * d11i + w1i * d11r) - (w0r * d12i + w0i * d12r);
                let l0r = n0r * inv_det_r - n0i * inv_det_i;
                let l0i = n0r * inv_det_i + n0i * inv_det_r;
                let l1r = n1r * inv_det_r - n1i * inv_det_i;
                let l1i = n1r * inv_det_i + n1i * inv_det_r;
                l_re[p0] = l0r;
                l_im[p0] = l0i;
                l_re[p1] = l1r;
                l_im[p1] = l1i;
                if rem <= 256usize {
                    let loc = r - (j + 2usize);
                    s_l0_re[loc] = l0r;
                    s_l0_im[loc] = l0i;
                    s_l1_re[loc] = l1r;
                    s_l1_im[loc] = l1i;
                }
                r += nthreads;
            }
            sync_cube();
            if tid == 0 {
                l_re[val_off + j + j * nrows] = F::new(1.0_f32);
                l_im[val_off + j + j * nrows] = F::new(0.0_f32);
                l_re[val_off + (j + 1usize) + j * nrows] = F::new(0.0_f32);
                l_im[val_off + (j + 1usize) + j * nrows] = F::new(0.0_f32);
                l_re[val_off + (j + 1usize) + (j + 1usize) * nrows] = F::new(1.0_f32);
                l_im[val_off + (j + 1usize) + (j + 1usize) * nrows] = F::new(0.0_f32);
            }

            // Coalesced 1-warp-per-column lower-triangle rank-2 update:
            // v = D * L^*[gc, j..j+2], then A[gr, gc] -= L[gr, j]*v0 + L[gr, j+1]*v1.
            if rem <= 256usize {
                let mut gc = j + 2usize + warp;
                while gc < k_s {
                    let cc = gc - (j + 2usize);
                    let lc0r = s_l0_re[cc];
                    let mut lc0i = s_l0_im[cc];
                    let lc1r = s_l1_re[cc];
                    let mut lc1i = s_l1_im[cc];
                    if comptime!(is_herm) {
                        lc0i = -lc0i;
                        lc1i = -lc1i;
                    }
                    let v0r = (d11r * lc0r - d11i * lc0i) + (d12r * lc1r - d12i * lc1i);
                    let v0i = (d11r * lc0i + d11i * lc0r) + (d12r * lc1i + d12i * lc1r);
                    let v1r = (d21r * lc0r - d21i * lc0i) + (d22r * lc1r - d22i * lc1i);
                    let v1i = (d21r * lc0i + d21i * lc0r) + (d22r * lc1i + d22i * lc1r);
                    let col_off = val_off + gc * nrows;
                    let mut gr = gc + lane;
                    while gr < k_s {
                        let rr = gr - (j + 2usize);
                        let l0r = s_l0_re[rr];
                        let l0i = s_l0_im[rr];
                        let l1r = s_l1_re[rr];
                        let l1i = s_l1_im[rr];
                        let dst = col_off + gr;
                        l_re[dst] = l_re[dst] - ((l0r * v0r - l0i * v0i) + (l1r * v1r - l1i * v1i));
                        if comptime!(is_herm) && gr == gc {
                            l_im[dst] = F::new(0.0_f32);
                        } else {
                            l_im[dst] =
                                l_im[dst] - ((l0r * v0i + l0i * v0r) + (l1r * v1i + l1i * v1r));
                        }
                        gr += 32usize;
                    }
                    gc += 8usize;
                }
            } else {
                let col_j0 = val_off + j * nrows;
                let col_j1 = val_off + (j + 1usize) * nrows;
                let mut gc = j + 2usize + warp;
                while gc < k_s {
                    let lc0r = l_re[col_j0 + gc];
                    let mut lc0i = l_im[col_j0 + gc];
                    let lc1r = l_re[col_j1 + gc];
                    let mut lc1i = l_im[col_j1 + gc];
                    if comptime!(is_herm) {
                        lc0i = -lc0i;
                        lc1i = -lc1i;
                    }
                    let v0r = (d11r * lc0r - d11i * lc0i) + (d12r * lc1r - d12i * lc1i);
                    let v0i = (d11r * lc0i + d11i * lc0r) + (d12r * lc1i + d12i * lc1r);
                    let v1r = (d21r * lc0r - d21i * lc0i) + (d22r * lc1r - d22i * lc1i);
                    let v1i = (d21r * lc0i + d21i * lc0r) + (d22r * lc1i + d22i * lc1r);
                    let col_off = val_off + gc * nrows;
                    let mut gr = gc + lane;
                    while gr < k_s {
                        let l0r = l_re[col_j0 + gr];
                        let l0i = l_im[col_j0 + gr];
                        let l1r = l_re[col_j1 + gr];
                        let l1i = l_im[col_j1 + gr];
                        let dst = col_off + gr;
                        l_re[dst] = l_re[dst] - ((l0r * v0r - l0i * v0i) + (l1r * v1r - l1i * v1i));
                        if comptime!(is_herm) && gr == gc {
                            l_im[dst] = F::new(0.0_f32);
                        } else {
                            l_im[dst] =
                                l_im[dst] - ((l0r * v0i + l0i * v0r) + (l1r * v1i + l1i * v1r));
                        }
                        gr += 32usize;
                    }
                    gc += 8usize;
                }
            }
            sync_cube();
            j += 2usize;
        }
    }

    if tid == 0 {
        if comptime!(is_herm) {
            if s_ctrl[3] > 0u32 {
                inertia[0].fetch_add(s_ctrl[3]);
            }
            if s_ctrl[4] > 0u32 {
                inertia[1].fetch_add(s_ctrl[4]);
            }
        }
        if s_ctrl[5] > 0u32 {
            inertia[2].fetch_add(s_ctrl[5]);
        }
    }
}

/// Permute columns of off-diagonal panel `F_21` (`m_off x k_s`) by intra-supernode `local_perm`
/// into scratch matrix `W` (`m_off x k_s`, stride `m_off`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zldlt_perm_f21_to_w_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    w_re: &mut [F],
    w_im: &mut [F],
    p_meta: &[u32],
    val_off_u32: u32,
    nrows_u32: u32,
    k_s_u32: u32,
    m_off_u32: u32,
    col_start_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let m_off = m_off_u32 as usize;
    let k_s = k_s_u32 as usize;
    if tid < m_off * k_s {
        let r = tid % m_off;
        let c = tid / m_off;
        let src_c = p_meta[(col_start_u32 as usize + c) * 2usize + 1usize] as usize;
        let s_idx = val_off_u32 as usize + k_s + r + src_c * (nrows_u32 as usize);
        let d_idx = r + c * m_off;
        w_re[d_idx] = l_re[s_idx];
        w_im[d_idx] = l_im[s_idx];
    }
}

/// Compute `L_21 = W * D^{-1}` (writing into `l_re/l_im` while keeping `W` intact for BLAS-3
/// Schur complement `CB += W * L_21^*`, zeroing `W` on any singular `d_type == 0` column).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zldlt_scale_w_to_l_kernel<F: Float>(
    w_re: &mut [F],
    w_im: &mut [F],
    l_re: &mut [F],
    l_im: &mut [F],
    d_data: &[F],
    p_meta: &[u32],
    val_off_u32: u32,
    nrows_u32: u32,
    k_s_u32: u32,
    m_off_u32: u32,
    col_start_u32: u32,
    #[comptime] is_herm: bool,
) {
    let tid = ABSOLUTE_POS;
    let m_off = m_off_u32 as usize;
    let k_s = k_s_u32 as usize;
    if tid < m_off * k_s {
        let r = tid % m_off;
        let c = tid / m_off;
        let gcol = col_start_u32 as usize + c;
        let dt = p_meta[gcol * 2usize];
        let nrows = nrows_u32 as usize;
        let l_base = val_off_u32 as usize + k_s + r;
        if dt == 1u32 {
            let dr = d_data[gcol * 4usize];
            let di = d_data[gcol * 4usize + 1usize];
            let inv_r = if comptime!(is_herm) {
                F::new(1.0_f32) / dr
            } else {
                zinv_re::<F>(dr, di)
            };
            let inv_i = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                zinv_im::<F>(dr, di)
            };
            let wr = w_re[r + c * m_off];
            let wi = w_im[r + c * m_off];
            l_re[l_base + c * nrows] = wr * inv_r - wi * inv_i;
            l_im[l_base + c * nrows] = wr * inv_i + wi * inv_r;
        } else if dt == 2u32 {
            let d11r = d_data[gcol * 4usize];
            let d11i = d_data[gcol * 4usize + 1usize];
            let d21r = d_data[gcol * 4usize + 2usize];
            let d21i = d_data[gcol * 4usize + 3usize];
            let d12r = d21r;
            let d12i = if comptime!(is_herm) { -d21i } else { d21i };
            let g1 = gcol + 1usize;
            let d22r = d_data[g1 * 4usize];
            let d22i = d_data[g1 * 4usize + 1usize];
            let det_r = if comptime!(is_herm) {
                d11r * d22r - (d21r * d21r + d21i * d21i)
            } else {
                (d11r * d22r - d11i * d22i) - (d21r * d21r - d21i * d21i)
            };
            let det_i = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                (d11r * d22i + d11i * d22r) - F::new(2.0_f32) * d21r * d21i
            };
            let inv_det_r = if comptime!(is_herm) {
                F::new(1.0_f32) / det_r
            } else {
                zinv_re::<F>(det_r, det_i)
            };
            let inv_det_i = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                zinv_im::<F>(det_r, det_i)
            };
            let w0r = w_re[r + c * m_off];
            let w0i = w_im[r + c * m_off];
            let w1r = w_re[r + (c + 1usize) * m_off];
            let w1i = w_im[r + (c + 1usize) * m_off];
            let n0r = (w0r * d22r - w0i * d22i) - (w1r * d21r - w1i * d21i);
            let n0i = (w0r * d22i + w0i * d22r) - (w1r * d21i + w1i * d21r);
            let n1r = (w1r * d11r - w1i * d11i) - (w0r * d12r - w0i * d12i);
            let n1i = (w1r * d11i + w1i * d11r) - (w0r * d12i + w0i * d12r);
            l_re[l_base + c * nrows] = n0r * inv_det_r - n0i * inv_det_i;
            l_im[l_base + c * nrows] = n0r * inv_det_i + n0i * inv_det_r;
            l_re[l_base + (c + 1usize) * nrows] = n1r * inv_det_r - n1i * inv_det_i;
            l_im[l_base + (c + 1usize) * nrows] = n1r * inv_det_i + n1i * inv_det_r;
        } else if dt == 0u32 {
            l_re[l_base + c * nrows] = F::new(0.0_f32);
            l_im[l_base + c * nrows] = F::new(0.0_f32);
            w_re[r + c * m_off] = F::new(0.0_f32);
            w_im[r + c * m_off] = F::new(0.0_f32);
        }
    }
}

/// Batched small-supernode LDLT forward solve (`k_s <= 256`, 8 storage buffers,
/// grid `(num_small, nrhs, 1)`): applies intra-supernode $P_s$, solves unit-lower $L_{11}$,
/// stores $P_s$-ordered $y_s$, and writes `fwd_work = L_21 * y_s`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zldlt_fwd_snode_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    y_re: &mut [F],
    y_im: &mut [F],
    fw_re: &mut [F],
    fw_im: &mut [F],
    p_meta: &[u32],
    snode_plan: &[u32],
    ids_off_u32: u32,
    n_u32: u32,
    work_ld_u32: u32,
) {
    let s = snode_plan[ids_off_u32 as usize + CUBE_POS_X as usize] as usize;
    let rhs = CUBE_POS_Y as usize;
    let m = s * 8usize;
    let col_start = snode_plan[m] as usize;
    let k_s = snode_plan[m + 1usize] as usize;
    let nrows = snode_plan[m + 2usize] as usize;
    let val_off = snode_plan[m + 3usize] as usize;
    let fwd_off = snode_plan[m + 7usize] as usize;
    let m_off = nrows - k_s;

    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let y_base = col_start + rhs * (n_u32 as usize);

    let mut sy_re = Shared::<[F]>::new_slice(SMALL_SOLVE_K);
    let mut sy_im = Shared::<[F]>::new_slice(SMALL_SOLVE_K);

    // Gather y with intra-supernode permutation P_s.
    if tid < k_s {
        let lp = p_meta[(col_start + tid) * 2usize + 1usize] as usize;
        sy_re[tid] = y_re[y_base + lp];
        sy_im[tid] = y_im[y_base + lp];
    }
    sync_cube();

    // Unit-lower forward substitution L_11 * sy = sy.
    let mut c = 0usize;
    while c < k_s {
        let xcr = sy_re[c];
        let xci = sy_im[c];
        let r = c + 1usize + tid;
        if r < k_s {
            let g = val_off + r + c * nrows;
            let lr = l_re[g];
            let li = l_im[g];
            sy_re[r] = sy_re[r] - (lr * xcr - li * xci);
            sy_im[r] = sy_im[r] - (lr * xci + li * xcr);
        }
        sync_cube();
        c += 1usize;
    }

    if tid < k_s {
        y_re[y_base + tid] = sy_re[tid];
        y_im[y_base + tid] = sy_im[tid];
    }

    if m_off > 0usize {
        let fw_base = fwd_off + rhs * (work_ld_u32 as usize);
        let mut r = tid;
        while r < m_off {
            let mut acc_r = F::new(0.0_f32);
            let mut acc_i = F::new(0.0_f32);
            let mut p = 0usize;
            while p < k_s {
                let g = val_off + k_s + r + p * nrows;
                let lr = l_re[g];
                let li = l_im[g];
                let xr = sy_re[p];
                let xi = sy_im[p];
                acc_r += lr * xr - li * xi;
                acc_i += lr * xi + li * xr;
                p += 1usize;
            }
            fw_re[fw_base + r] = acc_r;
            fw_im[fw_base + r] = acc_i;
            r += stride;
        }
    }
}

/// Single-launch GPU block-diagonal solve $D w = y$ across all `n * nrhs` entries
/// (handles 1x1, 2x2 Hermitian/Symmetric, and 0 blocks).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zldlt_diag_solve_kernel<F: Float>(
    d_data: &[F],
    p_meta: &[u32],
    y_re: &mut [F],
    y_im: &mut [F],
    n_u32: u32,
    nrhs_u32: u32,
    #[comptime] is_herm: bool,
) {
    let tid = ABSOLUTE_POS;
    let n = n_u32 as usize;
    if tid < n * (nrhs_u32 as usize) {
        let c = tid % n;
        let rhs = tid / n;
        let dt = p_meta[c * 2usize];
        let base = rhs * n;
        if dt == 1u32 {
            let dr = d_data[c * 4usize];
            let di = d_data[c * 4usize + 1usize];
            let inv_r = if comptime!(is_herm) {
                F::new(1.0_f32) / dr
            } else {
                zinv_re::<F>(dr, di)
            };
            let inv_i = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                zinv_im::<F>(dr, di)
            };
            let yr = y_re[base + c];
            let yi = y_im[base + c];
            y_re[base + c] = yr * inv_r - yi * inv_i;
            y_im[base + c] = yr * inv_i + yi * inv_r;
        } else if dt == 2u32 {
            let d11r = d_data[c * 4usize];
            let d11i = d_data[c * 4usize + 1usize];
            let d21r = d_data[c * 4usize + 2usize];
            let d21i = d_data[c * 4usize + 3usize];
            let d12r = d21r;
            let d12i = if comptime!(is_herm) { -d21i } else { d21i };
            let c1 = c + 1usize;
            let d22r = d_data[c1 * 4usize];
            let d22i = d_data[c1 * 4usize + 1usize];
            let det_r = if comptime!(is_herm) {
                d11r * d22r - (d21r * d21r + d21i * d21i)
            } else {
                (d11r * d22r - d11i * d22i) - (d21r * d21r - d21i * d21i)
            };
            let det_i = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                (d11r * d22i + d11i * d22r) - F::new(2.0_f32) * d21r * d21i
            };
            let inv_det_r = if comptime!(is_herm) {
                F::new(1.0_f32) / det_r
            } else {
                zinv_re::<F>(det_r, det_i)
            };
            let inv_det_i = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                zinv_im::<F>(det_r, det_i)
            };
            let y0r = y_re[base + c];
            let y0i = y_im[base + c];
            let y1r = y_re[base + c1];
            let y1i = y_im[base + c1];
            // [x0; x1] = D^{-1} [y0; y1]
            let n0r = (d22r * y0r - d22i * y0i) - (d12r * y1r - d12i * y1i);
            let n0i = (d22r * y0i + d22i * y0r) - (d12r * y1i + d12i * y1r);
            let n1r = (d11r * y1r - d11i * y1i) - (d21r * y0r - d21i * y0i);
            let n1i = (d11r * y1i + d11i * y1r) - (d21r * y0i + d21i * y0r);
            y_re[base + c] = n0r * inv_det_r - n0i * inv_det_i;
            y_im[base + c] = n0r * inv_det_i + n0i * inv_det_r;
            y_re[base + c1] = n1r * inv_det_r - n1i * inv_det_i;
            y_im[base + c1] = n1r * inv_det_i + n1i * inv_det_r;
        } else if dt == 0u32 {
            y_re[base + c] = F::new(0.0_f32);
            y_im[base + c] = F::new(0.0_f32);
        }
    }
}

/// Batched small-supernode LDLT backward solve (`k_s <= 256`, 7 storage buffers,
/// grid `(num_small, nrhs, 1)`): subtracts $L_{21}^* y_{\text{off}}$, solves unit-upper
/// $L_{11}^* z_s = y_s$, and scatters $P_s^T z_s$ back into AMD-ordered `y`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zldlt_bwd_snode_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    snode_rows: &[u32],
    y_re: &mut [F],
    y_im: &mut [F],
    p_meta: &[u32],
    snode_plan: &[u32],
    ids_off_u32: u32,
    n_u32: u32,
    #[comptime] is_herm: bool,
) {
    let s = snode_plan[ids_off_u32 as usize + CUBE_POS_X as usize] as usize;
    let rhs = CUBE_POS_Y as usize;
    let m = s * 8usize;
    let col_start = snode_plan[m] as usize;
    let k_s = snode_plan[m + 1usize] as usize;
    let nrows = snode_plan[m + 2usize] as usize;
    let val_off = snode_plan[m + 3usize] as usize;
    let row_off = snode_plan[m + 5usize] as usize;
    let m_off = nrows - k_s;

    let tid = UNIT_POS_X as usize;
    let y_col_off = rhs * (n_u32 as usize);
    let y_base = col_start + y_col_off;

    let mut sy_re = Shared::<[F]>::new_slice(SMALL_SOLVE_K);
    let mut sy_im = Shared::<[F]>::new_slice(SMALL_SOLVE_K);
    let mut s_re = Shared::<[F]>::new_slice(256usize);
    let mut s_im = Shared::<[F]>::new_slice(256usize);

    let mut acc_r = F::new(0.0_f32);
    let mut acc_i = F::new(0.0_f32);
    if k_s <= 64usize {
        let c_idx = tid >> 2usize;
        let lane = tid & 3usize;
        if c_idx < k_s && m_off > 0usize {
            let l_col = val_off + k_s + c_idx * nrows;
            let mut r = lane;
            while r < m_off {
                let glob_r = snode_rows[row_off + k_s + r] as usize;
                let yr = y_re[y_col_off + glob_r];
                let yi = y_im[y_col_off + glob_r];
                let lr = l_re[l_col + r];
                let mut li = l_im[l_col + r];
                if comptime!(is_herm) {
                    li = -li;
                }
                acc_r += lr * yr - li * yi;
                acc_i += lr * yi + li * yr;
                r += 4usize;
            }
        }
        s_re[tid] = acc_r;
        s_im[tid] = acc_i;
    } else if tid < k_s {
        if m_off > 0usize {
            let l_col = val_off + k_s + tid * nrows;
            let mut r = 0usize;
            while r < m_off {
                let glob_r = snode_rows[row_off + k_s + r] as usize;
                let yr = y_re[y_col_off + glob_r];
                let yi = y_im[y_col_off + glob_r];
                let lr = l_re[l_col + r];
                let mut li = l_im[l_col + r];
                if comptime!(is_herm) {
                    li = -li;
                }
                acc_r += lr * yr - li * yi;
                acc_i += lr * yi + li * yr;
                r += 1usize;
            }
        }
        sy_re[tid] = y_re[y_base + tid] - acc_r;
        sy_im[tid] = y_im[y_base + tid] - acc_i;
    }
    sync_cube();

    if k_s <= 64usize && tid < k_s {
        let b = tid * 4usize;
        let sub_r = s_re[b] + s_re[b + 1usize] + s_re[b + 2usize] + s_re[b + 3usize];
        let sub_i = s_im[b] + s_im[b + 1usize] + s_im[b + 2usize] + s_im[b + 3usize];
        sy_re[tid] = y_re[y_base + tid] - sub_r;
        sy_im[tid] = y_im[y_base + tid] - sub_i;
    }
    sync_cube();

    // Unit-upper backward substitution L_11^* * z = sy.
    let mut step = 0usize;
    while step < k_s {
        let col = k_s - 1usize - step;
        let xcr = sy_re[col];
        let xci = sy_im[col];
        if tid < col {
            let g = val_off + col + tid * nrows;
            let lr = l_re[g];
            let mut li = l_im[g];
            if comptime!(is_herm) {
                li = -li;
            }
            sy_re[tid] = sy_re[tid] - (lr * xcr - li * xci);
            sy_im[tid] = sy_im[tid] - (lr * xci + li * xcr);
        }
        sync_cube();
        step += 1usize;
    }

    // Scatter-unpermute P_s^T z back to AMD-ordered y.
    if tid < k_s {
        let lp = p_meta[(col_start + tid) * 2usize + 1usize] as usize;
        y_re[y_base + lp] = sy_re[tid];
        y_im[y_base + lp] = sy_im[tid];
    }
}

/// Apply intra-supernode permutation $P_s$ (`inverse == false`) or $P_s^T$ (`inverse == true`)
/// between `y[col_start..col_start+k_s, :]` and `tmp[0..k_s, :]` for large supernodes (`k_s > 256`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zldlt_perm_y_block_kernel<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
    p_meta: &[u32],
    col_start_u32: u32,
    k_s_u32: u32,
    nrhs_u32: u32,
    src_off_u32: u32,
    src_ld_u32: u32,
    dst_off_u32: u32,
    dst_ld_u32: u32,
    #[comptime] inverse: bool,
) {
    let tid = ABSOLUTE_POS;
    let k_s = k_s_u32 as usize;
    if tid < k_s * (nrhs_u32 as usize) {
        let i = tid % k_s;
        let rhs = tid / k_s;
        let lp = p_meta[(col_start_u32 as usize + i) * 2usize + 1usize] as usize;
        let s_col = src_off_u32 as usize + rhs * (src_ld_u32 as usize);
        let d_col = dst_off_u32 as usize + rhs * (dst_ld_u32 as usize);
        if comptime!(inverse) {
            dst_re[d_col + lp] = src_re[s_col + i];
            dst_im[d_col + lp] = src_im[s_col + i];
        } else {
            dst_re[d_col + i] = src_re[s_col + lp];
            dst_im[d_col + i] = src_im[s_col + lp];
        }
    }
}

#[cube(launch_unchecked)]
fn zldlt_copy_block_kernel<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
    k_s_u32: u32,
    nrhs_u32: u32,
    src_off_u32: u32,
    src_ld_u32: u32,
    dst_off_u32: u32,
    dst_ld_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let k_s = k_s_u32 as usize;
    if tid < k_s * (nrhs_u32 as usize) {
        let i = tid % k_s;
        let rhs = tid / k_s;
        let s_idx = src_off_u32 as usize + i + rhs * (src_ld_u32 as usize);
        let d_idx = dst_off_u32 as usize + i + rhs * (dst_ld_u32 as usize);
        dst_re[d_idx] = src_re[s_idx];
        dst_im[d_idx] = src_im[s_idx];
    }
}

struct LdltLevelPlan {
    small_factor_off: usize,
    small_factor_len: usize,
    large_diag_off: usize,
    large_diag_len: usize,
    large_offdiag: Vec<usize>,
    small_solve_off: usize,
    small_solve_len: usize,
    large_solve: Vec<usize>,
}

struct LdltGpuState<F: Float> {
    l_re: DeviceVec<F>,
    l_im: DeviceVec<F>,
    cb_re: DeviceVec<F>,
    cb_im: DeviceVec<F>,
    w_re: DeviceVec<F>,
    w_im: DeviceVec<F>,
    d_data: DeviceVec<F>,
    p_meta: DeviceVec<u32>,
    inertia_dev: DeviceVec<u32>,

    snode_plan_dev: DeviceVec<u32>,
    snode_rows_dev: DeviceVec<u32>,
    rel_maps_dev: DeviceVec<u32>,
    perm_dev: DeviceVec<u32>,
    a_to_l_src_dev: DeviceVec<u32>,
    a_to_l_dst_dev: DeviceVec<u32>,
    a_to_l_conj_dev: DeviceVec<u32>,
    level_gathers_dev: Vec<GatherTriple>,
    level_zero_cb_dev: Vec<(DeviceVec<u32>, usize)>,
    level_extend_dev: LevelExtendBatches,
    level_plans: Vec<LdltLevelPlan>,

    // Preallocated single-RHS solve scratch (zero allocations during solve()).
    solve_y_re: DeviceVec<F>,
    solve_y_im: DeviceVec<F>,
    solve_fw_re: DeviceVec<F>,
    solve_fw_im: DeviceVec<F>,
}

impl<F: Float + CubeElement + num_traits::Float> LdltGpuState<F> {
    fn new(client: &Client, symbolic: &SymbolicCholesky) -> Self {
        let n = symbolic.n;
        let l_len = symbolic.l_total_elems.max(1);
        let cb_len = symbolic.cb_workspace_elems.max(1);
        let max_large_w = symbolic
            .snodes
            .iter()
            .filter(|m| {
                m.nrows > m.ncols
                    && (m.ncols > SMALL_LDLT_FACTOR_K || m.nrows - m.ncols > SMALL_LDLT_FACTOR_MOFF)
            })
            .map(|m| (m.nrows - m.ncols) * m.ncols)
            .max()
            .unwrap_or(1)
            .max(1);

        let l_re = DeviceVec::<F>::zeros(client, l_len);
        let l_im = DeviceVec::<F>::zeros(client, l_len);
        let cb_re = DeviceVec::<F>::zeros(client, cb_len);
        let cb_im = DeviceVec::<F>::zeros(client, cb_len);
        let w_re = DeviceVec::<F>::zeros(client, max_large_w);
        let w_im = DeviceVec::<F>::zeros(client, max_large_w);
        let d_data = DeviceVec::<F>::zeros(client, (n * 4).max(4));
        let p_meta = DeviceVec::<u32>::zeros(client, (n * 2).max(2));
        let inertia_dev = DeviceVec::<u32>::from_slice(client, &[0u32, 0u32, 0u32]);

        // Pack snode_meta + all level batch IDs into one flat snode_plan buffer.
        let mut snode_plan = Vec::with_capacity(symbolic.snodes.len() * CHOL_META_STRIDE + 64);
        for m in &symbolic.snodes {
            snode_plan.push(m.col_start as u32);
            snode_plan.push(m.ncols as u32);
            snode_plan.push(m.nrows as u32);
            snode_plan.push(m.val_offset as u32);
            snode_plan.push(m.cb_offset as u32);
            snode_plan.push(m.row_offset as u32);
            snode_plan.push(m.rel_map_offset as u32);
            snode_plan.push(m.fwd_work_offset as u32);
        }

        let num_levels = symbolic.level_snodes.len();
        let mut level_zero_cb_dev = Vec::with_capacity(num_levels);
        let mut level_extend_dev = Vec::with_capacity(num_levels);
        let mut level_plans = Vec::with_capacity(num_levels);

        for (lvl, snodes_in_lvl) in symbolic.level_snodes.iter().enumerate() {
            let mut zcb = Vec::new();
            let mut sf = Vec::new();
            let mut ld = Vec::new();
            let mut lo = Vec::new();
            let mut ss = Vec::new();
            let mut ls = Vec::new();
            for &s in snodes_in_lvl {
                let meta = &symbolic.snodes[s];
                if meta.nrows > meta.ncols {
                    zcb.push(s as u32);
                }
                if meta.ncols <= SMALL_LDLT_FACTOR_K
                    && meta.nrows - meta.ncols <= SMALL_LDLT_FACTOR_MOFF
                {
                    sf.push(s as u32);
                } else {
                    ld.push(s as u32);
                    if meta.nrows > meta.ncols {
                        lo.push(s);
                    }
                }
                if meta.ncols <= SMALL_SOLVE_K {
                    ss.push(s as u32);
                } else {
                    ls.push(s);
                }
            }
            let zcb_n = zcb.len();
            level_zero_cb_dev.push((DeviceVec::from_slice(client, &zcb), zcb_n));

            let small_factor_off = snode_plan.len();
            let small_factor_len = sf.len();
            snode_plan.extend_from_slice(&sf);

            let large_diag_off = snode_plan.len();
            let large_diag_len = ld.len();
            snode_plan.extend_from_slice(&ld);

            let small_solve_off = snode_plan.len();
            let small_solve_len = ss.len();
            snode_plan.extend_from_slice(&ss);

            level_plans.push(LdltLevelPlan {
                small_factor_off,
                small_factor_len,
                large_diag_off,
                large_diag_len,
                large_offdiag: lo,
                small_solve_off,
                small_solve_len,
                large_solve: ls,
            });

            let mut ext_batches = Vec::new();
            for batch in &symbolic.level_extend_batches[lvl] {
                let mut cs = Vec::new();
                let mut ps = Vec::new();
                for (&c_u32, &p_u32) in batch.children.iter().zip(batch.parents.iter()) {
                    let c_meta = &symbolic.snodes[c_u32 as usize];
                    if c_meta.nrows > c_meta.ncols {
                        cs.push(c_u32);
                        ps.push(p_u32);
                    }
                }
                let cnt = cs.len();
                if cnt > 0 {
                    ext_batches.push((
                        DeviceVec::from_slice(client, &cs),
                        DeviceVec::from_slice(client, &ps),
                        cnt,
                    ));
                }
            }
            level_extend_dev.push(ext_batches);
        }

        if snode_plan.is_empty() {
            snode_plan.push(0);
        }
        let snode_plan_dev = DeviceVec::from_slice(client, &snode_plan);

        let perm_u32: Vec<u32> = symbolic.perm.iter().map(|&p| p as u32).collect();
        let snode_rows_dev = DeviceVec::from_slice(client, &symbolic.snode_rows_flat);
        let rel_maps_dev = DeviceVec::from_slice(client, &symbolic.child_rel_maps_flat);
        let perm_dev = DeviceVec::from_slice(client, &perm_u32);
        let a_to_l_src_dev = DeviceVec::from_slice(client, &symbolic.a_to_l_src);
        let a_to_l_dst_dev = DeviceVec::from_slice(client, &symbolic.a_to_l_dst);
        let a_to_l_conj_dev = DeviceVec::from_slice(client, &symbolic.a_to_l_conj);
        let level_gathers_dev = symbolic
            .level_fwd_gathers
            .iter()
            .map(|g| {
                (
                    DeviceVec::from_slice(client, &g.target_rows),
                    DeviceVec::from_slice(client, &g.row_ptr),
                    DeviceVec::from_slice(client, &g.src_indices),
                )
            })
            .collect();

        let n_len = n.max(1);
        let fw_len = symbolic.max_fwd_work_len.max(1);
        let solve_y_re = DeviceVec::<F>::zeros(client, n_len);
        let solve_y_im = DeviceVec::<F>::zeros(client, n_len);
        let solve_fw_re = DeviceVec::<F>::zeros(client, fw_len);
        let solve_fw_im = DeviceVec::<F>::zeros(client, fw_len);

        Self {
            l_re,
            l_im,
            cb_re,
            cb_im,
            w_re,
            w_im,
            d_data,
            p_meta,
            inertia_dev,
            snode_plan_dev,
            snode_rows_dev,
            rel_maps_dev,
            perm_dev,
            a_to_l_src_dev,
            a_to_l_dst_dev,
            a_to_l_conj_dev,
            level_gathers_dev,
            level_zero_cb_dev,
            level_extend_dev,
            level_plans,
            solve_y_re,
            solve_y_im,
            solve_fw_re,
            solve_fw_im,
        }
    }
}

/// GPU-resident supernodal multifrontal complex sparse `L D L*` solver with Bunch–Kaufman
/// `1 × 1` and `2 × 2` pivoting, supporting both **Hermitian indefinite** and
/// **complex-symmetric** linear systems.
///
/// Controlled by [`ComplexSymmetry`], this solver handles the two fundamental symmetric
/// classes of indefinite complex matrices while reusing [`SymbolicCholesky`] across repeated
/// numeric factorizations:
///
/// - **[`ComplexSymmetry::Hermitian`] (`A = Aᴴ`, factorization `P A Pᵀ = L D Lᴴ`)**:
///   for Hermitian indefinite systems whose eigenvalues are real but of mixed sign, such as
///   shifted quantum/DFT Hamiltonians `(H − σ I)`, Hermitian saddle-point systems, and
///   spectral shift-and-invert solvers. Uses Hermitian `1 × 1` (real diagonal) and `2 × 2`
///   Hermitian pivots and computes the exact Sylvester [`Inertia`] (`positive`, `negative`,
///   `zero` eigenvalue counts) in a single 3-`u32` readback.
/// - **[`ComplexSymmetry::Symmetric`] (`A = Aᵀ ≠ Aᴴ`, factorization `P A Pᵀ = L D Lᵀ`)**:
///   for **non-Hermitian complex-symmetric** systems using the **unconjugated** transpose `Lᵀ`,
///   which arise in frequency-domain Maxwell equations, Helmholtz wave propagation with
///   absorbing boundaries or perfectly matched layers (PML), RF/microwave finite elements,
///   eddy-current electromagnetics, and damped harmonic structural mechanics. Exploits
///   symmetry for half the memory and flops of [`ComplexSparseLu`] without losing accuracy on
///   indefinite complex-symmetric systems.
///
/// # Algorithm & GPU Execution
///
/// Performs bottom-up level-scheduled multifrontal Bunch–Kaufman factorization entirely on the
/// GPU (batched shared-memory kernels for small supernodes `k_s ≤ 16`, `m_off ≤ 48` and
/// blocked GPU BLAS-3 `ztrsm` / `zgemm` for large supernodes) with configurable pivot
/// threshold (`config.pivot_threshold`), zero-pivot tolerance (`config.zero_pivot_tol`), and
/// optional static regularization (`config.static_reg`).
///
/// # References
///
/// - I. S. Duff & J. K. Reid (1983), *The multifrontal solution of indefinite sparse symmetric
///   linear equations*, ACM Trans. Math. Softw. 9(3), 302–325 (MA27).
/// - I. S. Duff (2004), *MA57—A code for the solution of sparse symmetric definite and
///   indefinite systems*, ACM Trans. Math. Softw. 30(2), 118–144 (MA57).
/// - J. W. H. Liu (1992), *The multifrontal method for sparse matrix solution: Theory and
///   practice*, SIAM Review 34(1), 82–109.
/// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
pub struct ComplexSparseLdlt<F: Float> {
    symbolic: SymbolicCholesky,
    symmetry: ComplexSymmetry,
    config: LdltConfig,
    gpu: Option<LdltGpuState<F>>,
    inertia: Option<Inertia>,
    factorized: bool,
    _marker: PhantomData<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexSparseLdlt<F> {
    /// Run symbolic analysis on a square 0-based CSR sparsity pattern `(n, row_ptr, col_ind)`
    /// without touching the GPU (GPU workspaces are lazily allocated on the first
    /// [`factorize`](Self::factorize) call).
    ///
    /// Computes the fill-reducing permutation `P` via `ordering` and builds the supernodal
    /// elimination-tree plan using `config.supernode`.
    ///
    /// # Parameters
    ///
    /// - `n`: matrix dimension (number of rows and columns).
    /// - `row_ptr`: 0-based CSR row pointer array of length `n + 1`.
    /// - `col_ind`: 0-based CSR column index array of length `row_ptr[n]`.
    /// - `symmetry`: [`ComplexSymmetry::Hermitian`] for `P A Pᵀ = L D Lᴴ` or
    ///   [`ComplexSymmetry::Symmetric`] for `P A Pᵀ = L D Lᵀ`.
    /// - `ordering`: fill-reducing permutation strategy (e.g., [`Ordering::Amd`],
    ///   [`Ordering::NestedDissection`], or [`Ordering::Natural`]).
    /// - `config`: [`LdltConfig`] specifying Bunch–Kaufman `pivot_threshold`,
    ///   `zero_pivot_tol`, `static_reg`, and `supernode` amalgamation settings.
    ///
    /// # Returns
    ///
    /// An unfactorized [`ComplexSparseLdlt`] solver ready for [`factorize`](Self::factorize).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `(n, row_ptr, col_ind)` is not a valid CSR pattern.
    /// - [`LibreSparseError::InvalidConfig`] if `ordering` or `config` is invalid.
    ///
    /// # References
    ///
    /// - I. S. Duff & J. K. Reid (1983), *The multifrontal solution of indefinite sparse
    ///   symmetric linear equations*, ACM Trans. Math. Softw. 9(3), 302–325 (MA27).
    /// - I. S. Duff (2004), *MA57*, ACM Trans. Math. Softw. 30(2), 118–144.
    pub fn analyze(
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        symmetry: ComplexSymmetry,
        ordering: Ordering,
        config: LdltConfig,
    ) -> Result<Self> {
        let sym =
            SymbolicCholesky::analyze_with_config(n, row_ptr, col_ind, ordering, config.supernode)?;
        Ok(Self::from_symbolic(sym, symmetry, config))
    }

    /// Run symbolic analysis on a device-resident [`ComplexCsrMatrix`] and eagerly preallocate
    /// all GPU factorization and solve workspaces.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to read the pattern and allocate device buffers.
    /// - `a`: square `n × n` Hermitian or complex-symmetric [`ComplexCsrMatrix`] (full, lower,
    ///   or upper triangle).
    /// - `symmetry`: [`ComplexSymmetry::Hermitian`] (`L D Lᴴ`) or
    ///   [`ComplexSymmetry::Symmetric`] (`L D Lᵀ`).
    /// - `ordering`: fill-reducing ordering strategy (e.g., [`Ordering::Amd`]).
    /// - `config`: [`LdltConfig`] controlling pivoting, regularization, and supernodes.
    ///
    /// # Returns
    ///
    /// An unfactorized [`ComplexSparseLdlt`] solver with preallocated GPU state.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::InvalidConfig`] if symbolic
    ///   analysis fails.
    /// - [`LibreSparseError::DeviceError`] if reading the sparsity pattern from the device fails.
    ///
    /// # References
    ///
    /// - I. S. Duff (2004), *MA57—A code for the solution of sparse symmetric definite and
    ///   indefinite systems*, ACM Trans. Math. Softw. 30(2), 118–144.
    pub fn analyze_csr(
        client: &Client,
        a: &ComplexCsrMatrix<F>,
        symmetry: ComplexSymmetry,
        ordering: Ordering,
        config: LdltConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseLdlt::analyze_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let (rp, ci) = a.pattern_to_host(client)?;
        let mut solver = Self::analyze(a.nrows(), &rp, &ci, symmetry, ordering, config)?;
        solver.gpu = Some(LdltGpuState::new(client, &solver.symbolic));
        Ok(solver)
    }

    /// Construct a [`ComplexSparseLdlt`] solver from a precomputed [`SymbolicCholesky`] plan.
    ///
    /// GPU workspaces are allocated lazily on the first [`factorize`](Self::factorize) call.
    ///
    /// # Parameters
    ///
    /// - `symbolic`: precomputed [`SymbolicCholesky`] elimination-tree and supernode plan.
    /// - `symmetry`: [`ComplexSymmetry::Hermitian`] (`L D Lᴴ`) or
    ///   [`ComplexSymmetry::Symmetric`] (`L D Lᵀ`).
    /// - `config`: [`LdltConfig`] controlling Bunch–Kaufman pivoting and regularization.
    ///
    /// # Returns
    ///
    /// An unfactorized [`ComplexSparseLdlt`] solver.
    pub fn from_symbolic(
        symbolic: SymbolicCholesky,
        symmetry: ComplexSymmetry,
        config: LdltConfig,
    ) -> Self {
        Self {
            symbolic,
            symmetry,
            config,
            gpu: None,
            inertia: None,
            factorized: false,
            _marker: PhantomData,
        }
    }

    /// One-shot symbolic analysis and numeric GPU Bunch–Kaufman factorization (`L D Lᴴ` or
    /// `L D Lᵀ`) of a Hermitian or complex-symmetric [`ComplexCsrMatrix`].
    ///
    /// Equivalent to calling [`analyze_csr`](Self::analyze_csr) followed by
    /// [`factorize`](Self::factorize). For frequency sweeps or shift-and-invert iterations on
    /// a fixed mesh/sparsity pattern, prefer analyzing once and calling
    /// [`factorize`](Self::factorize) repeatedly.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used for allocation and GPU factorization.
    /// - `a`: square `n × n` Hermitian or complex-symmetric [`ComplexCsrMatrix`].
    /// - `symmetry`: [`ComplexSymmetry::Hermitian`] (`L D Lᴴ`) or
    ///   [`ComplexSymmetry::Symmetric`] (`L D Lᵀ`).
    /// - `ordering`: fill-reducing ordering strategy (e.g., [`Ordering::Amd`]).
    /// - `config`: [`LdltConfig`] controlling pivoting, regularization, and supernodes.
    ///
    /// # Returns
    ///
    /// A factorized [`ComplexSparseLdlt`] solver ready for [`solve`](Self::solve) and
    /// [`solve_mat`](Self::solve_mat).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::InvalidConfig`] if symbolic
    ///   analysis fails.
    /// - [`LibreSparseError::DeviceError`] if GPU operations or inertia readback fail.
    ///
    /// # References
    ///
    /// - I. S. Duff & J. K. Reid (1983), *MA27*, ACM Trans. Math. Softw. 9(3), 302–325.
    /// - I. S. Duff (2004), *MA57*, ACM Trans. Math. Softw. 30(2), 118–144.
    pub fn factorize_csr(
        client: &Client,
        a: &ComplexCsrMatrix<F>,
        symmetry: ComplexSymmetry,
        ordering: Ordering,
        config: LdltConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "factorize_csr")?;
        let mut solver = Self::analyze_csr(client, a, symmetry, ordering, config)?;
        solver.factorize(client, a)?;
        Ok(solver)
    }

    /// Return the exact Sylvester matrix [`Inertia`] (`positive`, `negative`, `zero` eigenvalue
    /// counts) computed during the most recent [`ComplexSymmetry::Hermitian`] factorization.
    ///
    /// Useful for eigenvalue-counting / spectrum slicing (`H − σ I`), positive-definiteness
    /// checks, and saddle-point optimality verification.
    ///
    /// # Returns
    ///
    /// `Some(Inertia)` after a successful [`ComplexSymmetry::Hermitian`] factorization, or
    /// `None` before factorization or when `symmetry == ComplexSymmetry::Symmetric` (where
    /// eigenvalues are generally complex and Sylvester inertia is undefined).
    pub fn inertia(&self) -> Option<Inertia> {
        self.inertia
    }

    /// Return the configured [`ComplexSymmetry`] mode ([`ComplexSymmetry::Hermitian`] for
    /// `L D Lᴴ` or [`ComplexSymmetry::Symmetric`] for `L D Lᵀ`).
    ///
    /// # Returns
    ///
    /// The [`ComplexSymmetry`] mode fixed at analysis time.
    pub fn symmetry(&self) -> ComplexSymmetry {
        self.symmetry
    }

    /// Run GPU-resident numeric multifrontal supernodal Bunch–Kaufman factorization
    /// (`P A Pᵀ = L D Lᴴ` for [`ComplexSymmetry::Hermitian`] or `P A Pᵀ = L D Lᵀ` for
    /// [`ComplexSymmetry::Symmetric`]).
    ///
    /// # Algorithm
    ///
    /// 1. Lazily initializes GPU workspaces if constructed via [`analyze`](Self::analyze) or
    ///    [`from_symbolic`](Self::from_symbolic), clears `L` and device inertia counters, and
    ///    scatters `a`'s values into `L` (conjugating reflected upper entries only in
    ///    [`ComplexSymmetry::Hermitian`] mode).
    /// 2. Sweeps bottom-up through elimination-tree levels:
    ///    - Zeroes contribution blocks (`CB`) and executes conflict-free batched child-to-parent
    ///      extend-add kernels.
    ///    - Factors small supernodes (`k_s ≤ 16`, `m_off ≤ 48`) in a single batched
    ///      shared-memory Bunch–Kaufman kernel with `1 × 1` and `2 × 2` symmetric/Hermitian
    ///      pivots, applying `L₂₁` solves and Schur-complement updates into `CB`.
    ///    - Factors large supernodes with GPU Bunch–Kaufman diagonal pivoting, `ztrsm` panel
    ///      solves, and BLAS-3 `zgemm` Schur complements (`L₂₁ D L₂₁ᴴ` or `L₂₁ D L₂₁ᵀ`).
    /// 3. Reads back the 3-`u32` inertia counters in a single host transfer and populates
    ///    [`inertia`](Self::inertia) when in [`ComplexSymmetry::Hermitian`] mode.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU kernels and read back inertia.
    /// - `a`: square `n × n` Hermitian or complex-symmetric [`ComplexCsrMatrix`] matching the
    ///   analyzed sparsity pattern and `nnz`.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success, marking the solver as factorized and ready for
    /// [`solve`](Self::solve) / [`solve_mat`](Self::solve_mat).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() != n` or `a.ncols() != n`.
    /// - [`LibreSparseError::InvalidCsr`] if `a.nnz()` differs from the analyzed `nnz`.
    /// - [`LibreSparseError::DeviceError`] if GPU operations or inertia readback fail.
    ///
    /// # References
    ///
    /// - I. S. Duff & J. K. Reid (1983), *The multifrontal solution of indefinite sparse
    ///   symmetric linear equations*, ACM Trans. Math. Softw. 9(3), 302–325 (MA27).
    /// - I. S. Duff (2004), *MA57—A code for the solution of sparse symmetric definite and
    ///   indefinite systems*, ACM Trans. Math. Softw. 30(2), 118–144 (MA57).
    /// - J. W. H. Liu (1992), *The multifrontal method for sparse matrix solution: Theory and
    ///   practice*, SIAM Review 34(1), 82–109.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn factorize(&mut self, client: &Client, a: &ComplexCsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        let n = self.symbolic.n;
        if a.nrows() != n || a.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseLdlt::factorize",
                expected: n,
                actual: a.nrows(),
            });
        }
        if a.nnz() != self.symbolic.nnz_a {
            return Err(LibreSparseError::InvalidCsr(format!(
                "ComplexSparseLdlt::factorize nnz mismatch: {} != {}",
                a.nnz(),
                self.symbolic.nnz_a
            )));
        }
        let is_herm = self.symmetry == ComplexSymmetry::Hermitian;
        if n == 0 {
            self.inertia = if is_herm {
                Some(Inertia {
                    positive: 0,
                    negative: 0,
                    zero: 0,
                })
            } else {
                None
            };
            self.factorized = true;
            return Ok(());
        }

        let gpu = self
            .gpu
            .get_or_insert_with(|| LdltGpuState::new(client, &self.symbolic));

        // 1. Zero L & inertia counters, then scatter A values into L (conjugating reflected upper
        //    entries only in Hermitian mode).
        gpu.l_re.fill_zero(client);
        gpu.l_im.fill_zero(client);
        gpu.inertia_dev.fill_zero(client);
        let map_len = self.symbolic.a_to_l_src.len();
        if map_len > 0 {
            let (cc, cd) = launch_config_1d(map_len);
            unsafe {
                scatter_complex_a_to_l_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    a.val_re_arg(),
                    a.val_im_arg(),
                    gpu.a_to_l_src_dev.as_arg(),
                    gpu.a_to_l_dst_dev.as_arg(),
                    gpu.a_to_l_conj_dev.as_arg(),
                    gpu.l_re.as_arg(),
                    gpu.l_im.as_arg(),
                    map_len as u32,
                    is_herm,
                );
            }
        }

        let alpha = f64_to_scalar::<F>(self.config.pivot_threshold.clamp(0.001, 0.5));
        let zero_tol = f64_to_scalar::<F>(self.config.zero_pivot_tol.max(0.0));
        let static_reg = f64_to_scalar::<F>(self.config.static_reg.max(0.0));
        let (l_re_buf, l_im_buf) = (
            RawBuf::new(gpu.l_re.handle(), gpu.l_re.len()),
            RawBuf::new(gpu.l_im.handle(), gpu.l_im.len()),
        );
        let (cb_re_buf, cb_im_buf) = (
            RawBuf::new(gpu.cb_re.handle(), gpu.cb_re.len()),
            RawBuf::new(gpu.cb_im.handle(), gpu.cb_im.len()),
        );
        let (w_re_buf, w_im_buf) = (
            RawBuf::new(gpu.w_re.handle(), gpu.w_re.len()),
            RawBuf::new(gpu.w_im.handle(), gpu.w_im.len()),
        );
        let c_one = Complex::<F>::one();
        let star_op = if is_herm {
            ComplexOp::ConjTrans
        } else {
            ComplexOp::Trans
        };

        // 2. Bottom-up level-scheduled multifrontal Bunch-Kaufman factorization.
        for lvl in 0..self.symbolic.level_snodes.len() {
            // 2a. Batched CB zeroing.
            let (ref zcb_dev, zcb_n) = gpu.level_zero_cb_dev[lvl];
            let mut base = 0usize;
            while base < zcb_n {
                let chunk = (zcb_n - base).min(MAX_BATCH_GRID_X);
                unsafe {
                    batched_zero_complex_cb_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(chunk as u32, 1, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        gpu.cb_re.as_arg(),
                        gpu.cb_im.as_arg(),
                        gpu.snode_plan_dev.as_arg(),
                        zcb_dev.as_arg(),
                        base as u32,
                        CHOL_META_STRIDE,
                        4usize,
                    );
                }
                base += chunk;
            }

            // 2b. Batched conflict-free extend-add of child contribution blocks.
            for &(ref cs_dev, ref ps_dev, cnt) in &gpu.level_extend_dev[lvl] {
                let mut eb = 0usize;
                while eb < cnt {
                    let chunk = (cnt - eb).min(MAX_BATCH_GRID_X);
                    unsafe {
                        batched_extend_add_hermitian_cb_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(chunk as u32, 1, 1),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            gpu.cb_re.as_arg(),
                            gpu.cb_im.as_arg(),
                            gpu.l_re.as_arg(),
                            gpu.l_im.as_arg(),
                            gpu.rel_maps_dev.as_arg(),
                            gpu.snode_plan_dev.as_arg(),
                            cs_dev.as_arg(),
                            ps_dev.as_arg(),
                            eb as u32,
                            is_herm,
                        );
                    }
                    eb += chunk;
                }
            }

            let plan = &gpu.level_plans[lvl];

            // 2c. Batched small-supernode fused BK + L_21 + CB (k_s <= 16): 1 launch/level.
            if plan.small_factor_len > 0 {
                let mut sb = 0usize;
                while sb < plan.small_factor_len {
                    let chunk = (plan.small_factor_len - sb).min(MAX_BATCH_GRID_X);
                    unsafe {
                        batched_zldlt_small_snode_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(chunk as u32, 1, 1),
                            CubeDim::new_1d(32),
                            gpu.l_re.as_arg(),
                            gpu.l_im.as_arg(),
                            gpu.cb_re.as_arg(),
                            gpu.cb_im.as_arg(),
                            gpu.d_data.as_arg(),
                            gpu.p_meta.as_arg(),
                            gpu.inertia_dev.as_arg(),
                            gpu.snode_plan_dev.as_arg(),
                            (plan.small_factor_off + sb) as u32,
                            InputScalar::new(alpha, F::elem_type_native()),
                            InputScalar::new(zero_tol, F::elem_type_native()),
                            InputScalar::new(static_reg, F::elem_type_native()),
                            is_herm,
                        );
                    }
                    sb += chunk;
                }
            }

            // 2d. Batched large-supernode diagonal BK (k_s > 16): 1 launch/level.
            if plan.large_diag_len > 0 {
                let mut lb = 0usize;
                while lb < plan.large_diag_len {
                    let chunk = (plan.large_diag_len - lb).min(MAX_BATCH_GRID_X);
                    unsafe {
                        batched_zldlt_large_diag_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(chunk as u32, 1, 1),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            gpu.l_re.as_arg(),
                            gpu.l_im.as_arg(),
                            gpu.d_data.as_arg(),
                            gpu.p_meta.as_arg(),
                            gpu.inertia_dev.as_arg(),
                            gpu.snode_plan_dev.as_arg(),
                            (plan.large_diag_off + lb) as u32,
                            InputScalar::new(alpha, F::elem_type_native()),
                            InputScalar::new(zero_tol, F::elem_type_native()),
                            InputScalar::new(static_reg, F::elem_type_native()),
                            is_herm,
                        );
                    }
                    lb += chunk;
                }
            }

            // 2e. Large-supernode off-diagonal TRSM + D^{-1} + 3M Gauss BLAS-3 Schur update.
            for &s in &plan.large_offdiag {
                let meta = &self.symbolic.snodes[s];
                let k_s = meta.ncols;
                let nrows = meta.nrows;
                let m_off = nrows - k_s;

                let (cc_w, cd_w) = launch_config_1d(m_off * k_s);
                unsafe {
                    zldlt_perm_f21_to_w_kernel::launch_unchecked::<F>(
                        client,
                        cc_w.clone(),
                        cd_w,
                        gpu.l_re.as_arg(),
                        gpu.l_im.as_arg(),
                        gpu.w_re.as_arg(),
                        gpu.w_im.as_arg(),
                        gpu.p_meta.as_arg(),
                        meta.val_offset as u32,
                        nrows as u32,
                        k_s as u32,
                        m_off as u32,
                        meta.col_start as u32,
                    );
                }

                // W = (F_21 P_s^T) L_11^{-*} (unit lower L_11).
                ztrsm_submatrix(
                    client,
                    Side::Right,
                    Uplo::Lower,
                    star_op,
                    Diag::Unit,
                    m_off,
                    k_s,
                    c_one,
                    l_re_buf,
                    l_im_buf,
                    meta.val_offset,
                    nrows,
                    w_re_buf,
                    w_im_buf,
                    0,
                    m_off,
                );

                // L_21 = W D^{-1} (keeping W intact for CB += W L_21^*).
                unsafe {
                    zldlt_scale_w_to_l_kernel::launch_unchecked::<F>(
                        client,
                        cc_w,
                        cd_w,
                        gpu.w_re.as_arg(),
                        gpu.w_im.as_arg(),
                        gpu.l_re.as_arg(),
                        gpu.l_im.as_arg(),
                        gpu.d_data.as_arg(),
                        gpu.p_meta.as_arg(),
                        meta.val_offset as u32,
                        nrows as u32,
                        k_s as u32,
                        m_off as u32,
                        meta.col_start as u32,
                        is_herm,
                    );
                }

                // CB_s += W * L_21^*.
                zgemm_submatrix(
                    client,
                    ComplexOp::NoTrans,
                    star_op,
                    m_off,
                    m_off,
                    k_s,
                    c_one,
                    w_re_buf,
                    w_im_buf,
                    0,
                    m_off,
                    l_re_buf,
                    l_im_buf,
                    meta.val_offset + k_s,
                    nrows,
                    c_one,
                    cb_re_buf,
                    cb_im_buf,
                    meta.cb_offset,
                    m_off,
                );
            }
        }

        // Single 3-u32 host readback at the end for Inertia (and singularity check if unregularized).
        let counts = gpu.inertia_dev.to_vec(client)?;
        self.inertia = if is_herm {
            Some(Inertia {
                positive: counts[0] as usize,
                negative: counts[1] as usize,
                zero: counts[2] as usize,
            })
        } else {
            None
        };
        self.factorized = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_raw(
        &self,
        client: &Client,
        nrhs: usize,
        b_re: RawBuf<'_>,
        b_im: RawBuf<'_>,
        ldb: usize,
        x_re: RawBuf<'_>,
        x_im: RawBuf<'_>,
        ldx: usize,
    ) -> Result<()> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("ComplexSparseLdlt::solve"));
        }
        let n = self.symbolic.n;
        if n == 0 || nrhs == 0 {
            return Ok(());
        }
        let gpu = self
            .gpu
            .as_ref()
            .ok_or(LibreSparseError::NotFactorized("ComplexSparseLdlt::solve"))?;
        let is_herm = self.symmetry == ComplexSymmetry::Hermitian;
        let star_op = if is_herm {
            ComplexOp::ConjTrans
        } else {
            ComplexOp::Trans
        };

        let work_ld = self.symbolic.max_fwd_work_len.max(1);
        let y_multi = if nrhs > 1 {
            Some(ComplexDenseMatrix::<F>::uninit(client, n, nrhs))
        } else {
            None
        };
        let fw_multi = if nrhs > 1 {
            Some(ComplexDenseMatrix::<F>::uninit(client, work_ld, nrhs))
        } else {
            None
        };
        let (y_re, y_im) = match y_multi.as_ref() {
            Some(m) => m.raw_bufs(),
            None => (
                RawBuf::new(gpu.solve_y_re.handle(), gpu.solve_y_re.len()),
                RawBuf::new(gpu.solve_y_im.handle(), gpu.solve_y_im.len()),
            ),
        };
        let (fw_re, fw_im) = match fw_multi.as_ref() {
            Some(m) => m.raw_bufs(),
            None => (
                RawBuf::new(gpu.solve_fw_re.handle(), gpu.solve_fw_re.len()),
                RawBuf::new(gpu.solve_fw_im.handle(), gpu.solve_fw_im.len()),
            ),
        };
        let (l_re_buf, l_im_buf) = (
            RawBuf::new(gpu.l_re.handle(), gpu.l_re.len()),
            RawBuf::new(gpu.l_im.handle(), gpu.l_im.len()),
        );
        let c_one = Complex::one();
        let c_zero = Complex::zero();
        let c_neg_one = Complex::from_real(-F::one());

        // Optional temporary buffer only if any supernode has k_s > SMALL_SOLVE_K (256).
        let max_large_k = gpu
            .level_plans
            .iter()
            .flat_map(|p| p.large_solve.iter())
            .map(|&s| self.symbolic.snodes[s].ncols)
            .max()
            .unwrap_or(0);
        let perm_tmp = if max_large_k > 0 {
            Some(ComplexDenseMatrix::<F>::uninit(client, max_large_k, nrhs))
        } else {
            None
        };

        // 1. Permute y = P_amd b.
        let (cc_p, cd_p) = launch_config_1d(n * nrhs);
        unsafe {
            permute_complex_rows_kernel::launch_unchecked::<F>(
                client,
                cc_p.clone(),
                cd_p,
                b_re.as_arg(),
                b_im.as_arg(),
                y_re.as_arg(),
                y_im.as_arg(),
                gpu.perm_dev.as_arg(),
                n as u32,
                nrhs as u32,
                ldb as u32,
                n as u32,
                false,
            );
        }

        // 2. Forward solve L y = P b (bottom-up).
        for lvl in 0..self.symbolic.level_snodes.len() {
            let plan = &gpu.level_plans[lvl];
            if plan.small_solve_len > 0 {
                let mut sb = 0usize;
                while sb < plan.small_solve_len {
                    let chunk = (plan.small_solve_len - sb).min(MAX_BATCH_GRID_X);
                    unsafe {
                        batched_zldlt_fwd_snode_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(chunk as u32, nrhs as u32, 1),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            gpu.l_re.as_arg(),
                            gpu.l_im.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            fw_re.as_arg(),
                            fw_im.as_arg(),
                            gpu.p_meta.as_arg(),
                            gpu.snode_plan_dev.as_arg(),
                            (plan.small_solve_off + sb) as u32,
                            n as u32,
                            work_ld as u32,
                        );
                    }
                    sb += chunk;
                }
            }
            for &s in &plan.large_solve {
                let meta = &self.symbolic.snodes[s];
                let k_s = meta.ncols;
                let nrows = meta.nrows;
                let m_off = nrows - k_s;
                let (pt_re, pt_im) = perm_tmp.as_ref().unwrap().raw_bufs();
                let (cc_k, cd_k) = launch_config_1d(k_s * nrhs);
                unsafe {
                    zldlt_perm_y_block_kernel::launch_unchecked::<F>(
                        client,
                        cc_k.clone(),
                        cd_k,
                        y_re.as_arg(),
                        y_im.as_arg(),
                        pt_re.as_arg(),
                        pt_im.as_arg(),
                        gpu.p_meta.as_arg(),
                        meta.col_start as u32,
                        k_s as u32,
                        nrhs as u32,
                        meta.col_start as u32,
                        n as u32,
                        0u32,
                        max_large_k as u32,
                        false,
                    );
                    zldlt_copy_block_kernel::launch_unchecked::<F>(
                        client,
                        cc_k,
                        cd_k,
                        pt_re.as_arg(),
                        pt_im.as_arg(),
                        y_re.as_arg(),
                        y_im.as_arg(),
                        k_s as u32,
                        nrhs as u32,
                        0u32,
                        max_large_k as u32,
                        meta.col_start as u32,
                        n as u32,
                    );
                }
                ztrsm_submatrix(
                    client,
                    Side::Left,
                    Uplo::Lower,
                    ComplexOp::NoTrans,
                    Diag::Unit,
                    k_s,
                    nrhs,
                    c_one,
                    l_re_buf,
                    l_im_buf,
                    meta.val_offset,
                    nrows,
                    y_re,
                    y_im,
                    meta.col_start,
                    n,
                );
                if m_off > 0 {
                    zgemm_submatrix(
                        client,
                        ComplexOp::NoTrans,
                        ComplexOp::NoTrans,
                        m_off,
                        nrhs,
                        k_s,
                        c_one,
                        l_re_buf,
                        l_im_buf,
                        meta.val_offset + k_s,
                        nrows,
                        y_re,
                        y_im,
                        meta.col_start,
                        n,
                        c_zero,
                        fw_re,
                        fw_im,
                        meta.fwd_work_offset,
                        work_ld,
                    );
                }
            }
            let nt = self.symbolic.level_fwd_gathers[lvl].target_rows.len();
            if nt > 0 {
                let (ref t_dev, ref rp_dev, ref src_dev) = gpu.level_gathers_dev[lvl];
                let (cc, cd) = launch_config_1d(nt * nrhs);
                unsafe {
                    level_fwd_gather_sub_complex_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        t_dev.as_arg(),
                        rp_dev.as_arg(),
                        src_dev.as_arg(),
                        fw_re.as_arg(),
                        fw_im.as_arg(),
                        y_re.as_arg(),
                        y_im.as_arg(),
                        nt as u32,
                        nrhs as u32,
                        work_ld as u32,
                        n as u32,
                    );
                }
            }
        }

        // 3. Block-diagonal solve D w = y in a single launch.
        unsafe {
            zldlt_diag_solve_kernel::launch_unchecked::<F>(
                client,
                cc_p.clone(),
                cd_p,
                gpu.d_data.as_arg(),
                gpu.p_meta.as_arg(),
                y_re.as_arg(),
                y_im.as_arg(),
                n as u32,
                nrhs as u32,
                is_herm,
            );
        }

        // 4. Backward solve L^* z = w (top-down, unpermuting P_s^T per supernode).
        for lvl in (0..self.symbolic.level_snodes.len()).rev() {
            let plan = &gpu.level_plans[lvl];
            if plan.small_solve_len > 0 {
                let mut sb = 0usize;
                while sb < plan.small_solve_len {
                    let chunk = (plan.small_solve_len - sb).min(MAX_BATCH_GRID_X);
                    unsafe {
                        batched_zldlt_bwd_snode_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(chunk as u32, nrhs as u32, 1),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            gpu.l_re.as_arg(),
                            gpu.l_im.as_arg(),
                            gpu.snode_rows_dev.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            gpu.p_meta.as_arg(),
                            gpu.snode_plan_dev.as_arg(),
                            (plan.small_solve_off + sb) as u32,
                            n as u32,
                            is_herm,
                        );
                    }
                    sb += chunk;
                }
            }
            for &s in &plan.large_solve {
                let meta = &self.symbolic.snodes[s];
                let k_s = meta.ncols;
                let nrows = meta.nrows;
                let m_off = nrows - k_s;
                if m_off > 0 {
                    let (cc, cd) = launch_config_1d(m_off * nrhs);
                    unsafe {
                        gather_snode_rows_complex_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            cd,
                            gpu.snode_rows_dev.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            fw_re.as_arg(),
                            fw_im.as_arg(),
                            (meta.row_offset + k_s) as u32,
                            m_off as u32,
                            nrhs as u32,
                            n as u32,
                            0u32,
                            work_ld as u32,
                        );
                    }
                    zgemm_submatrix(
                        client,
                        star_op,
                        ComplexOp::NoTrans,
                        k_s,
                        nrhs,
                        m_off,
                        c_neg_one,
                        l_re_buf,
                        l_im_buf,
                        meta.val_offset + k_s,
                        nrows,
                        fw_re,
                        fw_im,
                        0,
                        work_ld,
                        c_one,
                        y_re,
                        y_im,
                        meta.col_start,
                        n,
                    );
                }
                ztrsm_submatrix(
                    client,
                    Side::Left,
                    Uplo::Lower,
                    star_op,
                    Diag::Unit,
                    k_s,
                    nrhs,
                    c_one,
                    l_re_buf,
                    l_im_buf,
                    meta.val_offset,
                    nrows,
                    y_re,
                    y_im,
                    meta.col_start,
                    n,
                );
                let (pt_re, pt_im) = perm_tmp.as_ref().unwrap().raw_bufs();
                let (cc_k, cd_k) = launch_config_1d(k_s * nrhs);
                unsafe {
                    zldlt_copy_block_kernel::launch_unchecked::<F>(
                        client,
                        cc_k.clone(),
                        cd_k,
                        y_re.as_arg(),
                        y_im.as_arg(),
                        pt_re.as_arg(),
                        pt_im.as_arg(),
                        k_s as u32,
                        nrhs as u32,
                        meta.col_start as u32,
                        n as u32,
                        0u32,
                        max_large_k as u32,
                    );
                    zldlt_perm_y_block_kernel::launch_unchecked::<F>(
                        client,
                        cc_k,
                        cd_k,
                        pt_re.as_arg(),
                        pt_im.as_arg(),
                        y_re.as_arg(),
                        y_im.as_arg(),
                        gpu.p_meta.as_arg(),
                        meta.col_start as u32,
                        k_s as u32,
                        nrhs as u32,
                        0u32,
                        max_large_k as u32,
                        meta.col_start as u32,
                        n as u32,
                        true,
                    );
                }
            }
        }

        // 5. Unpermute x = P_amd^T z.
        unsafe {
            permute_complex_rows_kernel::launch_unchecked::<F>(
                client,
                cc_p,
                cd_p,
                y_re.as_arg(),
                y_im.as_arg(),
                x_re.as_arg(),
                x_im.as_arg(),
                gpu.perm_dev.as_arg(),
                n as u32,
                nrhs as u32,
                n as u32,
                ldx as u32,
                true,
            );
        }
        Ok(())
    }

    /// Solve `A x = b` for a single complex right-hand side vector on the GPU using the
    /// computed `P A Pᵀ = L D Lᴴ` (Hermitian) or `P A Pᵀ = L D Lᵀ` (complex-symmetric)
    /// factorization.
    ///
    /// Executes entirely on the GPU with zero workspace allocations: permutes `y = P b`, solves
    /// `L y ← y` bottom-up (applying per-supernode Bunch–Kaufman pivot permutations), solves the
    /// `1 × 1` / `2 × 2` block-diagonal system `D w = y` in a single kernel launch, solves
    /// `L* z = w` top-down (`Lᴴ` for [`ComplexSymmetry::Hermitian`], `Lᵀ` for
    /// [`ComplexSymmetry::Symmetric`]), and unpermutes `x = Pᵀ z`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU solve kernels.
    /// - `b`: right-hand side complex vector of length `n`.
    /// - `x`: output complex vector of length `n` receiving the solution `A⁻¹ b`.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`factorize`](Self::factorize) has not yet
    ///   succeeded on this solver.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != n` or `x.len() != n`.
    ///
    /// # References
    ///
    /// - I. S. Duff & J. K. Reid (1983), *MA27*, ACM Trans. Math. Softw. 9(3), 302–325.
    /// - I. S. Duff (2004), *MA57*, ACM Trans. Math. Softw. 30(2), 118–144.
    pub fn solve(
        &self,
        client: &Client,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        let n = self.symbolic.n;
        if b.len() != n || x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseLdlt::solve",
                expected: n,
                actual: b.len(),
            });
        }
        let (b_re, b_im) = b.raw_bufs();
        let (x_re, x_im) = x.raw_bufs();
        self.solve_raw(client, 1, b_re, b_im, n, x_re, x_im, n)
    }

    /// Solve `A X = B` for multiple complex right-hand sides simultaneously on the GPU using
    /// the computed `L D Lᴴ` or `L D Lᵀ` factorization.
    ///
    /// Processes all `nrhs = b.ncols()` right-hand side columns together through the supernodal
    /// forward (`L`), block-diagonal (`D`), and backward (`Lᴴ` or `Lᵀ`) sweeps.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU solve kernels.
    /// - `b`: `n × nrhs` right-hand side [`ComplexDenseMatrix`].
    /// - `x`: `n × nrhs` output [`ComplexDenseMatrix`] receiving `A⁻¹ B`.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`factorize`](Self::factorize) has not yet
    ///   succeeded on this solver.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != n`, `x.nrows() != n`, or
    ///   `x.ncols() != b.ncols()`.
    ///
    /// # References
    ///
    /// - I. S. Duff & J. K. Reid (1983), *MA27*, ACM Trans. Math. Softw. 9(3), 302–325.
    /// - I. S. Duff (2004), *MA57*, ACM Trans. Math. Softw. 30(2), 118–144.
    pub fn solve_mat(
        &self,
        client: &Client,
        b: &ComplexDenseMatrix<F>,
        x: &mut ComplexDenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        let n = self.symbolic.n;
        if b.nrows() != n || x.nrows() != n || x.ncols() != b.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseLdlt::solve_mat",
                expected: n * b.ncols(),
                actual: x.nrows() * x.ncols(),
            });
        }
        let (b_re, b_im) = b.raw_bufs();
        let (x_re, x_im) = x.raw_bufs();
        self.solve_raw(client, b.ncols(), b_re, b_im, b.ld(), x_re, x_im, x.ld())
    }
}

// ============================================================================
// 3. ComplexSparseLu (General Unsymmetric Complex: P_r A P_c = L U)
// ============================================================================

const LU_META_STRIDE: usize = 9;
const SMALL_LU_FACTOR_K: usize = 24;
const SMALL_LU_FACTOR_MOFF: usize = 48;
const SMALL_LU_SMEM_STRIDE: usize = SMALL_LU_FACTOR_K + 1;

/// Batched conflict-free LU extend-add (`1 CTA / (child, parent)` pair).
/// `snode_meta` stride 9: `[col_start, ncols, nrows, val_offset, u_offset, cb_offset, row_offset, rel_map_offset, fwd_work_offset]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_extend_add_lu_cb_kernel<F: Float>(
    cb_re: &mut [F],
    cb_im: &mut [F],
    l_re: &mut [F],
    l_im: &mut [F],
    u_re: &mut [F],
    u_im: &mut [F],
    rel_maps: &[u32],
    snode_meta: &[u32],
    children: &[u32],
    parents: &[u32],
    base_idx_u32: u32,
) {
    let pair = base_idx_u32 as usize + CUBE_POS_X as usize;
    let c_id = children[pair] as usize;
    let p_id = parents[pair] as usize;
    let cm = c_id * 9usize;
    let pm = p_id * 9usize;

    let c_k = snode_meta[cm + 1usize] as usize;
    let c_nrows = snode_meta[cm + 2usize] as usize;
    let m_off = c_nrows - c_k;
    let c_cb_off = snode_meta[cm + 5usize] as usize;
    let c_rel_off = snode_meta[cm + 7usize] as usize;

    let p_ncols = snode_meta[pm + 1usize] as usize;
    let p_nrows = snode_meta[pm + 2usize] as usize;
    let p_l_off = snode_meta[pm + 3usize] as usize;
    let p_u_off = snode_meta[pm + 4usize] as usize;
    let p_cb_off = snode_meta[pm + 5usize] as usize;
    let p_m_off = p_nrows - p_ncols;

    let total = m_off * m_off;
    let mut idx = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while idx < total {
        let r = idx % m_off;
        let c = idx / m_off;
        let pr = rel_maps[c_rel_off + r] as usize;
        let pc = rel_maps[c_rel_off + c] as usize;
        let c_idx = c_cb_off + r + c * m_off;
        let vr = cb_re[c_idx];
        let vi = cb_im[c_idx];
        if pc < p_ncols {
            let l_idx = p_l_off + pr + pc * p_nrows;
            l_re[l_idx] = l_re[l_idx] - vr;
            l_im[l_idx] = l_im[l_idx] - vi;
        } else if pr < p_ncols {
            let u_idx = p_u_off + pr + (pc - p_ncols) * p_ncols;
            u_re[u_idx] = u_re[u_idx] - vr;
            u_im[u_idx] = u_im[u_idx] - vi;
        } else {
            let cb_idx = p_cb_off + (pr - p_ncols) + (pc - p_ncols) * p_m_off;
            cb_re[cb_idx] = cb_re[cb_idx] + vr;
            cb_im[cb_idx] = cb_im[cb_idx] + vi;
        }
        idx += stride;
    }
}

/// Batched small-supernode complex LU factorization (`k_s <= 24`, `1 CTA of 64 threads / snode`):
/// Runs partial-pivoting `zgetrf(LU_11)` in SMEM (`10.1 KB f64` / `5.1 KB f32`), applies row
/// pivots & solves `L_11 * U_12 = P_s * F_12` and `L_21 * U_11 = F_21`, and accumulates
/// `CB_s += L_21 * U_12`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_small_snode_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    u_re: &mut [F],
    u_im: &mut [F],
    cb_re: &mut [F],
    cb_im: &mut [F],
    pivots: &mut [i32],
    info: &mut [u32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    base_idx_u32: u32,
) {
    let s = snode_ids[base_idx_u32 as usize + CUBE_POS_X as usize] as usize;
    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let u_off = snode_meta[m + 4usize] as usize;
    let cb_off = snode_meta[m + 5usize] as usize;
    let m_off = nrows - k_s;

    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;

    let mut s_re = Shared::<[F]>::new_slice(SMALL_LU_FACTOR_K * SMALL_LU_SMEM_STRIDE);
    let mut s_im = Shared::<[F]>::new_slice(SMALL_LU_FACTOR_K * SMALL_LU_SMEM_STRIDE);
    let mut inv_re = Shared::<[F]>::new_slice(SMALL_LU_FACTOR_K);
    let mut inv_im = Shared::<[F]>::new_slice(SMALL_LU_FACTOR_K);
    let mut spiv = Shared::<[u32]>::new_slice(SMALL_LU_FACTOR_K);

    // 1. Load diagonal block A_11 (k_s x k_s) into padded SMEM.
    let kk = k_s * k_s;
    let mut load_idx = tid;
    while load_idx < kk {
        let r = load_idx % k_s;
        let c = load_idx / k_s;
        let g = val_off + r + c * nrows;
        s_re[r + c * SMALL_LU_SMEM_STRIDE] = l_re[g];
        s_im[r + c * SMALL_LU_SMEM_STRIDE] = l_im[g];
        load_idx += stride;
    }
    sync_cube();

    // 2. Partial-pivoting LU of A_11 in SMEM.
    let mut j = 0usize;
    while j < k_s {
        if tid == 0 {
            let mut best_r = j;
            let mut best_v = F::abs(s_re[j + j * SMALL_LU_SMEM_STRIDE])
                + F::abs(s_im[j + j * SMALL_LU_SMEM_STRIDE]);
            let mut r = j + 1usize;
            while r < k_s {
                let v = F::abs(s_re[r + j * SMALL_LU_SMEM_STRIDE])
                    + F::abs(s_im[r + j * SMALL_LU_SMEM_STRIDE]);
                if v > best_v {
                    best_v = v;
                    best_r = r;
                }
                r += 1usize;
            }
            spiv[j] = best_r as u32;
            pivots[col_start + j] = best_r as i32;
            if best_v == F::new(0.0_f32) {
                info[0] = (col_start + j + 1usize) as u32;
                inv_re[j] = F::new(1.0_f32);
                inv_im[j] = F::new(0.0_f32);
            } else {
                let pr = s_re[best_r + j * SMALL_LU_SMEM_STRIDE];
                let pi = s_im[best_r + j * SMALL_LU_SMEM_STRIDE];
                inv_re[j] = zinv_re::<F>(pr, pi);
                inv_im[j] = zinv_im::<F>(pr, pi);
            }
        }
        sync_cube();

        let p = spiv[j] as usize;
        if p != j && tid < k_s {
            let i1 = j + tid * SMALL_LU_SMEM_STRIDE;
            let i2 = p + tid * SMALL_LU_SMEM_STRIDE;
            let tr = s_re[i1];
            let ti = s_im[i1];
            s_re[i1] = s_re[i2];
            s_im[i1] = s_im[i2];
            s_re[i2] = tr;
            s_im[i2] = ti;
        }
        sync_cube();

        let ir = inv_re[j];
        let ii = inv_im[j];
        let rem = k_s - (j + 1usize);
        if tid < rem {
            let r = j + 1usize + tid;
            let idx = r + j * SMALL_LU_SMEM_STRIDE;
            let ar = s_re[idx];
            let ai = s_im[idx];
            s_re[idx] = ar * ir - ai * ii;
            s_im[idx] = ar * ii + ai * ir;
        }
        sync_cube();

        let rem2 = rem * rem;
        let mut u_idx = tid;
        while u_idx < rem2 {
            let dr = u_idx % rem;
            let dc = u_idx / rem;
            let r = j + 1usize + dr;
            let c = j + 1usize + dc;
            let lr = s_re[r + j * SMALL_LU_SMEM_STRIDE];
            let li = s_im[r + j * SMALL_LU_SMEM_STRIDE];
            let ur = s_re[j + c * SMALL_LU_SMEM_STRIDE];
            let ui = s_im[j + c * SMALL_LU_SMEM_STRIDE];
            let dst = r + c * SMALL_LU_SMEM_STRIDE;
            s_re[dst] = s_re[dst] - (lr * ur - li * ui);
            s_im[dst] = s_im[dst] - (lr * ui + li * ur);
            u_idx += stride;
        }
        sync_cube();
        j += 1usize;
    }

    // 3. Write LU_11 back to global memory.
    let mut store_idx = tid;
    while store_idx < kk {
        let r = store_idx % k_s;
        let c = store_idx / k_s;
        let g = val_off + r + c * nrows;
        l_re[g] = s_re[r + c * SMALL_LU_SMEM_STRIDE];
        l_im[g] = s_im[r + c * SMALL_LU_SMEM_STRIDE];
        store_idx += stride;
    }

    if m_off > 0usize {
        // 4. Apply row pivots & solve L_11 * U_12 = P_s * F_12 (parallel across columns c of U_12).
        let mut c = tid;
        while c < m_off {
            let col_u = u_off + c * k_s;
            let mut i = 0usize;
            while i < k_s {
                let p = spiv[i] as usize;
                if p != i {
                    let tr = u_re[col_u + i];
                    let ti = u_im[col_u + i];
                    u_re[col_u + i] = u_re[col_u + p];
                    u_im[col_u + i] = u_im[col_u + p];
                    u_re[col_u + p] = tr;
                    u_im[col_u + p] = ti;
                }
                i += 1usize;
            }
            let mut col_j = 0usize;
            while col_j < k_s {
                let ur = u_re[col_u + col_j];
                let ui = u_im[col_u + col_j];
                let mut r = col_j + 1usize;
                while r < k_s {
                    let lr = s_re[r + col_j * SMALL_LU_SMEM_STRIDE];
                    let li = s_im[r + col_j * SMALL_LU_SMEM_STRIDE];
                    u_re[col_u + r] = u_re[col_u + r] - (lr * ur - li * ui);
                    u_im[col_u + r] = u_im[col_u + r] - (lr * ui + li * ur);
                    r += 1usize;
                }
                col_j += 1usize;
            }
            c += stride;
        }

        // 5. Solve L_21 * U_11 = F_21 (coalesced across rows r of L_21).
        let mut r = tid;
        while r < m_off {
            let row_g = val_off + k_s + r;
            let mut col_c = 0usize;
            while col_c < k_s {
                let mut sum_r = l_re[row_g + col_c * nrows];
                let mut sum_i = l_im[row_g + col_c * nrows];
                let mut p = 0usize;
                while p < col_c {
                    let xr = l_re[row_g + p * nrows];
                    let xi = l_im[row_g + p * nrows];
                    let ur = s_re[p + col_c * SMALL_LU_SMEM_STRIDE];
                    let ui = s_im[p + col_c * SMALL_LU_SMEM_STRIDE];
                    sum_r -= xr * ur - xi * ui;
                    sum_i -= xr * ui + xi * ur;
                    p += 1usize;
                }
                let ir = inv_re[col_c];
                let ii = inv_im[col_c];
                l_re[row_g + col_c * nrows] = sum_r * ir - sum_i * ii;
                l_im[row_g + col_c * nrows] = sum_r * ii + sum_i * ir;
                col_c += 1usize;
            }
            r += stride;
        }
    }
    sync_cube();

    if m_off > 0usize {
        // 6. Accumulate CB_s += L_21 * U_12.
        let cb_total = m_off * m_off;
        let mut idx = tid;
        while idx < cb_total {
            let row = idx % m_off;
            let col = idx / m_off;
            let col_u = u_off + col * k_s;
            let mut acc_r = F::new(0.0_f32);
            let mut acc_i = F::new(0.0_f32);
            let mut p = 0usize;
            while p < k_s {
                let ar = l_re[val_off + k_s + row + p * nrows];
                let ai = l_im[val_off + k_s + row + p * nrows];
                let br = u_re[col_u + p];
                let bi = u_im[col_u + p];
                acc_r += ar * br - ai * bi;
                acc_i += ar * bi + ai * br;
                p += 1usize;
            }
            let dst = cb_off + row + col * m_off;
            cb_re[dst] = cb_re[dst] + acc_r;
            cb_im[dst] = cb_im[dst] + acc_i;
            idx += stride;
        }
    }
}

/// Batched small-supernode LU forward solve (`k_s <= 256`, grid `(num_small, nrhs, 1)`):
/// - `op_mode == 0` (`NoTrans`): apply `P_s`, solve unit-lower `L_11`, compute `fwd_work = L_21 * y`
/// - `op_mode == 1` (`Trans`):   solve `U_11^T`, compute `fwd_work = U_12^T * y`
/// - `op_mode == 2` (`ConjTrans`): solve `U_11^H`, compute `fwd_work = U_12^H * y`
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_fwd_snode_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    u_re: &[F],
    u_im: &[F],
    pivots: &[i32],
    y_re: &mut [F],
    y_im: &mut [F],
    fw_re: &mut [F],
    fw_im: &mut [F],
    snode_meta: &[u32],
    snode_ids: &[u32],
    base_idx_u32: u32,
    n_u32: u32,
    work_ld_u32: u32,
    #[comptime] op_mode: u32,
) {
    let s = snode_ids[base_idx_u32 as usize + CUBE_POS_X as usize] as usize;
    let rhs = CUBE_POS_Y as usize;
    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let u_off = snode_meta[m + 4usize] as usize;
    let fwd_off = snode_meta[m + 8usize] as usize;
    let m_off = nrows - k_s;

    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let y_base = col_start + rhs * (n_u32 as usize);

    let mut sy_re = Shared::<[F]>::new_slice(SMALL_SOLVE_K);
    let mut sy_im = Shared::<[F]>::new_slice(SMALL_SOLVE_K);

    if tid < k_s {
        sy_re[tid] = y_re[y_base + tid];
        sy_im[tid] = y_im[y_base + tid];
    }
    sync_cube();

    if comptime!(op_mode == 0u32) {
        // Apply P_s forward on thread 0.
        if tid == 0 {
            let mut i = 0usize;
            while i < k_s {
                let p_raw = col_start + i;
                let p_idx = if p_raw < pivots.len() { p_raw } else { 0usize };
                let p = pivots[p_idx] as usize;
                if p != i && i < SMALL_SOLVE_K && p < SMALL_SOLVE_K {
                    let tr = sy_re[i];
                    let ti = sy_im[i];
                    sy_re[i] = sy_re[p];
                    sy_im[i] = sy_im[p];
                    sy_re[p] = tr;
                    sy_im[p] = ti;
                }
                i += 1usize;
            }
        }
        sync_cube();

        // Solve unit-lower L_11 * y = sy.
        let mut c = 0usize;
        while c < k_s {
            let xcr = sy_re[c];
            let xci = sy_im[c];
            let r = c + 1usize + tid;
            if r < k_s {
                let g = val_off + r + c * nrows;
                let lr = l_re[g];
                let li = l_im[g];
                sy_re[r] = sy_re[r] - (lr * xcr - li * xci);
                sy_im[r] = sy_im[r] - (lr * xci + li * xcr);
            }
            sync_cube();
            c += 1usize;
        }
    } else {
        // Solve op(U_11) * y = sy (lower-triangular; entry (r, c) is op(U_11[c, r])).
        let mut c = 0usize;
        while c < k_s {
            if tid == 0 {
                let g_raw = val_off + c + c * nrows;
                let g = if g_raw < l_re.len() { g_raw } else { 0usize };
                let dr = l_re[g];
                let mut di = l_im[g];
                if comptime!(op_mode == 2u32) {
                    di = -di;
                }
                let ir = zinv_re::<F>(dr, di);
                let ii = zinv_im::<F>(dr, di);
                let xr = sy_re[c];
                let xi = sy_im[c];
                sy_re[c] = xr * ir - xi * ii;
                sy_im[c] = xr * ii + xi * ir;
            }
            sync_cube();
            let xcr = sy_re[c];
            let xci = sy_im[c];
            let r = c + 1usize + tid;
            if r < k_s {
                let g = val_off + c + r * nrows;
                let ur = l_re[g];
                let mut ui = l_im[g];
                if comptime!(op_mode == 2u32) {
                    ui = -ui;
                }
                sy_re[r] = sy_re[r] - (ur * xcr - ui * xci);
                sy_im[r] = sy_im[r] - (ur * xci + ui * xcr);
            }
            sync_cube();
            c += 1usize;
        }
    }

    if tid < k_s {
        y_re[y_base + tid] = sy_re[tid];
        y_im[y_base + tid] = sy_im[tid];
    }

    if m_off > 0usize {
        let fw_base = fwd_off + rhs * (work_ld_u32 as usize);
        let mut r = tid;
        while r < m_off {
            let mut acc_r = F::new(0.0_f32);
            let mut acc_i = F::new(0.0_f32);
            let mut p = 0usize;
            while p < k_s {
                let xr = sy_re[p];
                let xi = sy_im[p];
                if comptime!(op_mode == 0u32) {
                    let g = val_off + k_s + r + p * nrows;
                    let lr = l_re[g];
                    let li = l_im[g];
                    acc_r += lr * xr - li * xi;
                    acc_i += lr * xi + li * xr;
                } else {
                    let g = u_off + p + r * k_s;
                    let ur = u_re[g];
                    let mut ui = u_im[g];
                    if comptime!(op_mode == 2u32) {
                        ui = -ui;
                    }
                    acc_r += ur * xr - ui * xi;
                    acc_i += ur * xi + ui * xr;
                }
                p += 1usize;
            }
            fw_re[fw_base + r] = acc_r;
            fw_im[fw_base + r] = acc_i;
            r += stride;
        }
    }
}

/// Batched small-supernode LU backward solve (`k_s <= 256`, grid `(num_small, nrhs, 1)`):
/// - `op_mode == 0` (`NoTrans`): subtract `U_12 * y_off`, solve `U_11`
/// - `op_mode == 1` (`Trans`):   subtract `L_21^T * y_off`, solve `L_11^T`, apply `P_s^T`
/// - `op_mode == 2` (`ConjTrans`): subtract `L_21^H * y_off`, solve `L_11^H`, apply `P_s^T`
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_bwd_snode_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    u_re: &[F],
    u_im: &[F],
    pivots: &[i32],
    snode_rows: &[u32],
    y_re: &mut [F],
    y_im: &mut [F],
    snode_meta: &[u32],
    snode_ids: &[u32],
    base_idx_u32: u32,
    n_u32: u32,
    #[comptime] op_mode: u32,
) {
    let s = snode_ids[base_idx_u32 as usize + CUBE_POS_X as usize] as usize;
    let rhs = CUBE_POS_Y as usize;
    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let u_off = snode_meta[m + 4usize] as usize;
    let row_off = snode_meta[m + 6usize] as usize;
    let m_off = nrows - k_s;

    let tid = UNIT_POS_X as usize;
    let y_col_off = rhs * (n_u32 as usize);
    let y_base = col_start + y_col_off;

    let mut sy_re = Shared::<[F]>::new_slice(SMALL_SOLVE_K);
    let mut sy_im = Shared::<[F]>::new_slice(SMALL_SOLVE_K);
    let mut s_re = Shared::<[F]>::new_slice(256usize);
    let mut s_im = Shared::<[F]>::new_slice(256usize);

    // 1. Subtract off-diagonal block * y_off directly (4 threads/row if k_s <= 64, 1 thread/row if 64 < k_s <= 256).
    let mut acc_r = F::new(0.0_f32);
    let mut acc_i = F::new(0.0_f32);
    if k_s <= 64usize {
        let c_idx = tid >> 2usize;
        let lane = tid & 3usize;
        if c_idx < k_s && m_off > 0usize {
            let mut r = lane;
            while r < m_off {
                let glob_r = snode_rows[row_off + k_s + r] as usize;
                let yr = y_re[y_col_off + glob_r];
                let yi = y_im[y_col_off + glob_r];
                if comptime!(op_mode == 0u32) {
                    let g = u_off + c_idx + r * k_s;
                    let ur = u_re[g];
                    let ui = u_im[g];
                    acc_r += ur * yr - ui * yi;
                    acc_i += ur * yi + ui * yr;
                } else {
                    let g = val_off + k_s + r + c_idx * nrows;
                    let lr = l_re[g];
                    let mut li = l_im[g];
                    if comptime!(op_mode == 2u32) {
                        li = -li;
                    }
                    acc_r += lr * yr - li * yi;
                    acc_i += lr * yi + li * yr;
                }
                r += 4usize;
            }
        }
        s_re[tid] = acc_r;
        s_im[tid] = acc_i;
    } else if tid < k_s {
        if m_off > 0usize {
            let mut r = 0usize;
            while r < m_off {
                let glob_r = snode_rows[row_off + k_s + r] as usize;
                let yr = y_re[y_col_off + glob_r];
                let yi = y_im[y_col_off + glob_r];
                if comptime!(op_mode == 0u32) {
                    let g = u_off + tid + r * k_s;
                    let ur = u_re[g];
                    let ui = u_im[g];
                    acc_r += ur * yr - ui * yi;
                    acc_i += ur * yi + ui * yr;
                } else {
                    let g = val_off + k_s + r + tid * nrows;
                    let lr = l_re[g];
                    let mut li = l_im[g];
                    if comptime!(op_mode == 2u32) {
                        li = -li;
                    }
                    acc_r += lr * yr - li * yi;
                    acc_i += lr * yi + li * yr;
                }
                r += 1usize;
            }
        }
        sy_re[tid] = y_re[y_base + tid] - acc_r;
        sy_im[tid] = y_im[y_base + tid] - acc_i;
    }
    sync_cube();

    if k_s <= 64usize && tid < k_s {
        let b = tid * 4usize;
        let sub_r = s_re[b] + s_re[b + 1usize] + s_re[b + 2usize] + s_re[b + 3usize];
        let sub_i = s_im[b] + s_im[b + 1usize] + s_im[b + 2usize] + s_im[b + 3usize];
        sy_re[tid] = y_re[y_base + tid] - sub_r;
        sy_im[tid] = y_im[y_base + tid] - sub_i;
    }
    sync_cube();

    // 2. Solve upper-triangular diagonal block in SMEM.
    if comptime!(op_mode == 0u32) {
        let mut step = 0usize;
        while step < k_s {
            let col_raw = k_s - 1usize - step;
            let col = if col_raw < SMALL_SOLVE_K {
                col_raw
            } else {
                0usize
            };
            if tid == 0 {
                let g_raw = val_off + col + col * nrows;
                let g = if g_raw < l_re.len() { g_raw } else { 0usize };
                let dr = l_re[g];
                let di = l_im[g];
                let ir = zinv_re::<F>(dr, di);
                let ii = zinv_im::<F>(dr, di);
                let xr = sy_re[col];
                let xi = sy_im[col];
                sy_re[col] = xr * ir - xi * ii;
                sy_im[col] = xr * ii + xi * ir;
            }
            sync_cube();
            let xcr = sy_re[col];
            let xci = sy_im[col];
            if tid < col {
                let g = val_off + tid + col * nrows;
                let ur = l_re[g];
                let ui = l_im[g];
                sy_re[tid] = sy_re[tid] - (ur * xcr - ui * xci);
                sy_im[tid] = sy_im[tid] - (ur * xci + ui * xcr);
            }
            sync_cube();
            step += 1usize;
        }
    } else {
        // Solve unit-upper op(L_11) * z = sy, then apply P_s^T (reverse swaps).
        let mut step = 0usize;
        while step < k_s {
            let col_raw = k_s - 1usize - step;
            let col = if col_raw < SMALL_SOLVE_K {
                col_raw
            } else {
                0usize
            };
            let xcr = sy_re[col];
            let xci = sy_im[col];
            if tid < col {
                let g = val_off + col + tid * nrows;
                let lr = l_re[g];
                let mut li = l_im[g];
                if comptime!(op_mode == 2u32) {
                    li = -li;
                }
                sy_re[tid] = sy_re[tid] - (lr * xcr - li * xci);
                sy_im[tid] = sy_im[tid] - (lr * xci + li * xcr);
            }
            sync_cube();
            step += 1usize;
        }
        if tid == 0 {
            let mut step = 0usize;
            while step < k_s {
                let i_raw = k_s - 1usize - step;
                let i = if i_raw < SMALL_SOLVE_K { i_raw } else { 0usize };
                let p_raw = col_start + i;
                let p_idx = if p_raw < pivots.len() { p_raw } else { 0usize };
                let p = pivots[p_idx] as usize;
                if p != i && p < SMALL_SOLVE_K {
                    let tr = sy_re[i];
                    let ti = sy_im[i];
                    sy_re[i] = sy_re[p];
                    sy_im[i] = sy_im[p];
                    sy_re[p] = tr;
                    sy_im[p] = ti;
                }
                step += 1usize;
            }
        }
        sync_cube();
    }

    if tid < k_s {
        y_re[y_base + tid] = sy_re[tid];
        y_im[y_base + tid] = sy_im[tid];
    }
}

/// GPU supernodal multifrontal **general unsymmetric / non-Hermitian** complex sparse LU
/// solver (`P_r A P_c = L U`).
///
/// Use `ComplexSparseLu` for general square complex sparse linear systems that are neither
/// Hermitian (`A = Aᴴ`) nor complex-symmetric (`A = Aᵀ`), such as non-reciprocal
/// electromagnetic/photonic waveguides, frequency-domain advection-diffusion-reaction,
/// gyroscopic or Floquet systems, and general coupled multiphysics Jacobian matrices.
///
/// For Hermitian positive-definite systems (`A = Aᴴ ≻ 0`), prefer [`ComplexSparseCholesky`];
/// for Hermitian indefinite (`A = Aᴴ`) or complex-symmetric (`A = Aᵀ ≠ Aᴴ`) systems, prefer
/// [`ComplexSparseLdlt`]; for overdetermined rectangular least-squares systems (`m ≥ n`), use
/// [`ComplexSparseQr`].
///
/// # Algorithm & GPU Execution
///
/// Reuses [`SymbolicLu`] across repeated numeric factorizations on the same sparsity pattern.
/// The symbolic phase combines fill-reducing ordering (`Ordering`) with bipartite diagonal
/// matching (Hopcroft–Karp by default, or Duff–Koster MC64 maximum-product weighted matching
/// & equilibration when built via [`SymbolicLu::analyze_mc64`] and passed to
/// [`from_symbolic`](Self::from_symbolic)). Numeric factorization executes bottom-up across
/// elimination-tree levels with zero per-supernode host synchronizations: small supernodes
/// (`k_s ≤ 24`, `m_off ≤ 48`) perform partial-pivoting LU, triangular solves, and Schur
/// updates inside a single batched shared-memory kernel, while large supernodes dispatch to
/// GPU BLAS-3 (`zgetrf`, `zlaswp`, `ztrsm`, `zgemm`). Supports `NoTrans`, `Trans`, and
/// `ConjTrans` solves via [`ComplexOp`].
///
/// # References
///
/// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, & J. W. H. Liu (1999),
///   *A supernodal approach to sparse partial pivoting*, SIAM J. Matrix Anal. Appl. 20(3),
///   720–755 (SuperLU).
/// - I. S. Duff & J. Koster (2001), *On algorithms for permuting large entries to the diagonal
///   of a sparse matrix*, SIAM J. Matrix Anal. Appl. 22(4), 973–996 (HSL MC64).
/// - J. W. H. Liu (1992), *The multifrontal method for sparse matrix solution: Theory and
///   practice*, SIAM Review 34(1), 82–109.
/// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
pub struct ComplexSparseLu<F: Float> {
    symbolic: SymbolicLu,
    factorized: bool,

    l_re: DeviceVec<F>,
    l_im: DeviceVec<F>,
    u_re: DeviceVec<F>,
    u_im: DeviceVec<F>,
    cb_re: DeviceVec<F>,
    cb_im: DeviceVec<F>,
    pivots_dev: DeviceVec<i32>,
    info_dev: DeviceVec<u32>,

    snode_meta_dev: DeviceVec<u32>,
    snode_rows_dev: DeviceVec<u32>,
    rel_maps_dev: DeviceVec<u32>,
    row_perm_dev: DeviceVec<u32>,
    col_perm_dev: DeviceVec<u32>,
    a_to_l_src_dev: DeviceVec<u32>,
    a_to_l_dst_dev: DeviceVec<u32>,
    a_to_u_src_dev: DeviceVec<u32>,
    a_to_u_dst_dev: DeviceVec<u32>,
    level_gathers_dev: Vec<GatherTriple>,
    level_zero_cb_dev: Vec<(DeviceVec<u32>, usize)>,
    level_extend_dev: LevelExtendBatches,
    level_small_factor_dev: Vec<(DeviceVec<u32>, usize)>,
    level_large_factor: Vec<Vec<usize>>,
    level_small_solve_dev: Vec<(DeviceVec<u32>, usize)>,
    level_large_solve: Vec<Vec<usize>>,

    // Preallocated single-RHS solve workspace (avoids per-solve GPU allocations).
    solve_y_re: DeviceVec<F>,
    solve_y_im: DeviceVec<F>,
    solve_fw_re: DeviceVec<F>,
    solve_fw_im: DeviceVec<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexSparseLu<F> {
    /// Run symbolic LU analysis on a square 0-based CSR sparsity pattern
    /// `(n, row_ptr, col_ind)` and preallocate GPU workspaces.
    ///
    /// Computes bipartite diagonal matching (default [`SparseLuConfig`]) and fill-reducing
    /// ordering `ordering` via [`SymbolicLu::analyze_with_config`], then uploads supernode
    /// metadata and level-scheduled gather/extend-add tables to the GPU.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate and upload device tables.
    /// - `n`: matrix dimension (number of rows and columns).
    /// - `row_ptr`: 0-based CSR row pointer array of length `n + 1`.
    /// - `col_ind`: 0-based CSR column index array of length `row_ptr[n]`.
    /// - `ordering`: fill-reducing permutation strategy (e.g., [`Ordering::Amd`],
    ///   [`Ordering::Colamd`], [`Ordering::NestedDissection`], or [`Ordering::Natural`]).
    ///
    /// # Returns
    ///
    /// An unfactorized [`ComplexSparseLu`] solver with preallocated GPU workspaces.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidCsr`] if `(n, row_ptr, col_ind)` is not a valid CSR pattern.
    /// - [`LibreSparseError::InvalidConfig`] if `ordering` is invalid.
    ///
    /// # References
    ///
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, & J. W. H. Liu (1999),
    ///   *SuperLU*, SIAM J. Matrix Anal. Appl. 20(3), 720–755.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn analyze(
        client: &Client,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze")?;
        let cfg = SparseLuConfig {
            ordering,
            ..Default::default()
        };
        let sym = SymbolicLu::analyze_with_config(n, row_ptr, col_ind, &cfg)?;
        Ok(Self::from_symbolic(client, sym))
    }

    /// Run symbolic LU analysis directly on a device-resident [`ComplexCsrMatrix`] and
    /// preallocate GPU workspaces.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to read the pattern and allocate device buffers.
    /// - `a`: square `n × n` general complex [`ComplexCsrMatrix`].
    /// - `ordering`: fill-reducing ordering strategy (e.g., [`Ordering::Amd`] or
    ///   [`Ordering::Colamd`]).
    ///
    /// # Returns
    ///
    /// An unfactorized [`ComplexSparseLu`] solver ready for [`factorize`](Self::factorize).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::InvalidConfig`] if symbolic
    ///   analysis fails.
    /// - [`LibreSparseError::DeviceError`] if reading the sparsity pattern from the device fails.
    ///
    /// # References
    ///
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, & J. W. H. Liu (1999),
    ///   *SuperLU*, SIAM J. Matrix Anal. Appl. 20(3), 720–755.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn analyze_csr(
        client: &Client,
        a: &ComplexCsrMatrix<F>,
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseLu::analyze_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let (rp, ci) = a.pattern_to_host(client)?;
        Self::analyze(client, a.nrows(), &rp, &ci, ordering)
    }

    /// Construct a [`ComplexSparseLu`] solver from a precomputed [`SymbolicLu`] plan (including
    /// plans built with custom [`SparseLuConfig`] or MC64 matching/equilibration via
    /// [`SymbolicLu::analyze_mc64`]), preallocating all GPU factor, pivot, contribution-block,
    /// and single-RHS solve workspaces.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate and upload device buffers.
    /// - `symbolic`: precomputed [`SymbolicLu`] analysis plan.
    ///
    /// # Returns
    ///
    /// An unfactorized [`ComplexSparseLu`] solver ready for [`factorize`](Self::factorize).
    pub fn from_symbolic(client: &Client, symbolic: SymbolicLu) -> Self {
        let l_len = symbolic.sym.l_total_elems.max(1);
        let u_len = symbolic.u_total_elems.max(1);
        let cb_len = symbolic.sym.cb_workspace_elems.max(1);
        let piv_len = symbolic.sym.n.max(1);

        let l_re = DeviceVec::<F>::zeros(client, l_len);
        let l_im = DeviceVec::<F>::zeros(client, l_len);
        let u_re = DeviceVec::<F>::zeros(client, u_len);
        let u_im = DeviceVec::<F>::zeros(client, u_len);
        let cb_re = DeviceVec::<F>::zeros(client, cb_len);
        let cb_im = DeviceVec::<F>::zeros(client, cb_len);
        let pivots_dev = DeviceVec::<i32>::zeros(client, piv_len);
        let info_dev = DeviceVec::<u32>::from_slice(client, &[0u32]);

        let mut snode_meta = Vec::with_capacity(symbolic.sym.snodes.len() * LU_META_STRIDE);
        for (s, m) in symbolic.sym.snodes.iter().enumerate() {
            snode_meta.push(m.col_start as u32);
            snode_meta.push(m.ncols as u32);
            snode_meta.push(m.nrows as u32);
            snode_meta.push(m.val_offset as u32);
            snode_meta.push(symbolic.u_offsets[s] as u32);
            snode_meta.push(m.cb_offset as u32);
            snode_meta.push(m.row_offset as u32);
            snode_meta.push(m.rel_map_offset as u32);
            snode_meta.push(m.fwd_work_offset as u32);
        }
        if snode_meta.is_empty() {
            snode_meta.push(0);
        }
        let snode_meta_dev = DeviceVec::from_slice(client, &snode_meta);

        let row_perm_u32: Vec<u32> = symbolic.row_perm.iter().map(|&p| p as u32).collect();
        let col_perm_u32: Vec<u32> = symbolic.col_perm.iter().map(|&p| p as u32).collect();

        let snode_rows_dev = DeviceVec::from_slice(client, &symbolic.sym.snode_rows_flat);
        let rel_maps_dev = DeviceVec::from_slice(client, &symbolic.sym.child_rel_maps_flat);
        let row_perm_dev = DeviceVec::from_slice(client, &row_perm_u32);
        let col_perm_dev = DeviceVec::from_slice(client, &col_perm_u32);
        let a_to_l_src_dev = DeviceVec::from_slice(client, &symbolic.a_to_l_src);
        let a_to_l_dst_dev = DeviceVec::from_slice(client, &symbolic.a_to_l_dst);
        let a_to_u_src_dev = DeviceVec::from_slice(client, &symbolic.a_to_u_src);
        let a_to_u_dst_dev = DeviceVec::from_slice(client, &symbolic.a_to_u_dst);

        let level_gathers_dev = symbolic
            .sym
            .level_fwd_gathers
            .iter()
            .map(|g| {
                (
                    DeviceVec::from_slice(client, &g.target_rows),
                    DeviceVec::from_slice(client, &g.row_ptr),
                    DeviceVec::from_slice(client, &g.src_indices),
                )
            })
            .collect();

        let num_levels = symbolic.sym.level_snodes.len();
        let mut level_zero_cb_dev = Vec::with_capacity(num_levels);
        let mut level_extend_dev = Vec::with_capacity(num_levels);
        let mut level_small_factor_dev = Vec::with_capacity(num_levels);
        let mut level_large_factor = Vec::with_capacity(num_levels);
        let mut level_small_solve_dev = Vec::with_capacity(num_levels);
        let mut level_large_solve = Vec::with_capacity(num_levels);

        for (lvl, snodes_in_lvl) in symbolic.sym.level_snodes.iter().enumerate() {
            let mut zcb = Vec::new();
            let mut sf = Vec::new();
            let mut lf = Vec::new();
            let mut ss = Vec::new();
            let mut ls = Vec::new();
            for &s in snodes_in_lvl {
                let meta = &symbolic.sym.snodes[s];
                if meta.nrows > meta.ncols {
                    zcb.push(s as u32);
                }
                if meta.ncols <= SMALL_LU_FACTOR_K
                    && meta.nrows - meta.ncols <= SMALL_LU_FACTOR_MOFF
                {
                    sf.push(s as u32);
                } else {
                    lf.push(s);
                }
                if meta.ncols <= SMALL_SOLVE_K {
                    ss.push(s as u32);
                } else {
                    ls.push(s);
                }
            }
            let zcb_n = zcb.len();
            level_zero_cb_dev.push((DeviceVec::from_slice(client, &zcb), zcb_n));
            let sf_n = sf.len();
            level_small_factor_dev.push((DeviceVec::from_slice(client, &sf), sf_n));
            level_large_factor.push(lf);
            let ss_n = ss.len();
            level_small_solve_dev.push((DeviceVec::from_slice(client, &ss), ss_n));
            level_large_solve.push(ls);

            let mut ext_batches = Vec::new();
            for batch in &symbolic.sym.level_extend_batches[lvl] {
                let mut cs = Vec::new();
                let mut ps = Vec::new();
                for (&c_u32, &p_u32) in batch.children.iter().zip(batch.parents.iter()) {
                    let c_meta = &symbolic.sym.snodes[c_u32 as usize];
                    if c_meta.nrows > c_meta.ncols {
                        cs.push(c_u32);
                        ps.push(p_u32);
                    }
                }
                let cnt = cs.len();
                if cnt > 0 {
                    ext_batches.push((
                        DeviceVec::from_slice(client, &cs),
                        DeviceVec::from_slice(client, &ps),
                        cnt,
                    ));
                }
            }
            level_extend_dev.push(ext_batches);
        }

        let y_len = symbolic.sym.n.max(1);
        let fw_len = symbolic.sym.max_fwd_work_len.max(1);
        let solve_y_re = DeviceVec::<F>::uninit(client, y_len);
        let solve_y_im = DeviceVec::<F>::uninit(client, y_len);
        let solve_fw_re = DeviceVec::<F>::uninit(client, fw_len);
        let solve_fw_im = DeviceVec::<F>::uninit(client, fw_len);

        Self {
            symbolic,
            factorized: false,
            l_re,
            l_im,
            u_re,
            u_im,
            cb_re,
            cb_im,
            pivots_dev,
            info_dev,
            snode_meta_dev,
            snode_rows_dev,
            rel_maps_dev,
            row_perm_dev,
            col_perm_dev,
            a_to_l_src_dev,
            a_to_l_dst_dev,
            a_to_u_src_dev,
            a_to_u_dst_dev,
            level_gathers_dev,
            level_zero_cb_dev,
            level_extend_dev,
            level_small_factor_dev,
            level_large_factor,
            level_small_solve_dev,
            level_large_solve,
            solve_y_re,
            solve_y_im,
            solve_fw_re,
            solve_fw_im,
        }
    }

    /// One-shot symbolic analysis and numeric GPU supernodal complex LU factorization
    /// (`P_r A P_c = L U`) of a general square [`ComplexCsrMatrix`].
    ///
    /// Equivalent to calling [`analyze_csr`](Self::analyze_csr) followed by
    /// [`factorize`](Self::factorize). For repeated factorizations on a fixed sparsity pattern,
    /// analyze once and call [`factorize`](Self::factorize) repeatedly.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used for symbolic upload and GPU factorization.
    /// - `a`: square `n × n` general complex [`ComplexCsrMatrix`].
    /// - `ordering`: fill-reducing ordering strategy (e.g., [`Ordering::Amd`] or
    ///   [`Ordering::Colamd`]).
    ///
    /// # Returns
    ///
    /// A factorized [`ComplexSparseLu`] solver ready for [`solve`](Self::solve),
    /// [`solve_op`](Self::solve_op), [`solve_mat`](Self::solve_mat), and
    /// [`solve_mat_op`](Self::solve_mat_op).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::InvalidConfig`] if symbolic
    ///   analysis fails.
    /// - [`LibreSparseError::SingularMatrix`] if an exact zero pivot is encountered.
    /// - [`LibreSparseError::DeviceError`] if GPU operations or readbacks fail.
    ///
    /// # References
    ///
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, & J. W. H. Liu (1999),
    ///   *SuperLU*, SIAM J. Matrix Anal. Appl. 20(3), 720–755.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn factorize_csr(
        client: &Client,
        a: &ComplexCsrMatrix<F>,
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "factorize_csr")?;
        let mut solver = Self::analyze_csr(client, a, ordering)?;
        solver.factorize(client, a)?;
        Ok(solver)
    }

    /// Return a reference to the underlying [`SymbolicLu`] analysis plan.
    ///
    /// # Returns
    ///
    /// Shared reference to the [`SymbolicLu`] plan (containing row/column permutations `row_perm`
    /// and `col_perm`, supernode descriptors, and factor storage layout).
    pub fn symbolic(&self) -> &SymbolicLu {
        &self.symbolic
    }

    /// Run numeric GPU supernodal multifrontal complex LU factorization (`P_r A P_c = L U`)
    /// with intra-supernode partial pivoting and zero per-supernode host synchronizations.
    ///
    /// # Algorithm
    ///
    /// 1. Clears `L`, `U`, and the device status flag, and scatters `a`'s values into the
    ///    supernodal lower (`L`) and upper (`U`) panels.
    /// 2. Sweeps bottom-up across elimination-tree levels:
    ///    - Zeroes contribution blocks (`CB`) and executes conflict-free batched child-to-parent
    ///      extend-add kernels updating `L`, `U`, and parent `CB`.
    ///    - Factors small supernodes (`k_s ≤ 24`, `m_off ≤ 48`) in a single batched
    ///      shared-memory kernel (`zgetrf` with partial pivoting, `L₂₁` & `U₁₂` triangular
    ///      solves, and Schur update `CB += L₂₁ U₁₂`).
    ///    - Factors large supernodes via blocked GPU BLAS-3 (`zgetrf`, `zlaswp`, `ztrsm`,
    ///      `zgemm`).
    /// 3. Reads back a single 1-`u32` status flag at the end to verify non-singularity.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU kernels and read back status.
    /// - `a`: square `n × n` general complex [`ComplexCsrMatrix`] matching the analyzed sparsity
    ///   pattern.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success, marking the solver as factorized and ready for solve calls.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() != n` or `a.ncols() != n`.
    /// - [`LibreSparseError::SingularMatrix`] if a zero pivot is encountered (carrying the
    ///   1-based column index in `pivot`).
    /// - [`LibreSparseError::DeviceError`] if GPU operations or status readback fail.
    ///
    /// # References
    ///
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, & J. W. H. Liu (1999),
    ///   *A supernodal approach to sparse partial pivoting*, SIAM J. Matrix Anal. Appl. 20(3),
    ///   720–755 (SuperLU).
    /// - J. W. H. Liu (1992), *The multifrontal method for sparse matrix solution: Theory and
    ///   practice*, SIAM Review 34(1), 82–109.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn factorize(&mut self, client: &Client, a: &ComplexCsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        let n = self.symbolic.sym.n;
        if a.nrows() != n || a.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseLu::factorize",
                expected: n,
                actual: a.nrows(),
            });
        }
        if n == 0 {
            self.factorized = true;
            return Ok(());
        }

        self.l_re.fill_zero(client);
        self.l_im.fill_zero(client);
        self.u_re.fill_zero(client);
        self.u_im.fill_zero(client);
        self.info_dev.fill_zero(client);

        let l_cnt = self.symbolic.a_to_l_src.len();
        if l_cnt > 0 {
            let (cc, cd) = launch_config_1d(l_cnt);
            unsafe {
                scatter_complex_raw_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    a.val_re_arg(),
                    a.val_im_arg(),
                    self.a_to_l_src_dev.as_arg(),
                    self.a_to_l_dst_dev.as_arg(),
                    self.l_re.as_arg(),
                    self.l_im.as_arg(),
                    l_cnt as u32,
                );
            }
        }
        let u_cnt = self.symbolic.a_to_u_src.len();
        if u_cnt > 0 {
            let (cc, cd) = launch_config_1d(u_cnt);
            unsafe {
                scatter_complex_raw_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    a.val_re_arg(),
                    a.val_im_arg(),
                    self.a_to_u_src_dev.as_arg(),
                    self.a_to_u_dst_dev.as_arg(),
                    self.u_re.as_arg(),
                    self.u_im.as_arg(),
                    u_cnt as u32,
                );
            }
        }

        let (l_re_buf, l_im_buf) = (
            RawBuf::new(self.l_re.handle(), self.l_re.len()),
            RawBuf::new(self.l_im.handle(), self.l_im.len()),
        );
        let (u_re_buf, u_im_buf) = (
            RawBuf::new(self.u_re.handle(), self.u_re.len()),
            RawBuf::new(self.u_im.handle(), self.u_im.len()),
        );
        let (cb_re_buf, cb_im_buf) = (
            RawBuf::new(self.cb_re.handle(), self.cb_re.len()),
            RawBuf::new(self.cb_im.handle(), self.cb_im.len()),
        );
        let piv_buf = RawBuf::new(self.pivots_dev.handle(), self.pivots_dev.len());
        let info_buf = RawBuf::new(self.info_dev.handle(), 1);
        let c_one = Complex::<F>::one();

        for lvl in 0..self.symbolic.sym.level_snodes.len() {
            // 1. Batched CB zeroing.
            let (ref zcb_dev, zcb_n) = self.level_zero_cb_dev[lvl];
            let mut base = 0usize;
            while base < zcb_n {
                let chunk = (zcb_n - base).min(MAX_BATCH_GRID_X);
                unsafe {
                    batched_zero_complex_cb_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(chunk as u32, 1, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        self.cb_re.as_arg(),
                        self.cb_im.as_arg(),
                        self.snode_meta_dev.as_arg(),
                        zcb_dev.as_arg(),
                        base as u32,
                        LU_META_STRIDE,
                        5usize,
                    );
                }
                base += chunk;
            }

            // 2. Batched conflict-free extend-add.
            for &(ref cs_dev, ref ps_dev, cnt) in &self.level_extend_dev[lvl] {
                let mut eb = 0usize;
                while eb < cnt {
                    let chunk = (cnt - eb).min(MAX_BATCH_GRID_X);
                    unsafe {
                        batched_extend_add_lu_cb_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(chunk as u32, 1, 1),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            self.cb_re.as_arg(),
                            self.cb_im.as_arg(),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            self.u_re.as_arg(),
                            self.u_im.as_arg(),
                            self.rel_maps_dev.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            cs_dev.as_arg(),
                            ps_dev.as_arg(),
                            eb as u32,
                        );
                    }
                    eb += chunk;
                }
            }

            // 3. Batched small-supernode LU factorization (k_s <= 24, 64 threads/CTA).
            let (ref sf_dev, sf_n) = self.level_small_factor_dev[lvl];
            let mut sb = 0usize;
            while sb < sf_n {
                let chunk = (sf_n - sb).min(MAX_BATCH_GRID_X);
                unsafe {
                    batched_zlu_small_snode_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(chunk as u32, 1, 1),
                        CubeDim::new_1d(64),
                        self.l_re.as_arg(),
                        self.l_im.as_arg(),
                        self.u_re.as_arg(),
                        self.u_im.as_arg(),
                        self.cb_re.as_arg(),
                        self.cb_im.as_arg(),
                        self.pivots_dev.as_arg(),
                        self.info_dev.as_arg(),
                        self.snode_meta_dev.as_arg(),
                        sf_dev.as_arg(),
                        sb as u32,
                    );
                }
                sb += chunk;
            }

            // 4. Large supernodes (k_s > 24): zero-sync BLAS-3 path.
            for &s in &self.level_large_factor[lvl] {
                let meta = &self.symbolic.sym.snodes[s];
                let k_s = meta.ncols;
                let nrows = meta.nrows;
                let m_off = nrows - k_s;
                let u_off = self.symbolic.u_offsets[s];

                zgetrf_submatrix_device_status::<F>(
                    client,
                    k_s,
                    k_s,
                    l_re_buf,
                    l_im_buf,
                    meta.val_offset,
                    nrows,
                    piv_buf,
                    meta.col_start,
                    info_buf,
                    meta.col_start,
                );

                if m_off > 0 {
                    zlaswp_submatrix_raw::<F>(
                        client,
                        u_re_buf,
                        u_im_buf,
                        u_off,
                        k_s,
                        m_off,
                        piv_buf,
                        meta.col_start,
                        0,
                        k_s,
                        false,
                    );
                    ztrsm_submatrix(
                        client,
                        Side::Left,
                        Uplo::Lower,
                        ComplexOp::NoTrans,
                        Diag::Unit,
                        k_s,
                        m_off,
                        c_one,
                        l_re_buf,
                        l_im_buf,
                        meta.val_offset,
                        nrows,
                        u_re_buf,
                        u_im_buf,
                        u_off,
                        k_s,
                    );
                    ztrsm_submatrix(
                        client,
                        Side::Right,
                        Uplo::Upper,
                        ComplexOp::NoTrans,
                        Diag::NonUnit,
                        m_off,
                        k_s,
                        c_one,
                        l_re_buf,
                        l_im_buf,
                        meta.val_offset,
                        nrows,
                        l_re_buf,
                        l_im_buf,
                        meta.val_offset + k_s,
                        nrows,
                    );
                    zgemm_submatrix(
                        client,
                        ComplexOp::NoTrans,
                        ComplexOp::NoTrans,
                        m_off,
                        m_off,
                        k_s,
                        c_one,
                        l_re_buf,
                        l_im_buf,
                        meta.val_offset + k_s,
                        nrows,
                        u_re_buf,
                        u_im_buf,
                        u_off,
                        k_s,
                        c_one,
                        cb_re_buf,
                        cb_im_buf,
                        meta.cb_offset,
                        m_off,
                    );
                }
            }
        }

        // Single host sync at end to verify non-singularity across all supernodes.
        let info_val = self.info_dev.to_vec(client)?[0] as usize;
        if info_val > 0 {
            return Err(LibreSparseError::SingularMatrix { pivot: info_val });
        }

        self.factorized = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_raw(
        &self,
        client: &Client,
        op: ComplexOp,
        nrhs: usize,
        b_re: RawBuf<'_>,
        b_im: RawBuf<'_>,
        ldb: usize,
        x_re: RawBuf<'_>,
        x_im: RawBuf<'_>,
        ldx: usize,
    ) -> Result<()> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("ComplexSparseLu::solve"));
        }
        let n = self.symbolic.sym.n;
        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        let work_ld = self.symbolic.sym.max_fwd_work_len.max(1);
        let y_multi = if nrhs > 1 {
            Some(ComplexDenseMatrix::<F>::uninit(client, n, nrhs))
        } else {
            None
        };
        let fw_multi = if nrhs > 1 {
            Some(ComplexDenseMatrix::<F>::uninit(client, work_ld, nrhs))
        } else {
            None
        };
        let (y_re, y_im) = match &y_multi {
            Some(m) => m.raw_bufs(),
            None => (
                RawBuf::new(self.solve_y_re.handle(), self.solve_y_re.len()),
                RawBuf::new(self.solve_y_im.handle(), self.solve_y_im.len()),
            ),
        };
        let (fw_re, fw_im) = match &fw_multi {
            Some(m) => m.raw_bufs(),
            None => (
                RawBuf::new(self.solve_fw_re.handle(), self.solve_fw_re.len()),
                RawBuf::new(self.solve_fw_im.handle(), self.solve_fw_im.len()),
            ),
        };
        let (l_re_buf, l_im_buf) = (
            RawBuf::new(self.l_re.handle(), self.l_re.len()),
            RawBuf::new(self.l_im.handle(), self.l_im.len()),
        );
        let (u_re_buf, u_im_buf) = (
            RawBuf::new(self.u_re.handle(), self.u_re.len()),
            RawBuf::new(self.u_im.handle(), self.u_im.len()),
        );
        let piv_buf = RawBuf::new(self.pivots_dev.handle(), self.pivots_dev.len());
        let c_one = Complex::one();
        let c_zero = Complex::zero();
        let c_neg_one = Complex::from_real(-F::one());
        let (cc_p, cd_p) = launch_config_1d(n * nrhs);
        let op_mode: u32 = match op {
            ComplexOp::NoTrans => 0,
            ComplexOp::Trans => 1,
            ComplexOp::ConjTrans => 2,
        };

        // 1. Input permutation: y = P_r b (NoTrans) or y = P_c^T b (Trans / ConjTrans).
        let in_perm = if op_mode == 0 {
            &self.row_perm_dev
        } else {
            &self.col_perm_dev
        };
        unsafe {
            permute_complex_rows_kernel::launch_unchecked::<F>(
                client,
                cc_p.clone(),
                cd_p,
                b_re.as_arg(),
                b_im.as_arg(),
                y_re.as_arg(),
                y_im.as_arg(),
                in_perm.as_arg(),
                n as u32,
                nrhs as u32,
                ldb as u32,
                n as u32,
                false,
            );
        }

        // 2. Forward solve (bottom-up: L for NoTrans, op(U) for Trans/ConjTrans).
        for lvl in 0..self.symbolic.sym.level_snodes.len() {
            let (ref ss_dev, ss_n) = self.level_small_solve_dev[lvl];
            let mut sb = 0usize;
            while sb < ss_n {
                let chunk = (ss_n - sb).min(MAX_BATCH_GRID_X);
                unsafe {
                    batched_zlu_fwd_snode_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(chunk as u32, nrhs as u32, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        self.l_re.as_arg(),
                        self.l_im.as_arg(),
                        self.u_re.as_arg(),
                        self.u_im.as_arg(),
                        self.pivots_dev.as_arg(),
                        y_re.as_arg(),
                        y_im.as_arg(),
                        fw_re.as_arg(),
                        fw_im.as_arg(),
                        self.snode_meta_dev.as_arg(),
                        ss_dev.as_arg(),
                        sb as u32,
                        n as u32,
                        work_ld as u32,
                        op_mode,
                    );
                }
                sb += chunk;
            }
            for &s in &self.level_large_solve[lvl] {
                let meta = &self.symbolic.sym.snodes[s];
                let k_s = meta.ncols;
                let nrows = meta.nrows;
                let m_off = nrows - k_s;
                let u_off = self.symbolic.u_offsets[s];
                if op_mode == 0 {
                    zlaswp_submatrix_raw::<F>(
                        client,
                        y_re,
                        y_im,
                        meta.col_start,
                        n,
                        nrhs,
                        piv_buf,
                        meta.col_start,
                        0,
                        k_s,
                        false,
                    );
                    ztrsm_submatrix(
                        client,
                        Side::Left,
                        Uplo::Lower,
                        ComplexOp::NoTrans,
                        Diag::Unit,
                        k_s,
                        nrhs,
                        c_one,
                        l_re_buf,
                        l_im_buf,
                        meta.val_offset,
                        nrows,
                        y_re,
                        y_im,
                        meta.col_start,
                        n,
                    );
                    if m_off > 0 {
                        zgemm_submatrix(
                            client,
                            ComplexOp::NoTrans,
                            ComplexOp::NoTrans,
                            m_off,
                            nrhs,
                            k_s,
                            c_one,
                            l_re_buf,
                            l_im_buf,
                            meta.val_offset + k_s,
                            nrows,
                            y_re,
                            y_im,
                            meta.col_start,
                            n,
                            c_zero,
                            fw_re,
                            fw_im,
                            meta.fwd_work_offset,
                            work_ld,
                        );
                    }
                } else {
                    ztrsm_submatrix(
                        client,
                        Side::Left,
                        Uplo::Upper,
                        op,
                        Diag::NonUnit,
                        k_s,
                        nrhs,
                        c_one,
                        l_re_buf,
                        l_im_buf,
                        meta.val_offset,
                        nrows,
                        y_re,
                        y_im,
                        meta.col_start,
                        n,
                    );
                    if m_off > 0 {
                        zgemm_submatrix(
                            client,
                            op,
                            ComplexOp::NoTrans,
                            m_off,
                            nrhs,
                            k_s,
                            c_one,
                            u_re_buf,
                            u_im_buf,
                            u_off,
                            k_s,
                            y_re,
                            y_im,
                            meta.col_start,
                            n,
                            c_zero,
                            fw_re,
                            fw_im,
                            meta.fwd_work_offset,
                            work_ld,
                        );
                    }
                }
            }
            let nt = self.symbolic.sym.level_fwd_gathers[lvl].target_rows.len();
            if nt > 0 {
                let (ref t_dev, ref rp_dev, ref src_dev) = self.level_gathers_dev[lvl];
                let (cc, cd) = launch_config_1d(nt * nrhs);
                unsafe {
                    level_fwd_gather_sub_complex_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        t_dev.as_arg(),
                        rp_dev.as_arg(),
                        src_dev.as_arg(),
                        fw_re.as_arg(),
                        fw_im.as_arg(),
                        y_re.as_arg(),
                        y_im.as_arg(),
                        nt as u32,
                        nrhs as u32,
                        work_ld as u32,
                        n as u32,
                    );
                }
            }
        }

        // 3. Backward solve (top-down: U for NoTrans, op(L) for Trans/ConjTrans).
        for lvl in (0..self.symbolic.sym.level_snodes.len()).rev() {
            let (ref ss_dev, ss_n) = self.level_small_solve_dev[lvl];
            let mut sb = 0usize;
            while sb < ss_n {
                let chunk = (ss_n - sb).min(MAX_BATCH_GRID_X);
                unsafe {
                    batched_zlu_bwd_snode_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(chunk as u32, nrhs as u32, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        self.l_re.as_arg(),
                        self.l_im.as_arg(),
                        self.u_re.as_arg(),
                        self.u_im.as_arg(),
                        self.pivots_dev.as_arg(),
                        self.snode_rows_dev.as_arg(),
                        y_re.as_arg(),
                        y_im.as_arg(),
                        self.snode_meta_dev.as_arg(),
                        ss_dev.as_arg(),
                        sb as u32,
                        n as u32,
                        op_mode,
                    );
                }
                sb += chunk;
            }
            for &s in &self.level_large_solve[lvl] {
                let meta = &self.symbolic.sym.snodes[s];
                let k_s = meta.ncols;
                let nrows = meta.nrows;
                let m_off = nrows - k_s;
                let u_off = self.symbolic.u_offsets[s];
                if m_off > 0 {
                    let (cc, cd) = launch_config_1d(m_off * nrhs);
                    unsafe {
                        gather_snode_rows_complex_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            cd,
                            self.snode_rows_dev.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            fw_re.as_arg(),
                            fw_im.as_arg(),
                            (meta.row_offset + k_s) as u32,
                            m_off as u32,
                            nrhs as u32,
                            n as u32,
                            0u32,
                            work_ld as u32,
                        );
                    }
                    if op_mode == 0 {
                        zgemm_submatrix(
                            client,
                            ComplexOp::NoTrans,
                            ComplexOp::NoTrans,
                            k_s,
                            nrhs,
                            m_off,
                            c_neg_one,
                            u_re_buf,
                            u_im_buf,
                            u_off,
                            k_s,
                            fw_re,
                            fw_im,
                            0,
                            work_ld,
                            c_one,
                            y_re,
                            y_im,
                            meta.col_start,
                            n,
                        );
                    } else {
                        zgemm_submatrix(
                            client,
                            op,
                            ComplexOp::NoTrans,
                            k_s,
                            nrhs,
                            m_off,
                            c_neg_one,
                            l_re_buf,
                            l_im_buf,
                            meta.val_offset + k_s,
                            nrows,
                            fw_re,
                            fw_im,
                            0,
                            work_ld,
                            c_one,
                            y_re,
                            y_im,
                            meta.col_start,
                            n,
                        );
                    }
                }
                if op_mode == 0 {
                    ztrsm_submatrix(
                        client,
                        Side::Left,
                        Uplo::Upper,
                        ComplexOp::NoTrans,
                        Diag::NonUnit,
                        k_s,
                        nrhs,
                        c_one,
                        l_re_buf,
                        l_im_buf,
                        meta.val_offset,
                        nrows,
                        y_re,
                        y_im,
                        meta.col_start,
                        n,
                    );
                } else {
                    ztrsm_submatrix(
                        client,
                        Side::Left,
                        Uplo::Lower,
                        op,
                        Diag::Unit,
                        k_s,
                        nrhs,
                        c_one,
                        l_re_buf,
                        l_im_buf,
                        meta.val_offset,
                        nrows,
                        y_re,
                        y_im,
                        meta.col_start,
                        n,
                    );
                    zlaswp_submatrix_raw::<F>(
                        client,
                        y_re,
                        y_im,
                        meta.col_start,
                        n,
                        nrhs,
                        piv_buf,
                        meta.col_start,
                        0,
                        k_s,
                        true,
                    );
                }
            }
        }

        // 4. Output unpermutation: x = P_c z (NoTrans) or x = P_r z (Trans / ConjTrans).
        let out_perm = if op_mode == 0 {
            &self.col_perm_dev
        } else {
            &self.row_perm_dev
        };
        unsafe {
            permute_complex_rows_kernel::launch_unchecked::<F>(
                client,
                cc_p,
                cd_p,
                y_re.as_arg(),
                y_im.as_arg(),
                x_re.as_arg(),
                x_im.as_arg(),
                out_perm.as_arg(),
                n as u32,
                nrhs as u32,
                n as u32,
                ldx as u32,
                true,
            );
        }
        Ok(())
    }

    /// Solve `A x = b` for a single complex right-hand side vector using the previously computed
    /// `P_r A P_c = L U` factorization.
    ///
    /// Convenience wrapper around [`solve_op`](Self::solve_op) with [`ComplexOp::NoTrans`].
    /// Executes entirely on the GPU with zero per-solve allocations.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU solve kernels.
    /// - `b`: right-hand side complex vector of length `n`.
    /// - `x`: output complex vector of length `n` receiving `A⁻¹ b`.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`factorize`](Self::factorize) has not yet
    ///   succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != n` or `x.len() != n`.
    ///
    /// # References
    ///
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, & J. W. H. Liu (1999),
    ///   *SuperLU*, SIAM J. Matrix Anal. Appl. 20(3), 720–755.
    pub fn solve(
        &self,
        client: &Client,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        self.solve_op(client, ComplexOp::NoTrans, b, x)
    }

    /// Solve `op(A) x = b` for a single complex right-hand side vector, where `op(A)` is
    /// `A` ([`ComplexOp::NoTrans`]), `Aᵀ` ([`ComplexOp::Trans`]), or `Aᴴ`
    /// ([`ComplexOp::ConjTrans`]).
    ///
    /// Reuses the single `P_r A P_c = L U` factorization to solve forward (`A x = b`),
    /// transpose (`Aᵀ x = b`), or adjoint/Hermitian-transpose (`Aᴴ x = b`) systems entirely on
    /// the GPU with zero workspace allocations (crucial for adjoint sensitivity analysis and
    /// two-sided Krylov/eigenproblem workflows).
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU solve kernels.
    /// - `op`: operator mode ([`ComplexOp::NoTrans`], [`ComplexOp::Trans`], or
    ///   [`ComplexOp::ConjTrans`]).
    /// - `b`: right-hand side complex vector of length `n`.
    /// - `x`: output complex vector of length `n` receiving `op(A)⁻¹ b`.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`factorize`](Self::factorize) has not yet
    ///   succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != n` or `x.len() != n`.
    ///
    /// # References
    ///
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, & J. W. H. Liu (1999),
    ///   *SuperLU*, SIAM J. Matrix Anal. Appl. 20(3), 720–755.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn solve_op(
        &self,
        client: &Client,
        op: ComplexOp,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_op")?;
        let n = self.symbolic.sym.n;
        if b.len() != n || x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseLu::solve_op",
                expected: n,
                actual: b.len(),
            });
        }
        let (b_re, b_im) = b.raw_bufs();
        let (x_re, x_im) = x.raw_bufs();
        self.solve_raw(client, op, 1, b_re, b_im, n, x_re, x_im, n)
    }

    /// Solve `A X = B` for multiple complex right-hand sides simultaneously on the GPU.
    ///
    /// Convenience wrapper around [`solve_mat_op`](Self::solve_mat_op) with
    /// [`ComplexOp::NoTrans`].
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU solve kernels.
    /// - `b`: `n × nrhs` right-hand side [`ComplexDenseMatrix`].
    /// - `x`: `n × nrhs` output [`ComplexDenseMatrix`] receiving `A⁻¹ B`.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`factorize`](Self::factorize) has not yet
    ///   succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != n`, `x.nrows() != n`, or
    ///   `x.ncols() != b.ncols()`.
    ///
    /// # References
    ///
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, & J. W. H. Liu (1999),
    ///   *SuperLU*, SIAM J. Matrix Anal. Appl. 20(3), 720–755.
    pub fn solve_mat(
        &self,
        client: &Client,
        b: &ComplexDenseMatrix<F>,
        x: &mut ComplexDenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        self.solve_mat_op(client, ComplexOp::NoTrans, b, x)
    }

    /// Solve `op(A) X = B` for multiple complex right-hand sides simultaneously on the GPU,
    /// where `op(A)` is `A` ([`ComplexOp::NoTrans`]), `Aᵀ` ([`ComplexOp::Trans`]), or `Aᴴ`
    /// ([`ComplexOp::ConjTrans`]).
    ///
    /// Batches all `nrhs = b.ncols()` columns through the supernodal triangular sweeps using
    /// GPU BLAS-3 kernels.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU solve kernels.
    /// - `op`: operator mode ([`ComplexOp::NoTrans`], [`ComplexOp::Trans`], or
    ///   [`ComplexOp::ConjTrans`]).
    /// - `b`: `n × nrhs` right-hand side [`ComplexDenseMatrix`].
    /// - `x`: `n × nrhs` output [`ComplexDenseMatrix`] receiving `op(A)⁻¹ B`.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::NotFactorized`] if [`factorize`](Self::factorize) has not yet
    ///   succeeded.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != n`, `x.nrows() != n`, or
    ///   `x.ncols() != b.ncols()`.
    ///
    /// # References
    ///
    /// - J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li, & J. W. H. Liu (1999),
    ///   *SuperLU*, SIAM J. Matrix Anal. Appl. 20(3), 720–755.
    /// - T. A. Davis (2006), *Direct Methods for Sparse Linear Systems*, SIAM.
    pub fn solve_mat_op(
        &self,
        client: &Client,
        op: ComplexOp,
        b: &ComplexDenseMatrix<F>,
        x: &mut ComplexDenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat_op")?;
        let n = self.symbolic.sym.n;
        if b.nrows() != n || x.nrows() != n || x.ncols() != b.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseLu::solve_mat_op",
                expected: n * b.ncols(),
                actual: x.nrows() * x.ncols(),
            });
        }
        let (b_re, b_im) = b.raw_bufs();
        let (x_re, x_im) = x.raw_bufs();
        self.solve_raw(
            client,
            op,
            b.ncols(),
            b_re,
            b_im,
            b.ld(),
            x_re,
            x_im,
            x.ld(),
        )
    }
}

// ============================================================================
// 4. ComplexSparseQr (Multifrontal Complex Sparse QR: A P_c = Q R)
// ============================================================================

const QR_META_STRIDE: usize = 15;
const SMALL_QR_FACTOR_H: usize = 384;
const SMALL_QR_FACTOR_W: usize = 128;
const SMALL_QR_APPLY_H: usize = 512;
const SMALL_QR_APPLY_P: usize = 512;
const SMALL_QR_BWD_K: usize = 256;

/// Single-launch zero fill of a complex raw buffer pair `(re, im)` of length `len`.
#[cube(launch_unchecked)]
fn zero_complex_raw_kernel<F: Float>(re: &mut [F], im: &mut [F], len_u32: u32) {
    let tid = ABSOLUTE_POS;
    if tid < len_u32 as usize {
        re[tid] = F::new(0.0_f32);
        im[tid] = F::new(0.0_f32);
    }
}

/// Single-launch flat scatter of original RHS rows `B[orig_src[i], col]` into
/// `rhs_front[orig_dst[i], col]` across all fronts.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn scatter_qr_rhs_orig_flat_kernel<F: Float>(
    orig_src: &[u32],
    orig_dst: &[u32],
    b_re: &[F],
    b_im: &[F],
    rhs_re: &mut [F],
    rhs_im: &mut [F],
    count_u32: u32,
    nrhs_u32: u32,
    ldb_u32: u32,
    rhs_ld_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let count = count_u32 as usize;
    if tid < count * (nrhs_u32 as usize) {
        let i = tid % count;
        let col = tid / count;
        let s_idx = orig_src[i] as usize + col * (ldb_u32 as usize);
        let d_idx = orig_dst[i] as usize + col * (rhs_ld_u32 as usize);
        rhs_re[d_idx] = b_re[s_idx];
        rhs_im[d_idx] = b_im[s_idx];
    }
}

/// Batched small-front complex Householder QR factorization + fused parent CB scatter
/// (`1 CTA of 256 threads / front`, `h_s <= 384`, `w_s <= 128`, 10.3 KB SMEM f64 / 5.1 KB f32).
///
/// `front_meta` stride 15:
/// `[col_start, k_s, w_s, h_s, p_s, eff_r_cb, front_off, tau_off, rhs_off, row_off, rel_off,
///   p_front_off, p_h, child_row_start, p_rhs_off]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zqr_small_front_kernel<F: Float>(
    front_re: &mut [F],
    front_im: &mut [F],
    tau_re: &mut [F],
    tau_im: &mut [F],
    rel_maps: &[u32],
    front_meta: &[u32],
    batch_snodes: &[u32],
    base_idx_u32: u32,
) {
    let s = batch_snodes[base_idx_u32 as usize + CUBE_POS_X as usize] as usize;
    let m_base = s * 15usize;
    let k_s = front_meta[m_base + 1usize] as usize;
    let w_s = front_meta[m_base + 2usize] as usize;
    let h_s = front_meta[m_base + 3usize] as usize;
    let p_s = front_meta[m_base + 4usize] as usize;
    let eff_r_cb = front_meta[m_base + 5usize] as usize;
    let front_off = front_meta[m_base + 6usize] as usize;
    let tau_off = front_meta[m_base + 7usize] as usize;
    let rel_off = front_meta[m_base + 10usize] as usize;
    let p_front_off = front_meta[m_base + 11usize] as usize;
    let p_h = front_meta[m_base + 12usize] as usize;
    let child_row_start = front_meta[m_base + 13usize] as usize;

    let tid = UNIT_POS_X as usize; // 0..256
    let col_grp = tid >> 2usize; // 0..64
    let lane = tid & 3usize; // 0..4
    let g_base = col_grp * 4usize;

    let mut s_re = Shared::<[F]>::new_slice(256usize);
    let mut s_im = Shared::<[F]>::new_slice(256usize);
    let mut s_vr = Shared::<[F]>::new_slice(SMALL_QR_FACTOR_H);
    let mut s_vi = Shared::<[F]>::new_slice(SMALL_QR_FACTOR_H);
    let mut s_scalars = Shared::<[F]>::new_slice(4usize);

    let mut k = 0usize;
    while k < p_s {
        let col_k = front_off + k * h_s;
        let mut acc = F::new(0.0_f32);
        let mut r = k + 1usize + tid;
        while r < h_s {
            let ar = front_re[col_k + r];
            let ai = front_im[col_k + r];
            acc += ar * ar + ai * ai;
            r += 256usize;
        }
        s_re[tid] = acc;
        sync_cube();
        #[unroll]
        for step in 0..8usize {
            let st = 128usize >> step;
            if tid < st {
                s_re[tid] = s_re[tid] + s_re[tid + st];
            }
            sync_cube();
        }

        if tid == 0 {
            let sigma = s_re[0];
            let x0r = front_re[col_k + k];
            let x0i = front_im[col_k + k];
            if sigma == F::new(0.0_f32) && x0i == F::new(0.0_f32) {
                tau_re[tau_off + k] = F::new(0.0_f32);
                tau_im[tau_off + k] = F::new(0.0_f32);
                s_scalars[0] = F::new(0.0_f32);
                s_scalars[1] = F::new(0.0_f32);
                s_scalars[2] = F::new(0.0_f32);
                s_scalars[3] = F::new(0.0_f32);
            } else {
                let norm = F::sqrt(x0r * x0r + x0i * x0i + sigma);
                let beta = if x0r >= F::new(0.0_f32) { -norm } else { norm };
                let tr = (beta - x0r) / beta;
                let ti = -x0i / beta;
                let dr = x0r - beta;
                let di = x0i;
                let sr = zinv_re::<F>(dr, di);
                let si = zinv_im::<F>(dr, di);
                front_re[col_k + k] = beta;
                front_im[col_k + k] = F::new(0.0_f32);
                tau_re[tau_off + k] = tr;
                tau_im[tau_off + k] = ti;
                s_scalars[0] = tr;
                s_scalars[1] = ti;
                s_scalars[2] = sr;
                s_scalars[3] = si;
            }
        }
        sync_cube();

        let tr = s_scalars[0];
        let ti = s_scalars[1];
        let sr = s_scalars[2];
        let si = s_scalars[3];

        if tr != F::new(0.0_f32) || ti != F::new(0.0_f32) {
            let mut rr = k + 1usize + tid;
            while rr < h_s {
                let ar = front_re[col_k + rr];
                let ai = front_im[col_k + rr];
                let vr = ar * sr - ai * si;
                let vi = ar * si + ai * sr;
                front_re[col_k + rr] = vr;
                front_im[col_k + rr] = vi;
                s_vr[rr] = vr;
                s_vi[rr] = vi;
                rr += 256usize;
            }
            sync_cube();

            let ctau_r = tr;
            let ctau_i = -ti;
            let mut c_base = k + 1usize;
            while c_base < w_s {
                let c = c_base + col_grp;
                let mut dot_r = F::new(0.0_f32);
                let mut dot_i = F::new(0.0_f32);
                if c < w_s {
                    let col_c = front_off + c * h_s;
                    if lane == 0 {
                        dot_r = front_re[col_c + k];
                        dot_i = front_im[col_c + k];
                    }
                    let mut r2 = k + 1usize + lane;
                    while r2 < h_s {
                        let vr = s_vr[r2];
                        let vi = s_vi[r2];
                        let xr = front_re[col_c + r2];
                        let xi = front_im[col_c + r2];
                        dot_r += vr * xr + vi * xi;
                        dot_i += vr * xi - vi * xr;
                        r2 += 4usize;
                    }
                }
                s_re[g_base + lane] = dot_r;
                s_im[g_base + lane] = dot_i;
                sync_cube();
                if lane < 2usize {
                    s_re[g_base + lane] = s_re[g_base + lane] + s_re[g_base + lane + 2usize];
                    s_im[g_base + lane] = s_im[g_base + lane] + s_im[g_base + lane + 2usize];
                }
                sync_cube();
                if lane == 0usize {
                    s_re[g_base] = s_re[g_base] + s_re[g_base + 1usize];
                    s_im[g_base] = s_im[g_base] + s_im[g_base + 1usize];
                }
                sync_cube();
                if c < w_s {
                    let dr = s_re[g_base];
                    let di = s_im[g_base];
                    let wr = ctau_r * dr - ctau_i * di;
                    let wi = ctau_r * di + ctau_i * dr;
                    let col_c = front_off + c * h_s;
                    if lane == 0 {
                        front_re[col_c + k] = front_re[col_c + k] - wr;
                        front_im[col_c + k] = front_im[col_c + k] - wi;
                    }
                    let mut r2 = k + 1usize + lane;
                    while r2 < h_s {
                        let vr = s_vr[r2];
                        let vi = s_vi[r2];
                        front_re[col_c + r2] = front_re[col_c + r2] - (wr * vr - wi * vi);
                        front_im[col_c + r2] = front_im[col_c + r2] - (wr * vi + wi * vr);
                        r2 += 4usize;
                    }
                }
                sync_cube();
                c_base += 64usize;
            }
        }
        k += 1usize;
    }

    // Fused race-free scatter of child CB R[k_s..k_s+eff_r_cb, k_s..w_s] into parent front.
    sync_cube();
    if eff_r_cb > 0 {
        let m_off = w_s - k_s;
        let total = eff_r_cb * m_off;
        let mut idx = tid;
        while idx < total {
            let r = idx % eff_r_cb;
            let c = idx / eff_r_cb;
            if r <= c {
                let src_r = k_s + r;
                let src_c = k_s + c;
                let s_idx = front_off + src_r + src_c * h_s;
                let p_col = rel_maps[rel_off + c] as usize;
                let p_row = child_row_start + r;
                let d_idx = p_front_off + p_row + p_col * p_h;
                front_re[d_idx] = front_re[s_idx];
                front_im[d_idx] = front_im[s_idx];
            }
            idx += 256usize;
        }
    }
}

/// Batched small-front bottom-up `Q_s^H` application + fused CB RHS propagation to parent
/// (`grid (batch, nrhs, 1)`, 256 threads/CTA, `h_s <= 512`, `p_s <= 512`, 12.3 KB SMEM f64 / 6.1 KB f32).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zqr_apply_qh_small_kernel<F: Float>(
    front_re: &[F],
    front_im: &[F],
    tau_re: &[F],
    tau_im: &[F],
    rhs_re: &mut [F],
    rhs_im: &mut [F],
    front_meta: &[u32],
    batch_snodes: &[u32],
    base_idx_u32: u32,
    rhs_ld_u32: u32,
) {
    let s = batch_snodes[base_idx_u32 as usize + CUBE_POS_X as usize] as usize;
    let col = CUBE_POS_Y as usize;
    let rhs_ld = rhs_ld_u32 as usize;

    let m_base = s * 15usize;
    let k_s = front_meta[m_base + 1usize] as usize;
    let h_s = front_meta[m_base + 3usize] as usize;
    let p_s = front_meta[m_base + 4usize] as usize;
    let eff_r_cb = front_meta[m_base + 5usize] as usize;
    let front_off = front_meta[m_base + 6usize] as usize;
    let tau_off = front_meta[m_base + 7usize] as usize;
    let rhs_off = front_meta[m_base + 8usize] as usize;
    let child_row_start = front_meta[m_base + 13usize] as usize;
    let p_rhs_off = front_meta[m_base + 14usize] as usize;

    let tid = UNIT_POS_X as usize;
    let mut sx_re = Shared::<[F]>::new_slice(SMALL_QR_APPLY_H);
    let mut sx_im = Shared::<[F]>::new_slice(SMALL_QR_APPLY_H);
    let mut s_re = Shared::<[F]>::new_slice(256usize);
    let mut s_im = Shared::<[F]>::new_slice(256usize);

    let col_rhs = col * rhs_ld;
    let mut r = tid;
    while r < h_s {
        let idx = rhs_off + r + col_rhs;
        sx_re[r] = rhs_re[idx];
        sx_im[r] = rhs_im[idx];
        r += 256usize;
    }
    sync_cube();

    let mut k = 0usize;
    while k < p_s {
        let tr = tau_re[tau_off + k];
        let ti = tau_im[tau_off + k];
        if tr != F::new(0.0_f32) || ti != F::new(0.0_f32) {
            let col_k = front_off + k * h_s;
            let mut dot_r = F::new(0.0_f32);
            let mut dot_i = F::new(0.0_f32);
            if tid == 0 {
                dot_r = sx_re[k];
                dot_i = sx_im[k];
            }
            let mut rr = k + 1usize + tid;
            while rr < h_s {
                let vr = front_re[col_k + rr];
                let vi = front_im[col_k + rr];
                let xr = sx_re[rr];
                let xi = sx_im[rr];
                dot_r += vr * xr + vi * xi;
                dot_i += vr * xi - vi * xr;
                rr += 256usize;
            }
            s_re[tid] = dot_r;
            s_im[tid] = dot_i;
            sync_cube();
            #[unroll]
            for step in 0..8usize {
                let st = 128usize >> step;
                if tid < st {
                    s_re[tid] = s_re[tid] + s_re[tid + st];
                    s_im[tid] = s_im[tid] + s_im[tid + st];
                }
                sync_cube();
            }
            let dr = s_re[0];
            let di = s_im[0];
            // w = conj(tau) * dot = (tr - i ti) * (dr + i di)
            let wr = tr * dr + ti * di;
            let wi = tr * di - ti * dr;
            if tid == 0 {
                sx_re[k] = sx_re[k] - wr;
                sx_im[k] = sx_im[k] - wi;
            }
            let mut r2 = k + 1usize + tid;
            while r2 < h_s {
                let vr = front_re[col_k + r2];
                let vi = front_im[col_k + r2];
                sx_re[r2] = sx_re[r2] - (wr * vr - wi * vi);
                sx_im[r2] = sx_im[r2] - (wr * vi + wi * vr);
                r2 += 256usize;
            }
            sync_cube();
        }
        k += 1usize;
    }

    // Write top k_s rows to own front RHS for top-down back-substitution.
    let mut r_out = tid;
    while r_out < k_s {
        let dst = rhs_off + r_out + col_rhs;
        rhs_re[dst] = sx_re[r_out];
        rhs_im[dst] = sx_im[r_out];
        r_out += 256usize;
    }
    // Directly propagate CB rows to parent front RHS (disjoint per child -> race-free).
    if eff_r_cb > 0 {
        let mut r_cb = tid;
        while r_cb < eff_r_cb {
            let dst = p_rhs_off + child_row_start + r_cb + col_rhs;
            rhs_re[dst] = sx_re[k_s + r_cb];
            rhs_im[dst] = sx_im[k_s + r_cb];
            r_cb += 256usize;
        }
    }
}

/// Batched small-front top-down back-substitution (`grid (batch, nrhs, 1)`, 256 threads/CTA,
/// `k_s <= 256`, 4.1 KB SMEM f64 / 2.0 KB f32): `R_11 y_s = rhs_s - R_12 y_off`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zqr_bwd_small_kernel<F: Float>(
    front_re: &[F],
    front_im: &[F],
    rhs_re: &[F],
    rhs_im: &[F],
    y_re: &mut [F],
    y_im: &mut [F],
    snode_cols: &[u32],
    front_meta: &[u32],
    batch_snodes: &[u32],
    base_idx_u32: u32,
    rhs_ld_u32: u32,
    ncols_u32: u32,
) {
    let s = batch_snodes[base_idx_u32 as usize + CUBE_POS_X as usize] as usize;
    let col = CUBE_POS_Y as usize;
    let rhs_ld = rhs_ld_u32 as usize;
    let ncols = ncols_u32 as usize;

    let m_base = s * 15usize;
    let col_start = front_meta[m_base] as usize;
    let k_s = front_meta[m_base + 1usize] as usize;
    let w_s = front_meta[m_base + 2usize] as usize;
    let h_s = front_meta[m_base + 3usize] as usize;
    let front_off = front_meta[m_base + 6usize] as usize;
    let rhs_off = front_meta[m_base + 8usize] as usize;
    let row_off = front_meta[m_base + 9usize] as usize;
    let m_off = w_s - k_s;

    let tid = UNIT_POS_X as usize;
    let mut sy_re = Shared::<[F]>::new_slice(SMALL_QR_BWD_K);
    let mut sy_im = Shared::<[F]>::new_slice(SMALL_QR_BWD_K);

    let y_col_off = col * ncols;
    if tid < k_s {
        let r_idx = rhs_off + tid + col * rhs_ld;
        let mut acc_r = rhs_re[r_idx];
        let mut acc_i = rhs_im[r_idx];
        let mut q = 0usize;
        while q < m_off {
            let glob_col = snode_cols[row_off + k_s + q] as usize;
            let yr = y_re[glob_col + y_col_off];
            let yi = y_im[glob_col + y_col_off];
            let r_pos = front_off + tid + (k_s + q) * h_s;
            let rr = front_re[r_pos];
            let ri = front_im[r_pos];
            acc_r -= rr * yr - ri * yi;
            acc_i -= rr * yi + ri * yr;
            q += 1usize;
        }
        sy_re[tid] = acc_r;
        sy_im[tid] = acc_i;
    }
    sync_cube();

    let mut jj = 0usize;
    while jj < k_s {
        let j = k_s - 1usize - jj;
        if tid == j {
            let d_pos = front_off + j + j * h_s;
            let dr = front_re[d_pos];
            let di = front_im[d_pos];
            let inv_r = zinv_re::<F>(dr, di);
            let inv_i = zinv_im::<F>(dr, di);
            let vr = sy_re[j];
            let vi = sy_im[j];
            sy_re[j] = vr * inv_r - vi * inv_i;
            sy_im[j] = vr * inv_i + vi * inv_r;
        }
        sync_cube();
        if tid < j {
            let xj_r = sy_re[j];
            let xj_i = sy_im[j];
            let r_pos = front_off + tid + j * h_s;
            let rr = front_re[r_pos];
            let ri = front_im[r_pos];
            sy_re[tid] = sy_re[tid] - (rr * xj_r - ri * xj_i);
            sy_im[tid] = sy_im[tid] - (rr * xj_i + ri * xj_r);
        }
        sync_cube();
        jj += 1usize;
    }

    if tid < k_s {
        let y_idx = col_start + tid + y_col_off;
        y_re[y_idx] = sy_re[tid];
        y_im[y_idx] = sy_im[tid];
    }
}

/// Scatter child QR contribution block `R[k_s..k_s+r_cb, k_s..w_s]` into parent front rows
/// `child_row_start..child_row_start+r_cb` at columns `rel_map[0..m_off]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn scatter_qr_cb_complex_kernel<F: Float>(
    front_re: &mut [F],
    front_im: &mut [F],
    rel_maps: &[u32],
    c_off_u32: u32,
    c_h_u32: u32,
    c_k_u32: u32,
    c_rcb_u32: u32,
    c_moff_u32: u32,
    c_rel_off_u32: u32,
    p_off_u32: u32,
    p_h_u32: u32,
    p_row_start_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let r_cb = c_rcb_u32 as usize;
    let m_off = c_moff_u32 as usize;
    if tid < r_cb * m_off {
        let r = tid % r_cb;
        let c = tid / r_cb;
        let src_r = c_k_u32 as usize + r;
        let src_c = c_k_u32 as usize + c;
        if r <= c {
            let s_idx = c_off_u32 as usize + src_r + src_c * (c_h_u32 as usize);
            let p_col = rel_maps[c_rel_off_u32 as usize + c] as usize;
            let p_row = p_row_start_u32 as usize + r;
            let d_idx = p_off_u32 as usize + p_row + p_col * (p_h_u32 as usize);
            front_re[d_idx] = front_re[s_idx];
            front_im[d_idx] = front_im[s_idx];
        }
    }
}

/// Copy child front RHS contribution rows `k_s..k_s+r_cb` into parent front RHS rows
/// `child_row_start..child_row_start+r_cb`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn copy_qr_rhs_cb_kernel<F: Float>(
    rhs_re: &mut [F],
    rhs_im: &mut [F],
    src_off_u32: u32,
    dst_off_u32: u32,
    r_cb_u32: u32,
    nrhs_u32: u32,
    rhs_ld_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let r_cb = r_cb_u32 as usize;
    if tid < r_cb * (nrhs_u32 as usize) {
        let r = tid % r_cb;
        let col = tid / r_cb;
        let ld = rhs_ld_u32 as usize;
        let s_idx = src_off_u32 as usize + r + col * ld;
        let d_idx = dst_off_u32 as usize + r + col * ld;
        rhs_re[d_idx] = rhs_re[s_idx];
        rhs_im[d_idx] = rhs_im[s_idx];
    }
}

/// Copy `k_s x nrhs` rows from front RHS (`rhs_off`, `rhs_ld`) into `y[col_start..col_start+k_s, :]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn copy_qr_rhs_to_y_kernel<F: Float>(
    rhs_re: &[F],
    rhs_im: &[F],
    y_re: &mut [F],
    y_im: &mut [F],
    rhs_off_u32: u32,
    rhs_ld_u32: u32,
    y_off_u32: u32,
    y_ld_u32: u32,
    k_s_u32: u32,
    nrhs_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let k_s = k_s_u32 as usize;
    if tid < k_s * (nrhs_u32 as usize) {
        let r = tid % k_s;
        let col = tid / k_s;
        let s_idx = rhs_off_u32 as usize + r + col * (rhs_ld_u32 as usize);
        let d_idx = y_off_u32 as usize + r + col * (y_ld_u32 as usize);
        y_re[d_idx] = rhs_re[s_idx];
        y_im[d_idx] = rhs_im[s_idx];
    }
}

struct QrLevelPlan {
    small_factor_off: usize,
    small_factor_len: usize,
    large_factor: Vec<usize>,
    small_apply_off: usize,
    small_apply_len: usize,
    large_apply: Vec<usize>,
    small_bwd_off: usize,
    small_bwd_len: usize,
    large_bwd: Vec<usize>,
}

/// GPU multifrontal complex sparse Householder QR solver (`A P_c = Q R`) for
/// square and overdetermined rectangular (`nrows >= ncols`) complex linear
/// systems and least-squares problems.
///
/// Computes a column-permuted unitary-triangular factorization
/// `A P_c = Q R` for a general complex sparse matrix `A ∈ ℂ^(m×n)` with `m ≥ n`,
/// where `P_c` is a fill-reducing column permutation (typically computed on the
/// column intersection graph `Aᴴ A`), `Q ∈ ℂ^(m×m)` is implicitly represented
/// as a tree-ordered product of unitary complex Householder reflectors
/// (`Qᴴ Q = I`), and `R ∈ ℂ^(n×n)` is upper triangular. No symmetry or
/// Hermiticity is assumed; complex conjugation enters both the Householder
/// inner products (`H = I − τ v vᴴ`) and the unitary projection `Qᴴ b` during
/// triangular solve.
///
/// The solver solves both square systems `A x = b` and overdetermined linear
/// least-squares problems `min_x ‖A x − b‖₂` (and multi-RHS `min_X ‖A X − B‖_F`)
/// directly via `Qᴴ b` without forming the normal equations `Aᴴ A`, avoiding
/// squaring the condition number `κ(A)`.
///
/// # Algorithm
///
/// 1. **Symbolic analysis** ([`Self::analyze`], [`Self::analyze_with_config`],
///    [`Self::analyze_csr`]): builds a column-elimination-tree [`SymbolicQr`]
///    supernodal frontal plan using the chosen [`Ordering`] (e.g., COLAMD or
///    nested dissection on `Aᴴ A`).
/// 2. **Numeric factorization** ([`Self::factorize`]): scatters `A` into device
///    frontal buffers in SoA (`front_re`, `front_im`) layout and traverses the
///    assembly tree bottom-up level by level. Small fronts are factored with a
///    fused batched GPU kernel that computes Householder QR and scatters the
///    rectangular contribution block (`r_cb × m_off`) into the parent front in
///    a single launch per level; large fronts use a blocked BLAS-3 complex
///    Householder QR routine (`zgeqrf`) backed by a preallocated workspace
///    followed by a contribution-block scatter kernel.
/// 3. **Least-squares solve** ([`Self::solve`], [`Self::solve_mat`]): applies
///    `Qᴴ` to the right-hand side bottom-up across the frontal tree, performs
///    top-down supernodal back-substitution with `R`, and applies the column
///    unpermutation `x = P_c y`.
///
/// Reusing one [`ComplexSparseQr`] across repeated [`Self::factorize`] calls on
/// matrices sharing the same sparsity pattern avoids symbolic re-analysis and
/// performs zero GPU allocations during factorization and single-RHS solves.
///
/// # References
///
/// - T. A. Davis, *Algorithm 915, SuiteSparseQR: Multifrontal multithreaded
///   rank-revealing sparse QR factorization*, ACM Trans. Math. Softw. 38(1),
///   Article 8 (2011).
/// - J. W. H. Liu, *The multifrontal method for sparse matrix solution: Theory
///   and practice*, SIAM Review 34(1), 82–109 (1992).
/// - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM (2006),
///   Ch. 5 & Ch. 10.
pub struct ComplexSparseQr<F: Float> {
    symbolic: SymbolicQr,
    factorized: bool,

    front_re: DeviceVec<F>,
    front_im: DeviceVec<F>,
    tau_re: DeviceVec<F>,
    tau_im: DeviceVec<F>,

    snode_cols_dev: DeviceVec<u32>,
    rel_maps_dev: DeviceVec<u32>,
    col_perm_dev: DeviceVec<u32>,
    a_to_front_src_dev: DeviceVec<u32>,
    a_to_front_dst_dev: DeviceVec<u32>,
    orig_rhs_src_dev: DeviceVec<u32>,
    orig_rhs_dst_dev: DeviceVec<u32>,
    orig_rhs_count: usize,

    front_meta_dev: DeviceVec<u32>,
    small_factor_snodes_dev: DeviceVec<u32>,
    small_apply_snodes_dev: DeviceVec<u32>,
    small_bwd_snodes_dev: DeviceVec<u32>,
    level_plans: Vec<QrLevelPlan>,

    // Preallocated single-RHS solve workspace (avoids per-solve GPU allocations).
    max_moff: usize,
    solve_rhs_re: DeviceVec<F>,
    solve_rhs_im: DeviceVec<F>,
    solve_y_re: DeviceVec<F>,
    solve_y_im: DeviceVec<F>,
    solve_off_re: DeviceVec<F>,
    solve_off_im: DeviceVec<F>,
    // Preallocated large-front zgeqrf workspace (zero allocations during factorize()).
    qr_ws: Option<ZgeqrfWorkspace<F>>,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexSparseQr<F> {
    /// Run symbolic QR analysis on a rectangular (`nrows >= ncols`) 0-based CSR
    /// sparsity pattern using default supernode settings and allocate all GPU
    /// buffers.
    ///
    /// Computes the column fill-reducing ordering, column elimination tree, and
    /// supernodal multifrontal structure of `A P_c = Q R` via
    /// [`SymbolicQr::analyze`], then preallocates device frontal storage,
    /// Householder scalar (`tau`) buffers, batched level schedules, and
    /// workspaces via [`Self::from_symbolic`]. Call [`Self::factorize`] next to
    /// supply complex numerical values.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate and populate device
    ///   buffers.
    /// - `nrows`: Number of rows `m` of `A` (must satisfy `nrows >= ncols`).
    /// - `ncols`: Number of columns `n` of `A`.
    /// - `row_ptr`: 0-based CSR row pointer array of length `nrows + 1`.
    /// - `col_ind`: 0-based CSR column index array of length `row_ptr[nrows]`.
    /// - `ordering`: Fill-reducing column ordering strategy ([`Ordering`]).
    ///
    /// # Returns
    ///
    /// An unfactorized [`ComplexSparseQr`] instance ready for
    /// [`Self::factorize`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `nrows < ncols`
    ///   (underdetermined systems are not supported).
    /// - [`LibreSparseError::InvalidCsr`] if `row_ptr` or `col_ind` violates
    ///   0-based CSR invariants (wrong length, non-monotonic offsets, or
    ///   out-of-range column indices).
    /// - [`LibreSparseError::InvalidConfig`] if the requested [`Ordering`] is
    ///   invalid for the input dimensions.
    ///
    /// # References
    ///
    /// - T. A. Davis, *Algorithm 915, SuiteSparseQR*, ACM Trans. Math. Softw.
    ///   38(1), Article 8 (2011).
    pub fn analyze(
        client: &Client,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze")?;
        let sym = SymbolicQr::analyze(nrows, ncols, row_ptr, col_ind, ordering)?;
        Ok(Self::from_symbolic(client, sym))
    }

    /// Run symbolic QR analysis on a rectangular (`nrows >= ncols`) 0-based CSR
    /// sparsity pattern with custom supernode amalgamation settings.
    ///
    /// Identical to [`Self::analyze`], except that relaxed supernode
    /// amalgamation and frontal-matrix grouping are controlled by `config` via
    /// [`SymbolicQr::analyze_with_config`]. Tuning `config` lets callers trade
    /// a modest increase in explicit zeros within fronts for higher GPU BLAS-3
    /// arithmetic intensity.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate and populate device
    ///   buffers.
    /// - `nrows`: Number of rows `m` of `A` (must satisfy `nrows >= ncols`).
    /// - `ncols`: Number of columns `n` of `A`.
    /// - `row_ptr`: 0-based CSR row pointer array of length `nrows + 1`.
    /// - `col_ind`: 0-based CSR column index array of length `row_ptr[nrows]`.
    /// - `ordering`: Fill-reducing column ordering strategy ([`Ordering`]).
    /// - `config`: Supernode amalgamation configuration ([`SupernodeConfig`]).
    ///
    /// # Returns
    ///
    /// An unfactorized [`ComplexSparseQr`] instance ready for
    /// [`Self::factorize`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `nrows < ncols`.
    /// - [`LibreSparseError::InvalidCsr`] if `row_ptr` or `col_ind` violates
    ///   0-based CSR invariants.
    /// - [`LibreSparseError::InvalidConfig`] if `ordering` or `config` is
    ///   invalid.
    ///
    /// # References
    ///
    /// - T. A. Davis, *Algorithm 915, SuiteSparseQR*, ACM Trans. Math. Softw.
    ///   38(1), Article 8 (2011).
    pub fn analyze_with_config(
        client: &Client,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
        config: SupernodeConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_with_config")?;
        let sym =
            SymbolicQr::analyze_with_config(nrows, ncols, row_ptr, col_ind, ordering, config)?;
        Ok(Self::from_symbolic(client, sym))
    }

    /// Run symbolic QR analysis directly from a device-resident
    /// [`ComplexCsrMatrix`] (`nrows >= ncols`).
    ///
    /// Reads only the sparsity structure (`row_ptr`, `col_ind`) of `a` to the
    /// host via [`ComplexCsrMatrix::pattern_to_host`] and delegates to
    /// [`Self::analyze`]. The numerical values of `a` are not read until
    /// [`Self::factorize`] is called.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client.
    /// - `a`: Device-resident complex sparse matrix (`nrows >= ncols`) whose
    ///   sparsity pattern defines the symbolic plan.
    /// - `ordering`: Fill-reducing column ordering strategy ([`Ordering`]).
    ///
    /// # Returns
    ///
    /// An unfactorized [`ComplexSparseQr`] instance ready for
    /// [`Self::factorize`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] if reading the CSR pattern from the
    ///   device fails.
    /// - [`LibreSparseError::DimensionMismatch`],
    ///   [`LibreSparseError::InvalidCsr`], or
    ///   [`LibreSparseError::InvalidConfig`] propagated from [`Self::analyze`].
    pub fn analyze_csr(
        client: &Client,
        a: &ComplexCsrMatrix<F>,
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_csr")?;
        let (rp, ci) = a.pattern_to_host(client)?;
        Self::analyze(client, a.nrows(), a.ncols(), &rp, &ci, ordering)
    }

    /// Build a [`ComplexSparseQr`] solver from a precomputed [`SymbolicQr`]
    /// plan.
    ///
    /// Uploads all static index maps (supernode columns, child-to-parent
    /// relative row/column maps, column permutation, CSR-to-front scatter
    /// indices, original RHS scatter indices, and packed per-front metadata) to
    /// the device, classifies each assembly-tree level into batched small
    /// fronts vs. large BLAS-3 fronts for factorization, `Qᴴ` application, and
    /// triangular back-substitution, and preallocates the single-RHS solve
    /// workspace and large-front `zgeqrf` workspace.
    ///
    /// Sharing a cloned [`SymbolicQr`] across multiple solvers avoids repeating
    /// host-side ordering and elimination-tree analysis.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate and initialize device
    ///   buffers.
    /// - `symbolic`: Precomputed symbolic QR plan ([`SymbolicQr`]).
    ///
    /// # Returns
    ///
    /// An unfactorized [`ComplexSparseQr`] instance ready for
    /// [`Self::factorize`].
    pub fn from_symbolic(client: &Client, symbolic: SymbolicQr) -> Self {
        let f_len = symbolic.total_front_elems.max(1);
        let t_len = symbolic.total_tau_elems.max(1);
        let front_re = DeviceVec::<F>::zeros(client, f_len);
        let front_im = DeviceVec::<F>::zeros(client, f_len);
        let tau_re = DeviceVec::<F>::zeros(client, t_len);
        let tau_im = DeviceVec::<F>::zeros(client, t_len);

        let col_perm_u32: Vec<u32> = symbolic.col_perm.iter().map(|&p| p as u32).collect();
        let snode_cols_dev = DeviceVec::from_slice(client, &symbolic.snode_cols_flat);
        let rel_maps_dev = DeviceVec::from_slice(client, &symbolic.child_rel_maps_flat);
        let col_perm_dev = DeviceVec::from_slice(client, &col_perm_u32);
        let a_to_front_src_dev = DeviceVec::from_slice(client, &symbolic.a_to_front_src);
        let a_to_front_dst_dev = DeviceVec::from_slice(client, &symbolic.a_to_front_dst);

        // Flatten all original RHS scatter mappings into a single pair of device buffers.
        let mut orig_rhs_src = Vec::new();
        let mut orig_rhs_dst = Vec::new();
        for (s, f) in symbolic.fronts.iter().enumerate() {
            for (r, &glob_r) in symbolic.orig_rows_per_front[s].iter().enumerate() {
                orig_rhs_src.push(glob_r);
                orig_rhs_dst.push((f.rhs_row_offset + r) as u32);
            }
        }
        let orig_rhs_count = orig_rhs_src.len();
        if orig_rhs_src.is_empty() {
            orig_rhs_src.push(0);
            orig_rhs_dst.push(0);
        }
        let orig_rhs_src_dev = DeviceVec::from_slice(client, &orig_rhs_src);
        let orig_rhs_dst_dev = DeviceVec::from_slice(client, &orig_rhs_dst);

        // Pre-pack per-front metadata for batched GPU kernels.
        let num_fronts = symbolic.fronts.len();
        let mut front_meta = Vec::with_capacity(num_fronts.max(1) * QR_META_STRIDE);
        for f in &symbolic.fronts {
            let has_parent = f.parent != usize::MAX;
            let (p_front_off, p_h, p_rhs_off) = if has_parent {
                let p = &symbolic.fronts[f.parent];
                (p.front_offset, p.front_height, p.rhs_row_offset)
            } else {
                (0, 0, 0)
            };
            let eff_r_cb = if has_parent { f.r_cb } else { 0 };
            front_meta.push(f.col_start as u32);
            front_meta.push(f.ncols as u32);
            front_meta.push(f.front_width as u32);
            front_meta.push(f.front_height as u32);
            front_meta.push(f.num_reflectors as u32);
            front_meta.push(eff_r_cb as u32);
            front_meta.push(f.front_offset as u32);
            front_meta.push(f.tau_offset as u32);
            front_meta.push(f.rhs_row_offset as u32);
            front_meta.push(f.row_offset as u32);
            front_meta.push(f.rel_map_offset as u32);
            front_meta.push(p_front_off as u32);
            front_meta.push(p_h as u32);
            front_meta.push(f.child_row_start as u32);
            front_meta.push(p_rhs_off as u32);
        }
        if front_meta.is_empty() {
            front_meta.resize(QR_META_STRIDE, 0);
        }
        let front_meta_dev = DeviceVec::from_slice(client, &front_meta);

        let mut small_factor_snodes = Vec::new();
        let mut small_apply_snodes = Vec::new();
        let mut small_bwd_snodes = Vec::new();
        let mut level_plans = Vec::with_capacity(symbolic.level_snodes.len());

        for snodes_in_lvl in &symbolic.level_snodes {
            let small_factor_off = small_factor_snodes.len();
            let mut large_factor = Vec::new();
            let small_apply_off = small_apply_snodes.len();
            let mut large_apply = Vec::new();
            let small_bwd_off = small_bwd_snodes.len();
            let mut large_bwd = Vec::new();

            for &s in snodes_in_lvl {
                let f = &symbolic.fronts[s];
                if f.front_height > 0 && f.front_width > 0 {
                    if f.front_height <= SMALL_QR_FACTOR_H && f.front_width <= SMALL_QR_FACTOR_W {
                        small_factor_snodes.push(s as u32);
                    } else {
                        large_factor.push(s);
                    }
                }
                if f.num_reflectors > 0 || (f.parent != usize::MAX && f.r_cb > 0) {
                    if f.front_height <= SMALL_QR_APPLY_H && f.num_reflectors <= SMALL_QR_APPLY_P {
                        small_apply_snodes.push(s as u32);
                    } else {
                        large_apply.push(s);
                    }
                }
                if f.ncols > 0 {
                    if f.ncols <= SMALL_QR_BWD_K {
                        small_bwd_snodes.push(s as u32);
                    } else {
                        large_bwd.push(s);
                    }
                }
            }

            level_plans.push(QrLevelPlan {
                small_factor_off,
                small_factor_len: small_factor_snodes.len() - small_factor_off,
                large_factor,
                small_apply_off,
                small_apply_len: small_apply_snodes.len() - small_apply_off,
                large_apply,
                small_bwd_off,
                small_bwd_len: small_bwd_snodes.len() - small_bwd_off,
                large_bwd,
            });
        }

        if small_factor_snodes.is_empty() {
            small_factor_snodes.push(0);
        }
        if small_apply_snodes.is_empty() {
            small_apply_snodes.push(0);
        }
        if small_bwd_snodes.is_empty() {
            small_bwd_snodes.push(0);
        }
        let small_factor_snodes_dev = DeviceVec::from_slice(client, &small_factor_snodes);
        let small_apply_snodes_dev = DeviceVec::from_slice(client, &small_apply_snodes);
        let small_bwd_snodes_dev = DeviceVec::from_slice(client, &small_bwd_snodes);

        let rhs_ld = symbolic.total_rhs_rows.max(1);
        let y_len = symbolic.ncols.max(1);
        let has_large_bwd = level_plans.iter().any(|p| !p.large_bwd.is_empty());
        let max_moff = if has_large_bwd {
            symbolic
                .fronts
                .iter()
                .map(|f| f.front_width.saturating_sub(f.ncols))
                .max()
                .unwrap_or(1)
                .max(1)
        } else {
            1
        };
        let solve_rhs_re = DeviceVec::<F>::uninit(client, rhs_ld);
        let solve_rhs_im = DeviceVec::<F>::uninit(client, rhs_ld);
        let solve_y_re = DeviceVec::<F>::uninit(client, y_len);
        let solve_y_im = DeviceVec::<F>::uninit(client, y_len);
        let solve_off_re = DeviceVec::<F>::uninit(client, max_moff);
        let solve_off_im = DeviceVec::<F>::uninit(client, max_moff);

        let mut max_large_h = 0usize;
        let mut max_large_w = 0usize;
        for plan in &level_plans {
            for &s in &plan.large_factor {
                let f = &symbolic.fronts[s];
                max_large_h = max_large_h.max(f.front_height);
                max_large_w = max_large_w.max(f.front_width);
            }
        }
        let qr_ws = if max_large_h > 0 && max_large_w > 0 {
            Some(ZgeqrfWorkspace::<F>::new(client, max_large_h, max_large_w))
        } else {
            None
        };

        Self {
            symbolic,
            factorized: false,
            front_re,
            front_im,
            tau_re,
            tau_im,
            snode_cols_dev,
            rel_maps_dev,
            col_perm_dev,
            a_to_front_src_dev,
            a_to_front_dst_dev,
            orig_rhs_src_dev,
            orig_rhs_dst_dev,
            orig_rhs_count,
            front_meta_dev,
            small_factor_snodes_dev,
            small_apply_snodes_dev,
            small_bwd_snodes_dev,
            level_plans,
            max_moff,
            solve_rhs_re,
            solve_rhs_im,
            solve_y_re,
            solve_y_im,
            solve_off_re,
            solve_off_im,
            qr_ws,
        }
    }

    /// Convenience one-shot symbolic analysis and numeric QR factorization of a
    /// device-resident [`ComplexCsrMatrix`].
    ///
    /// Equivalent to calling [`Self::analyze_csr`] followed immediately by
    /// [`Self::factorize`]. If multiple matrices share the same sparsity
    /// pattern, prefer calling [`Self::analyze_csr`] once and reusing
    /// [`Self::factorize`] to avoid repeating symbolic analysis and GPU buffer
    /// allocation.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client.
    /// - `a`: Device-resident rectangular or square complex sparse matrix
    ///   (`nrows >= ncols`) to analyze and factorize.
    /// - `ordering`: Fill-reducing column ordering strategy ([`Ordering`]).
    ///
    /// # Returns
    ///
    /// A factorized [`ComplexSparseQr`] instance ready for [`Self::solve`] and
    /// [`Self::solve_mat`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DeviceError`] if reading the CSR sparsity pattern
    ///   from the device fails during [`Self::analyze_csr`].
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() < a.ncols()`.
    /// - [`LibreSparseError::InvalidCsr`] or [`LibreSparseError::InvalidConfig`]
    ///   propagated from symbolic analysis.
    pub fn factorize_csr(
        client: &Client,
        a: &ComplexCsrMatrix<F>,
        ordering: Ordering,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "factorize_csr")?;
        let mut solver = Self::analyze_csr(client, a, ordering)?;
        solver.factorize(client, a)?;
        Ok(solver)
    }

    /// Borrow the underlying [`SymbolicQr`] plan.
    ///
    /// Provides read-only access to the column permutation, frontal dimensions,
    /// assembly-tree metadata, and fill-in statistics computed during symbolic
    /// analysis.
    ///
    /// # Returns
    ///
    /// Reference to the [`SymbolicQr`] associated with this solver.
    pub fn symbolic(&self) -> &SymbolicQr {
        &self.symbolic
    }

    /// Run numeric GPU multifrontal complex Householder QR factorization
    /// `A P_c = Q R`.
    ///
    /// Zeroes the preallocated frontal (`front_re`, `front_im`) and Householder
    /// scalar (`tau_re`, `tau_im`) buffers, scatters the nonzeros of `a` into
    /// their target frontal matrices, and processes the assembly tree bottom-up
    /// level by level:
    /// - **Small fronts** within the batched tile thresholds are factored in
    ///   parallel by a fused GPU kernel that computes complex Householder
    ///   reflectors (`H = I − τ v vᴴ`) and scatters each front's rectangular
    ///   contribution block directly into its parent front in a single kernel
    ///   launch per tree level.
    /// - **Large fronts** are factored with a blocked BLAS-3 complex
    ///   Householder QR kernel (`zgeqrf`) using the preallocated workspace,
    ///   followed by a dedicated contribution-block scatter launch.
    ///
    /// Zero GPU memory allocations occur during `factorize`. The matrix `a`
    /// must match the dimensions and sparsity pattern used during symbolic
    /// analysis.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client.
    /// - `a`: Device-resident complex sparse matrix (`nrows >= ncols`) sharing
    ///   the analyzed sparsity pattern.
    ///
    /// # Returns
    ///
    /// `Ok(())` once all frontal Householder reflectors and `R` blocks have
    /// been computed on the device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows()` or `a.ncols()`
    ///   does not match the dimensions stored in [`Self::symbolic`].
    ///
    /// # References
    ///
    /// - T. A. Davis, *Algorithm 915, SuiteSparseQR: Multifrontal multithreaded
    ///   rank-revealing sparse QR factorization*, ACM Trans. Math. Softw. 38(1),
    ///   Article 8 (2011).
    /// - J. W. H. Liu, *The multifrontal method for sparse matrix solution:
    ///   Theory and practice*, SIAM Review 34(1), 82–109 (1992).
    pub fn factorize(&mut self, client: &Client, a: &ComplexCsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        if a.nrows() != self.symbolic.nrows || a.ncols() != self.symbolic.ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseQr::factorize",
                expected: self.symbolic.nrows * self.symbolic.ncols,
                actual: a.nrows() * a.ncols(),
            });
        }
        if self.symbolic.ncols == 0 {
            self.factorized = true;
            return Ok(());
        }

        self.front_re.fill_zero(client);
        self.front_im.fill_zero(client);
        self.tau_re.fill_zero(client);
        self.tau_im.fill_zero(client);

        let cnt = self.symbolic.a_to_front_src.len();
        if cnt > 0 {
            let (cc, cd) = launch_config_1d(cnt);
            unsafe {
                scatter_complex_raw_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    a.val_re_arg(),
                    a.val_im_arg(),
                    self.a_to_front_src_dev.as_arg(),
                    self.a_to_front_dst_dev.as_arg(),
                    self.front_re.as_arg(),
                    self.front_im.as_arg(),
                    cnt as u32,
                );
            }
        }

        let (f_re_buf, f_im_buf) = (
            RawBuf::new(self.front_re.handle(), self.front_re.len()),
            RawBuf::new(self.front_im.handle(), self.front_im.len()),
        );
        let (t_re_buf, t_im_buf) = (
            RawBuf::new(self.tau_re.handle(), self.tau_re.len()),
            RawBuf::new(self.tau_im.handle(), self.tau_im.len()),
        );

        for plan in &self.level_plans {
            // 1. Batched small fronts (fused QR + parent CB scatter in 1 launch/level).
            if plan.small_factor_len > 0 {
                let mut done = 0usize;
                while done < plan.small_factor_len {
                    let chunk = (plan.small_factor_len - done).min(MAX_BATCH_GRID_X);
                    unsafe {
                        batched_zqr_small_front_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(chunk as u32, 1, 1),
                            CubeDim::new_1d(256),
                            self.front_re.as_arg(),
                            self.front_im.as_arg(),
                            self.tau_re.as_arg(),
                            self.tau_im.as_arg(),
                            self.rel_maps_dev.as_arg(),
                            self.front_meta_dev.as_arg(),
                            self.small_factor_snodes_dev.as_arg(),
                            (plan.small_factor_off + done) as u32,
                        );
                    }
                    done += chunk;
                }
            }

            // 2. Large fronts via blocked BLAS-3 zgeqrf_submatrix_with_ws + CB scatter.
            if let Some(ws) = self.qr_ws.as_ref() {
                for &s in &plan.large_factor {
                    let f = &self.symbolic.fronts[s];
                    zgeqrf_submatrix_with_ws::<F>(
                        client,
                        f.front_height,
                        f.front_width,
                        f_re_buf,
                        f_im_buf,
                        f.front_offset,
                        f.front_height,
                        t_re_buf,
                        t_im_buf,
                        f.tau_offset,
                        ws,
                    );
                    if f.parent != usize::MAX && f.r_cb > 0 {
                        let m_off = f.front_width - f.ncols;
                        let p = &self.symbolic.fronts[f.parent];
                        let (cc, cd) = launch_config_1d(f.r_cb * m_off);
                        unsafe {
                            scatter_qr_cb_complex_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                cd,
                                self.front_re.as_arg(),
                                self.front_im.as_arg(),
                                self.rel_maps_dev.as_arg(),
                                f.front_offset as u32,
                                f.front_height as u32,
                                f.ncols as u32,
                                f.r_cb as u32,
                                m_off as u32,
                                f.rel_map_offset as u32,
                                p.front_offset as u32,
                                p.front_height as u32,
                                f.child_row_start as u32,
                            );
                        }
                    }
                }
            }
        }

        self.factorized = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_raw(
        &self,
        client: &Client,
        nrhs: usize,
        b_re: RawBuf<'_>,
        b_im: RawBuf<'_>,
        ldb: usize,
        x_re: RawBuf<'_>,
        x_im: RawBuf<'_>,
        ldx: usize,
    ) -> Result<()> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("ComplexSparseQr::solve"));
        }
        let ncols = self.symbolic.ncols;
        if ncols == 0 || nrhs == 0 {
            return Ok(());
        }

        let rhs_ld = self.symbolic.total_rhs_rows.max(1);
        let max_moff = self.max_moff;

        let rhs_multi = if nrhs > 1 {
            Some(ComplexDenseMatrix::<F>::zeros(client, rhs_ld, nrhs))
        } else {
            None
        };
        let y_multi = if nrhs > 1 {
            Some(ComplexDenseMatrix::<F>::uninit(client, ncols, nrhs))
        } else {
            None
        };
        let off_multi = if nrhs > 1 {
            Some(ComplexDenseMatrix::<F>::uninit(client, max_moff, nrhs))
        } else {
            None
        };

        let (rf_re, rf_im) = match &rhs_multi {
            Some(m) => m.raw_bufs(),
            None => {
                let re = RawBuf::new(self.solve_rhs_re.handle(), self.solve_rhs_re.len());
                let im = RawBuf::new(self.solve_rhs_im.handle(), self.solve_rhs_im.len());
                let (cc, cd) = launch_config_1d(rhs_ld);
                unsafe {
                    zero_complex_raw_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        re.as_arg(),
                        im.as_arg(),
                        rhs_ld as u32,
                    );
                }
                (re, im)
            }
        };
        let (y_re, y_im) = match &y_multi {
            Some(m) => m.raw_bufs(),
            None => (
                RawBuf::new(self.solve_y_re.handle(), self.solve_y_re.len()),
                RawBuf::new(self.solve_y_im.handle(), self.solve_y_im.len()),
            ),
        };
        let (ow_re, ow_im) = match &off_multi {
            Some(m) => m.raw_bufs(),
            None => (
                RawBuf::new(self.solve_off_re.handle(), self.solve_off_re.len()),
                RawBuf::new(self.solve_off_im.handle(), self.solve_off_im.len()),
            ),
        };
        let (f_re_buf, f_im_buf) = (
            RawBuf::new(self.front_re.handle(), self.front_re.len()),
            RawBuf::new(self.front_im.handle(), self.front_im.len()),
        );
        let (t_re_buf, t_im_buf) = (
            RawBuf::new(self.tau_re.handle(), self.tau_re.len()),
            RawBuf::new(self.tau_im.handle(), self.tau_im.len()),
        );

        // 1. Single-launch flat scatter of all original rows of B into front RHS buffers.
        if self.orig_rhs_count > 0 {
            let (cc, cd) = launch_config_1d(self.orig_rhs_count * nrhs);
            unsafe {
                scatter_qr_rhs_orig_flat_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    self.orig_rhs_src_dev.as_arg(),
                    self.orig_rhs_dst_dev.as_arg(),
                    b_re.as_arg(),
                    b_im.as_arg(),
                    rf_re.as_arg(),
                    rf_im.as_arg(),
                    self.orig_rhs_count as u32,
                    nrhs as u32,
                    ldb as u32,
                    rhs_ld as u32,
                );
            }
        }

        // 2. Bottom-up: apply Q_s^H to each front RHS and propagate contribution rows to parent.
        for plan in &self.level_plans {
            if plan.small_apply_len > 0 {
                let mut done = 0usize;
                while done < plan.small_apply_len {
                    let chunk = (plan.small_apply_len - done).min(MAX_BATCH_GRID_X);
                    unsafe {
                        batched_zqr_apply_qh_small_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(chunk as u32, nrhs as u32, 1),
                            CubeDim::new_1d(256),
                            self.front_re.as_arg(),
                            self.front_im.as_arg(),
                            self.tau_re.as_arg(),
                            self.tau_im.as_arg(),
                            rf_re.as_arg(),
                            rf_im.as_arg(),
                            self.front_meta_dev.as_arg(),
                            self.small_apply_snodes_dev.as_arg(),
                            (plan.small_apply_off + done) as u32,
                            rhs_ld as u32,
                        );
                    }
                    done += chunk;
                }
            }
            for &s in &plan.large_apply {
                let f = &self.symbolic.fronts[s];
                if f.num_reflectors > 0 {
                    zunmqr_submatrix::<F>(
                        client,
                        Side::Left,
                        ComplexOp::ConjTrans,
                        f.front_height,
                        nrhs,
                        f.num_reflectors,
                        f_re_buf,
                        f_im_buf,
                        f.front_offset,
                        f.front_height,
                        t_re_buf,
                        t_im_buf,
                        f.tau_offset,
                        rf_re,
                        rf_im,
                        f.rhs_row_offset,
                        rhs_ld,
                    );
                }
                if f.parent != usize::MAX && f.r_cb > 0 {
                    let p = &self.symbolic.fronts[f.parent];
                    let (cc, cd) = launch_config_1d(f.r_cb * nrhs);
                    unsafe {
                        copy_qr_rhs_cb_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            cd,
                            rf_re.as_arg(),
                            rf_im.as_arg(),
                            (f.rhs_row_offset + f.ncols) as u32,
                            (p.rhs_row_offset + f.child_row_start) as u32,
                            f.r_cb as u32,
                            nrhs as u32,
                            rhs_ld as u32,
                        );
                    }
                }
            }
        }

        // 3. Top-down back-substitution: R y = Q^H b.
        let c_one = Complex::one();
        let c_neg_one = Complex::from_real(-F::one());
        for plan in self.level_plans.iter().rev() {
            if plan.small_bwd_len > 0 {
                let mut done = 0usize;
                while done < plan.small_bwd_len {
                    let chunk = (plan.small_bwd_len - done).min(MAX_BATCH_GRID_X);
                    unsafe {
                        batched_zqr_bwd_small_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(chunk as u32, nrhs as u32, 1),
                            CubeDim::new_1d(256),
                            self.front_re.as_arg(),
                            self.front_im.as_arg(),
                            rf_re.as_arg(),
                            rf_im.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            self.snode_cols_dev.as_arg(),
                            self.front_meta_dev.as_arg(),
                            self.small_bwd_snodes_dev.as_arg(),
                            (plan.small_bwd_off + done) as u32,
                            rhs_ld as u32,
                            ncols as u32,
                        );
                    }
                    done += chunk;
                }
            }
            for &s in &plan.large_bwd {
                let f = &self.symbolic.fronts[s];
                let k_s = f.ncols;
                let m_off = f.front_width - k_s;
                let (cc_c, cd_c) = launch_config_1d(k_s * nrhs);
                unsafe {
                    copy_qr_rhs_to_y_kernel::launch_unchecked::<F>(
                        client,
                        cc_c,
                        cd_c,
                        rf_re.as_arg(),
                        rf_im.as_arg(),
                        y_re.as_arg(),
                        y_im.as_arg(),
                        f.rhs_row_offset as u32,
                        rhs_ld as u32,
                        f.col_start as u32,
                        ncols as u32,
                        k_s as u32,
                        nrhs as u32,
                    );
                }
                if m_off > 0 {
                    let (cc_g, cd_g) = launch_config_1d(m_off * nrhs);
                    unsafe {
                        gather_snode_rows_complex_kernel::launch_unchecked::<F>(
                            client,
                            cc_g,
                            cd_g,
                            self.snode_cols_dev.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            ow_re.as_arg(),
                            ow_im.as_arg(),
                            (f.row_offset + k_s) as u32,
                            m_off as u32,
                            nrhs as u32,
                            ncols as u32,
                            0u32,
                            max_moff as u32,
                        );
                    }
                    zgemm_submatrix(
                        client,
                        ComplexOp::NoTrans,
                        ComplexOp::NoTrans,
                        k_s,
                        nrhs,
                        m_off,
                        c_neg_one,
                        f_re_buf,
                        f_im_buf,
                        f.front_offset + k_s * f.front_height,
                        f.front_height,
                        ow_re,
                        ow_im,
                        0,
                        max_moff,
                        c_one,
                        y_re,
                        y_im,
                        f.col_start,
                        ncols,
                    );
                }
                ztrsm_submatrix(
                    client,
                    Side::Left,
                    Uplo::Upper,
                    ComplexOp::NoTrans,
                    Diag::NonUnit,
                    k_s,
                    nrhs,
                    c_one,
                    f_re_buf,
                    f_im_buf,
                    f.front_offset,
                    f.front_height,
                    y_re,
                    y_im,
                    f.col_start,
                    ncols,
                );
            }
        }

        // 4. Unpermute x = P_c y.
        let (cc_p, cd_p) = launch_config_1d(ncols * nrhs);
        unsafe {
            permute_complex_rows_kernel::launch_unchecked::<F>(
                client,
                cc_p,
                cd_p,
                y_re.as_arg(),
                y_im.as_arg(),
                x_re.as_arg(),
                x_im.as_arg(),
                self.col_perm_dev.as_arg(),
                ncols as u32,
                nrhs as u32,
                ncols as u32,
                ldx as u32,
                true,
            );
        }
        Ok(())
    }

    /// Solve the complex linear least-squares problem `min_x ‖A x − b‖₂` (or
    /// exact linear system `A x = b` when `nrows == ncols`) for a single
    /// complex right-hand side.
    ///
    /// Executes the three-stage multifrontal QR solve entirely on the GPU using
    /// preallocated single-RHS scratch buffers (zero device allocations):
    /// 1. **Unitary projection (`c = Qᴴ b`)**: scatters `b` into the frontal
    ///    RHS slots and applies the conjugate-transpose Householder reflectors
    ///    bottom-up across the assembly tree, propagating contribution-block
    ///    rows into parent fronts.
    /// 2. **Triangular back-substitution (`R y = c_{0..ncols}`)**: traverses
    ///    the assembly tree top-down, solving each front's diagonal `R` block
    ///    and updating off-diagonal dependencies.
    /// 3. **Column unpermutation (`x = P_c y`)**: scatters the permuted
    ///    solution `y` back to original column order into `x`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client.
    /// - `b`: Right-hand side complex vector of length `nrows`
    ///   ([`ComplexDeviceVec`]).
    /// - `x`: Output solution complex vector of length `ncols`
    ///   ([`ComplexDeviceVec`]), overwritten with `x`.
    ///
    /// # Returns
    ///
    /// `Ok(())` once `x` contains the least-squares solution on the device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != nrows` or
    ///   `x.len() != ncols`.
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not
    ///   been called yet.
    ///
    /// # References
    ///
    /// - T. A. Davis, *Algorithm 915, SuiteSparseQR*, ACM Trans. Math. Softw.
    ///   38(1), Article 8 (2011).
    pub fn solve(
        &self,
        client: &Client,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        if b.len() != self.symbolic.nrows {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseQr::solve (b length)",
                expected: self.symbolic.nrows,
                actual: b.len(),
            });
        }
        if x.len() != self.symbolic.ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseQr::solve (x length)",
                expected: self.symbolic.ncols,
                actual: x.len(),
            });
        }
        let (b_re, b_im) = b.raw_bufs();
        let (x_re, x_im) = x.raw_bufs();
        self.solve_raw(
            client,
            1,
            b_re,
            b_im,
            self.symbolic.nrows,
            x_re,
            x_im,
            self.symbolic.ncols,
        )
    }

    /// Solve the multi-RHS complex linear least-squares problem
    /// `min_X ‖A X − B‖_F` (or `A X = B` when `nrows == ncols`) for a dense
    /// matrix of complex right-hand sides.
    ///
    /// Applies the bottom-up `Qᴴ B` unitary Householder projection, top-down
    /// supernodal triangular back-substitution `R Y = (Qᴴ B)_{0..ncols, :}`,
    /// and column unpermutation `X = P_c Y` simultaneously across all
    /// `b.ncols()` right-hand sides. When `b.ncols() == 1`, reuses the
    /// preallocated single-RHS scratch buffers; for `b.ncols() > 1`, allocates
    /// temporary multi-RHS frontal workspaces sized to `b.ncols()`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client.
    /// - `b`: Right-hand side complex dense matrix of shape `nrows × nrhs`
    ///   ([`ComplexDenseMatrix`]).
    /// - `x`: Output solution complex dense matrix of shape `ncols × nrhs`
    ///   ([`ComplexDenseMatrix`]), overwritten with `X`.
    ///
    /// # Returns
    ///
    /// `Ok(())` once `x` contains all `nrhs` least-squares solution columns on
    /// the device.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != nrows`,
    ///   `x.nrows() != ncols`, or `x.ncols() != b.ncols()`.
    /// - [`LibreSparseError::NotFactorized`] if [`Self::factorize`] has not
    ///   been called yet.
    ///
    /// # References
    ///
    /// - T. A. Davis, *Algorithm 915, SuiteSparseQR*, ACM Trans. Math. Softw.
    ///   38(1), Article 8 (2011).
    pub fn solve_mat(
        &self,
        client: &Client,
        b: &ComplexDenseMatrix<F>,
        x: &mut ComplexDenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        if b.nrows() != self.symbolic.nrows {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseQr::solve_mat (B.nrows)",
                expected: self.symbolic.nrows,
                actual: b.nrows(),
            });
        }
        if x.nrows() != self.symbolic.ncols || x.ncols() != b.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseQr::solve_mat (X shape)",
                expected: self.symbolic.ncols * b.ncols(),
                actual: x.nrows() * x.ncols(),
            });
        }
        let (b_re, b_im) = b.raw_bufs();
        let (x_re, x_im) = x.raw_bufs();
        self.solve_raw(client, b.ncols(), b_re, b_im, b.ld(), x_re, x_im, x.ld())
    }
}
