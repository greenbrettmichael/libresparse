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
use std::sync::Mutex;

use cubecl::prelude::*;

use crate::blas1::plane_reduce_params;
use crate::complex::{
    Complex, ComplexCsrMatrix, ComplexDenseMatrix, ComplexDeviceVec, ComplexOp, ComplexSymmetry,
    zgemm_submatrix, zherk_submatrix, ztrsm_submatrix,
};
use crate::complex_dense::{
    ZgeqrfWorkspace, zgeqrf_submatrix_with_ws, zgetf2_reg_panel_impl, zgetf2_smem_panel_impl,
    zgetrf_smem_impl, zgetrf_submatrix_device_status, zlaswp_submatrix_raw,
    zpotrf_64_smem_lower_impl, zpotrf_submatrix_device_status, zunmqr_submatrix,
};
use crate::dense::RawBuf;
use crate::descriptors::{Diag, Side, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::ordering::Ordering;
use crate::sparse_cholesky::{CachedGraph, default_graph_capture};
use crate::sparse_ldlt::{Inertia, LdltConfig};
use crate::sparse_lu::{SparseLuConfig, SymbolicLu};
use crate::sparse_qr::SymbolicQr;
use crate::spectral_common::f64_to_scalar;
use crate::stream::StreamPool;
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
const SMALL_CHOL_FACTOR_K: usize = 32;
const SMALL_CHOL_SMEM_STRIDE: usize = SMALL_CHOL_FACTOR_K + 1;
const MED_CHOL_FACTOR_K: usize = 64;
const ZCHOL_FUSED_CB_MAX_MOFF: usize = 32;
const ZCHOL_FUSED_TRSM_MAX_MOFF: usize = 64;
const ZCHOL_BATCHED_HERK_MAX_MOFF: usize = 640;
const ZCHOL_HERK64_MIN_MOFF: usize = 97;
const ZCHOL_HERK_TILE: usize = 32;
const ZCHOL_HERK_BK: usize = 16;
const ZCHOL_HERK_SMEM_STRIDE: usize = ZCHOL_HERK_TILE + 1;
const ZCHOL_HERK64_TILE: usize = 64;
const ZCHOL_HERK64_BK: usize = 8;
const ZCHOL_HERK64_SMEM_STRIDE: usize = ZCHOL_HERK64_TILE + 1;
const Z_ZERO_CHUNK_ELEMS: usize = 4096;
const Z_EXTEND_CHUNK_ELEMS: usize = 4096;
const SMALL_SOLVE_K: usize = 256;
const ZSOLVE_SMALL_K: usize = 32;
const ZSOLVE_SMALL_MOFF: usize = 64;
const ZSOLVE_MED_K: usize = 512;
const ZSOLVE_TRSV_PANEL: usize = 16;
const ZSOLVE_TRSV_SMEM_STRIDE: usize = ZSOLVE_TRSV_PANEL + 1;
const ZSOLVE_BATCHED_MAX_NRHS: usize = 4;
const ZSOLVE_GEMV_ROWS: usize = 32;
const ZSOLVE_GEMV_KSLICES: usize = 8;
const ZSOLVE_GEMV_STRIDE: usize = 33;
const MAX_BATCH_GRID_X: usize = 65535;
const COMPLEX_MAX_GRID_X: usize = 32_768;

#[inline]
fn grid_2d_for_blocks(num_blocks: usize, z: usize) -> CubeCount {
    let gx = num_blocks.clamp(1, COMPLEX_MAX_GRID_X);
    let gy = num_blocks.div_ceil(gx).max(1);
    CubeCount::Static(gx as u32, gy as u32, z.max(1) as u32)
}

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

/// Chunked multi-CTA zeroing of complex contribution blocks (`[cb_off, len]` pairs).
#[cube(launch_unchecked)]
fn batched_zero_complex_cb_chunks_kernel<F: Float>(
    cb_re: &mut [F],
    cb_im: &mut [F],
    chunks: &[u32],
    num_chunks: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_chunks as usize {
        terminate!();
    }
    let base = chunks[bidx * 2usize] as usize;
    let len = chunks[bidx * 2usize + 1usize] as usize;
    let mut i = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while i < len {
        cb_re[base + i] = F::new(0.0_f32);
        cb_im[base + i] = F::new(0.0_f32);
        i += stride;
    }
}

/// Multi-CTA chunked conflict-free Hermitian / Complex-Symmetric extend-add
/// (`[c_id, p_id, elem_start, elem_end]` tasks, `4096` elements per CTA).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_extend_add_hermitian_cb_chunks_kernel<F: Float>(
    cb_re: &mut [F],
    cb_im: &mut [F],
    l_re: &mut [F],
    l_im: &mut [F],
    rel_maps: &[u32],
    snode_meta: &[u32],
    tasks: &[u32],
    num_tasks: u32,
    #[comptime] is_herm: bool,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tasks as usize {
        terminate!();
    }
    let c_id = tasks[tidx * 4usize] as usize;
    let p_id = tasks[tidx * 4usize + 1usize] as usize;
    let elem_start = tasks[tidx * 4usize + 2usize] as usize;
    let elem_end = tasks[tidx * 4usize + 3usize] as usize;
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

    let mut idx = elem_start + UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while idx < elem_end {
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

/// Batched small-supernode Hermitian Cholesky panel (`k_s <= 32`, `64` threads/CTA).
/// Runs `zpotrf(L_11)` in `32x33` SMEM (`17.1 KB f64 / 8.6 KB f32`), fuses `L_21` TRSM when
/// `m_off <= 64`, and fuses `CB_s += L_21 * L_21^H` when `m_off <= 32`.
/// Larger `m_off` values are handled by multi-CTA `batched_zchol_trsm_right_kernel` and
/// `batched_zchol_herk_tiled_kernel` / `zherk_submatrix`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_small_panel_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    cb_re: &mut [F],
    cb_im: &mut [F],
    info: &mut [u32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
    let m = s * 8usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let cb_off = snode_meta[m + 4usize] as usize;
    let m_off = nrows - k_s;

    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;

    let mut s_re =
        Shared::<[F]>::new_slice(comptime!(SMALL_CHOL_FACTOR_K * SMALL_CHOL_SMEM_STRIDE));
    let mut s_im =
        Shared::<[F]>::new_slice(comptime!(SMALL_CHOL_FACTOR_K * SMALL_CHOL_SMEM_STRIDE));
    let mut inv_d = Shared::<[F]>::new_slice(comptime!(SMALL_CHOL_FACTOR_K));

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

    // 4. Fused L_21 TRSM for m_off <= 64 (and fused HERK for m_off <= 32).
    if m_off > 0usize && m_off <= ZCHOL_FUSED_TRSM_MAX_MOFF {
        if tid < m_off {
            let row_g = val_off + k_s + tid;
            let mut c = 0usize;
            while c < k_s {
                let mut sum_r = l_re[row_g + c * nrows];
                let mut sum_i = l_im[row_g + c * nrows];
                let mut p = 0usize;
                while p < c {
                    let xr = l_re[row_g + p * nrows];
                    let xi = l_im[row_g + p * nrows];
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
        }
        if m_off <= ZCHOL_FUSED_CB_MAX_MOFF {
            sync_cube();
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
}

/// Batched medium-supernode Hermitian Cholesky diagonal factorization (`32 < k_s <= 64`,
/// `64` threads/CTA). Uses 2x2 blocked `32x33` SMEM (`17.1 KB f64 / 8.6 KB f32`) so it runs
/// portably on every GPU backend including 32 KB WGSL/Metal.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_med_panel_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    info: &mut [u32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
    let m = s * 8usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let k2 = k_s - 32usize;

    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;

    let mut s_re =
        Shared::<[F]>::new_slice(comptime!(SMALL_CHOL_FACTOR_K * SMALL_CHOL_SMEM_STRIDE));
    let mut s_im =
        Shared::<[F]>::new_slice(comptime!(SMALL_CHOL_FACTOR_K * SMALL_CHOL_SMEM_STRIDE));
    let mut inv_d = Shared::<[F]>::new_slice(comptime!(SMALL_CHOL_FACTOR_K));

    // A. Factor top-left 32x32 block L_00 in SMEM.
    let mut idx = tid;
    while idx < 1024usize {
        let r = idx % 32usize;
        let c = idx / 32usize;
        if r >= c {
            let g = val_off + r + c * nrows;
            s_re[r + c * SMALL_CHOL_SMEM_STRIDE] = l_re[g];
            s_im[r + c * SMALL_CHOL_SMEM_STRIDE] = l_im[g];
        }
        idx += stride;
    }
    sync_cube();

    let mut j = 0usize;
    while j < 32usize {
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
        let rem = 32usize - (j + 1usize);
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

    // Write L_00 back.
    let mut w0 = tid;
    while w0 < 1024usize {
        let r = w0 % 32usize;
        let c = w0 / 32usize;
        if r >= c {
            let g = val_off + r + c * nrows;
            l_re[g] = s_re[r + c * SMALL_CHOL_SMEM_STRIDE];
            l_im[g] = s_im[r + c * SMALL_CHOL_SMEM_STRIDE];
        }
        w0 += stride;
    }

    // B. Solve L_10 (k2 x 32) = F_10 * L_00^{-H} directly against SMEM L_00.
    if tid < k2 {
        let row_g = val_off + 32usize + tid;
        let mut c = 0usize;
        while c < 32usize {
            let mut sum_r = l_re[row_g + c * nrows];
            let mut sum_i = l_im[row_g + c * nrows];
            let mut p = 0usize;
            while p < c {
                let xr = l_re[row_g + p * nrows];
                let xi = l_im[row_g + p * nrows];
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
    }
    sync_cube();

    // C. Load L_10 (k2 x 32) into SMEM and update L_11 -= L_10 * L_10^H.
    let mut l10_idx = tid;
    let l10_total = k2 * 32usize;
    while l10_idx < l10_total {
        let dr = l10_idx % k2;
        let c = l10_idx / k2;
        let g = val_off + (32usize + dr) + c * nrows;
        s_re[dr + c * SMALL_CHOL_SMEM_STRIDE] = l_re[g];
        s_im[dr + c * SMALL_CHOL_SMEM_STRIDE] = l_im[g];
        l10_idx += stride;
    }
    sync_cube();

    let k2_sq = k2 * k2;
    let mut u11_idx = tid;
    while u11_idx < k2_sq {
        let dr = u11_idx % k2;
        let dc = u11_idx / k2;
        if dr >= dc {
            let mut acc_r = F::new(0.0_f32);
            let mut acc_i = F::new(0.0_f32);
            let mut p = 0usize;
            while p < 32usize {
                let ar = s_re[dr + p * SMALL_CHOL_SMEM_STRIDE];
                let ai = s_im[dr + p * SMALL_CHOL_SMEM_STRIDE];
                let br = s_re[dc + p * SMALL_CHOL_SMEM_STRIDE];
                let bi = s_im[dc + p * SMALL_CHOL_SMEM_STRIDE];
                acc_r += ar * br + ai * bi;
                acc_i += ai * br - ar * bi;
                p += 1usize;
            }
            let g = val_off + (32usize + dr) + (32usize + dc) * nrows;
            l_re[g] = l_re[g] - acc_r;
            if dr == dc {
                l_im[g] = F::new(0.0_f32);
            } else {
                l_im[g] = l_im[g] - acc_i;
            }
        }
        u11_idx += stride;
    }
    sync_cube();

    // D. Load updated lower triangle of L_11 (k2 x k2) into SMEM and run zpotrf.
    let mut ld11 = tid;
    while ld11 < k2_sq {
        let dr = ld11 % k2;
        let dc = ld11 / k2;
        if dr >= dc {
            let g = val_off + (32usize + dr) + (32usize + dc) * nrows;
            s_re[dr + dc * SMALL_CHOL_SMEM_STRIDE] = l_re[g];
            s_im[dr + dc * SMALL_CHOL_SMEM_STRIDE] = l_im[g];
        }
        ld11 += stride;
    }
    sync_cube();

    let mut j2 = 0usize;
    while j2 < k2 {
        if tid == 0 {
            let d = s_re[j2 + j2 * SMALL_CHOL_SMEM_STRIDE];
            if d > F::new(0.0_f32) {
                let sq = F::sqrt(d);
                s_re[j2 + j2 * SMALL_CHOL_SMEM_STRIDE] = sq;
                s_im[j2 + j2 * SMALL_CHOL_SMEM_STRIDE] = F::new(0.0_f32);
                inv_d[j2] = F::new(1.0_f32) / sq;
            } else {
                info[0] = (col_start + 32usize + j2 + 1usize) as u32;
                s_re[j2 + j2 * SMALL_CHOL_SMEM_STRIDE] = F::new(1.0_f32);
                s_im[j2 + j2 * SMALL_CHOL_SMEM_STRIDE] = F::new(0.0_f32);
                inv_d[j2] = F::new(1.0_f32);
            }
        }
        sync_cube();
        let inv_jj = inv_d[j2];
        let rem = k2 - (j2 + 1usize);
        if tid < rem {
            let r = j2 + 1usize + tid;
            let pos = r + j2 * SMALL_CHOL_SMEM_STRIDE;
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
                let r = j2 + 1usize + dr;
                let c = j2 + 1usize + dc;
                let lr = s_re[r + j2 * SMALL_CHOL_SMEM_STRIDE];
                let li = s_im[r + j2 * SMALL_CHOL_SMEM_STRIDE];
                let cr = s_re[c + j2 * SMALL_CHOL_SMEM_STRIDE];
                let ci = s_im[c + j2 * SMALL_CHOL_SMEM_STRIDE];
                let dst = r + c * SMALL_CHOL_SMEM_STRIDE;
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
        j2 += 1usize;
    }

    // Write L_11 back.
    let mut w11 = tid;
    while w11 < k2_sq {
        let dr = w11 % k2;
        let dc = w11 / k2;
        if dr >= dc {
            let g = val_off + (32usize + dr) + (32usize + dc) * nrows;
            l_re[g] = s_re[dr + dc * SMALL_CHOL_SMEM_STRIDE];
            l_im[g] = s_im[dr + dc * SMALL_CHOL_SMEM_STRIDE];
        }
        w11 += stride;
    }
}

/// Batched all-in-SMEM `64x64` Hermitian Cholesky diagonal panel (`32 < k_s <= 64`, `f32`,
/// `33.3 KB` SMEM, `CubeDim::new_2d(32, 8)`). Delegates to [`zpotrf_64_smem_lower_impl`].
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_med_64_smem_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    info: &mut [u32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
    let m = s * 8usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;

    zpotrf_64_smem_lower_impl::<F>(l_re, l_im, info, val_off, nrows, k_s, col_start);
}

/// All-in-SMEM 2-stage `32x2` Hermitian Cholesky diagonal panel for any `1 <= n <= 64`
/// (`CubeDim::new_2d(32, 8)`, `34.1 KB f64 / 17.1 KB f32` SMEM).
///
/// Uses 1-barrier/column warp-0 pipelining for `L_00` and `L_11`, zero-barrier warp-shuffle
/// right-TRSM for `L_10`, and unrolled SMEM trailing HERK into `L_11` with zero intermediate
/// global memory round-trips.
#[cube]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::implicit_saturating_sub
)]
fn zpotrf_64_32x2_smem_lower_impl<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    info: &mut [u32],
    diag_off: usize,
    nrows: usize,
    n: usize,
    col_base: usize,
) {
    let b0 = if n < 32usize { n } else { 32usize };
    let k2 = if n > 32usize { n - 32usize } else { 0usize };

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32usize + lane;

    let mut s_re =
        Shared::<[F]>::new_slice(comptime!(SMALL_CHOL_FACTOR_K * SMALL_CHOL_SMEM_STRIDE));
    let mut s_im =
        Shared::<[F]>::new_slice(comptime!(SMALL_CHOL_FACTOR_K * SMALL_CHOL_SMEM_STRIDE));
    let mut x_re =
        Shared::<[F]>::new_slice(comptime!(SMALL_CHOL_FACTOR_K * SMALL_CHOL_SMEM_STRIDE));
    let mut x_im =
        Shared::<[F]>::new_slice(comptime!(SMALL_CHOL_FACTOR_K * SMALL_CHOL_SMEM_STRIDE));
    let mut inv_d = Shared::<[F]>::new_slice(comptime!(SMALL_CHOL_FACTOR_K));
    let mut s_fail = Shared::<[u32]>::new_slice(1usize);

    if tid == 0 {
        s_fail[0] = 0u32;
    }

    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    // Phase A: Load L_00 (b0 x b0 lower) into s_re/s_im and (if k2 > 0) F_10 (k2 x 32) into x_re/x_im.
    let mut c_ld = warp;
    while c_ld < b0 {
        if lane >= c_ld && lane < b0 {
            let g = diag_off + lane + c_ld * nrows;
            s_re[c_ld * SMALL_CHOL_SMEM_STRIDE + lane] = l_re[g];
            s_im[c_ld * SMALL_CHOL_SMEM_STRIDE + lane] = if lane == c_ld { zero } else { l_im[g] };
        }
        if k2 > 0usize && lane < k2 {
            let g10 = diag_off + (32usize + lane) + c_ld * nrows;
            x_re[lane * SMALL_CHOL_SMEM_STRIDE + c_ld] = l_re[g10];
            x_im[lane * SMALL_CHOL_SMEM_STRIDE + c_ld] = l_im[g10];
        }
        c_ld += 8usize;
    }
    sync_cube();

    // Factor L_00 (b0 x b0) with 1-barrier/column warp-0 pipelining.
    if warp == 0 {
        let mut inv0 = zero;
        if lane == 0 {
            let d = s_re[0];
            if d > zero {
                let sq = F::sqrt(d);
                s_re[0] = sq;
                s_im[0] = zero;
                inv0 = one / sq;
                inv_d[0] = inv0;
            } else {
                if s_fail[0] == 0u32 {
                    s_fail[0] = (col_base + 1usize) as u32;
                }
                s_re[0] = one;
                s_im[0] = zero;
                inv0 = one;
                inv_d[0] = one;
            }
        }
        let inv_b = plane_shuffle(inv0, 0u32);
        if lane > 0usize && lane < b0 {
            s_re[lane] *= inv_b;
            s_im[lane] *= inv_b;
        }
    }
    sync_cube();

    let mut j = 0usize;
    while j + 1usize < b0 {
        let lj_re = if lane < b0 {
            s_re[j * SMALL_CHOL_SMEM_STRIDE + lane]
        } else {
            zero
        };
        let lj_im = if lane < b0 {
            s_im[j * SMALL_CHOL_SMEM_STRIDE + lane]
        } else {
            zero
        };
        let mut c = j + 1usize + warp;
        while c < b0 {
            if lane >= c && lane < b0 {
                let cj_re = s_re[j * SMALL_CHOL_SMEM_STRIDE + c];
                let cj_im = s_im[j * SMALL_CHOL_SMEM_STRIDE + c];
                let dst = c * SMALL_CHOL_SMEM_STRIDE + lane;
                s_re[dst] = fma(-lj_re, cj_re, fma(-lj_im, cj_im, s_re[dst]));
                if lane == c {
                    s_im[dst] = zero;
                } else {
                    s_im[dst] = fma(-lj_im, cj_re, fma(lj_re, cj_im, s_im[dst]));
                }
            }
            if warp == 0 && c == j + 1usize {
                let mut inv_next = zero;
                if lane == c {
                    let d = s_re[c * SMALL_CHOL_SMEM_STRIDE + c];
                    if d > zero {
                        let sq = F::sqrt(d);
                        s_re[c * SMALL_CHOL_SMEM_STRIDE + c] = sq;
                        s_im[c * SMALL_CHOL_SMEM_STRIDE + c] = zero;
                        inv_next = one / sq;
                        inv_d[c] = inv_next;
                    } else {
                        if s_fail[0] == 0u32 {
                            s_fail[0] = (col_base + c + 1usize) as u32;
                        }
                        s_re[c * SMALL_CHOL_SMEM_STRIDE + c] = one;
                        s_im[c * SMALL_CHOL_SMEM_STRIDE + c] = zero;
                        inv_next = one;
                        inv_d[c] = one;
                    }
                }
                let inv_b = plane_shuffle(inv_next, c as u32);
                if lane > c && lane < b0 {
                    s_re[c * SMALL_CHOL_SMEM_STRIDE + lane] *= inv_b;
                    s_im[c * SMALL_CHOL_SMEM_STRIDE + lane] *= inv_b;
                }
            }
            c += 8usize;
        }
        sync_cube();
        j += 1usize;
    }

    // Write L_00 back to global memory.
    let mut c_st = warp;
    while c_st < b0 {
        if lane >= c_st && lane < b0 {
            let g = diag_off + lane + c_st * nrows;
            l_re[g] = s_re[c_st * SMALL_CHOL_SMEM_STRIDE + lane];
            l_im[g] = s_im[c_st * SMALL_CHOL_SMEM_STRIDE + lane];
        }
        c_st += 8usize;
    }

    if k2 > 0usize {
        // Phase B: Zero-barrier warp-shuffle right-TRSM L_10 = F_10 * L_00^{-H} in x_re/x_im.
        let mut base_r = 0usize;
        while base_r < k2 {
            let ra = base_r + warp;
            let rb = base_r + 8usize + warp;
            let mut xar = if ra < k2 {
                x_re[ra * SMALL_CHOL_SMEM_STRIDE + lane]
            } else {
                zero
            };
            let mut xai = if ra < k2 {
                x_im[ra * SMALL_CHOL_SMEM_STRIDE + lane]
            } else {
                zero
            };
            let mut xbr = if rb < k2 {
                x_re[rb * SMALL_CHOL_SMEM_STRIDE + lane]
            } else {
                zero
            };
            let mut xbi = if rb < k2 {
                x_im[rb * SMALL_CHOL_SMEM_STRIDE + lane]
            } else {
                zero
            };

            let mut kk = 0usize;
            while kk < 32usize {
                if lane == kk {
                    let inv_kk = inv_d[kk];
                    xar *= inv_kk;
                    xai *= inv_kk;
                    xbr *= inv_kk;
                    xbi *= inv_kk;
                }
                let xkar = plane_shuffle(xar, kk as u32);
                let xkai = plane_shuffle(xai, kk as u32);
                let xkbr = plane_shuffle(xbr, kk as u32);
                let xkbi = plane_shuffle(xbi, kk as u32);
                if lane > kk {
                    let lr = s_re[kk * SMALL_CHOL_SMEM_STRIDE + lane];
                    let li = s_im[kk * SMALL_CHOL_SMEM_STRIDE + lane];
                    xar = fma(-xkar, lr, fma(-xkai, li, xar));
                    xai = fma(-xkai, lr, fma(xkar, li, xai));
                    xbr = fma(-xkbr, lr, fma(-xkbi, li, xbr));
                    xbi = fma(-xkbi, lr, fma(xkbr, li, xbi));
                }
                kk += 1usize;
            }
            if ra < k2 {
                x_re[ra * SMALL_CHOL_SMEM_STRIDE + lane] = xar;
                x_im[ra * SMALL_CHOL_SMEM_STRIDE + lane] = xai;
            }
            if rb < k2 {
                x_re[rb * SMALL_CHOL_SMEM_STRIDE + lane] = xbr;
                x_im[rb * SMALL_CHOL_SMEM_STRIDE + lane] = xbi;
            }
            base_r += 16usize;
        }
        sync_cube();

        // Write solved L_10 coalesced back to global memory while x_re/x_im stays resident.
        let mut c_w10 = warp;
        while c_w10 < 32usize {
            if lane < k2 {
                let g10 = diag_off + (32usize + lane) + c_w10 * nrows;
                l_re[g10] = x_re[lane * SMALL_CHOL_SMEM_STRIDE + c_w10];
                l_im[g10] = x_im[lane * SMALL_CHOL_SMEM_STRIDE + c_w10];
            }
            c_w10 += 8usize;
        }

        // Phase C: Load L_11, subtract L_10 * L_10^H from SMEM x_re/x_im, write directly into s_re/s_im.
        let mut c_u = warp;
        while c_u < k2 {
            if lane >= c_u && lane < k2 {
                let g11 = diag_off + (32usize + lane) + (32usize + c_u) * nrows;
                let mut acc_r = l_re[g11];
                let mut acc_i = if lane == c_u { zero } else { l_im[g11] };
                let r_off = lane * SMALL_CHOL_SMEM_STRIDE;
                let c_off = c_u * SMALL_CHOL_SMEM_STRIDE;
                #[unroll]
                for p in 0..32usize {
                    let ar = x_re[r_off + p];
                    let ai = x_im[r_off + p];
                    let br = x_re[c_off + p];
                    let bi = x_im[c_off + p];
                    acc_r = fma(-ar, br, fma(-ai, bi, acc_r));
                    acc_i = fma(-ai, br, fma(ar, bi, acc_i));
                }
                s_re[c_u * SMALL_CHOL_SMEM_STRIDE + lane] = acc_r;
                s_im[c_u * SMALL_CHOL_SMEM_STRIDE + lane] = if lane == c_u { zero } else { acc_i };
            }
            c_u += 8usize;
        }
        sync_cube();

        // Phase D: Factor L_11 (k2 x k2) in s_re/s_im with 1-barrier/column warp-0 pipelining.
        if warp == 0 {
            let mut inv0 = zero;
            if lane == 0 {
                let d = s_re[0];
                if d > zero {
                    let sq = F::sqrt(d);
                    s_re[0] = sq;
                    s_im[0] = zero;
                    inv0 = one / sq;
                } else {
                    if s_fail[0] == 0u32 {
                        s_fail[0] = (col_base + 33usize) as u32;
                    }
                    s_re[0] = one;
                    s_im[0] = zero;
                    inv0 = one;
                }
            }
            let inv_b = plane_shuffle(inv0, 0u32);
            if lane > 0usize && lane < k2 {
                s_re[lane] *= inv_b;
                s_im[lane] *= inv_b;
            }
        }
        sync_cube();

        let mut j2 = 0usize;
        while j2 + 1usize < k2 {
            let lj_re = if lane < k2 {
                s_re[j2 * SMALL_CHOL_SMEM_STRIDE + lane]
            } else {
                zero
            };
            let lj_im = if lane < k2 {
                s_im[j2 * SMALL_CHOL_SMEM_STRIDE + lane]
            } else {
                zero
            };
            let mut c = j2 + 1usize + warp;
            while c < k2 {
                if lane >= c && lane < k2 {
                    let cj_re = s_re[j2 * SMALL_CHOL_SMEM_STRIDE + c];
                    let cj_im = s_im[j2 * SMALL_CHOL_SMEM_STRIDE + c];
                    let dst = c * SMALL_CHOL_SMEM_STRIDE + lane;
                    s_re[dst] = fma(-lj_re, cj_re, fma(-lj_im, cj_im, s_re[dst]));
                    if lane == c {
                        s_im[dst] = zero;
                    } else {
                        s_im[dst] = fma(-lj_im, cj_re, fma(lj_re, cj_im, s_im[dst]));
                    }
                }
                if warp == 0 && c == j2 + 1usize {
                    let mut inv_next = zero;
                    if lane == c {
                        let d = s_re[c * SMALL_CHOL_SMEM_STRIDE + c];
                        if d > zero {
                            let sq = F::sqrt(d);
                            s_re[c * SMALL_CHOL_SMEM_STRIDE + c] = sq;
                            s_im[c * SMALL_CHOL_SMEM_STRIDE + c] = zero;
                            inv_next = one / sq;
                        } else {
                            if s_fail[0] == 0u32 {
                                s_fail[0] = (col_base + 32usize + c + 1usize) as u32;
                            }
                            s_re[c * SMALL_CHOL_SMEM_STRIDE + c] = one;
                            s_im[c * SMALL_CHOL_SMEM_STRIDE + c] = zero;
                            inv_next = one;
                        }
                    }
                    let inv_b = plane_shuffle(inv_next, c as u32);
                    if lane > c && lane < k2 {
                        s_re[c * SMALL_CHOL_SMEM_STRIDE + lane] *= inv_b;
                        s_im[c * SMALL_CHOL_SMEM_STRIDE + lane] *= inv_b;
                    }
                }
                c += 8usize;
            }
            sync_cube();
            j2 += 1usize;
        }

        // Write L_11 back to global memory.
        let mut c_w11 = warp;
        while c_w11 < k2 {
            if lane >= c_w11 && lane < k2 {
                let g11 = diag_off + (32usize + lane) + (32usize + c_w11) * nrows;
                l_re[g11] = s_re[c_w11 * SMALL_CHOL_SMEM_STRIDE + lane];
                l_im[g11] = s_im[c_w11 * SMALL_CHOL_SMEM_STRIDE + lane];
            }
            c_w11 += 8usize;
        }
    }

    if tid == 0 && s_fail[0] != 0u32 {
        info[0] = s_fail[0];
    }
}

/// Batched all-in-SMEM 2-stage `32x2` Hermitian Cholesky diagonal panel (`32 < k_s <= 64`,
/// `CubeDim::new_2d(32, 8)`, `34.1 KB f64 / 17.1 KB f32` SMEM).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_med_32x2_smem_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    info: &mut [u32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
    let m = s * 8usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;

    zpotrf_64_32x2_smem_lower_impl::<F>(l_re, l_im, info, val_off, nrows, k_s, col_start);
}

/// Batched `f32` diagonal panel step (`L[j0..j1, j0..j1]`, `jb = min(k_s - j0, 64)`) for
/// level-batched large Cholesky supernodes (`k_s > 64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_potrf_step_64_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    info: &mut [u32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    j0: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
    let m = s * 8usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let j0_u = j0 as usize;
    let rem = k_s - j0_u;
    let jb = if rem < 64usize { rem } else { 64usize };

    zpotrf_64_smem_lower_impl::<F>(
        l_re,
        l_im,
        info,
        val_off + j0_u + j0_u * nrows,
        nrows,
        jb,
        col_start + j0_u,
    );
}

/// Batched `f64` diagonal panel step (`L[j0..j1, j0..j1]`, `jb = min(k_s - j0, 64)`) for
/// level-batched large Cholesky supernodes (`k_s > 64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_potrf_step_32x2_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    info: &mut [u32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    j0: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
    let m = s * 8usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let j0_u = j0 as usize;
    let rem = k_s - j0_u;
    let jb = if rem < 64usize { rem } else { 64usize };

    zpotrf_64_32x2_smem_lower_impl::<F>(
        l_re,
        l_im,
        info,
        val_off + j0_u + j0_u * nrows,
        nrows,
        jb,
        col_start + j0_u,
    );
}

/// Batched multi-CTA right-TRSM `L_21 = F_21 * L_11^{-H}` for any `k_s <= 64` (`64` coalesced
/// rows per CTA, `17.1 KB f64 / 8.6 KB f32` SMEM).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_trsm_right_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let s = tiles[tidx * 2usize] as usize;
    let row0 = tiles[tidx * 2usize + 1usize] as usize;
    let m = s * 8usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let m_off = nrows - k_s;

    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let r = row0 + tid;
    let row_g = val_off + k_s + r;

    let mut s_re =
        Shared::<[F]>::new_slice(comptime!(SMALL_CHOL_FACTOR_K * SMALL_CHOL_SMEM_STRIDE));
    let mut s_im =
        Shared::<[F]>::new_slice(comptime!(SMALL_CHOL_FACTOR_K * SMALL_CHOL_SMEM_STRIDE));
    let mut inv_d = Shared::<[F]>::new_slice(comptime!(SMALL_CHOL_FACTOR_K));

    // Block 0: columns 0..b0 (b0 = min(k_s, 32)).
    let b0 = if k_s < 32usize { k_s } else { 32usize };
    let b0_sq = b0 * b0;
    let mut idx = tid;
    while idx < b0_sq {
        let lr = idx % b0;
        let lc = idx / b0;
        if lr >= lc {
            let g = val_off + lr + lc * nrows;
            s_re[lr + lc * SMALL_CHOL_SMEM_STRIDE] = l_re[g];
            s_im[lr + lc * SMALL_CHOL_SMEM_STRIDE] = l_im[g];
            if lr == lc {
                inv_d[lc] = F::new(1.0_f32) / l_re[g];
            }
        }
        idx += stride;
    }
    sync_cube();

    if r < m_off {
        let mut c = 0usize;
        while c < b0 {
            let mut sum_r = l_re[row_g + c * nrows];
            let mut sum_i = l_im[row_g + c * nrows];
            let mut p = 0usize;
            while p < c {
                let xr = l_re[row_g + p * nrows];
                let xi = l_im[row_g + p * nrows];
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
    }

    // Block 1 (uniform across workgroup when k_s > 32): columns 32..k_s.
    if k_s > 32usize {
        let b1 = k_s - 32usize;
        sync_cube();
        // Load L_10 (b1 x 32) into SMEM.
        let l10_total = b1 * 32usize;
        let mut l10_idx = tid;
        while l10_idx < l10_total {
            let dr = l10_idx % b1;
            let p = l10_idx / b1;
            let g = val_off + (32usize + dr) + p * nrows;
            s_re[dr + p * SMALL_CHOL_SMEM_STRIDE] = l_re[g];
            s_im[dr + p * SMALL_CHOL_SMEM_STRIDE] = l_im[g];
            l10_idx += stride;
        }
        sync_cube();

        if r < m_off {
            let mut dc = 0usize;
            while dc < b1 {
                let mut sum_r = l_re[row_g + (32usize + dc) * nrows];
                let mut sum_i = l_im[row_g + (32usize + dc) * nrows];
                let mut p = 0usize;
                while p < 32usize {
                    let xr = l_re[row_g + p * nrows];
                    let xi = l_im[row_g + p * nrows];
                    let lr = s_re[dc + p * SMALL_CHOL_SMEM_STRIDE];
                    let li = s_im[dc + p * SMALL_CHOL_SMEM_STRIDE];
                    sum_r -= xr * lr + xi * li;
                    sum_i -= xi * lr - xr * li;
                    p += 1usize;
                }
                l_re[row_g + (32usize + dc) * nrows] = sum_r;
                l_im[row_g + (32usize + dc) * nrows] = sum_i;
                dc += 1usize;
            }
        }
        sync_cube();

        // Load lower triangle of L_11 (b1 x b1) into SMEM.
        let b1_sq = b1 * b1;
        let mut l11_idx = tid;
        while l11_idx < b1_sq {
            let lr = l11_idx % b1;
            let lc = l11_idx / b1;
            if lr >= lc {
                let g = val_off + (32usize + lr) + (32usize + lc) * nrows;
                s_re[lr + lc * SMALL_CHOL_SMEM_STRIDE] = l_re[g];
                s_im[lr + lc * SMALL_CHOL_SMEM_STRIDE] = l_im[g];
                if lr == lc {
                    inv_d[lc] = F::new(1.0_f32) / l_re[g];
                }
            }
            l11_idx += stride;
        }
        sync_cube();

        if r < m_off {
            let mut c = 0usize;
            while c < b1 {
                let mut sum_r = l_re[row_g + (32usize + c) * nrows];
                let mut sum_i = l_im[row_g + (32usize + c) * nrows];
                let mut p = 0usize;
                while p < c {
                    let xr = l_re[row_g + (32usize + p) * nrows];
                    let xi = l_im[row_g + (32usize + p) * nrows];
                    let lr = s_re[c + p * SMALL_CHOL_SMEM_STRIDE];
                    let li = s_im[c + p * SMALL_CHOL_SMEM_STRIDE];
                    sum_r -= xr * lr + xi * li;
                    sum_i -= xi * lr - xr * li;
                    p += 1usize;
                }
                let inv_cc = inv_d[c];
                l_re[row_g + (32usize + c) * nrows] = sum_r * inv_cc;
                l_im[row_g + (32usize + c) * nrows] = sum_i * inv_cc;
                c += 1usize;
            }
        }
    }
}

/// Zero-barrier warp-shuffle right-TRSM `X = F * L^{-H}` for any `1 <= jb <= 64`
/// (`16` coalesced rows per `32x8` CTA, `12.7 KB f32 / 25.3 KB f64` SMEM).
///
/// Keeps solved `X[:, 0..32]` resident in shared memory across the `32x32` trailing GEMM into
/// `X[:, 32..jb]`, achieving 1 coalesced global read + 1 coalesced global write per element
/// with zero barriers inside the triangular solves.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn zchol_trsm_right_warp_impl<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    diag_off: usize,
    row_base: usize,
    nrows: usize,
    nr: usize,
    jb: usize,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32usize + lane;
    let tx = tid & 15usize;
    let ty = tid >> 4usize;

    let mut sl_re =
        Shared::<[F]>::new_slice(comptime!(SMALL_CHOL_FACTOR_K * SMALL_CHOL_SMEM_STRIDE));
    let mut sl_im =
        Shared::<[F]>::new_slice(comptime!(SMALL_CHOL_FACTOR_K * SMALL_CHOL_SMEM_STRIDE));
    let mut sx_re = Shared::<[F]>::new_slice(comptime!(16usize * SMALL_CHOL_SMEM_STRIDE));
    let mut sx_im = Shared::<[F]>::new_slice(comptime!(16usize * SMALL_CHOL_SMEM_STRIDE));

    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    // Phase A: Solve X[:, 0..b0] = F[:, 0..b0] * L_00^{-H} (b0 = min(jb, 32)).
    let b0 = if jb < 32usize { jb } else { 32usize };
    if tx < nr {
        if ty < b0 {
            let g0 = row_base + tx + ty * nrows;
            sx_re[tx * SMALL_CHOL_SMEM_STRIDE + ty] = l_re[g0];
            sx_im[tx * SMALL_CHOL_SMEM_STRIDE + ty] = l_im[g0];
        }
        if ty + 16usize < b0 {
            let g1 = row_base + tx + (ty + 16usize) * nrows;
            sx_re[tx * SMALL_CHOL_SMEM_STRIDE + ty + 16usize] = l_re[g1];
            sx_im[tx * SMALL_CHOL_SMEM_STRIDE + ty + 16usize] = l_im[g1];
        }
    }
    let mut c0 = warp;
    while c0 < b0 {
        if lane >= c0 && lane < b0 {
            let g = diag_off + lane + c0 * nrows;
            if lane == c0 {
                sl_re[c0 * SMALL_CHOL_SMEM_STRIDE + c0] = one / l_re[g];
                sl_im[c0 * SMALL_CHOL_SMEM_STRIDE + c0] = zero;
            } else {
                sl_re[c0 * SMALL_CHOL_SMEM_STRIDE + lane] = l_re[g];
                sl_im[c0 * SMALL_CHOL_SMEM_STRIDE + lane] = l_im[g];
            }
        }
        c0 += 8usize;
    }
    sync_cube();

    let ra = warp;
    let rb = warp + 8usize;
    let mut xar = if ra < nr && lane < b0 {
        sx_re[ra * SMALL_CHOL_SMEM_STRIDE + lane]
    } else {
        zero
    };
    let mut xai = if ra < nr && lane < b0 {
        sx_im[ra * SMALL_CHOL_SMEM_STRIDE + lane]
    } else {
        zero
    };
    let mut xbr = if rb < nr && lane < b0 {
        sx_re[rb * SMALL_CHOL_SMEM_STRIDE + lane]
    } else {
        zero
    };
    let mut xbi = if rb < nr && lane < b0 {
        sx_im[rb * SMALL_CHOL_SMEM_STRIDE + lane]
    } else {
        zero
    };

    let mut kk = 0usize;
    while kk < b0 {
        if lane == kk {
            let inv_d = sl_re[kk * SMALL_CHOL_SMEM_STRIDE + kk];
            xar *= inv_d;
            xai *= inv_d;
            xbr *= inv_d;
            xbi *= inv_d;
        }
        let xkar = plane_shuffle(xar, kk as u32);
        let xkai = plane_shuffle(xai, kk as u32);
        let xkbr = plane_shuffle(xbr, kk as u32);
        let xkbi = plane_shuffle(xbi, kk as u32);
        if lane > kk && lane < b0 {
            let lr = sl_re[kk * SMALL_CHOL_SMEM_STRIDE + lane];
            let li = sl_im[kk * SMALL_CHOL_SMEM_STRIDE + lane];
            xar = fma(-xkar, lr, fma(-xkai, li, xar));
            xai = fma(-xkai, lr, fma(xkar, li, xai));
            xbr = fma(-xkbr, lr, fma(-xkbi, li, xbr));
            xbi = fma(-xkbi, lr, fma(xkbr, li, xbi));
        }
        kk += 1usize;
    }
    if ra < nr && lane < b0 {
        sx_re[ra * SMALL_CHOL_SMEM_STRIDE + lane] = xar;
        sx_im[ra * SMALL_CHOL_SMEM_STRIDE + lane] = xai;
    }
    if rb < nr && lane < b0 {
        sx_re[rb * SMALL_CHOL_SMEM_STRIDE + lane] = xbr;
        sx_im[rb * SMALL_CHOL_SMEM_STRIDE + lane] = xbi;
    }
    sync_cube();

    // Coalesced writeback of X[:, 0..b0] while keeping sx_re/sx_im resident for Phase B.
    if tx < nr {
        if ty < b0 {
            let g0 = row_base + tx + ty * nrows;
            l_re[g0] = sx_re[tx * SMALL_CHOL_SMEM_STRIDE + ty];
            l_im[g0] = sx_im[tx * SMALL_CHOL_SMEM_STRIDE + ty];
        }
        if ty + 16usize < b0 {
            let g1 = row_base + tx + (ty + 16usize) * nrows;
            l_re[g1] = sx_re[tx * SMALL_CHOL_SMEM_STRIDE + ty + 16usize];
            l_im[g1] = sx_im[tx * SMALL_CHOL_SMEM_STRIDE + ty + 16usize];
        }
    }

    if jb > 32usize {
        let b1 = jb - 32usize;
        // Phase B: Trailing GEMM X[:, 32..jb] -= X[:, 0..32] * L_10^H.
        let mut acc0r = if tx < nr && ty < b1 {
            l_re[row_base + tx + (32usize + ty) * nrows]
        } else {
            zero
        };
        let mut acc0i = if tx < nr && ty < b1 {
            l_im[row_base + tx + (32usize + ty) * nrows]
        } else {
            zero
        };
        let mut acc1r = if tx < nr && ty + 16usize < b1 {
            l_re[row_base + tx + (48usize + ty) * nrows]
        } else {
            zero
        };
        let mut acc1i = if tx < nr && ty + 16usize < b1 {
            l_im[row_base + tx + (48usize + ty) * nrows]
        } else {
            zero
        };

        let mut c10 = warp;
        while c10 < 32usize {
            if lane < b1 {
                let g = diag_off + (32usize + lane) + c10 * nrows;
                sl_re[c10 * SMALL_CHOL_SMEM_STRIDE + lane] = l_re[g];
                sl_im[c10 * SMALL_CHOL_SMEM_STRIDE + lane] = l_im[g];
            } else {
                sl_re[c10 * SMALL_CHOL_SMEM_STRIDE + lane] = zero;
                sl_im[c10 * SMALL_CHOL_SMEM_STRIDE + lane] = zero;
            }
            c10 += 8usize;
        }
        sync_cube();

        let x_row = tx * SMALL_CHOL_SMEM_STRIDE;
        #[unroll]
        for p in 0..32usize {
            let xr = sx_re[x_row + p];
            let xi = sx_im[x_row + p];
            let l0r = sl_re[p * SMALL_CHOL_SMEM_STRIDE + ty];
            let l0i = sl_im[p * SMALL_CHOL_SMEM_STRIDE + ty];
            let l1r = sl_re[p * SMALL_CHOL_SMEM_STRIDE + ty + 16usize];
            let l1i = sl_im[p * SMALL_CHOL_SMEM_STRIDE + ty + 16usize];
            acc0r = fma(-xr, l0r, fma(-xi, l0i, acc0r));
            acc0i = fma(-xi, l0r, fma(xr, l0i, acc0i));
            acc1r = fma(-xr, l1r, fma(-xi, l1i, acc1r));
            acc1i = fma(-xi, l1r, fma(xr, l1i, acc1i));
        }
        sync_cube();

        // Phase C: Solve X[:, 32..jb] = X[:, 32..jb] * L_11^{-H}.
        if tx < nr {
            if ty < b1 {
                sx_re[x_row + ty] = acc0r;
                sx_im[x_row + ty] = acc0i;
            }
            if ty + 16usize < b1 {
                sx_re[x_row + ty + 16usize] = acc1r;
                sx_im[x_row + ty + 16usize] = acc1i;
            }
        }
        let mut c1 = warp;
        while c1 < b1 {
            if lane >= c1 && lane < b1 {
                let g = diag_off + (32usize + lane) + (32usize + c1) * nrows;
                if lane == c1 {
                    sl_re[c1 * SMALL_CHOL_SMEM_STRIDE + c1] = one / l_re[g];
                    sl_im[c1 * SMALL_CHOL_SMEM_STRIDE + c1] = zero;
                } else {
                    sl_re[c1 * SMALL_CHOL_SMEM_STRIDE + lane] = l_re[g];
                    sl_im[c1 * SMALL_CHOL_SMEM_STRIDE + lane] = l_im[g];
                }
            }
            c1 += 8usize;
        }
        sync_cube();

        let mut yar = if ra < nr && lane < b1 {
            sx_re[ra * SMALL_CHOL_SMEM_STRIDE + lane]
        } else {
            zero
        };
        let mut yai = if ra < nr && lane < b1 {
            sx_im[ra * SMALL_CHOL_SMEM_STRIDE + lane]
        } else {
            zero
        };
        let mut ybr = if rb < nr && lane < b1 {
            sx_re[rb * SMALL_CHOL_SMEM_STRIDE + lane]
        } else {
            zero
        };
        let mut ybi = if rb < nr && lane < b1 {
            sx_im[rb * SMALL_CHOL_SMEM_STRIDE + lane]
        } else {
            zero
        };

        let mut kk2 = 0usize;
        while kk2 < b1 {
            if lane == kk2 {
                let inv_d = sl_re[kk2 * SMALL_CHOL_SMEM_STRIDE + kk2];
                yar *= inv_d;
                yai *= inv_d;
                ybr *= inv_d;
                ybi *= inv_d;
            }
            let ykar = plane_shuffle(yar, kk2 as u32);
            let ykai = plane_shuffle(yai, kk2 as u32);
            let ykbr = plane_shuffle(ybr, kk2 as u32);
            let ykbi = plane_shuffle(ybi, kk2 as u32);
            if lane > kk2 && lane < b1 {
                let lr = sl_re[kk2 * SMALL_CHOL_SMEM_STRIDE + lane];
                let li = sl_im[kk2 * SMALL_CHOL_SMEM_STRIDE + lane];
                yar = fma(-ykar, lr, fma(-ykai, li, yar));
                yai = fma(-ykai, lr, fma(ykar, li, yai));
                ybr = fma(-ykbr, lr, fma(-ykbi, li, ybr));
                ybi = fma(-ykbi, lr, fma(ykbr, li, ybi));
            }
            kk2 += 1usize;
        }
        if ra < nr && lane < b1 {
            sx_re[ra * SMALL_CHOL_SMEM_STRIDE + lane] = yar;
            sx_im[ra * SMALL_CHOL_SMEM_STRIDE + lane] = yai;
        }
        if rb < nr && lane < b1 {
            sx_re[rb * SMALL_CHOL_SMEM_STRIDE + lane] = ybr;
            sx_im[rb * SMALL_CHOL_SMEM_STRIDE + lane] = ybi;
        }
        sync_cube();

        if tx < nr {
            if ty < b1 {
                let g0 = row_base + tx + (32usize + ty) * nrows;
                l_re[g0] = sx_re[x_row + ty];
                l_im[g0] = sx_im[x_row + ty];
            }
            if ty + 16usize < b1 {
                let g1 = row_base + tx + (48usize + ty) * nrows;
                l_re[g1] = sx_re[x_row + ty + 16usize];
                l_im[g1] = sx_im[x_row + ty + 16usize];
            }
        }
    }
}

/// Batched zero-barrier warp-shuffle right-TRSM `L_21 = F_21 * L_11^{-H}` for any `k_s <= 64`
/// (`16` coalesced rows per `32x8` CTA, `12.7 KB f32 / 25.3 KB f64` SMEM).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_trsm_right_warp_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let s = tiles[tidx * 2usize] as usize;
    let row0 = tiles[tidx * 2usize + 1usize] as usize;
    let m = s * 8usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let m_off = nrows - k_s;

    let mut nr = m_off - row0;
    if nr > 16usize {
        nr = 16usize;
    }
    let row_base = val_off + k_s + row0;

    zchol_trsm_right_warp_impl::<F>(l_re, l_im, val_off, row_base, nrows, nr, k_s);
}

/// Batched unified panel right-TRSM `L[j1..nrows, j0..j1] *= L[j0..j1, j0..j1]^{-H}` for
/// level-batched large Cholesky supernodes (`k_s > 64`), solving both remaining `L_11` rows
/// and all `L_21` rows in one launch (`16` rows per `32x8` CTA).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_trsm_step_warp_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    j0: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let s = tiles[tidx * 2usize] as usize;
    let row0 = tiles[tidx * 2usize + 1usize] as usize;
    let m = s * 8usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let j0_u = j0 as usize;
    let rem = k_s - j0_u;
    let jb = if rem < 64usize { rem } else { 64usize };
    let j1 = j0_u + jb;
    let m_rem = nrows - j1;

    let mut nr = m_rem - row0;
    if nr > 16usize {
        nr = 16usize;
    }
    let diag_off = val_off + j0_u + j0_u * nrows;
    let row_base = val_off + j1 + row0 + j0_u * nrows;

    zchol_trsm_right_warp_impl::<F>(l_re, l_im, diag_off, row_base, nrows, nr, jb);
}

/// Batched tiled `32x32` Hermitian rank-k update (`CB_s += L_21 * L_21^H`, lower triangle) for
/// small and medium supernodes (`k_s <= 64`, `m_off <= 128`).
/// `16x16` CTA (`2x2` complex elements/thread, `BK = 16`, SMEM `16.9 KB f64 / 8.4 KB f32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_herk_tiled_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    cb_re: &mut [F],
    cb_im: &mut [F],
    snode_meta: &[u32],
    tasks: &[u32],
    num_tasks: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tasks as usize {
        terminate!();
    }
    let s = tasks[tidx * 3usize] as usize;
    let r0 = (tasks[tidx * 3usize + 1usize] as usize) * ZCHOL_HERK_TILE;
    let c0 = (tasks[tidx * 3usize + 2usize] as usize) * ZCHOL_HERK_TILE;
    let m = s * 8usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let cb_off = snode_meta[m + 4usize] as usize;
    let m_off = nrows - k_s;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let gr0 = r0 + tx;
    let gr1 = r0 + tx + 16usize;
    let gc0 = c0 + ty;
    let gc1 = c0 + ty + 16usize;

    let mut sa_re = Shared::<[F]>::new_slice(comptime!(ZCHOL_HERK_SMEM_STRIDE * ZCHOL_HERK_BK));
    let mut sa_im = Shared::<[F]>::new_slice(comptime!(ZCHOL_HERK_SMEM_STRIDE * ZCHOL_HERK_BK));
    let mut sb_re = Shared::<[F]>::new_slice(comptime!(ZCHOL_HERK_SMEM_STRIDE * ZCHOL_HERK_BK));
    let mut sb_im = Shared::<[F]>::new_slice(comptime!(ZCHOL_HERK_SMEM_STRIDE * ZCHOL_HERK_BK));

    let zero = F::new(0.0_f32);
    let mut r00 = zero;
    let mut i00 = zero;
    let mut r10 = zero;
    let mut i10 = zero;
    let mut r01 = zero;
    let mut i01 = zero;
    let mut r11 = zero;
    let mut i11 = zero;

    let mut kb = 0usize;
    while kb < k_s {
        let k = kb + ty;
        let k_valid = k < k_s;
        let col_base = val_off + k_s + k * nrows;

        if k_valid && gr0 < m_off {
            sa_re[tx + ty * ZCHOL_HERK_SMEM_STRIDE] = l_re[col_base + gr0];
            sa_im[tx + ty * ZCHOL_HERK_SMEM_STRIDE] = l_im[col_base + gr0];
        } else {
            sa_re[tx + ty * ZCHOL_HERK_SMEM_STRIDE] = zero;
            sa_im[tx + ty * ZCHOL_HERK_SMEM_STRIDE] = zero;
        }
        if k_valid && gr1 < m_off {
            sa_re[tx + 16usize + ty * ZCHOL_HERK_SMEM_STRIDE] = l_re[col_base + gr1];
            sa_im[tx + 16usize + ty * ZCHOL_HERK_SMEM_STRIDE] = l_im[col_base + gr1];
        } else {
            sa_re[tx + 16usize + ty * ZCHOL_HERK_SMEM_STRIDE] = zero;
            sa_im[tx + 16usize + ty * ZCHOL_HERK_SMEM_STRIDE] = zero;
        }

        let br0 = c0 + tx;
        let br1 = c0 + tx + 16usize;
        if k_valid && br0 < m_off {
            sb_re[tx + ty * ZCHOL_HERK_SMEM_STRIDE] = l_re[col_base + br0];
            sb_im[tx + ty * ZCHOL_HERK_SMEM_STRIDE] = l_im[col_base + br0];
        } else {
            sb_re[tx + ty * ZCHOL_HERK_SMEM_STRIDE] = zero;
            sb_im[tx + ty * ZCHOL_HERK_SMEM_STRIDE] = zero;
        }
        if k_valid && br1 < m_off {
            sb_re[tx + 16usize + ty * ZCHOL_HERK_SMEM_STRIDE] = l_re[col_base + br1];
            sb_im[tx + 16usize + ty * ZCHOL_HERK_SMEM_STRIDE] = l_im[col_base + br1];
        } else {
            sb_re[tx + 16usize + ty * ZCHOL_HERK_SMEM_STRIDE] = zero;
            sb_im[tx + 16usize + ty * ZCHOL_HERK_SMEM_STRIDE] = zero;
        }
        sync_cube();

        #[unroll]
        for kk in 0..ZCHOL_HERK_BK {
            let k_off = kk * ZCHOL_HERK_SMEM_STRIDE;
            let a0r = sa_re[tx + k_off];
            let a0i = sa_im[tx + k_off];
            let a1r = sa_re[tx + 16usize + k_off];
            let a1i = sa_im[tx + 16usize + k_off];
            let b0r = sb_re[ty + k_off];
            let b0i = sb_im[ty + k_off];
            let b1r = sb_re[ty + 16usize + k_off];
            let b1i = sb_im[ty + 16usize + k_off];

            // a * conj(b) = (ar*br + ai*bi) + i*(ai*br - ar*bi)
            r00 = fma(a0r, b0r, fma(a0i, b0i, r00));
            i00 = fma(a0i, b0r, fma(-a0r, b0i, i00));
            r10 = fma(a1r, b0r, fma(a1i, b0i, r10));
            i10 = fma(a1i, b0r, fma(-a1r, b0i, i10));
            r01 = fma(a0r, b1r, fma(a0i, b1i, r01));
            i01 = fma(a0i, b1r, fma(-a0r, b1i, i01));
            r11 = fma(a1r, b1r, fma(a1i, b1i, r11));
            i11 = fma(a1i, b1r, fma(-a1r, b1i, i11));
        }
        sync_cube();
        kb += ZCHOL_HERK_BK;
    }

    if gr0 < m_off && gc0 < m_off && gr0 >= gc0 {
        let d = cb_off + gr0 + gc0 * m_off;
        cb_re[d] = cb_re[d] + r00;
        if gr0 == gc0 {
            cb_im[d] = zero;
        } else {
            cb_im[d] = cb_im[d] + i00;
        }
    }
    if gr1 < m_off && gc0 < m_off && gr1 >= gc0 {
        let d = cb_off + gr1 + gc0 * m_off;
        cb_re[d] = cb_re[d] + r10;
        if gr1 == gc0 {
            cb_im[d] = zero;
        } else {
            cb_im[d] = cb_im[d] + i10;
        }
    }
    if gr0 < m_off && gc1 < m_off && gr0 >= gc1 {
        let d = cb_off + gr0 + gc1 * m_off;
        cb_re[d] = cb_re[d] + r01;
        if gr0 == gc1 {
            cb_im[d] = zero;
        } else {
            cb_im[d] = cb_im[d] + i01;
        }
    }
    if gr1 < m_off && gc1 < m_off && gr1 >= gc1 {
        let d = cb_off + gr1 + gc1 * m_off;
        cb_re[d] = cb_re[d] + r11;
        if gr1 == gc1 {
            cb_im[d] = zero;
        } else {
            cb_im[d] = cb_im[d] + i11;
        }
    }
}

/// Batched tiled `64x64` Hermitian rank-k update (`CB_s += L_21 * L_21^H`, lower triangle)
/// for larger fronts (`96 < m_off <= 640`).
/// `16x16` CTA (`4x4` complex elements/thread, `BK = 8`, SMEM `16.6 KB f64 / 8.3 KB f32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zchol_herk_tiled64_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    cb_re: &mut [F],
    cb_im: &mut [F],
    snode_meta: &[u32],
    tasks: &[u32],
    num_tasks: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tasks as usize {
        terminate!();
    }
    let s = tasks[tidx * 3usize] as usize;
    let r0 = (tasks[tidx * 3usize + 1usize] as usize) * ZCHOL_HERK64_TILE;
    let c0 = (tasks[tidx * 3usize + 2usize] as usize) * ZCHOL_HERK64_TILE;
    let m = s * 8usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let cb_off = snode_meta[m + 4usize] as usize;
    let m_off = nrows - k_s;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16usize + tx;
    let ld_row = tid & 31usize;
    let ld_kk = tid >> 5usize;

    let mut sa_re = Shared::<[F]>::new_slice(comptime!(ZCHOL_HERK64_SMEM_STRIDE * ZCHOL_HERK64_BK));
    let mut sa_im = Shared::<[F]>::new_slice(comptime!(ZCHOL_HERK64_SMEM_STRIDE * ZCHOL_HERK64_BK));
    let mut sb_re = Shared::<[F]>::new_slice(comptime!(ZCHOL_HERK64_SMEM_STRIDE * ZCHOL_HERK64_BK));
    let mut sb_im = Shared::<[F]>::new_slice(comptime!(ZCHOL_HERK64_SMEM_STRIDE * ZCHOL_HERK64_BK));

    let zero = F::new(0.0_f32);
    let mut r00 = zero;
    let mut i00 = zero;
    let mut r10 = zero;
    let mut i10 = zero;
    let mut r20 = zero;
    let mut i20 = zero;
    let mut r30 = zero;
    let mut i30 = zero;
    let mut r01 = zero;
    let mut i01 = zero;
    let mut r11 = zero;
    let mut i11 = zero;
    let mut r21 = zero;
    let mut i21 = zero;
    let mut r31 = zero;
    let mut i31 = zero;
    let mut r02 = zero;
    let mut i02 = zero;
    let mut r12 = zero;
    let mut i12 = zero;
    let mut r22 = zero;
    let mut i22 = zero;
    let mut r32 = zero;
    let mut i32 = zero;
    let mut r03 = zero;
    let mut i03 = zero;
    let mut r13 = zero;
    let mut i13 = zero;
    let mut r23 = zero;
    let mut i23 = zero;
    let mut r33 = zero;
    let mut i33 = zero;

    let mut kb = 0usize;
    while kb < k_s {
        let k = kb + ld_kk;
        let k_valid = k < k_s;
        let col_base = val_off + k_s + k * nrows;
        let s_off = ld_kk * ZCHOL_HERK64_SMEM_STRIDE + ld_row;

        let ar0 = r0 + ld_row;
        let ar1 = ar0 + 32usize;
        if k_valid && ar0 < m_off {
            sa_re[s_off] = l_re[col_base + ar0];
            sa_im[s_off] = l_im[col_base + ar0];
        } else {
            sa_re[s_off] = zero;
            sa_im[s_off] = zero;
        }
        if k_valid && ar1 < m_off {
            sa_re[s_off + 32usize] = l_re[col_base + ar1];
            sa_im[s_off + 32usize] = l_im[col_base + ar1];
        } else {
            sa_re[s_off + 32usize] = zero;
            sa_im[s_off + 32usize] = zero;
        }

        let br0 = c0 + ld_row;
        let br1 = br0 + 32usize;
        if k_valid && br0 < m_off {
            sb_re[s_off] = l_re[col_base + br0];
            sb_im[s_off] = l_im[col_base + br0];
        } else {
            sb_re[s_off] = zero;
            sb_im[s_off] = zero;
        }
        if k_valid && br1 < m_off {
            sb_re[s_off + 32usize] = l_re[col_base + br1];
            sb_im[s_off + 32usize] = l_im[col_base + br1];
        } else {
            sb_re[s_off + 32usize] = zero;
            sb_im[s_off + 32usize] = zero;
        }
        sync_cube();

        #[unroll]
        for kk in 0..ZCHOL_HERK64_BK {
            let k_off = kk * ZCHOL_HERK64_SMEM_STRIDE;
            let a0r = sa_re[k_off + tx];
            let a0i = sa_im[k_off + tx];
            let a1r = sa_re[k_off + tx + 16usize];
            let a1i = sa_im[k_off + tx + 16usize];
            let a2r = sa_re[k_off + tx + 32usize];
            let a2i = sa_im[k_off + tx + 32usize];
            let a3r = sa_re[k_off + tx + 48usize];
            let a3i = sa_im[k_off + tx + 48usize];

            let b0r = sb_re[k_off + ty];
            let b0i = sb_im[k_off + ty];
            r00 = fma(a0r, b0r, fma(a0i, b0i, r00));
            i00 = fma(a0i, b0r, fma(-a0r, b0i, i00));
            r10 = fma(a1r, b0r, fma(a1i, b0i, r10));
            i10 = fma(a1i, b0r, fma(-a1r, b0i, i10));
            r20 = fma(a2r, b0r, fma(a2i, b0i, r20));
            i20 = fma(a2i, b0r, fma(-a2r, b0i, i20));
            r30 = fma(a3r, b0r, fma(a3i, b0i, r30));
            i30 = fma(a3i, b0r, fma(-a3r, b0i, i30));

            let b1r = sb_re[k_off + ty + 16usize];
            let b1i = sb_im[k_off + ty + 16usize];
            r01 = fma(a0r, b1r, fma(a0i, b1i, r01));
            i01 = fma(a0i, b1r, fma(-a0r, b1i, i01));
            r11 = fma(a1r, b1r, fma(a1i, b1i, r11));
            i11 = fma(a1i, b1r, fma(-a1r, b1i, i11));
            r21 = fma(a2r, b1r, fma(a2i, b1i, r21));
            i21 = fma(a2i, b1r, fma(-a2r, b1i, i21));
            r31 = fma(a3r, b1r, fma(a3i, b1i, r31));
            i31 = fma(a3i, b1r, fma(-a3r, b1i, i31));

            let b2r = sb_re[k_off + ty + 32usize];
            let b2i = sb_im[k_off + ty + 32usize];
            r02 = fma(a0r, b2r, fma(a0i, b2i, r02));
            i02 = fma(a0i, b2r, fma(-a0r, b2i, i02));
            r12 = fma(a1r, b2r, fma(a1i, b2i, r12));
            i12 = fma(a1i, b2r, fma(-a1r, b2i, i12));
            r22 = fma(a2r, b2r, fma(a2i, b2i, r22));
            i22 = fma(a2i, b2r, fma(-a2r, b2i, i22));
            r32 = fma(a3r, b2r, fma(a3i, b2i, r32));
            i32 = fma(a3i, b2r, fma(-a3r, b2i, i32));

            let b3r = sb_re[k_off + ty + 48usize];
            let b3i = sb_im[k_off + ty + 48usize];
            r03 = fma(a0r, b3r, fma(a0i, b3i, r03));
            i03 = fma(a0i, b3r, fma(-a0r, b3i, i03));
            r13 = fma(a1r, b3r, fma(a1i, b3i, r13));
            i13 = fma(a1i, b3r, fma(-a1r, b3i, i13));
            r23 = fma(a2r, b3r, fma(a2i, b3i, r23));
            i23 = fma(a2i, b3r, fma(-a2r, b3i, i23));
            r33 = fma(a3r, b3r, fma(a3i, b3i, r33));
            i33 = fma(a3i, b3r, fma(-a3r, b3i, i33));
        }
        sync_cube();
        kb += ZCHOL_HERK64_BK;
    }

    let gr0 = r0 + tx;
    let gr1 = gr0 + 16usize;
    let gr2 = gr0 + 32usize;
    let gr3 = gr0 + 48usize;
    let gc0 = c0 + ty;
    let gc1 = gc0 + 16usize;
    let gc2 = gc0 + 32usize;
    let gc3 = gc0 + 48usize;

    if gc0 < m_off {
        let cbase = cb_off + gc0 * m_off;
        if gr0 < m_off && gr0 >= gc0 {
            let d = cbase + gr0;
            cb_re[d] = cb_re[d] + r00;
            cb_im[d] = if gr0 == gc0 { zero } else { cb_im[d] + i00 };
        }
        if gr1 < m_off && gr1 >= gc0 {
            let d = cbase + gr1;
            cb_re[d] = cb_re[d] + r10;
            cb_im[d] = if gr1 == gc0 { zero } else { cb_im[d] + i10 };
        }
        if gr2 < m_off && gr2 >= gc0 {
            let d = cbase + gr2;
            cb_re[d] = cb_re[d] + r20;
            cb_im[d] = if gr2 == gc0 { zero } else { cb_im[d] + i20 };
        }
        if gr3 < m_off && gr3 >= gc0 {
            let d = cbase + gr3;
            cb_re[d] = cb_re[d] + r30;
            cb_im[d] = if gr3 == gc0 { zero } else { cb_im[d] + i30 };
        }
    }
    if gc1 < m_off {
        let cbase = cb_off + gc1 * m_off;
        if gr0 < m_off && gr0 >= gc1 {
            let d = cbase + gr0;
            cb_re[d] = cb_re[d] + r01;
            cb_im[d] = if gr0 == gc1 { zero } else { cb_im[d] + i01 };
        }
        if gr1 < m_off && gr1 >= gc1 {
            let d = cbase + gr1;
            cb_re[d] = cb_re[d] + r11;
            cb_im[d] = if gr1 == gc1 { zero } else { cb_im[d] + i11 };
        }
        if gr2 < m_off && gr2 >= gc1 {
            let d = cbase + gr2;
            cb_re[d] = cb_re[d] + r21;
            cb_im[d] = if gr2 == gc1 { zero } else { cb_im[d] + i21 };
        }
        if gr3 < m_off && gr3 >= gc1 {
            let d = cbase + gr3;
            cb_re[d] = cb_re[d] + r31;
            cb_im[d] = if gr3 == gc1 { zero } else { cb_im[d] + i31 };
        }
    }
    if gc2 < m_off {
        let cbase = cb_off + gc2 * m_off;
        if gr0 < m_off && gr0 >= gc2 {
            let d = cbase + gr0;
            cb_re[d] = cb_re[d] + r02;
            cb_im[d] = if gr0 == gc2 { zero } else { cb_im[d] + i02 };
        }
        if gr1 < m_off && gr1 >= gc2 {
            let d = cbase + gr1;
            cb_re[d] = cb_re[d] + r12;
            cb_im[d] = if gr1 == gc2 { zero } else { cb_im[d] + i12 };
        }
        if gr2 < m_off && gr2 >= gc2 {
            let d = cbase + gr2;
            cb_re[d] = cb_re[d] + r22;
            cb_im[d] = if gr2 == gc2 { zero } else { cb_im[d] + i22 };
        }
        if gr3 < m_off && gr3 >= gc2 {
            let d = cbase + gr3;
            cb_re[d] = cb_re[d] + r32;
            cb_im[d] = if gr3 == gc2 { zero } else { cb_im[d] + i32 };
        }
    }
    if gc3 < m_off {
        let cbase = cb_off + gc3 * m_off;
        if gr0 < m_off && gr0 >= gc3 {
            let d = cbase + gr0;
            cb_re[d] = cb_re[d] + r03;
            cb_im[d] = if gr0 == gc3 { zero } else { cb_im[d] + i03 };
        }
        if gr1 < m_off && gr1 >= gc3 {
            let d = cbase + gr1;
            cb_re[d] = cb_re[d] + r13;
            cb_im[d] = if gr1 == gc3 { zero } else { cb_im[d] + i13 };
        }
        if gr2 < m_off && gr2 >= gc3 {
            let d = cbase + gr2;
            cb_re[d] = cb_re[d] + r23;
            cb_im[d] = if gr2 == gc3 { zero } else { cb_im[d] + i23 };
        }
        if gr3 < m_off && gr3 >= gc3 {
            let d = cbase + gr3;
            cb_re[d] = cb_re[d] + r33;
            cb_im[d] = if gr3 == gc3 { zero } else { cb_im[d] + i33 };
        }
    }
}

/// Batched unified lower-trapezoid trailing update for level-batched large Cholesky supernodes
/// (`k_s > j0 + 64`): updates BOTH trailing `L_11` and trailing `L_21` in one launch:
/// `L[j1 + r, j1 + c] -= sum_{p=j0..j1} L[j1 + r, p] * conj(L[j1 + c, p])` for `r >= c`.
/// `64x64` output tile (`16x16` CTA, `4x4`/thread, `BK = 8`, fixed `K = 64`, `16.6 KB f64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zchol_trap_update_64_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    snode_meta: &[u32],
    tasks: &[u32],
    num_tasks: u32,
    j0: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tasks as usize {
        terminate!();
    }
    let s = tasks[tidx * 3usize] as usize;
    let r0 = (tasks[tidx * 3usize + 1usize] as usize) * ZCHOL_HERK64_TILE;
    let c0 = (tasks[tidx * 3usize + 2usize] as usize) * ZCHOL_HERK64_TILE;
    let m = s * 8usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let j0_u = j0 as usize;
    let j1 = j0_u + 64usize;
    let m_rem = nrows - j1;
    let k_rem = k_s - j1;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16usize + tx;
    let ld_row = tid & 31usize;
    let ld_kk = tid >> 5usize;

    let mut sa_re = Shared::<[F]>::new_slice(comptime!(ZCHOL_HERK64_SMEM_STRIDE * ZCHOL_HERK64_BK));
    let mut sa_im = Shared::<[F]>::new_slice(comptime!(ZCHOL_HERK64_SMEM_STRIDE * ZCHOL_HERK64_BK));
    let mut sb_re = Shared::<[F]>::new_slice(comptime!(ZCHOL_HERK64_SMEM_STRIDE * ZCHOL_HERK64_BK));
    let mut sb_im = Shared::<[F]>::new_slice(comptime!(ZCHOL_HERK64_SMEM_STRIDE * ZCHOL_HERK64_BK));

    let zero = F::new(0.0_f32);
    let mut r00 = zero;
    let mut i00 = zero;
    let mut r10 = zero;
    let mut i10 = zero;
    let mut r20 = zero;
    let mut i20 = zero;
    let mut r30 = zero;
    let mut i30 = zero;
    let mut r01 = zero;
    let mut i01 = zero;
    let mut r11 = zero;
    let mut i11 = zero;
    let mut r21 = zero;
    let mut i21 = zero;
    let mut r31 = zero;
    let mut i31 = zero;
    let mut r02 = zero;
    let mut i02 = zero;
    let mut r12 = zero;
    let mut i12 = zero;
    let mut r22 = zero;
    let mut i22 = zero;
    let mut r32 = zero;
    let mut i32 = zero;
    let mut r03 = zero;
    let mut i03 = zero;
    let mut r13 = zero;
    let mut i13 = zero;
    let mut r23 = zero;
    let mut i23 = zero;
    let mut r33 = zero;
    let mut i33 = zero;

    let mut kb = 0usize;
    while kb < 64usize {
        let k = j0_u + kb + ld_kk;
        let col_base = val_off + j1 + k * nrows;
        let s_off = ld_kk * ZCHOL_HERK64_SMEM_STRIDE + ld_row;

        let ar0 = r0 + ld_row;
        let ar1 = ar0 + 32usize;
        if ar0 < m_rem {
            sa_re[s_off] = l_re[col_base + ar0];
            sa_im[s_off] = l_im[col_base + ar0];
        } else {
            sa_re[s_off] = zero;
            sa_im[s_off] = zero;
        }
        if ar1 < m_rem {
            sa_re[s_off + 32usize] = l_re[col_base + ar1];
            sa_im[s_off + 32usize] = l_im[col_base + ar1];
        } else {
            sa_re[s_off + 32usize] = zero;
            sa_im[s_off + 32usize] = zero;
        }

        let br0 = c0 + ld_row;
        let br1 = br0 + 32usize;
        if br0 < k_rem {
            sb_re[s_off] = l_re[col_base + br0];
            sb_im[s_off] = l_im[col_base + br0];
        } else {
            sb_re[s_off] = zero;
            sb_im[s_off] = zero;
        }
        if br1 < k_rem {
            sb_re[s_off + 32usize] = l_re[col_base + br1];
            sb_im[s_off + 32usize] = l_im[col_base + br1];
        } else {
            sb_re[s_off + 32usize] = zero;
            sb_im[s_off + 32usize] = zero;
        }
        sync_cube();

        #[unroll]
        for kk in 0..ZCHOL_HERK64_BK {
            let k_off = kk * ZCHOL_HERK64_SMEM_STRIDE;
            let a0r = sa_re[k_off + tx];
            let a0i = sa_im[k_off + tx];
            let a1r = sa_re[k_off + tx + 16usize];
            let a1i = sa_im[k_off + tx + 16usize];
            let a2r = sa_re[k_off + tx + 32usize];
            let a2i = sa_im[k_off + tx + 32usize];
            let a3r = sa_re[k_off + tx + 48usize];
            let a3i = sa_im[k_off + tx + 48usize];

            let b0r = sb_re[k_off + ty];
            let b0i = sb_im[k_off + ty];
            r00 = fma(a0r, b0r, fma(a0i, b0i, r00));
            i00 = fma(a0i, b0r, fma(-a0r, b0i, i00));
            r10 = fma(a1r, b0r, fma(a1i, b0i, r10));
            i10 = fma(a1i, b0r, fma(-a1r, b0i, i10));
            r20 = fma(a2r, b0r, fma(a2i, b0i, r20));
            i20 = fma(a2i, b0r, fma(-a2r, b0i, i20));
            r30 = fma(a3r, b0r, fma(a3i, b0i, r30));
            i30 = fma(a3i, b0r, fma(-a3r, b0i, i30));

            let b1r = sb_re[k_off + ty + 16usize];
            let b1i = sb_im[k_off + ty + 16usize];
            r01 = fma(a0r, b1r, fma(a0i, b1i, r01));
            i01 = fma(a0i, b1r, fma(-a0r, b1i, i01));
            r11 = fma(a1r, b1r, fma(a1i, b1i, r11));
            i11 = fma(a1i, b1r, fma(-a1r, b1i, i11));
            r21 = fma(a2r, b1r, fma(a2i, b1i, r21));
            i21 = fma(a2i, b1r, fma(-a2r, b1i, i21));
            r31 = fma(a3r, b1r, fma(a3i, b1i, r31));
            i31 = fma(a3i, b1r, fma(-a3r, b1i, i31));

            let b2r = sb_re[k_off + ty + 32usize];
            let b2i = sb_im[k_off + ty + 32usize];
            r02 = fma(a0r, b2r, fma(a0i, b2i, r02));
            i02 = fma(a0i, b2r, fma(-a0r, b2i, i02));
            r12 = fma(a1r, b2r, fma(a1i, b2i, r12));
            i12 = fma(a1i, b2r, fma(-a1r, b2i, i12));
            r22 = fma(a2r, b2r, fma(a2i, b2i, r22));
            i22 = fma(a2i, b2r, fma(-a2r, b2i, i22));
            r32 = fma(a3r, b2r, fma(a3i, b2i, r32));
            i32 = fma(a3i, b2r, fma(-a3r, b2i, i32));

            let b3r = sb_re[k_off + ty + 48usize];
            let b3i = sb_im[k_off + ty + 48usize];
            r03 = fma(a0r, b3r, fma(a0i, b3i, r03));
            i03 = fma(a0i, b3r, fma(-a0r, b3i, i03));
            r13 = fma(a1r, b3r, fma(a1i, b3i, r13));
            i13 = fma(a1i, b3r, fma(-a1r, b3i, i13));
            r23 = fma(a2r, b3r, fma(a2i, b3i, r23));
            i23 = fma(a2i, b3r, fma(-a2r, b3i, i23));
            r33 = fma(a3r, b3r, fma(a3i, b3i, r33));
            i33 = fma(a3i, b3r, fma(-a3r, b3i, i33));
        }
        sync_cube();
        kb += ZCHOL_HERK64_BK;
    }

    let gr0 = r0 + tx;
    let gr1 = gr0 + 16usize;
    let gr2 = gr0 + 32usize;
    let gr3 = gr0 + 48usize;
    let gc0 = c0 + ty;
    let gc1 = gc0 + 16usize;
    let gc2 = gc0 + 32usize;
    let gc3 = gc0 + 48usize;

    if gc0 < k_rem {
        let cbase = val_off + j1 + (j1 + gc0) * nrows;
        if gr0 < m_rem && gr0 >= gc0 {
            let d = cbase + gr0;
            l_re[d] -= r00;
            l_im[d] = if gr0 == gc0 { zero } else { l_im[d] - i00 };
        }
        if gr1 < m_rem && gr1 >= gc0 {
            let d = cbase + gr1;
            l_re[d] -= r10;
            l_im[d] = if gr1 == gc0 { zero } else { l_im[d] - i10 };
        }
        if gr2 < m_rem && gr2 >= gc0 {
            let d = cbase + gr2;
            l_re[d] -= r20;
            l_im[d] = if gr2 == gc0 { zero } else { l_im[d] - i20 };
        }
        if gr3 < m_rem && gr3 >= gc0 {
            let d = cbase + gr3;
            l_re[d] -= r30;
            l_im[d] = if gr3 == gc0 { zero } else { l_im[d] - i30 };
        }
    }
    if gc1 < k_rem {
        let cbase = val_off + j1 + (j1 + gc1) * nrows;
        if gr0 < m_rem && gr0 >= gc1 {
            let d = cbase + gr0;
            l_re[d] -= r01;
            l_im[d] = if gr0 == gc1 { zero } else { l_im[d] - i01 };
        }
        if gr1 < m_rem && gr1 >= gc1 {
            let d = cbase + gr1;
            l_re[d] -= r11;
            l_im[d] = if gr1 == gc1 { zero } else { l_im[d] - i11 };
        }
        if gr2 < m_rem && gr2 >= gc1 {
            let d = cbase + gr2;
            l_re[d] -= r21;
            l_im[d] = if gr2 == gc1 { zero } else { l_im[d] - i21 };
        }
        if gr3 < m_rem && gr3 >= gc1 {
            let d = cbase + gr3;
            l_re[d] -= r31;
            l_im[d] = if gr3 == gc1 { zero } else { l_im[d] - i31 };
        }
    }
    if gc2 < k_rem {
        let cbase = val_off + j1 + (j1 + gc2) * nrows;
        if gr0 < m_rem && gr0 >= gc2 {
            let d = cbase + gr0;
            l_re[d] -= r02;
            l_im[d] = if gr0 == gc2 { zero } else { l_im[d] - i02 };
        }
        if gr1 < m_rem && gr1 >= gc2 {
            let d = cbase + gr1;
            l_re[d] -= r12;
            l_im[d] = if gr1 == gc2 { zero } else { l_im[d] - i12 };
        }
        if gr2 < m_rem && gr2 >= gc2 {
            let d = cbase + gr2;
            l_re[d] -= r22;
            l_im[d] = if gr2 == gc2 { zero } else { l_im[d] - i22 };
        }
        if gr3 < m_rem && gr3 >= gc2 {
            let d = cbase + gr3;
            l_re[d] -= r32;
            l_im[d] = if gr3 == gc2 { zero } else { l_im[d] - i32 };
        }
    }
    if gc3 < k_rem {
        let cbase = val_off + j1 + (j1 + gc3) * nrows;
        if gr0 < m_rem && gr0 >= gc3 {
            let d = cbase + gr0;
            l_re[d] -= r03;
            l_im[d] = if gr0 == gc3 { zero } else { l_im[d] - i03 };
        }
        if gr1 < m_rem && gr1 >= gc3 {
            let d = cbase + gr1;
            l_re[d] -= r13;
            l_im[d] = if gr1 == gc3 { zero } else { l_im[d] - i13 };
        }
        if gr2 < m_rem && gr2 >= gc3 {
            let d = cbase + gr2;
            l_re[d] -= r23;
            l_im[d] = if gr2 == gc3 { zero } else { l_im[d] - i23 };
        }
        if gr3 < m_rem && gr3 >= gc3 {
            let d = cbase + gr3;
            l_re[d] -= r33;
            l_im[d] = if gr3 == gc3 { zero } else { l_im[d] - i33 };
        }
    }
}

/// Batched unified lower-trapezoid trailing update (`32x32` tile, `16x16` CTA, `2x2`/thread,
/// `BK = 16`, fixed `K = 64`, `16.9 KB f64`) for high SM occupancy when fewer `64x64` tiles exist.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zchol_trap_update_32_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    snode_meta: &[u32],
    tasks: &[u32],
    num_tasks: u32,
    j0: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tasks as usize {
        terminate!();
    }
    let s = tasks[tidx * 3usize] as usize;
    let r0 = (tasks[tidx * 3usize + 1usize] as usize) * ZCHOL_HERK_TILE;
    let c0 = (tasks[tidx * 3usize + 2usize] as usize) * ZCHOL_HERK_TILE;
    let m = s * 8usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let j0_u = j0 as usize;
    let j1 = j0_u + 64usize;
    let m_rem = nrows - j1;
    let k_rem = k_s - j1;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;

    let mut sa_re = Shared::<[F]>::new_slice(comptime!(ZCHOL_HERK_SMEM_STRIDE * ZCHOL_HERK_BK));
    let mut sa_im = Shared::<[F]>::new_slice(comptime!(ZCHOL_HERK_SMEM_STRIDE * ZCHOL_HERK_BK));
    let mut sb_re = Shared::<[F]>::new_slice(comptime!(ZCHOL_HERK_SMEM_STRIDE * ZCHOL_HERK_BK));
    let mut sb_im = Shared::<[F]>::new_slice(comptime!(ZCHOL_HERK_SMEM_STRIDE * ZCHOL_HERK_BK));

    let zero = F::new(0.0_f32);
    let mut r00 = zero;
    let mut i00 = zero;
    let mut r10 = zero;
    let mut i10 = zero;
    let mut r01 = zero;
    let mut i01 = zero;
    let mut r11 = zero;
    let mut i11 = zero;

    let mut kb = 0usize;
    while kb < 64usize {
        let k = j0_u + kb + ty;
        let col_base = val_off + j1 + k * nrows;
        let s_off = ty * ZCHOL_HERK_SMEM_STRIDE + tx;

        let ar0 = r0 + tx;
        let ar1 = ar0 + 16usize;
        if ar0 < m_rem {
            sa_re[s_off] = l_re[col_base + ar0];
            sa_im[s_off] = l_im[col_base + ar0];
        } else {
            sa_re[s_off] = zero;
            sa_im[s_off] = zero;
        }
        if ar1 < m_rem {
            sa_re[s_off + 16usize] = l_re[col_base + ar1];
            sa_im[s_off + 16usize] = l_im[col_base + ar1];
        } else {
            sa_re[s_off + 16usize] = zero;
            sa_im[s_off + 16usize] = zero;
        }

        let br0 = c0 + tx;
        let br1 = br0 + 16usize;
        if br0 < k_rem {
            sb_re[s_off] = l_re[col_base + br0];
            sb_im[s_off] = l_im[col_base + br0];
        } else {
            sb_re[s_off] = zero;
            sb_im[s_off] = zero;
        }
        if br1 < k_rem {
            sb_re[s_off + 16usize] = l_re[col_base + br1];
            sb_im[s_off + 16usize] = l_im[col_base + br1];
        } else {
            sb_re[s_off + 16usize] = zero;
            sb_im[s_off + 16usize] = zero;
        }
        sync_cube();

        #[unroll]
        for kk in 0..ZCHOL_HERK_BK {
            let k_off = kk * ZCHOL_HERK_SMEM_STRIDE;
            let a0r = sa_re[k_off + tx];
            let a0i = sa_im[k_off + tx];
            let a1r = sa_re[k_off + tx + 16usize];
            let a1i = sa_im[k_off + tx + 16usize];
            let b0r = sb_re[k_off + ty];
            let b0i = sb_im[k_off + ty];
            let b1r = sb_re[k_off + ty + 16usize];
            let b1i = sb_im[k_off + ty + 16usize];

            r00 = fma(a0r, b0r, fma(a0i, b0i, r00));
            i00 = fma(a0i, b0r, fma(-a0r, b0i, i00));
            r10 = fma(a1r, b0r, fma(a1i, b0i, r10));
            i10 = fma(a1i, b0r, fma(-a1r, b0i, i10));
            r01 = fma(a0r, b1r, fma(a0i, b1i, r01));
            i01 = fma(a0i, b1r, fma(-a0r, b1i, i01));
            r11 = fma(a1r, b1r, fma(a1i, b1i, r11));
            i11 = fma(a1i, b1r, fma(-a1r, b1i, i11));
        }
        sync_cube();
        kb += ZCHOL_HERK_BK;
    }

    let gr0 = r0 + tx;
    let gr1 = gr0 + 16usize;
    let gc0 = c0 + ty;
    let gc1 = gc0 + 16usize;

    if gc0 < k_rem {
        let cbase = val_off + j1 + (j1 + gc0) * nrows;
        if gr0 < m_rem && gr0 >= gc0 {
            let d = cbase + gr0;
            l_re[d] -= r00;
            l_im[d] = if gr0 == gc0 { zero } else { l_im[d] - i00 };
        }
        if gr1 < m_rem && gr1 >= gc0 {
            let d = cbase + gr1;
            l_re[d] -= r10;
            l_im[d] = if gr1 == gc0 { zero } else { l_im[d] - i10 };
        }
    }
    if gc1 < k_rem {
        let cbase = val_off + j1 + (j1 + gc1) * nrows;
        if gr0 < m_rem && gr0 >= gc1 {
            let d = cbase + gr0;
            l_re[d] -= r01;
            l_im[d] = if gr0 == gc1 { zero } else { l_im[d] - i01 };
        }
        if gr1 < m_rem && gr1 >= gc1 {
            let d = cbase + gr1;
            l_re[d] -= r11;
            l_im[d] = if gr1 == gc1 { zero } else { l_im[d] - i11 };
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
        let c_safe = if c < SMALL_SOLVE_K { c } else { 0usize };
        if tid == 0 {
            let d_raw = val_off + c_safe + c_safe * nrows;
            let d_idx = if d_raw < l_re.len() { d_raw } else { 0usize };
            let d = l_re[d_idx];
            sy_re[c_safe] = sy_re[c_safe] / d;
            sy_im[c_safe] = sy_im[c_safe] / d;
        }
        sync_cube();
        let xcr = sy_re[c_safe];
        let xci = sy_im[c_safe];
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
                let sr_idx = if row_off + k_s + r < snode_rows.len() {
                    row_off + k_s + r
                } else {
                    0usize
                };
                let glob_r = snode_rows[sr_idx] as usize;
                let y_idx = if y_col_off + glob_r < y_re.len() {
                    y_col_off + glob_r
                } else {
                    0usize
                };
                let yr = y_re[y_idx];
                let yi = y_im[y_idx];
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
                let sr_idx = if row_off + k_s + r < snode_rows.len() {
                    row_off + k_s + r
                } else {
                    0usize
                };
                let glob_r = snode_rows[sr_idx] as usize;
                let y_idx = if y_col_off + glob_r < y_re.len() {
                    y_col_off + glob_r
                } else {
                    0usize
                };
                let yr = y_re[y_idx];
                let yi = y_im[y_idx];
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
        let col_raw = k_s - 1usize - step;
        let col = if step < k_s && col_raw < SMALL_SOLVE_K {
            col_raw
        } else {
            0usize
        };
        if tid == 0 {
            let d_raw = val_off + col + col * nrows;
            let d_idx = if d_raw < l_re.len() { d_raw } else { 0usize };
            let d = l_re[d_idx];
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

/// Fused small-supernode Hermitian Cholesky forward solve (`k_s <= 32`, `m_off <= 64`, `nrhs <= 4`):
/// 1 warp (32 threads) solves `L_11 * y_1 = y_1` in SMEM and computes `fwd_work = L_21 * y_1`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_fwd_small_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    y_re: &mut [F],
    y_im: &mut [F],
    fw_re: &mut [F],
    fw_im: &mut [F],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    n_u32: u32,
    work_ld_u32: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let s = snode_ids[bidx] as usize;
    let m = s * 8usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let fwd_off = snode_meta[m + 7usize] as usize;
    let m_off = nrows - k_s;

    let tid = UNIT_POS_X as usize;
    let y_base = col_start + rhs * (n_u32 as usize);

    let mut sy_re = Shared::<[F]>::new_slice(comptime!(ZSOLVE_SMALL_K));
    let mut sy_im = Shared::<[F]>::new_slice(comptime!(ZSOLVE_SMALL_K));

    if tid < k_s {
        sy_re[tid] = y_re[y_base + tid];
        sy_im[tid] = y_im[y_base + tid];
    }
    sync_cube();

    let mut c = 0usize;
    while c < k_s {
        let c_safe = if c < ZSOLVE_SMALL_K { c } else { 0usize };
        if tid == 0 {
            let d_raw = val_off + c_safe + c_safe * nrows;
            let d_idx = if d_raw < l_re.len() { d_raw } else { 0usize };
            let d = l_re[d_idx];
            sy_re[c_safe] = sy_re[c_safe] / d;
            sy_im[c_safe] = sy_im[c_safe] / d;
        }
        sync_cube();
        let xcr = sy_re[c_safe];
        let xci = sy_im[c_safe];
        if tid > c && tid < k_s {
            let g = val_off + tid + c * nrows;
            let lr = l_re[g];
            let li = l_im[g];
            sy_re[tid] = sy_re[tid] - (lr * xcr - li * xci);
            sy_im[tid] = sy_im[tid] - (lr * xci + li * xcr);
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
            r += ZSOLVE_SMALL_K;
        }
    }
}

/// Fused small-supernode Hermitian Cholesky backward solve (`k_s <= 32`, `m_off <= 64`, `nrhs <= 4`):
/// 1 warp (32 threads) gathers `y_off` into SMEM, subtracts `L_21^H * y_off`, and solves `L_11^H * z = y_1`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_bwd_small_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    snode_rows: &[u32],
    y_re: &mut [F],
    y_im: &mut [F],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    n_u32: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let s = snode_ids[bidx] as usize;
    let m = s * 8usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let row_off = snode_meta[m + 5usize] as usize;
    let m_off = nrows - k_s;

    let tid = UNIT_POS_X as usize;
    let y_col = rhs * (n_u32 as usize);
    let y_base = col_start + y_col;

    let mut sy_re = Shared::<[F]>::new_slice(comptime!(ZSOLVE_SMALL_K));
    let mut sy_im = Shared::<[F]>::new_slice(comptime!(ZSOLVE_SMALL_K));
    let mut syo_re = Shared::<[F]>::new_slice(comptime!(ZSOLVE_SMALL_MOFF));
    let mut syo_im = Shared::<[F]>::new_slice(comptime!(ZSOLVE_SMALL_MOFF));

    if tid < k_s {
        sy_re[tid] = y_re[y_base + tid];
        sy_im[tid] = y_im[y_base + tid];
    }
    let mut gr = tid;
    while gr < m_off {
        let glob_r = snode_rows[row_off + k_s + gr] as usize;
        syo_re[gr] = y_re[y_col + glob_r];
        syo_im[gr] = y_im[y_col + glob_r];
        gr += ZSOLVE_SMALL_K;
    }
    sync_cube();

    if m_off > 0usize && tid < k_s {
        let l_col = val_off + k_s + tid * nrows;
        let mut acc_r = F::new(0.0_f32);
        let mut acc_i = F::new(0.0_f32);
        let mut r = 0usize;
        while r < m_off {
            let lr = l_re[l_col + r];
            let li = l_im[l_col + r];
            let yr = syo_re[r];
            let yi = syo_im[r];
            // conj(L) * y = (lr*yr + li*yi) + i*(lr*yi - li*yr)
            acc_r += lr * yr + li * yi;
            acc_i += lr * yi - li * yr;
            r += 1usize;
        }
        sy_re[tid] = sy_re[tid] - acc_r;
        sy_im[tid] = sy_im[tid] - acc_i;
    }
    sync_cube();

    let mut step = 0usize;
    while step < k_s {
        let col_raw = k_s - 1usize - step;
        let col = if step < k_s && col_raw < ZSOLVE_SMALL_K {
            col_raw
        } else {
            0usize
        };
        if tid == 0 {
            let d_raw = val_off + col + col * nrows;
            let d_idx = if d_raw < l_re.len() { d_raw } else { 0usize };
            let d = l_re[d_idx];
            sy_re[col] = sy_re[col] / d;
            sy_im[col] = sy_im[col] / d;
        }
        sync_cube();
        let xcr = sy_re[col];
        let xci = sy_im[col];
        if tid < col {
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

/// Batched medium-supernode Hermitian Cholesky diagonal TRSV (`k_s <= 512`, `nrhs <= 4`):
/// One 256-thread CTA per `(snode, rhs)` solves `L_11 * y_1 = y_1` (`is_fwd = true`) or
/// `L_11^H * z_1 = y_1` (`is_fwd = false`) in 16-column panels with 100% coalesced loads,
/// warp-shuffle (`plane_shuffle`/`plane_sum`) on 32-wide plane backends, and a portable SMEM
/// fallback (`<= 16.3 KB` SMEM in `f64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::manual_div_ceil)]
fn batched_zchol_med_trsv_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    y_re: &mut [F],
    y_im: &mut [F],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    n_u32: u32,
    #[comptime] is_fwd: bool,
    #[comptime] use_plane: bool,
    #[comptime] sred_len: usize,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let s = snode_ids[bidx] as usize;
    let m = s * 8usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let y_base = col_start + rhs * (n_u32 as usize);

    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;

    let mut sy_re = Shared::<[F]>::new_slice(comptime!(ZSOLVE_MED_K));
    let mut sy_im = Shared::<[F]>::new_slice(comptime!(ZSOLVE_MED_K));
    let mut sa_re =
        Shared::<[F]>::new_slice(comptime!(ZSOLVE_TRSV_PANEL * ZSOLVE_TRSV_SMEM_STRIDE));
    let mut sa_im =
        Shared::<[F]>::new_slice(comptime!(ZSOLVE_TRSV_PANEL * ZSOLVE_TRSV_SMEM_STRIDE));
    let mut sred_re = Shared::<[F]>::new_slice(sred_len);
    let mut sred_im = Shared::<[F]>::new_slice(sred_len);

    let mut idx = tid;
    while idx < k_s {
        sy_re[idx] = y_re[y_base + idx];
        sy_im[idx] = y_im[y_base + idx];
        idx += 256usize;
    }
    sync_cube();

    if comptime!(is_fwd) {
        // Forward sweep: L_11 * x = y in 16-column panels (2 barriers per panel).
        let mut c0 = 0usize;
        while c0 < k_s {
            let rem = k_s - c0;
            let mut jb = rem;
            if jb > ZSOLVE_TRSV_PANEL {
                jb = ZSOLVE_TRSV_PANEL;
            }

            // Load lower triangle of jb x jb diagonal block: sa[c * 17 + lane] = L[c0+lane, c0+c].
            if lane < jb {
                let mut c = warp;
                while c <= lane {
                    let g = val_off + (c0 + lane) + (c0 + c) * nrows;
                    sa_re[c * ZSOLVE_TRSV_SMEM_STRIDE + lane] = l_re[g];
                    sa_im[c * ZSOLVE_TRSV_SMEM_STRIDE + lane] = l_im[g];
                    c += 8usize;
                }
            }
            sync_cube();

            if comptime!(use_plane) {
                if warp == 0 {
                    let mut xr = if lane < jb {
                        sy_re[c0 + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let mut xi = if lane < jb {
                        sy_im[c0 + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let inv_d = if lane < jb {
                        F::new(1.0_f32) / sa_re[lane * ZSOLVE_TRSV_SMEM_STRIDE + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let mut k = 0usize;
                    while k < jb {
                        if lane == k {
                            xr *= inv_d;
                            xi *= inv_d;
                        }
                        let xkr = plane_shuffle(xr, k as u32);
                        let xki = plane_shuffle(xi, k as u32);
                        if lane > k && lane < jb {
                            let lr = sa_re[k * ZSOLVE_TRSV_SMEM_STRIDE + lane];
                            let li = sa_im[k * ZSOLVE_TRSV_SMEM_STRIDE + lane];
                            xr -= lr * xkr - li * xki;
                            xi -= lr * xki + li * xkr;
                        }
                        k += 1usize;
                    }
                    if lane < jb {
                        sy_re[c0 + lane] = xr;
                        sy_im[c0 + lane] = xi;
                    }
                }
                sync_cube();
            } else {
                let mut k = 0usize;
                while k < jb {
                    let k_safe = if k < ZSOLVE_TRSV_PANEL { k } else { 0usize };
                    let sy_idx = if c0 + k_safe < ZSOLVE_MED_K {
                        c0 + k_safe
                    } else {
                        0usize
                    };
                    if tid == k {
                        let d = sa_re[k_safe * ZSOLVE_TRSV_SMEM_STRIDE + k_safe];
                        sy_re[sy_idx] = sy_re[sy_idx] / d;
                        sy_im[sy_idx] = sy_im[sy_idx] / d;
                    }
                    sync_cube();
                    let xkr = sy_re[sy_idx];
                    let xki = sy_im[sy_idx];
                    if tid > k && tid < jb {
                        let lr = sa_re[k_safe * ZSOLVE_TRSV_SMEM_STRIDE + tid];
                        let li = sa_im[k_safe * ZSOLVE_TRSV_SMEM_STRIDE + tid];
                        sy_re[c0 + tid] -= lr * xkr - li * xki;
                        sy_im[c0 + tid] -= lr * xki + li * xkr;
                    }
                    sync_cube();
                    k += 1usize;
                }
            }

            // Update remaining rows sy[c0+jb..k_s] with coalesced column reads.
            let mut r = c0 + jb + tid;
            while r < k_s {
                let col_base = val_off + r + c0 * nrows;
                let mut acc_r = F::new(0.0_f32);
                let mut acc_i = F::new(0.0_f32);
                let mut k = 0usize;
                while k < jb {
                    let g = col_base + k * nrows;
                    let lr = l_re[g];
                    let li = l_im[g];
                    let xkr = sy_re[c0 + k];
                    let xki = sy_im[c0 + k];
                    acc_r += lr * xkr - li * xki;
                    acc_i += lr * xki + li * xkr;
                    k += 1usize;
                }
                sy_re[r] -= acc_r;
                sy_im[r] -= acc_i;
                r += 256usize;
            }

            c0 += jb;
        }
    } else {
        // Backward sweep: L_11^H * x = y in 16-column panels from bottom to top (2 barriers/panel).
        let num_panels = (k_s + ZSOLVE_TRSV_PANEL - 1usize) / ZSOLVE_TRSV_PANEL;
        let mut p_step = 0usize;
        while p_step < num_panels {
            let p = if p_step < num_panels {
                num_panels - 1usize - p_step
            } else {
                0usize
            };
            let c0 = p * ZSOLVE_TRSV_PANEL;
            let rem = k_s - c0;
            let mut jb = rem;
            if jb > ZSOLVE_TRSV_PANEL {
                jb = ZSOLVE_TRSV_PANEL;
            }

            // 1. Subtract already-solved sy[c0+jb..k_s] into sy[c0..c0+jb] via coalesced column dots.
            let tail_start = c0 + jb;
            if tail_start < k_s {
                if comptime!(use_plane) {
                    // tail_start < k_s implies jb == 16; each of the 8 warps handles 2 columns.
                    let k0 = warp * 2usize;
                    let b0 = val_off + (c0 + k0) * nrows;
                    let b1 = b0 + nrows;
                    let mut ar0 = F::new(0.0_f32);
                    let mut ai0 = F::new(0.0_f32);
                    let mut ar1 = F::new(0.0_f32);
                    let mut ai1 = F::new(0.0_f32);
                    let mut r = tail_start + lane;
                    while r < k_s {
                        let xr = sy_re[r];
                        let xi = sy_im[r];
                        let l0r = l_re[b0 + r];
                        let l0i = l_im[b0 + r];
                        ar0 += l0r * xr + l0i * xi;
                        ai0 += l0r * xi - l0i * xr;
                        let l1r = l_re[b1 + r];
                        let l1i = l_im[b1 + r];
                        ar1 += l1r * xr + l1i * xi;
                        ai1 += l1r * xi - l1i * xr;
                        r += 32usize;
                    }
                    let d0r = plane_sum(ar0);
                    let d0i = plane_sum(ai0);
                    let d1r = plane_sum(ar1);
                    let d1i = plane_sum(ai1);
                    if lane == 0 {
                        sy_re[c0 + k0] -= d0r;
                        sy_im[c0 + k0] -= d0i;
                        sy_re[c0 + k0 + 1usize] -= d1r;
                        sy_im[c0 + k0 + 1usize] -= d1i;
                    }
                } else {
                    let mut step = 0usize;
                    while step < 2usize {
                        let k = warp + step * 8usize;
                        let mut acc_r = F::new(0.0_f32);
                        let mut acc_i = F::new(0.0_f32);
                        if k < jb {
                            let col_base = val_off + (c0 + k) * nrows;
                            let mut r = tail_start + lane;
                            while r < k_s {
                                let lr = l_re[col_base + r];
                                let li = l_im[col_base + r];
                                let xr = sy_re[r];
                                let xi = sy_im[r];
                                acc_r += lr * xr + li * xi;
                                acc_i += lr * xi - li * xr;
                                r += 32usize;
                            }
                        }
                        let wbase = warp * 32usize;
                        sred_re[wbase + lane] = acc_r;
                        sred_im[wbase + lane] = acc_i;
                        sync_cube();
                        if lane < 16usize {
                            sred_re[wbase + lane] =
                                sred_re[wbase + lane] + sred_re[wbase + lane + 16usize];
                            sred_im[wbase + lane] =
                                sred_im[wbase + lane] + sred_im[wbase + lane + 16usize];
                        }
                        sync_cube();
                        if lane < 8usize {
                            sred_re[wbase + lane] =
                                sred_re[wbase + lane] + sred_re[wbase + lane + 8usize];
                            sred_im[wbase + lane] =
                                sred_im[wbase + lane] + sred_im[wbase + lane + 8usize];
                        }
                        sync_cube();
                        if lane < 4usize {
                            sred_re[wbase + lane] =
                                sred_re[wbase + lane] + sred_re[wbase + lane + 4usize];
                            sred_im[wbase + lane] =
                                sred_im[wbase + lane] + sred_im[wbase + lane + 4usize];
                        }
                        sync_cube();
                        if lane < 2usize {
                            sred_re[wbase + lane] =
                                sred_re[wbase + lane] + sred_re[wbase + lane + 2usize];
                            sred_im[wbase + lane] =
                                sred_im[wbase + lane] + sred_im[wbase + lane + 2usize];
                        }
                        sync_cube();
                        if k < jb && lane == 0 {
                            sy_re[c0 + k] -= sred_re[wbase] + sred_re[wbase + 1usize];
                            sy_im[c0 + k] -= sred_im[wbase] + sred_im[wbase + 1usize];
                        }
                        sync_cube();
                        step += 1usize;
                    }
                }
            }

            // 2. Load lower triangle L_11[c0+lane, c0+r] (r <= lane) into sa[lane * 17 + r].
            if lane < jb {
                let mut r = warp;
                while r <= lane {
                    let g = val_off + (c0 + lane) + (c0 + r) * nrows;
                    sa_re[lane * ZSOLVE_TRSV_SMEM_STRIDE + r] = l_re[g];
                    sa_im[lane * ZSOLVE_TRSV_SMEM_STRIDE + r] = l_im[g];
                    r += 8usize;
                }
            }
            sync_cube();

            // 3. Solve jb x jb upper-triangular L_11^H panel.
            if comptime!(use_plane) {
                if warp == 0 {
                    let mut xr = if lane < jb {
                        sy_re[c0 + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let mut xi = if lane < jb {
                        sy_im[c0 + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let inv_d = if lane < jb {
                        F::new(1.0_f32) / sa_re[lane * ZSOLVE_TRSV_SMEM_STRIDE + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let mut step = 0usize;
                    while step < jb {
                        let k = if step < jb {
                            jb - 1usize - step
                        } else {
                            0usize
                        };
                        if lane == k {
                            xr *= inv_d;
                            xi *= inv_d;
                        }
                        let xkr = plane_shuffle(xr, k as u32);
                        let xki = plane_shuffle(xi, k as u32);
                        if lane < k {
                            let lr = sa_re[k * ZSOLVE_TRSV_SMEM_STRIDE + lane];
                            let li = sa_im[k * ZSOLVE_TRSV_SMEM_STRIDE + lane];
                            xr -= lr * xkr + li * xki;
                            xi -= lr * xki - li * xkr;
                        }
                        step += 1usize;
                    }
                    if lane < jb {
                        sy_re[c0 + lane] = xr;
                        sy_im[c0 + lane] = xi;
                    }
                }
                sync_cube();
            } else {
                let mut step = 0usize;
                while step < jb {
                    let k_raw = jb - 1usize - step;
                    let k = if step < jb && k_raw < ZSOLVE_TRSV_PANEL {
                        k_raw
                    } else {
                        0usize
                    };
                    let sy_idx = if c0 + k < ZSOLVE_MED_K {
                        c0 + k
                    } else {
                        0usize
                    };
                    if tid == k {
                        let d = sa_re[k * ZSOLVE_TRSV_SMEM_STRIDE + k];
                        sy_re[sy_idx] = sy_re[sy_idx] / d;
                        sy_im[sy_idx] = sy_im[sy_idx] / d;
                    }
                    sync_cube();
                    let xkr = sy_re[sy_idx];
                    let xki = sy_im[sy_idx];
                    if tid < k {
                        let lr = sa_re[k * ZSOLVE_TRSV_SMEM_STRIDE + tid];
                        let li = sa_im[k * ZSOLVE_TRSV_SMEM_STRIDE + tid];
                        sy_re[c0 + tid] -= lr * xkr + li * xki;
                        sy_im[c0 + tid] -= lr * xki - li * xkr;
                    }
                    sync_cube();
                    step += 1usize;
                }
            }

            p_step += 1usize;
        }
    }

    let mut out = tid;
    while out < k_s {
        y_re[y_base + out] = sy_re[out];
        y_im[y_base + out] = sy_im[out];
        out += 256usize;
    }
}

/// Level-batched tiled forward off-diagonal GEMV (`fwd_work = L_21 * y_1`, `nrhs <= 4`).
/// `32 x 8 = 256` threads per CTA compute `32` coalesced rows across `8` parallel K-slices.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_fwd_gemv_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    y_re: &[F],
    y_im: &[F],
    fw_re: &mut [F],
    fw_im: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    ld_y: u32,
    ld_work: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let y_base = rhs * (ld_y as usize);
    let w_base = rhs * (ld_work as usize);

    let s = tiles[bidx * 2usize] as usize;
    let r0 = tiles[bidx * 2usize + 1usize] as usize;

    let m = s * 8usize;
    let col_start = snode_meta[m] as usize;
    let ncols = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let fwd_off = snode_meta[m + 7usize] as usize;
    let m_off = nrows - ncols;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let row = r0 + tx;
    let valid_row = row < m_off;

    let mut p_re = Shared::<[F]>::new_slice(comptime!(ZSOLVE_GEMV_KSLICES * ZSOLVE_GEMV_STRIDE));
    let mut p_im = Shared::<[F]>::new_slice(comptime!(ZSOLVE_GEMV_KSLICES * ZSOLVE_GEMV_STRIDE));
    let zero = F::new(0.0_f32);
    let mut acc_r = zero;
    let mut acc_i = zero;

    if valid_row {
        let mut col = ty;
        let mut a_idx = val_off + (ncols + row) + ty * nrows;
        let col_step = ZSOLVE_GEMV_KSLICES * nrows;
        let y_off = y_base + col_start;
        while col < ncols {
            let lr = l_re[a_idx];
            let li = l_im[a_idx];
            let yr = y_re[y_off + col];
            let yi = y_im[y_off + col];
            acc_r += lr * yr - li * yi;
            acc_i += lr * yi + li * yr;
            a_idx += col_step;
            col += ZSOLVE_GEMV_KSLICES;
        }
    }

    p_re[ty * ZSOLVE_GEMV_STRIDE + tx] = acc_r;
    p_im[ty * ZSOLVE_GEMV_STRIDE + tx] = acc_i;
    sync_cube();

    if ty == 0 && valid_row {
        let sum_r = p_re[tx]
            + p_re[ZSOLVE_GEMV_STRIDE + tx]
            + p_re[2usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_re[3usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_re[4usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_re[5usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_re[6usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_re[7usize * ZSOLVE_GEMV_STRIDE + tx];
        let sum_i = p_im[tx]
            + p_im[ZSOLVE_GEMV_STRIDE + tx]
            + p_im[2usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_im[3usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_im[4usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_im[5usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_im[6usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_im[7usize * ZSOLVE_GEMV_STRIDE + tx];
        fw_re[w_base + fwd_off + row] = sum_r;
        fw_im[w_base + fwd_off + row] = sum_i;
    }
}

/// Level-batched tiled backward off-diagonal GEMV (`y_1 -= L_21^H * y_off`, `nrhs <= 4`).
/// `256` threads (`8` warps x `2` cols = `16` cols/CTA) cooperatively gather `256`-element
/// chunks of `y_off` into SMEM and stream `L_21` with 100% coalesced column reads.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zchol_bwd_gemv_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    snode_rows: &[u32],
    y_re: &mut [F],
    y_im: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    ld_y: u32,
    #[comptime] use_plane: bool,
    #[comptime] sred_len: usize,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let y_col = rhs * (ld_y as usize);

    let s = tiles[bidx * 2usize] as usize;
    let c0 = tiles[bidx * 2usize + 1usize] as usize;

    let m = s * 8usize;
    let col_start = snode_meta[m] as usize;
    let ncols = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let row_off = snode_meta[m + 5usize] as usize;
    let m_off = nrows - ncols;

    let tid = UNIT_POS_X as usize;
    let warp = tid >> 5usize;
    let lane = tid & 31usize;
    let col0 = c0 + warp * 2usize;
    let col1 = col0 + 1usize;
    let valid0 = col0 < ncols;
    let valid1 = col1 < ncols;

    let mut sy_re = Shared::<[F]>::new_slice(256usize);
    let mut sy_im = Shared::<[F]>::new_slice(256usize);
    let mut sr_re = Shared::<[F]>::new_slice(comptime!(sred_len));
    let mut sr_im = Shared::<[F]>::new_slice(comptime!(sred_len));

    let zero = F::new(0.0_f32);
    let mut acc0_r = zero;
    let mut acc0_i = zero;
    let mut acc1_r = zero;
    let mut acc1_i = zero;

    let l_col0 = val_off + ncols + col0 * nrows;
    let l_col1 = val_off + ncols + col1 * nrows;

    let mut r_base = 0usize;
    while r_base < m_off {
        let gr = r_base + tid;
        if gr < m_off {
            let glob_r = snode_rows[row_off + ncols + gr] as usize;
            sy_re[tid] = y_re[y_col + glob_r];
            sy_im[tid] = y_im[y_col + glob_r];
        } else {
            sy_re[tid] = zero;
            sy_im[tid] = zero;
        }
        sync_cube();

        let rem = m_off - r_base;
        let mut chunk = 256usize;
        if rem < 256usize {
            chunk = rem;
        }
        let mut j = lane;
        while j < chunk {
            let yr = sy_re[j];
            let yi = sy_im[j];
            if valid0 {
                let lr = l_re[l_col0 + r_base + j];
                let li = l_im[l_col0 + r_base + j];
                acc0_r += lr * yr + li * yi;
                acc0_i += lr * yi - li * yr;
            }
            if valid1 {
                let lr = l_re[l_col1 + r_base + j];
                let li = l_im[l_col1 + r_base + j];
                acc1_r += lr * yr + li * yi;
                acc1_i += lr * yi - li * yr;
            }
            j += 32usize;
        }
        sync_cube();
        r_base += 256usize;
    }

    if comptime!(use_plane) {
        let sum0_r = plane_sum(acc0_r);
        let sum0_i = plane_sum(acc0_i);
        let sum1_r = plane_sum(acc1_r);
        let sum1_i = plane_sum(acc1_i);
        if lane == 0 {
            if valid0 {
                let dst = y_col + col_start + col0;
                y_re[dst] = y_re[dst] - sum0_r;
                y_im[dst] = y_im[dst] - sum0_i;
            }
            if valid1 {
                let dst = y_col + col_start + col1;
                y_re[dst] = y_re[dst] - sum1_r;
                y_im[dst] = y_im[dst] - sum1_i;
            }
        }
    } else {
        sr_re[tid] = acc0_r;
        sr_im[tid] = acc0_i;
        sync_cube();
        let mut stride = 16usize;
        while stride >= 1usize {
            if lane < stride {
                let or = sr_re[tid + stride];
                let oi = sr_im[tid + stride];
                sr_re[tid] = sr_re[tid] + or;
                sr_im[tid] = sr_im[tid] + oi;
            }
            sync_cube();
            stride >>= 1usize;
        }
        if lane == 0 && valid0 {
            let dst = y_col + col_start + col0;
            y_re[dst] = y_re[dst] - sr_re[tid];
            y_im[dst] = y_im[dst] - sr_im[tid];
        }
        sync_cube();

        sr_re[tid] = acc1_r;
        sr_im[tid] = acc1_i;
        sync_cube();
        let mut stride2 = 16usize;
        while stride2 >= 1usize {
            if lane < stride2 {
                let or = sr_re[tid + stride2];
                let oi = sr_im[tid + stride2];
                sr_re[tid] = sr_re[tid] + or;
                sr_im[tid] = sr_im[tid] + oi;
            }
            sync_cube();
            stride2 >>= 1usize;
        }
        if lane == 0 && valid1 {
            let dst = y_col + col_start + col1;
            y_re[dst] = y_re[dst] - sr_re[tid];
            y_im[dst] = y_im[dst] - sr_im[tid];
        }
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
    graph_capture: bool,
    // Declare cached graphs BEFORE all device buffers so graphs drop before buffers.
    factorize_graph: CachedGraph,
    solve_graph: Mutex<CachedGraph>,
    streams: StreamPool,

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
    level_zero_chunks_dev: Vec<(DeviceVec<u32>, usize)>,
    level_extend_chunks_dev: Vec<Vec<(DeviceVec<u32>, usize)>>,
    level_small_factor_dev: Vec<(DeviceVec<u32>, usize)>,
    level_med_factor_dev: Vec<(DeviceVec<u32>, usize)>,
    level_trsm_tiles_dev: Vec<(DeviceVec<u32>, usize)>,
    level_herk_tasks_dev: Vec<(DeviceVec<u32>, usize)>,
    level_herk64_tasks_dev: Vec<(DeviceVec<u32>, usize)>,
    level_large_herk: Vec<Vec<usize>>,
    level_large_factor: Vec<Vec<usize>>,
    level_large_plans: Vec<ZcholLargeLevelPlan>,
    use_warp_trsm: bool,
    use_med_smem: bool,
    // Multi-CTA coalesced solve tables (used for nrhs <= ZSOLVE_BATCHED_MAX_NRHS).
    level_solve_small_dev: Vec<(DeviceVec<u32>, usize)>,
    level_solve_med_trsv_dev: Vec<(DeviceVec<u32>, usize)>,
    level_solve_huge_trsv: Vec<Vec<usize>>,
    level_solve_fwd_gemv_tiles_dev: Vec<(DeviceVec<u32>, usize)>,
    level_solve_bwd_gemv_tiles_dev: Vec<(DeviceVec<u32>, usize)>,
    // Fallback solve tables (used for nrhs > ZSOLVE_BATCHED_MAX_NRHS).
    level_small_solve_dev: Vec<(DeviceVec<u32>, usize)>,
    level_large_solve: Vec<Vec<usize>>,

    // Preallocated single-RHS solve scratch (zero allocations during solve()).
    solve_y_re: DeviceVec<F>,
    solve_y_im: DeviceVec<F>,
    solve_fw_re: DeviceVec<F>,
    solve_fw_im: DeviceVec<F>,
}

struct ZcholLargeStepPlan {
    j0: usize,
    potrf_snodes: DeviceVec<u32>,
    potrf_count: usize,
    trsm_tiles: Option<(DeviceVec<u32>, usize)>,
    trap_tasks: Option<(DeviceVec<u32>, usize)>,
    trap_use_64: bool,
}

struct ZcholLargeLevelPlan {
    steps: Vec<ZcholLargeStepPlan>,
    cb_herk_tasks: Option<(DeviceVec<u32>, usize)>,
    cb_herk_use_64: bool,
    cb_herk_fallback: Vec<usize>,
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

    /// Enable or disable GPU graph capture/replay for repeated [`factorize`](Self::factorize) and
    /// single-RHS [`solve`](Self::solve) calls.
    pub fn set_graph_capture(&mut self, enable: bool) {
        self.graph_capture = enable;
        if !enable {
            self.factorize_graph.invalidate();
            if let Ok(mut g) = self.solve_graph.lock() {
                g.invalidate();
            }
        }
    }

    /// Return whether GPU graph capture/replay is currently enabled on this solver.
    pub fn graph_capture(&self) -> bool {
        self.graph_capture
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
        let mut level_zero_chunks_dev = Vec::with_capacity(num_levels);
        let mut level_extend_chunks_dev = Vec::with_capacity(num_levels);
        let mut level_small_factor_dev = Vec::with_capacity(num_levels);
        let mut level_med_factor_dev = Vec::with_capacity(num_levels);
        let (use_plane_raw, num_warps) = plane_reduce_params(client);
        let use_plane = use_plane_raw && num_warps == 8;
        let max_smem = client.properties().hardware.max_shared_memory_size;
        let is_f32 = core::mem::size_of::<F>() == 4;
        let use_warp_trsm = use_plane && (is_f32 || max_smem >= 28_672);
        let use_med_smem = use_plane && max_smem >= 36_864;
        let trsm_tile_rows = if use_warp_trsm { 16usize } else { 64usize };

        let mut level_trsm_tiles_dev = Vec::with_capacity(num_levels);
        let mut level_herk_tasks_dev = Vec::with_capacity(num_levels);
        let mut level_herk64_tasks_dev = Vec::with_capacity(num_levels);
        let mut level_large_herk = Vec::with_capacity(num_levels);
        let mut level_large_factor = Vec::with_capacity(num_levels);
        let mut level_large_plans = Vec::with_capacity(num_levels);
        let mut level_solve_small_dev = Vec::with_capacity(num_levels);
        let mut level_solve_med_trsv_dev = Vec::with_capacity(num_levels);
        let mut level_solve_huge_trsv = Vec::with_capacity(num_levels);
        let mut level_solve_fwd_gemv_tiles_dev = Vec::with_capacity(num_levels);
        let mut level_solve_bwd_gemv_tiles_dev = Vec::with_capacity(num_levels);
        let mut level_small_solve_dev = Vec::with_capacity(num_levels);
        let mut level_large_solve = Vec::with_capacity(num_levels);
        let mut has_parallel_large = false;

        for (lvl, snodes_in_lvl) in symbolic.level_snodes.iter().enumerate() {
            let mut zchunks = Vec::new();
            let mut sf = Vec::new();
            let mut mf = Vec::new();
            let mut trsm_tiles = Vec::new();
            let mut herk_tasks = Vec::new();
            let mut herk64_tasks = Vec::new();
            let mut lherk = Vec::new();
            let mut lf = Vec::new();
            let mut solve_small = Vec::new();
            let mut solve_med_trsv = Vec::new();
            let mut solve_huge_trsv = Vec::new();
            let mut fwd_gemv_tiles = Vec::new();
            let mut bwd_gemv_tiles = Vec::new();
            let mut ss = Vec::new();
            let mut ls = Vec::new();

            for &s in snodes_in_lvl {
                let meta = &symbolic.snodes[s];
                let k_s = meta.ncols;
                let m_off = meta.nrows - k_s;

                if m_off > 0 {
                    let total = m_off * m_off;
                    let mut off = 0usize;
                    while off < total {
                        let len = (total - off).min(Z_ZERO_CHUNK_ELEMS);
                        zchunks.push((meta.cb_offset + off) as u32);
                        zchunks.push(len as u32);
                        off += len;
                    }
                }

                if k_s <= SMALL_CHOL_FACTOR_K {
                    sf.push(s as u32);
                    if m_off > ZCHOL_FUSED_TRSM_MAX_MOFF {
                        let mut r0 = 0usize;
                        while r0 < m_off {
                            trsm_tiles.push(s as u32);
                            trsm_tiles.push(r0 as u32);
                            r0 += trsm_tile_rows;
                        }
                    }
                    if m_off > ZCHOL_FUSED_CB_MAX_MOFF {
                        if m_off < ZCHOL_HERK64_MIN_MOFF {
                            let ntiles = m_off.div_ceil(ZCHOL_HERK_TILE);
                            for bi in 0..ntiles {
                                for bj in 0..=bi {
                                    herk_tasks.push(s as u32);
                                    herk_tasks.push(bi as u32);
                                    herk_tasks.push(bj as u32);
                                }
                            }
                        } else if m_off <= ZCHOL_BATCHED_HERK_MAX_MOFF {
                            let ntiles = m_off.div_ceil(ZCHOL_HERK64_TILE);
                            for bi in 0..ntiles {
                                for bj in 0..=bi {
                                    herk64_tasks.push(s as u32);
                                    herk64_tasks.push(bi as u32);
                                    herk64_tasks.push(bj as u32);
                                }
                            }
                        } else {
                            lherk.push(s);
                        }
                    }
                } else if k_s <= MED_CHOL_FACTOR_K {
                    mf.push(s as u32);
                    if m_off > 0 {
                        let mut r0 = 0usize;
                        while r0 < m_off {
                            trsm_tiles.push(s as u32);
                            trsm_tiles.push(r0 as u32);
                            r0 += trsm_tile_rows;
                        }
                        if m_off < ZCHOL_HERK64_MIN_MOFF {
                            let ntiles = m_off.div_ceil(ZCHOL_HERK_TILE);
                            for bi in 0..ntiles {
                                for bj in 0..=bi {
                                    herk_tasks.push(s as u32);
                                    herk_tasks.push(bi as u32);
                                    herk_tasks.push(bj as u32);
                                }
                            }
                        } else if m_off <= ZCHOL_BATCHED_HERK_MAX_MOFF {
                            let ntiles = m_off.div_ceil(ZCHOL_HERK64_TILE);
                            for bi in 0..ntiles {
                                for bj in 0..=bi {
                                    herk64_tasks.push(s as u32);
                                    herk64_tasks.push(bi as u32);
                                    herk64_tasks.push(bj as u32);
                                }
                            }
                        } else {
                            lherk.push(s);
                        }
                    }
                } else {
                    lf.push(s);
                }

                // Multi-CTA coalesced solve bucketing (for nrhs <= ZSOLVE_BATCHED_MAX_NRHS).
                if k_s <= ZSOLVE_SMALL_K && m_off <= ZSOLVE_SMALL_MOFF {
                    solve_small.push(s as u32);
                } else {
                    if k_s <= ZSOLVE_MED_K {
                        solve_med_trsv.push(s as u32);
                    } else {
                        solve_huge_trsv.push(s);
                    }
                    if m_off > 0 {
                        let mut r0 = 0usize;
                        while r0 < m_off {
                            fwd_gemv_tiles.push(s as u32);
                            fwd_gemv_tiles.push(r0 as u32);
                            r0 += ZSOLVE_GEMV_ROWS;
                        }
                        let mut c0 = 0usize;
                        while c0 < k_s {
                            bwd_gemv_tiles.push(s as u32);
                            bwd_gemv_tiles.push(c0 as u32);
                            c0 += 16;
                        }
                    }
                }

                // Fallback solve bucketing (for nrhs > ZSOLVE_BATCHED_MAX_NRHS).
                if k_s <= SMALL_SOLVE_K {
                    ss.push(s as u32);
                } else {
                    ls.push(s);
                }
            }

            if lf.len() >= 2 || lherk.len() >= 2 {
                has_parallel_large = true;
            }

            let zc_n = zchunks.len() / 2;
            level_zero_chunks_dev.push((DeviceVec::from_slice(client, &zchunks), zc_n));
            let sf_n = sf.len();
            level_small_factor_dev.push((DeviceVec::from_slice(client, &sf), sf_n));
            let mf_n = mf.len();
            level_med_factor_dev.push((DeviceVec::from_slice(client, &mf), mf_n));
            let tt_n = trsm_tiles.len() / 2;
            level_trsm_tiles_dev.push((DeviceVec::from_slice(client, &trsm_tiles), tt_n));
            let ht_n = herk_tasks.len() / 3;
            level_herk_tasks_dev.push((DeviceVec::from_slice(client, &herk_tasks), ht_n));
            let ht64_n = herk64_tasks.len() / 3;
            level_herk64_tasks_dev.push((DeviceVec::from_slice(client, &herk64_tasks), ht64_n));
            let mut large_plan = ZcholLargeLevelPlan {
                steps: Vec::new(),
                cb_herk_tasks: None,
                cb_herk_use_64: false,
                cb_herk_fallback: Vec::new(),
            };
            if use_med_smem && use_warp_trsm && !lf.is_empty() {
                const ZCHOL_LARGE_TILE64_MIN_CTAS: usize = 48;
                let max_k = lf
                    .iter()
                    .map(|&s| symbolic.snodes[s].ncols)
                    .max()
                    .unwrap_or(0);
                let mut j0 = 0usize;
                while j0 < max_k {
                    let mut potrf_ids = Vec::new();
                    let mut trsm_t = Vec::new();
                    let mut total_trap64 = 0usize;
                    for &s in &lf {
                        let meta = &symbolic.snodes[s];
                        let k_s = meta.ncols;
                        if k_s <= j0 {
                            continue;
                        }
                        potrf_ids.push(s as u32);
                        let jb = (k_s - j0).min(64);
                        let j1 = j0 + jb;
                        let m_rem = meta.nrows - j1;
                        let mut r0 = 0usize;
                        while r0 < m_rem {
                            trsm_t.push(s as u32);
                            trsm_t.push(r0 as u32);
                            r0 += 16;
                        }
                        if k_s > j0 + 64 {
                            let j1_full = j0 + 64;
                            let m_r = meta.nrows - j1_full;
                            let k_r = k_s - j1_full;
                            let nr64 = m_r.div_ceil(ZCHOL_HERK64_TILE);
                            let nc64 = k_r.div_ceil(ZCHOL_HERK64_TILE);
                            total_trap64 += nc64 * nr64 - nc64 * (nc64 - 1) / 2;
                        }
                    }
                    let trap_use_64 = total_trap64 >= ZCHOL_LARGE_TILE64_MIN_CTAS;
                    let t_sz = if trap_use_64 {
                        ZCHOL_HERK64_TILE
                    } else {
                        ZCHOL_HERK_TILE
                    };
                    let mut trap_t = Vec::new();
                    if total_trap64 > 0 {
                        let j1_full = j0 + 64;
                        for &s in &lf {
                            let meta = &symbolic.snodes[s];
                            let k_s = meta.ncols;
                            if k_s <= j1_full {
                                continue;
                            }
                            let m_r = meta.nrows - j1_full;
                            let k_r = k_s - j1_full;
                            let nr = m_r.div_ceil(t_sz);
                            let nc = k_r.div_ceil(t_sz);
                            for tj in 0..nc {
                                for ti in tj..nr {
                                    trap_t.push(s as u32);
                                    trap_t.push(ti as u32);
                                    trap_t.push(tj as u32);
                                }
                            }
                        }
                    }
                    let potrf_count = potrf_ids.len();
                    let trsm_count = trsm_t.len() / 2;
                    let trap_count = trap_t.len() / 3;
                    large_plan.steps.push(ZcholLargeStepPlan {
                        j0,
                        potrf_snodes: DeviceVec::from_slice(client, &potrf_ids),
                        potrf_count,
                        trsm_tiles: if trsm_count > 0 {
                            Some((DeviceVec::from_slice(client, &trsm_t), trsm_count))
                        } else {
                            None
                        },
                        trap_tasks: if trap_count > 0 {
                            Some((DeviceVec::from_slice(client, &trap_t), trap_count))
                        } else {
                            None
                        },
                        trap_use_64,
                    });
                    j0 += 64;
                }

                let mut total_cb64 = 0usize;
                for &s in &lf {
                    let meta = &symbolic.snodes[s];
                    let m_off = meta.nrows - meta.ncols;
                    if m_off == 0 {
                        continue;
                    }
                    if m_off <= ZCHOL_BATCHED_HERK_MAX_MOFF {
                        let nt = m_off.div_ceil(ZCHOL_HERK64_TILE);
                        total_cb64 += nt * (nt + 1) / 2;
                    } else {
                        large_plan.cb_herk_fallback.push(s);
                    }
                }
                if total_cb64 > 0 {
                    let cb_use_64 = total_cb64 >= ZCHOL_LARGE_TILE64_MIN_CTAS;
                    let t_sz = if cb_use_64 {
                        ZCHOL_HERK64_TILE
                    } else {
                        ZCHOL_HERK_TILE
                    };
                    let mut cb_t = Vec::new();
                    for &s in &lf {
                        let meta = &symbolic.snodes[s];
                        let m_off = meta.nrows - meta.ncols;
                        if m_off > 0 && m_off <= ZCHOL_BATCHED_HERK_MAX_MOFF {
                            let nt = m_off.div_ceil(t_sz);
                            for tj in 0..nt {
                                for ti in tj..nt {
                                    cb_t.push(s as u32);
                                    cb_t.push(ti as u32);
                                    cb_t.push(tj as u32);
                                }
                            }
                        }
                    }
                    let cb_cnt = cb_t.len() / 3;
                    large_plan.cb_herk_tasks = Some((DeviceVec::from_slice(client, &cb_t), cb_cnt));
                    large_plan.cb_herk_use_64 = cb_use_64;
                }
            }
            level_large_herk.push(lherk);
            level_large_factor.push(lf);
            level_large_plans.push(large_plan);

            let ssm_n = solve_small.len();
            level_solve_small_dev.push((DeviceVec::from_slice(client, &solve_small), ssm_n));
            let smt_n = solve_med_trsv.len();
            level_solve_med_trsv_dev.push((DeviceVec::from_slice(client, &solve_med_trsv), smt_n));
            level_solve_huge_trsv.push(solve_huge_trsv);
            let fg_n = fwd_gemv_tiles.len() / 2;
            level_solve_fwd_gemv_tiles_dev
                .push((DeviceVec::from_slice(client, &fwd_gemv_tiles), fg_n));
            let bg_n = bwd_gemv_tiles.len() / 2;
            level_solve_bwd_gemv_tiles_dev
                .push((DeviceVec::from_slice(client, &bwd_gemv_tiles), bg_n));

            let ss_n = ss.len();
            level_small_solve_dev.push((DeviceVec::from_slice(client, &ss), ss_n));
            level_large_solve.push(ls);

            let mut ext_batches = Vec::new();
            for batch in &symbolic.level_extend_batches[lvl] {
                let mut tasks = Vec::new();
                for (&c_u32, &p_u32) in batch.children.iter().zip(batch.parents.iter()) {
                    let c_meta = &symbolic.snodes[c_u32 as usize];
                    let m_off = c_meta.nrows - c_meta.ncols;
                    if m_off > 0 {
                        let total = m_off * m_off;
                        let mut s_off = 0usize;
                        while s_off < total {
                            let e_off = (s_off + Z_EXTEND_CHUNK_ELEMS).min(total);
                            tasks.push(c_u32);
                            tasks.push(p_u32);
                            tasks.push(s_off as u32);
                            tasks.push(e_off as u32);
                            s_off = e_off;
                        }
                    }
                }
                let cnt = tasks.len() / 4;
                if cnt > 0 {
                    ext_batches.push((DeviceVec::from_slice(client, &tasks), cnt));
                }
            }
            level_extend_chunks_dev.push(ext_batches);
        }

        let streams = if has_parallel_large {
            StreamPool::new(client, 7)
        } else {
            StreamPool::new(client, 0)
        };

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
            graph_capture: default_graph_capture(client),
            factorize_graph: CachedGraph::Cold,
            solve_graph: Mutex::new(CachedGraph::Cold),
            streams,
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
            level_zero_chunks_dev,
            level_extend_chunks_dev,
            level_small_factor_dev,
            level_med_factor_dev,
            level_trsm_tiles_dev,
            level_herk_tasks_dev,
            level_herk64_tasks_dev,
            level_large_herk,
            level_large_factor,
            level_large_plans,
            use_warp_trsm,
            use_med_smem,
            level_solve_small_dev,
            level_solve_med_trsv_dev,
            level_solve_huge_trsv,
            level_solve_fwd_gemv_tiles_dev,
            level_solve_bwd_gemv_tiles_dev,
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

    fn stage_a_into_l(&mut self, client: &Client, a: &ComplexCsrMatrix<F>) {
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
    }

    fn factorize_interior(&self, client: &Client) {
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
        let can_stream = self.streams.is_multi_stream() && !client.is_capturing();

        for lvl in 0..self.symbolic.level_snodes.len() {
            // 2a. Multi-CTA chunked CB zeroing for all supernodes in this level.
            let (ref zc_dev, zc_n) = self.level_zero_chunks_dev[lvl];
            if zc_n > 0 {
                let cc = grid_2d_for_blocks(zc_n, 1);
                unsafe {
                    batched_zero_complex_cb_chunks_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        self.cb_re.as_arg(),
                        self.cb_im.as_arg(),
                        zc_dev.as_arg(),
                        zc_n as u32,
                    );
                }
            }

            // 2b. Multi-CTA chunked conflict-free extend-add of child contribution blocks.
            for &(ref tasks_dev, cnt) in &self.level_extend_chunks_dev[lvl] {
                if cnt > 0 {
                    let cc = grid_2d_for_blocks(cnt, 1);
                    unsafe {
                        batched_extend_add_hermitian_cb_chunks_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            self.cb_re.as_arg(),
                            self.cb_im.as_arg(),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            self.rel_maps_dev.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            tasks_dev.as_arg(),
                            cnt as u32,
                            true,
                        );
                    }
                }
            }

            // 2c. Batched small-supernode panel factorization (k_s <= 32; fuses L_21 for m_off <= 64
            //     and CB for m_off <= 32).
            let (ref sf_dev, sf_n) = self.level_small_factor_dev[lvl];
            if sf_n > 0 {
                let cc = grid_2d_for_blocks(sf_n, 1);
                unsafe {
                    batched_zchol_small_panel_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(64),
                        self.l_re.as_arg(),
                        self.l_im.as_arg(),
                        self.cb_re.as_arg(),
                        self.cb_im.as_arg(),
                        self.info_dev.as_arg(),
                        self.snode_meta_dev.as_arg(),
                        sf_dev.as_arg(),
                        sf_n as u32,
                    );
                }
            }

            // 2d. Batched medium-supernode panel factorization (32 < k_s <= 64).
            let (ref mf_dev, mf_n) = self.level_med_factor_dev[lvl];
            if mf_n > 0 {
                let cc = grid_2d_for_blocks(mf_n, 1);
                if self.use_med_smem {
                    if core::mem::size_of::<F>() == 4 {
                        unsafe {
                            batched_zchol_med_64_smem_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_2d(32, 8),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.info_dev.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                mf_dev.as_arg(),
                                mf_n as u32,
                            );
                        }
                    } else {
                        unsafe {
                            batched_zchol_med_32x2_smem_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_2d(32, 8),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.info_dev.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                mf_dev.as_arg(),
                                mf_n as u32,
                            );
                        }
                    }
                } else {
                    unsafe {
                        batched_zchol_med_panel_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(64),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            self.info_dev.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            mf_dev.as_arg(),
                            mf_n as u32,
                        );
                    }
                }
            }

            // 2e. Batched coalesced right TRSM (L_21 = F_21 L_11^{-H}) for k_s <= 64 tiles.
            let (ref tt_dev, tt_n) = self.level_trsm_tiles_dev[lvl];
            if tt_n > 0 {
                let cc = grid_2d_for_blocks(tt_n, 1);
                if self.use_warp_trsm {
                    unsafe {
                        batched_zchol_trsm_right_warp_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_2d(32, 8),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            tt_dev.as_arg(),
                            tt_n as u32,
                        );
                    }
                } else {
                    unsafe {
                        batched_zchol_trsm_right_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(64),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            tt_dev.as_arg(),
                            tt_n as u32,
                        );
                    }
                }
            }

            // 2f. Batched tiled 32x32 and 64x64 HERK (CB += L_21 * L_21^H) for m_off <= 640.
            let (ref ht_dev, ht_n) = self.level_herk_tasks_dev[lvl];
            if ht_n > 0 {
                let cc = grid_2d_for_blocks(ht_n, 1);
                unsafe {
                    batched_zchol_herk_tiled_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_2d(16, 16),
                        self.l_re.as_arg(),
                        self.l_im.as_arg(),
                        self.cb_re.as_arg(),
                        self.cb_im.as_arg(),
                        self.snode_meta_dev.as_arg(),
                        ht_dev.as_arg(),
                        ht_n as u32,
                    );
                }
            }
            let (ref ht64_dev, ht64_n) = self.level_herk64_tasks_dev[lvl];
            if ht64_n > 0 {
                let cc = grid_2d_for_blocks(ht64_n, 1);
                unsafe {
                    batched_zchol_herk_tiled64_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_2d(16, 16),
                        self.l_re.as_arg(),
                        self.l_im.as_arg(),
                        self.cb_re.as_arg(),
                        self.cb_im.as_arg(),
                        self.snode_meta_dev.as_arg(),
                        ht64_dev.as_arg(),
                        ht64_n as u32,
                    );
                }
            }

            // 2g. Tier-2 zherk for k_s <= 64 fronts with m_off > 640.
            let large_herks = &self.level_large_herk[lvl];
            let run_herk = |c: &Client, s: usize| {
                let meta = &self.symbolic.snodes[s];
                let k_s = meta.ncols;
                let nrows = meta.nrows;
                let m_off = nrows - k_s;
                zherk_submatrix(
                    c,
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
            };
            if large_herks.len() >= 2 && can_stream {
                self.streams.fork_join_indexed(large_herks.len(), |c, idx| {
                    run_herk(c, large_herks[idx]);
                });
            } else {
                for &s in large_herks {
                    run_herk(client, s);
                }
            }

            // 2h. Large supernodes (k_s > 64): unified trapezoid level-batched path when
            //     plane ops + SMEM support it, else fallback to per-supernode BLAS-3 path.
            let large_snodes = &self.level_large_factor[lvl];
            let large_plan = &self.level_large_plans[lvl];
            if !large_plan.steps.is_empty() {
                let is_f32 = core::mem::size_of::<F>() == 4;
                for step in &large_plan.steps {
                    let cc_p = grid_2d_for_blocks(step.potrf_count, 1);
                    unsafe {
                        if is_f32 {
                            batched_zchol_potrf_step_64_kernel::launch_unchecked::<F>(
                                client,
                                cc_p,
                                CubeDim::new_2d(32, 8),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.info_dev.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                step.potrf_snodes.as_arg(),
                                step.potrf_count as u32,
                                step.j0 as u32,
                            );
                        } else {
                            batched_zchol_potrf_step_32x2_kernel::launch_unchecked::<F>(
                                client,
                                cc_p,
                                CubeDim::new_2d(32, 8),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.info_dev.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                step.potrf_snodes.as_arg(),
                                step.potrf_count as u32,
                                step.j0 as u32,
                            );
                        }
                    }
                    if let Some((ref trsm_dev, trsm_n)) = step.trsm_tiles {
                        let cc_t = grid_2d_for_blocks(trsm_n, 1);
                        unsafe {
                            batched_zchol_trsm_step_warp_kernel::launch_unchecked::<F>(
                                client,
                                cc_t,
                                CubeDim::new_2d(32, 8),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                trsm_dev.as_arg(),
                                trsm_n as u32,
                                step.j0 as u32,
                            );
                        }
                    }
                    if let Some((ref trap_dev, trap_n)) = step.trap_tasks {
                        let cc_u = grid_2d_for_blocks(trap_n, 1);
                        unsafe {
                            if step.trap_use_64 {
                                batched_zchol_trap_update_64_kernel::launch_unchecked::<F>(
                                    client,
                                    cc_u,
                                    CubeDim::new_2d(16, 16),
                                    self.l_re.as_arg(),
                                    self.l_im.as_arg(),
                                    self.snode_meta_dev.as_arg(),
                                    trap_dev.as_arg(),
                                    trap_n as u32,
                                    step.j0 as u32,
                                );
                            } else {
                                batched_zchol_trap_update_32_kernel::launch_unchecked::<F>(
                                    client,
                                    cc_u,
                                    CubeDim::new_2d(16, 16),
                                    self.l_re.as_arg(),
                                    self.l_im.as_arg(),
                                    self.snode_meta_dev.as_arg(),
                                    trap_dev.as_arg(),
                                    trap_n as u32,
                                    step.j0 as u32,
                                );
                            }
                        }
                    }
                }
                if let Some((ref cb_dev, cb_n)) = large_plan.cb_herk_tasks {
                    let cc_cb = grid_2d_for_blocks(cb_n, 1);
                    unsafe {
                        if large_plan.cb_herk_use_64 {
                            batched_zchol_herk_tiled64_kernel::launch_unchecked::<F>(
                                client,
                                cc_cb,
                                CubeDim::new_2d(16, 16),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.cb_re.as_arg(),
                                self.cb_im.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                cb_dev.as_arg(),
                                cb_n as u32,
                            );
                        } else {
                            batched_zchol_herk_tiled_kernel::launch_unchecked::<F>(
                                client,
                                cc_cb,
                                CubeDim::new_2d(16, 16),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.cb_re.as_arg(),
                                self.cb_im.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                cb_dev.as_arg(),
                                cb_n as u32,
                            );
                        }
                    }
                }
                if !large_plan.cb_herk_fallback.is_empty() {
                    if large_plan.cb_herk_fallback.len() >= 2 && can_stream {
                        self.streams.fork_join_indexed(
                            large_plan.cb_herk_fallback.len(),
                            |c, idx| {
                                run_herk(c, large_plan.cb_herk_fallback[idx]);
                            },
                        );
                    } else {
                        for &s in &large_plan.cb_herk_fallback {
                            run_herk(client, s);
                        }
                    }
                }
            } else if !large_snodes.is_empty() {
                let run_large = |c: &Client, s: usize| {
                    let meta = &self.symbolic.snodes[s];
                    let k_s = meta.ncols;
                    let nrows = meta.nrows;
                    let m_off = nrows - k_s;

                    zpotrf_submatrix_device_status::<F>(
                        c,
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
                            c,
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
                            c,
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
                };
                if large_snodes.len() >= 2 && can_stream {
                    self.streams
                        .fork_join_indexed(large_snodes.len(), |c, idx| {
                            run_large(c, large_snodes[idx]);
                        });
                } else {
                    for &s in large_snodes {
                        run_large(client, s);
                    }
                }
            }
        }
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
    ///    - Zeroes contribution blocks (`CB`) in multi-CTA chunked launches.
    ///    - Runs conflict-free multi-CTA batched child-to-parent extend-add kernels.
    ///    - Factors small (`k_s ≤ 32`) and medium (`32 < k_s ≤ 64`) supernodes via decoupled
    ///      batched panel, coalesced right-TRSM, and `32 × 32` tiled HERK kernels.
    ///    - Factors large supernodes (`k_s > 64`) via blocked GPU BLAS-3 (`zpotrf`, `ztrsm`,
    ///      `zherk`) with multi-stream concurrency across independent fronts.
    /// 3. Reads back a single 1-`u32` device status flag at the very end to check SPD status.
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

        self.stage_a_into_l(client, a);

        let mut graph = core::mem::replace(&mut self.factorize_graph, CachedGraph::Cold);
        let needs_retry = graph.execute_or_replay(client, self.graph_capture, || {
            self.factorize_interior(client);
        });
        self.factorize_graph = graph;
        if needs_retry {
            self.stage_a_into_l(client, a);
            self.factorize_interior(client);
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
    fn solve_interior(
        &self,
        client: &Client,
        nrhs: usize,
        y_re: RawBuf<'_>,
        y_im: RawBuf<'_>,
        fw_re: RawBuf<'_>,
        fw_im: RawBuf<'_>,
    ) {
        let n = self.symbolic.n;
        let work_ld = self.symbolic.max_fwd_work_len.max(1);
        let (l_re_buf, l_im_buf) = (
            RawBuf::new(self.l_re.handle(), self.l_re.len()),
            RawBuf::new(self.l_im.handle(), self.l_im.len()),
        );
        let c_one = Complex::one();
        let c_zero = Complex::zero();
        let c_neg_one = Complex::from_real(-F::one());

        if nrhs <= ZSOLVE_BATCHED_MAX_NRHS {
            let (use_plane_raw, num_warps) = plane_reduce_params(client);
            let use_plane = use_plane_raw && num_warps == 8;
            let sred_len = if use_plane { 1usize } else { 256usize };

            // 2. Forward solve L y = P b (bottom-up).
            for lvl in 0..self.symbolic.level_snodes.len() {
                let (ref ss_dev, ss_n) = self.level_solve_small_dev[lvl];
                if ss_n > 0 {
                    let cc = grid_2d_for_blocks(ss_n, nrhs);
                    unsafe {
                        batched_zchol_fwd_small_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(ZSOLVE_SMALL_K as u32),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            fw_re.as_arg(),
                            fw_im.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            ss_dev.as_arg(),
                            ss_n as u32,
                            n as u32,
                            work_ld as u32,
                        );
                    }
                }

                let (ref mt_dev, mt_n) = self.level_solve_med_trsv_dev[lvl];
                if mt_n > 0 {
                    let cc = grid_2d_for_blocks(mt_n, nrhs);
                    unsafe {
                        batched_zchol_med_trsv_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            mt_dev.as_arg(),
                            mt_n as u32,
                            n as u32,
                            true,
                            use_plane,
                            sred_len,
                        );
                    }
                }

                for &s in &self.level_solve_huge_trsv[lvl] {
                    let meta = &self.symbolic.snodes[s];
                    ztrsm_submatrix(
                        client,
                        Side::Left,
                        Uplo::Lower,
                        ComplexOp::NoTrans,
                        Diag::NonUnit,
                        meta.ncols,
                        nrhs,
                        c_one,
                        l_re_buf,
                        l_im_buf,
                        meta.val_offset,
                        meta.nrows,
                        y_re,
                        y_im,
                        meta.col_start,
                        n,
                    );
                }

                let (ref fg_dev, fg_n) = self.level_solve_fwd_gemv_tiles_dev[lvl];
                if fg_n > 0 {
                    let cc = grid_2d_for_blocks(fg_n, nrhs);
                    unsafe {
                        batched_zchol_fwd_gemv_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_2d(ZSOLVE_GEMV_ROWS as u32, ZSOLVE_GEMV_KSLICES as u32),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            fw_re.as_arg(),
                            fw_im.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            fg_dev.as_arg(),
                            fg_n as u32,
                            n as u32,
                            work_ld as u32,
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

            // 3. Backward solve L^H z = y (top-down).
            for lvl in (0..self.symbolic.level_snodes.len()).rev() {
                let (ref ss_dev, ss_n) = self.level_solve_small_dev[lvl];
                if ss_n > 0 {
                    let cc = grid_2d_for_blocks(ss_n, nrhs);
                    unsafe {
                        batched_zchol_bwd_small_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(ZSOLVE_SMALL_K as u32),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            self.snode_rows_dev.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            ss_dev.as_arg(),
                            ss_n as u32,
                            n as u32,
                        );
                    }
                }

                let (ref bg_dev, bg_n) = self.level_solve_bwd_gemv_tiles_dev[lvl];
                if bg_n > 0 {
                    let cc = grid_2d_for_blocks(bg_n, nrhs);
                    unsafe {
                        batched_zchol_bwd_gemv_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            self.snode_rows_dev.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            bg_dev.as_arg(),
                            bg_n as u32,
                            n as u32,
                            use_plane,
                            sred_len,
                        );
                    }
                }

                let (ref mt_dev, mt_n) = self.level_solve_med_trsv_dev[lvl];
                if mt_n > 0 {
                    let cc = grid_2d_for_blocks(mt_n, nrhs);
                    unsafe {
                        batched_zchol_med_trsv_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            mt_dev.as_arg(),
                            mt_n as u32,
                            n as u32,
                            false,
                            use_plane,
                            sred_len,
                        );
                    }
                }

                for &s in &self.level_solve_huge_trsv[lvl] {
                    let meta = &self.symbolic.snodes[s];
                    ztrsm_submatrix(
                        client,
                        Side::Left,
                        Uplo::Lower,
                        ComplexOp::ConjTrans,
                        Diag::NonUnit,
                        meta.ncols,
                        nrhs,
                        c_one,
                        l_re_buf,
                        l_im_buf,
                        meta.val_offset,
                        meta.nrows,
                        y_re,
                        y_im,
                        meta.col_start,
                        n,
                    );
                }
            }
            return;
        }

        // Multi-RHS fallback (nrhs > ZSOLVE_BATCHED_MAX_NRHS): BLAS-3 path for large supernodes.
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

        // 1. Permute y = P b.
        let (cc_p, cd_p) = launch_config_1d(n * nrhs);
        let permute_in = || unsafe {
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
        };
        permute_in();

        // 2 & 3. Forward and backward solve sweeps (with lazy graph capture for nrhs == 1).
        if nrhs == 1 && self.graph_capture {
            if let Ok(mut g) = self.solve_graph.lock() {
                let needs_retry = g.execute_or_replay(client, self.graph_capture, || {
                    self.solve_interior(client, 1, y_re, y_im, fw_re, fw_im);
                });
                if needs_retry {
                    permute_in();
                    self.solve_interior(client, 1, y_re, y_im, fw_re, fw_im);
                }
            } else {
                self.solve_interior(client, 1, y_re, y_im, fw_re, fw_im);
            }
        } else {
            self.solve_interior(client, nrhs, y_re, y_im, fw_re, fw_im);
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
            let dj_raw = val_off + j + j * nrows;
            let dj_idx = if dj_raw < l_re.len() { dj_raw } else { 0usize };
            let djr = l_re[dj_idx];
            let dji = if comptime!(is_herm) {
                F::new(0.0_f32)
            } else {
                l_im[dj_idx]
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
                let dr_raw = val_off + r_idx + r_idx * nrows;
                let dr_idx = if dr_raw < l_re.len() { dr_raw } else { 0usize };
                let drr = l_re[dr_idx];
                let dri = if comptime!(is_herm) {
                    F::new(0.0_f32)
                } else {
                    l_im[dr_idx]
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
                let dj_raw = val_off + j + j * nrows;
                let dj_idx = if dj_raw < l_re.len() { dj_raw } else { 0usize };
                let orig_r = l_re[dj_idx];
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
                l_re[dj_idx] = F::new(1.0_f32);
                l_im[dj_idx] = F::new(0.0_f32);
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
                let sr_idx = if row_off + k_s + r < snode_rows.len() {
                    row_off + k_s + r
                } else {
                    0usize
                };
                let glob_r = snode_rows[sr_idx] as usize;
                let y_idx = if y_col_off + glob_r < y_re.len() {
                    y_col_off + glob_r
                } else {
                    0usize
                };
                let yr = y_re[y_idx];
                let yi = y_im[y_idx];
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
                let sr_idx = if row_off + k_s + r < snode_rows.len() {
                    row_off + k_s + r
                } else {
                    0usize
                };
                let glob_r = snode_rows[sr_idx] as usize;
                let y_idx = if y_col_off + glob_r < y_re.len() {
                    y_col_off + glob_r
                } else {
                    0usize
                };
                let yr = y_re[y_idx];
                let yi = y_im[y_idx];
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
        let col_raw = k_s - 1usize - step;
        let col = if step < k_s && col_raw < SMALL_SOLVE_K {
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
const SMALL_LU_FACTOR_K: usize = 32;
const MED_LU_FACTOR_K: usize = 64;
const SMALL_LU_SMEM_STRIDE: usize = SMALL_LU_FACTOR_K + 1;
const ZLU_FUSED_CB_MAX_MOFF: usize = 32;
const ZLU_FUSED_TRSM_MAX_MOFF: usize = 64;
const ZLU_BATCHED_SCHUR_MAX_MOFF: usize = 640;
const ZLU_SCHUR64_MIN_MOFF: usize = 97;
const ZLU_SCHUR_TILE: usize = 32;
const ZLU_SCHUR_BK: usize = 16;
const ZLU_SCHUR_SMEM_STRIDE: usize = 33;
const ZLU_SCHUR_SMEM_A_STRIDE: usize = 33;
const ZLU_SCHUR_SMEM_B_STRIDE: usize = 17;
const ZLU_SCHUR64_TILE: usize = 64;
const ZLU_SCHUR64_BK: usize = 8;
const ZLU_SCHUR64_SMEM_STRIDE: usize = 65;

/// Multi-CTA chunked conflict-free LU extend-add (`[c_id, p_id, elem_start, elem_end]`,
/// `4096` elements per CTA).
/// `snode_meta` stride 9: `[col_start, ncols, nrows, val_offset, u_offset, cb_offset, row_offset, rel_map_offset, fwd_work_offset]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_extend_add_lu_cb_chunks_kernel<F: Float>(
    cb_re: &mut [F],
    cb_im: &mut [F],
    l_re: &mut [F],
    l_im: &mut [F],
    u_re: &mut [F],
    u_im: &mut [F],
    rel_maps: &[u32],
    snode_meta: &[u32],
    tasks: &[u32],
    num_tasks: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tasks as usize {
        terminate!();
    }
    let c_id = tasks[tidx * 4usize] as usize;
    let p_id = tasks[tidx * 4usize + 1usize] as usize;
    let elem_start = tasks[tidx * 4usize + 2usize] as usize;
    let elem_end = tasks[tidx * 4usize + 3usize] as usize;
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

    let mut idx = elem_start + (UNIT_POS_X as usize);
    let stride = CUBE_DIM_X as usize;
    while idx < elem_end {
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

/// Batched small-supernode complex LU factorization (`k_s <= 32`, `64` threads/CTA, `17.5 KB f64`).
/// Always factors `LU_11` in SMEM; fuses `U_12` & `L_21` when `m_off <= 64`, and fuses
/// `CB_s += L_21 * U_12` when `m_off <= 32`. Larger `m_off` dispatches to tiled TRSM & Schur.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_small_panel_kernel<F: Float>(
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
    num_snodes: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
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

    let mut s_re = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K * SMALL_LU_SMEM_STRIDE));
    let mut s_im = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K * SMALL_LU_SMEM_STRIDE));
    let mut inv_re = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K));
    let mut inv_im = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K));
    let mut spiv = Shared::<[u32]>::new_slice(comptime!(SMALL_LU_FACTOR_K));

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

    if m_off > 0usize && m_off <= ZLU_FUSED_TRSM_MAX_MOFF {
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
        sync_cube();

        if m_off <= ZLU_FUSED_CB_MAX_MOFF {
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
}

/// Batched medium-supernode complex LU diagonal factorization (`32 < k_s <= 64`, `64` threads/CTA).
/// Uses L1-hot in-place row-coalesced rank-1 updates with only `2.1 KB f64 / 1.1 KB f32` SMEM
/// (portable to every GPU backend including 32 KB WGSL/Metal).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_med_panel_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    pivots: &mut [i32],
    info: &mut [u32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let tid = UNIT_POS_X as usize;

    let mut col_re = Shared::<[F]>::new_slice(comptime!(MED_LU_FACTOR_K));
    let mut col_im = Shared::<[F]>::new_slice(comptime!(MED_LU_FACTOR_K));
    let mut row_re = Shared::<[F]>::new_slice(comptime!(MED_LU_FACTOR_K));
    let mut row_im = Shared::<[F]>::new_slice(comptime!(MED_LU_FACTOR_K));
    let mut spiv = Shared::<[u32]>::new_slice(1usize);
    let mut sinv_re = Shared::<[F]>::new_slice(1usize);
    let mut sinv_im = Shared::<[F]>::new_slice(1usize);

    let mut j = 0usize;
    while j < k_s {
        let rem_all = k_s - j;
        if tid < rem_all {
            let g = val_off + (j + tid) + j * nrows;
            col_re[tid] = l_re[g];
            col_im[tid] = l_im[g];
        }
        sync_cube();

        if tid == 0 {
            let mut best_d = 0usize;
            let mut best_v = F::abs(col_re[0]) + F::abs(col_im[0]);
            let mut d = 1usize;
            while d < rem_all {
                let v = F::abs(col_re[d]) + F::abs(col_im[d]);
                if v > best_v {
                    best_v = v;
                    best_d = d;
                }
                d += 1usize;
            }
            let best_r = j + best_d;
            spiv[0] = best_r as u32;
            pivots[col_start + j] = best_r as i32;
            if best_v == F::new(0.0_f32) {
                info[0] = (col_start + j + 1usize) as u32;
                sinv_re[0] = F::new(1.0_f32);
                sinv_im[0] = F::new(0.0_f32);
            } else {
                let pr = col_re[best_d];
                let pi = col_im[best_d];
                sinv_re[0] = zinv_re::<F>(pr, pi);
                sinv_im[0] = zinv_im::<F>(pr, pi);
            }
        }
        sync_cube();

        let p = spiv[0] as usize;
        if p != j && tid < k_s {
            let g1 = val_off + j + tid * nrows;
            let g2 = val_off + p + tid * nrows;
            let tr = l_re[g1];
            let ti = l_im[g1];
            l_re[g1] = l_re[g2];
            l_im[g1] = l_im[g2];
            l_re[g2] = tr;
            l_im[g2] = ti;
        }
        sync_cube();

        let rem = rem_all - 1usize;
        let ir = sinv_re[0];
        let ii = sinv_im[0];
        if tid < rem {
            let r = j + 1usize + tid;
            let g = val_off + r + j * nrows;
            let ar = l_re[g];
            let ai = l_im[g];
            let lr = ar * ir - ai * ii;
            let li = ar * ii + ai * ir;
            l_re[g] = lr;
            l_im[g] = li;
            col_re[tid] = lr;
            col_im[tid] = li;

            let ug = val_off + j + r * nrows;
            row_re[tid] = l_re[ug];
            row_im[tid] = l_im[ug];
        }
        sync_cube();

        if tid < rem {
            let r = j + 1usize + tid;
            let lr = col_re[tid];
            let li = col_im[tid];
            let mut dc = 0usize;
            while dc < rem {
                let ur = row_re[dc];
                let ui = row_im[dc];
                let dst = val_off + r + (j + 1usize + dc) * nrows;
                l_re[dst] = l_re[dst] - (lr * ur - li * ui);
                l_im[dst] = l_im[dst] - (lr * ui + li * ur);
                dc += 1usize;
            }
        }
        sync_cube();
        j += 1usize;
    }
}

/// Batched all-in-SMEM `64x64` complex LU diagonal panel (`32 < k_s <= 64`, `f32`,
/// `33.3 KB` SMEM, `CubeDim::new_2d(64, 4)`). Delegates to [`zgetrf_smem_impl`].
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_med_64_smem_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    pivots: &mut [i32],
    info: &mut [u32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;

    zgetrf_smem_impl::<F>(
        l_re, l_im, pivots, info, val_off, nrows, col_start, k_s, k_s, 0usize, col_start, 64usize,
    );
}

/// Batched all-in-SMEM 2-stage `64x32` complex LU diagonal panel (`32 < k_s <= 64`,
/// `CubeDim::new_2d(64, 4)`, `41.9 KB f64 / 21.0 KB f32` SMEM).
///
/// Replaces global rank-1 sweeps with 2-stage SMEM-resident partial-pivoting LU (`plane_max`/
/// `plane_min` pivot search, parallel SMEM row swaps, fused 256-thread scale+rank-1 updates,
/// and 8-column buffered left-TRSM/Schur update of the right half).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zlu_med_32x2_smem_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    pivots: &mut [i32],
    info: &mut [u32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let k2 = k_s - 32usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let row_warp = tx >> 5usize;
    let lane = tx & 31usize;

    // 32 cols x 65 rows (33.3 KB f64) + 8 cols x 65 rows (8.3 KB f64) = 41.6 KB f64 <= 48 KB.
    let mut s_re = Shared::<[F]>::new_slice(comptime!(32usize * 65usize));
    let mut s_im = Shared::<[F]>::new_slice(comptime!(32usize * 65usize));
    let mut lt_re = Shared::<[F]>::new_slice(comptime!(8usize * 65usize));
    let mut lt_im = Shared::<[F]>::new_slice(comptime!(8usize * 65usize));
    let mut spiv = Shared::<[u32]>::new_slice(comptime!(MED_LU_FACTOR_K));
    let mut s_v = Shared::<[F]>::new_slice(2usize);
    let mut s_i = Shared::<[u32]>::new_slice(2usize);
    let mut s_inv_r = Shared::<[F]>::new_slice(1usize);
    let mut s_inv_i = Shared::<[F]>::new_slice(1usize);
    let mut s_fail = Shared::<[u32]>::new_slice(1usize);

    if tx == 0 && ty == 0 {
        s_fail[0] = 0u32;
    }

    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let neg_one = F::new(-1.0_f32);

    // Stage 1: Load left panel A[0..k_s, 0..32] into s_re/s_im and factor 32 columns in SMEM.
    let mut c_ld = ty;
    while c_ld < 32usize {
        if tx < k_s {
            let g = val_off + tx + c_ld * nrows;
            s_re[c_ld * 65usize + tx] = l_re[g];
            s_im[c_ld * 65usize + tx] = l_im[g];
        }
        c_ld += 4usize;
    }
    sync_cube();

    let mut j = 0usize;
    while j < 32usize {
        if ty == 0 {
            let v = if tx >= j && tx < k_s {
                F::abs(s_re[j * 65usize + tx]) + F::abs(s_im[j * 65usize + tx])
            } else {
                neg_one
            };
            let wmax = plane_max(v);
            let cand = if tx >= j && tx < k_s && v == wmax {
                tx as u32
            } else {
                9999u32
            };
            let widx = plane_min(cand);
            if lane == 0 {
                s_v[row_warp] = wmax;
                s_i[row_warp] = widx;
            }
        }
        sync_cube();

        if tx == 0 && ty == 0 {
            let mut best_v = s_v[0];
            let mut best_r = s_i[0] as usize;
            if s_v[1] > best_v {
                best_v = s_v[1];
                best_r = s_i[1] as usize;
            }
            if best_r >= k_s {
                best_r = j;
            }
            spiv[j] = best_r as u32;
            pivots[col_start + j] = best_r as i32;
            let pr = s_re[j * 65usize + best_r];
            let pi = s_im[j * 65usize + best_r];
            if best_v <= zero {
                if s_fail[0] == 0u32 {
                    s_fail[0] = (col_start + j + 1usize) as u32;
                }
                s_inv_r[0] = one;
                s_inv_i[0] = zero;
            } else {
                s_inv_r[0] = zinv_re::<F>(pr, pi);
                s_inv_i[0] = zinv_im::<F>(pr, pi);
            }
        }
        sync_cube();

        let p = spiv[j] as usize;
        if p != j && ty == 0 && tx < 32usize {
            let i1 = tx * 65usize + j;
            let i2 = tx * 65usize + p;
            let tr = s_re[i1];
            let ti = s_im[i1];
            s_re[i1] = s_re[i2];
            s_im[i1] = s_im[i2];
            s_re[i2] = tr;
            s_im[i2] = ti;
        }
        sync_cube();

        let ir = s_inv_r[0];
        let ii = s_inv_i[0];
        if tx > j && tx < k_s {
            let ar = s_re[j * 65usize + tx];
            let ai = s_im[j * 65usize + tx];
            let lr = ar * ir - ai * ii;
            let li = ar * ii + ai * ir;
            if ty == 0 {
                s_re[j * 65usize + tx] = lr;
                s_im[j * 65usize + tx] = li;
            }
            let mut c = j + 1usize + ty;
            while c < 32usize {
                let ur = s_re[c * 65usize + j];
                let ui = s_im[c * 65usize + j];
                let dst = c * 65usize + tx;
                s_re[dst] = fma(-lr, ur, fma(li, ui, s_re[dst]));
                s_im[dst] = fma(-lr, ui, fma(-li, ur, s_im[dst]));
                c += 4usize;
            }
        }
        sync_cube();
        j += 1usize;
    }

    // Write factored left panel L[:, 0..32] / U[0..32, 0..32] back to global memory.
    let mut c_st = ty;
    while c_st < 32usize {
        if tx < k_s {
            let g = val_off + tx + c_st * nrows;
            l_re[g] = s_re[c_st * 65usize + tx];
            l_im[g] = s_im[c_st * 65usize + tx];
        }
        c_st += 4usize;
    }
    sync_cube();

    // Stage 2: Load right panel A[0..k_s, 32..k_s] into s_re/s_im, apply Stage-1 pivots,
    // and run 8-column buffered left-TRSM + Schur complement against L[:, 0..32].
    let mut dc_ld = ty;
    while dc_ld < k2 {
        if tx < k_s {
            let g = val_off + tx + (32usize + dc_ld) * nrows;
            s_re[dc_ld * 65usize + tx] = l_re[g];
            s_im[dc_ld * 65usize + tx] = l_im[g];
        }
        dc_ld += 4usize;
    }
    sync_cube();

    if ty == 0 && tx < k2 {
        let col_off = tx * 65usize;
        let mut step = 0usize;
        while step < 32usize {
            let p = spiv[step] as usize;
            if p != step {
                let i1 = col_off + step;
                let i2 = col_off + p;
                let tr = s_re[i1];
                let ti = s_im[i1];
                s_re[i1] = s_re[i2];
                s_im[i1] = s_im[i2];
                s_re[i2] = tr;
                s_im[i2] = ti;
            }
            step += 1usize;
        }
    }
    sync_cube();

    let mut j0 = 0usize;
    while j0 < 32usize {
        // Load 8 columns of L[0..k_s, j0..j0+8] into lt_re/lt_im.
        if tx < k_s {
            let g0 = val_off + tx + (j0 + ty) * nrows;
            lt_re[ty * 65usize + tx] = l_re[g0];
            lt_im[ty * 65usize + tx] = l_im[g0];
            let g1 = val_off + tx + (j0 + ty + 4usize) * nrows;
            lt_re[(ty + 4usize) * 65usize + tx] = l_re[g1];
            lt_im[(ty + 4usize) * 65usize + tx] = l_im[g1];
        }
        sync_cube();

        let mut jj = 0usize;
        while jj < 8usize {
            let col_j = j0 + jj;
            if tx > col_j && tx < k_s {
                let lr = lt_re[jj * 65usize + tx];
                let li = lt_im[jj * 65usize + tx];
                let mut dc = ty;
                while dc < k2 {
                    let ur = s_re[dc * 65usize + col_j];
                    let ui = s_im[dc * 65usize + col_j];
                    let dst = dc * 65usize + tx;
                    s_re[dst] = fma(-lr, ur, fma(li, ui, s_re[dst]));
                    s_im[dst] = fma(-lr, ui, fma(-li, ur, s_im[dst]));
                    dc += 4usize;
                }
            }
            sync_cube();
            jj += 1usize;
        }
        j0 += 8usize;
    }

    // Stage 3: Factor bottom-right k2 x k2 block (rows 32..k_s, cols 0..k2 of s_re/s_im) in SMEM.
    let mut dj = 0usize;
    while dj < k2 {
        let row_j = 32usize + dj;
        if ty == 0 {
            let v = if tx >= row_j && tx < k_s {
                F::abs(s_re[dj * 65usize + tx]) + F::abs(s_im[dj * 65usize + tx])
            } else {
                neg_one
            };
            let wmax = plane_max(v);
            let cand = if tx >= row_j && tx < k_s && v == wmax {
                tx as u32
            } else {
                9999u32
            };
            let widx = plane_min(cand);
            if lane == 0 {
                s_v[row_warp] = wmax;
                s_i[row_warp] = widx;
            }
        }
        sync_cube();

        if tx == 0 && ty == 0 {
            let mut best_v = s_v[0];
            let mut best_r = s_i[0] as usize;
            if s_v[1] > best_v {
                best_v = s_v[1];
                best_r = s_i[1] as usize;
            }
            if best_r < row_j || best_r >= k_s {
                best_r = row_j;
            }
            spiv[row_j] = best_r as u32;
            pivots[col_start + row_j] = best_r as i32;
            let pr = s_re[dj * 65usize + best_r];
            let pi = s_im[dj * 65usize + best_r];
            if best_v <= zero {
                if s_fail[0] == 0u32 {
                    s_fail[0] = (col_start + row_j + 1usize) as u32;
                }
                s_inv_r[0] = one;
                s_inv_i[0] = zero;
            } else {
                s_inv_r[0] = zinv_re::<F>(pr, pi);
                s_inv_i[0] = zinv_im::<F>(pr, pi);
            }
        }
        sync_cube();

        let p = spiv[row_j] as usize;
        if p != row_j && ty == 0 && tx < k2 {
            let i1 = tx * 65usize + row_j;
            let i2 = tx * 65usize + p;
            let tr = s_re[i1];
            let ti = s_im[i1];
            s_re[i1] = s_re[i2];
            s_im[i1] = s_im[i2];
            s_re[i2] = tr;
            s_im[i2] = ti;
        }
        sync_cube();

        let ir = s_inv_r[0];
        let ii = s_inv_i[0];
        if tx > row_j && tx < k_s {
            let ar = s_re[dj * 65usize + tx];
            let ai = s_im[dj * 65usize + tx];
            let lr = ar * ir - ai * ii;
            let li = ar * ii + ai * ir;
            if ty == 0 {
                s_re[dj * 65usize + tx] = lr;
                s_im[dj * 65usize + tx] = li;
            }
            let mut dc = dj + 1usize + ty;
            while dc < k2 {
                let ur = s_re[dc * 65usize + row_j];
                let ui = s_im[dc * 65usize + row_j];
                let dst = dc * 65usize + tx;
                s_re[dst] = fma(-lr, ur, fma(li, ui, s_re[dst]));
                s_im[dst] = fma(-lr, ui, fma(-li, ur, s_im[dst]));
                dc += 4usize;
            }
        }
        sync_cube();
        dj += 1usize;
    }

    // Write factored right panel back to global memory.
    let mut dc_st = ty;
    while dc_st < k2 {
        if tx < k_s {
            let g = val_off + tx + (32usize + dc_st) * nrows;
            l_re[g] = s_re[dc_st * 65usize + tx];
            l_im[g] = s_im[dc_st * 65usize + tx];
        }
        dc_st += 4usize;
    }

    // Apply Stage-3 pivots (rows 32..k_s) to the already-written left panel L[:, 0..32].
    if ty == 0 && tx < 32usize {
        let mut step = 32usize;
        while step < k_s {
            let p = spiv[step] as usize;
            if p != step {
                let g1 = val_off + step + tx * nrows;
                let g2 = val_off + p + tx * nrows;
                let tr = l_re[g1];
                let ti = l_im[g1];
                l_re[g1] = l_re[g2];
                l_im[g1] = l_im[g2];
                l_re[g2] = tr;
                l_im[g2] = ti;
            }
            step += 1usize;
        }
    }

    if tx == 0 && ty == 0 && s_fail[0] != 0u32 {
        info[0] = s_fail[0];
    }
}

/// Batched tiled `U_12 = L_11^{-1} (P_s F_12)` for small and medium supernodes (`k_s <= 64`).
/// Each `64`-thread CTA processes `64` columns of `U_12` using 2x2 blocked `32x33` SMEM
/// (`17.3 KB f64 / 8.7 KB f32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_trsm_u12_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    u_re: &mut [F],
    u_im: &mut [F],
    pivots: &[i32],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let s = tiles[tidx * 2usize] as usize;
    let col0 = tiles[tidx * 2usize + 1usize] as usize;
    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let u_off = snode_meta[m + 4usize] as usize;
    let m_off = nrows - k_s;

    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let col = col0 + tid;
    let valid_col = col < m_off;
    let col_u = u_off + col * k_s;

    let mut s_re = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K * SMALL_LU_SMEM_STRIDE));
    let mut s_im = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K * SMALL_LU_SMEM_STRIDE));
    let mut spiv = Shared::<[u32]>::new_slice(comptime!(MED_LU_FACTOR_K));

    if tid < k_s {
        spiv[tid] = pivots[col_start + tid] as u32;
    }

    let k0 = if k_s < 32usize { k_s } else { 32usize };
    // Load L_00 (strictly lower triangle of top-left k0 x k0 block).
    let mut idx = tid;
    let k0_sq = k0 * k0;
    while idx < k0_sq {
        let r = idx % k0;
        let c = idx / k0;
        if r > c {
            let g = val_off + r + c * nrows;
            s_re[r + c * SMALL_LU_SMEM_STRIDE] = l_re[g];
            s_im[r + c * SMALL_LU_SMEM_STRIDE] = l_im[g];
        }
        idx += stride;
    }
    sync_cube();

    if valid_col {
        // Apply all k_s row swaps P_s.
        let mut step = 0usize;
        while step < k_s {
            let p = spiv[step] as usize;
            if p != step {
                let tr = u_re[col_u + step];
                let ti = u_im[col_u + step];
                u_re[col_u + step] = u_re[col_u + p];
                u_im[col_u + step] = u_im[col_u + p];
                u_re[col_u + p] = tr;
                u_im[col_u + p] = ti;
            }
            step += 1usize;
        }
        // Solve L_00 * U_12[0..k0, col] = U_12[0..k0, col].
        let mut r = 0usize;
        while r < k0 {
            let mut sum_r = u_re[col_u + r];
            let mut sum_i = u_im[col_u + r];
            let mut j = 0usize;
            while j < r {
                let lr = s_re[r + j * SMALL_LU_SMEM_STRIDE];
                let li = s_im[r + j * SMALL_LU_SMEM_STRIDE];
                let ur = u_re[col_u + j];
                let ui = u_im[col_u + j];
                sum_r -= lr * ur - li * ui;
                sum_i -= lr * ui + li * ur;
                j += 1usize;
            }
            u_re[col_u + r] = sum_r;
            u_im[col_u + r] = sum_i;
            r += 1usize;
        }
    }

    if k_s > 32usize {
        let k2 = k_s - 32usize;
        sync_cube();
        // Load L_20 (k2 x 32) into SMEM.
        let mut idx2 = tid;
        let tot20 = k2 * 32usize;
        while idx2 < tot20 {
            let dr = idx2 % k2;
            let c = idx2 / k2;
            let g = val_off + (32usize + dr) + c * nrows;
            s_re[dr + c * SMALL_LU_SMEM_STRIDE] = l_re[g];
            s_im[dr + c * SMALL_LU_SMEM_STRIDE] = l_im[g];
            idx2 += stride;
        }
        sync_cube();

        if valid_col {
            let mut dr = 0usize;
            while dr < k2 {
                let mut sum_r = u_re[col_u + 32usize + dr];
                let mut sum_i = u_im[col_u + 32usize + dr];
                let mut j = 0usize;
                while j < 32usize {
                    let lr = s_re[dr + j * SMALL_LU_SMEM_STRIDE];
                    let li = s_im[dr + j * SMALL_LU_SMEM_STRIDE];
                    let ur = u_re[col_u + j];
                    let ui = u_im[col_u + j];
                    sum_r -= lr * ur - li * ui;
                    sum_i -= lr * ui + li * ur;
                    j += 1usize;
                }
                u_re[col_u + 32usize + dr] = sum_r;
                u_im[col_u + 32usize + dr] = sum_i;
                dr += 1usize;
            }
        }
        sync_cube();

        // Load L_22 (strictly lower triangle of k2 x k2) into SMEM.
        let mut idx3 = tid;
        let k2_sq = k2 * k2;
        while idx3 < k2_sq {
            let dr = idx3 % k2;
            let dc = idx3 / k2;
            if dr > dc {
                let g = val_off + (32usize + dr) + (32usize + dc) * nrows;
                s_re[dr + dc * SMALL_LU_SMEM_STRIDE] = l_re[g];
                s_im[dr + dc * SMALL_LU_SMEM_STRIDE] = l_im[g];
            }
            idx3 += stride;
        }
        sync_cube();

        if valid_col {
            let mut dr = 0usize;
            while dr < k2 {
                let mut sum_r = u_re[col_u + 32usize + dr];
                let mut sum_i = u_im[col_u + 32usize + dr];
                let mut j = 0usize;
                while j < dr {
                    let lr = s_re[dr + j * SMALL_LU_SMEM_STRIDE];
                    let li = s_im[dr + j * SMALL_LU_SMEM_STRIDE];
                    let ur = u_re[col_u + 32usize + j];
                    let ui = u_im[col_u + 32usize + j];
                    sum_r -= lr * ur - li * ui;
                    sum_i -= lr * ui + li * ur;
                    j += 1usize;
                }
                u_re[col_u + 32usize + dr] = sum_r;
                u_im[col_u + 32usize + dr] = sum_i;
                dr += 1usize;
            }
        }
    }
}

/// Batched coalesced zero-barrier warp-shuffle left unit-lower TRSM `U_12 = L_11^{-1} (P_s F_12)`
/// for `k_s <= 64` (`16` columns per `32x8` CTA, `17.0 KB f32 / 33.8 KB f64` SMEM).
///
/// Loads `k_s x nc` contiguous elements linearly into shared memory, applies all row pivots `P_s`
/// in SMEM, runs zero-barrier warp-shuffle triangular solves + unrolled SMEM trailing GEMM, and
/// stores the result in one coalesced linear pass.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zlu_trsm_u12_warp_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    u_re: &mut [F],
    u_im: &mut [F],
    pivots: &[i32],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let s = tiles[tidx * 2usize] as usize;
    let col0 = tiles[tidx * 2usize + 1usize] as usize;
    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let u_off = snode_meta[m + 4usize] as usize;
    let m_off = nrows - k_s;

    let mut nc = m_off - col0;
    if nc > 16usize {
        nc = 16usize;
    }

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32usize + lane;
    let tx = tid & 15usize;
    let ty = tid >> 4usize;

    let mut su_re = Shared::<[F]>::new_slice(comptime!(16usize * 65usize));
    let mut su_im = Shared::<[F]>::new_slice(comptime!(16usize * 65usize));
    let mut sl_re = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K * SMALL_LU_SMEM_STRIDE));
    let mut sl_im = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K * SMALL_LU_SMEM_STRIDE));
    let mut spiv = Shared::<[u32]>::new_slice(comptime!(MED_LU_FACTOR_K));

    let zero = F::new(0.0_f32);

    // 1. Coalesced linear load of U_12[0..k_s, col0..col0+nc] into su_re/su_im.
    let base_u = u_off + col0 * k_s;
    let total_u = k_s * nc;
    let mut idx = tid;
    while idx < total_u {
        let r = idx % k_s;
        let c = idx / k_s;
        su_re[c * 65usize + r] = u_re[base_u + idx];
        su_im[c * 65usize + r] = u_im[base_u + idx];
        idx += 256usize;
    }
    if tid < k_s {
        spiv[tid] = pivots[col_start + tid] as u32;
    }

    // Load strictly lower triangle of L_00 (k0 x k0).
    let k0 = if k_s < 32usize { k_s } else { 32usize };
    let mut c0 = warp;
    while c0 < k0 {
        if lane > c0 && lane < k0 {
            let g = val_off + lane + c0 * nrows;
            sl_re[c0 * SMALL_LU_SMEM_STRIDE + lane] = l_re[g];
            sl_im[c0 * SMALL_LU_SMEM_STRIDE + lane] = l_im[g];
        }
        c0 += 8usize;
    }
    sync_cube();

    // 2. Apply all k_s row swaps P_s completely in SMEM (16 columns in parallel).
    if tid < nc {
        let col_s = tid * 65usize;
        let mut step = 0usize;
        while step < k_s {
            let p = spiv[step] as usize;
            if p != step {
                let tr = su_re[col_s + step];
                let ti = su_im[col_s + step];
                su_re[col_s + step] = su_re[col_s + p];
                su_im[col_s + step] = su_im[col_s + p];
                su_re[col_s + p] = tr;
                su_im[col_s + p] = ti;
            }
            step += 1usize;
        }
    }
    sync_cube();

    // 3. Phase A: Zero-barrier warp-shuffle unit-lower TRSM L_00 * U[0..k0, 0..nc].
    let ca = warp;
    let cb = warp + 8usize;
    let mut uar = if ca < nc && lane < k0 {
        su_re[ca * 65usize + lane]
    } else {
        zero
    };
    let mut uai = if ca < nc && lane < k0 {
        su_im[ca * 65usize + lane]
    } else {
        zero
    };
    let mut ubr = if cb < nc && lane < k0 {
        su_re[cb * 65usize + lane]
    } else {
        zero
    };
    let mut ubi = if cb < nc && lane < k0 {
        su_im[cb * 65usize + lane]
    } else {
        zero
    };

    let mut kk = 0usize;
    while kk < k0 {
        let ukar = plane_shuffle(uar, kk as u32);
        let ukai = plane_shuffle(uai, kk as u32);
        let ukbr = plane_shuffle(ubr, kk as u32);
        let ukbi = plane_shuffle(ubi, kk as u32);
        if lane > kk && lane < k0 {
            let lr = sl_re[kk * SMALL_LU_SMEM_STRIDE + lane];
            let li = sl_im[kk * SMALL_LU_SMEM_STRIDE + lane];
            uar = fma(-lr, ukar, fma(li, ukai, uar));
            uai = fma(-lr, ukai, fma(-li, ukar, uai));
            ubr = fma(-lr, ukbr, fma(li, ukbi, ubr));
            ubi = fma(-lr, ukbi, fma(-li, ukbr, ubi));
        }
        kk += 1usize;
    }
    if ca < nc && lane < k0 {
        su_re[ca * 65usize + lane] = uar;
        su_im[ca * 65usize + lane] = uai;
    }
    if cb < nc && lane < k0 {
        su_re[cb * 65usize + lane] = ubr;
        su_im[cb * 65usize + lane] = ubi;
    }
    sync_cube();

    if k_s > 32usize {
        let k2 = k_s - 32usize;
        // Phase B: Load L_20 (k2 x 32) into sl_re/sl_im and update U[32..k_s, 0..nc] -= L_20 * U[0..32, 0..nc].
        let mut c20 = warp;
        while c20 < 32usize {
            if lane < k2 {
                let g = val_off + (32usize + lane) + c20 * nrows;
                sl_re[c20 * SMALL_LU_SMEM_STRIDE + lane] = l_re[g];
                sl_im[c20 * SMALL_LU_SMEM_STRIDE + lane] = l_im[g];
            } else {
                sl_re[c20 * SMALL_LU_SMEM_STRIDE + lane] = zero;
                sl_im[c20 * SMALL_LU_SMEM_STRIDE + lane] = zero;
            }
            c20 += 8usize;
        }
        sync_cube();

        // tx = col (0..15), ty = row (0..15) and ty + 16.
        let u_col = tx * 65usize;
        let mut acc0r = if tx < nc && ty < k2 {
            su_re[u_col + 32usize + ty]
        } else {
            zero
        };
        let mut acc0i = if tx < nc && ty < k2 {
            su_im[u_col + 32usize + ty]
        } else {
            zero
        };
        let mut acc1r = if tx < nc && ty + 16usize < k2 {
            su_re[u_col + 48usize + ty]
        } else {
            zero
        };
        let mut acc1i = if tx < nc && ty + 16usize < k2 {
            su_im[u_col + 48usize + ty]
        } else {
            zero
        };

        #[unroll]
        for p in 0..32usize {
            let ur = su_re[u_col + p];
            let ui = su_im[u_col + p];
            let l0r = sl_re[p * SMALL_LU_SMEM_STRIDE + ty];
            let l0i = sl_im[p * SMALL_LU_SMEM_STRIDE + ty];
            let l1r = sl_re[p * SMALL_LU_SMEM_STRIDE + ty + 16usize];
            let l1i = sl_im[p * SMALL_LU_SMEM_STRIDE + ty + 16usize];
            acc0r = fma(-l0r, ur, fma(l0i, ui, acc0r));
            acc0i = fma(-l0r, ui, fma(-l0i, ur, acc0i));
            acc1r = fma(-l1r, ur, fma(l1i, ui, acc1r));
            acc1i = fma(-l1r, ui, fma(-l1i, ur, acc1i));
        }
        sync_cube();

        if tx < nc {
            if ty < k2 {
                su_re[u_col + 32usize + ty] = acc0r;
                su_im[u_col + 32usize + ty] = acc0i;
            }
            if ty + 16usize < k2 {
                su_re[u_col + 48usize + ty] = acc1r;
                su_im[u_col + 48usize + ty] = acc1i;
            }
        }

        // Phase C: Load strictly lower L_22 (k2 x k2) and solve L_22 * U[32..k_s, 0..nc].
        let mut c22 = warp;
        while c22 < k2 {
            if lane > c22 && lane < k2 {
                let g = val_off + (32usize + lane) + (32usize + c22) * nrows;
                sl_re[c22 * SMALL_LU_SMEM_STRIDE + lane] = l_re[g];
                sl_im[c22 * SMALL_LU_SMEM_STRIDE + lane] = l_im[g];
            }
            c22 += 8usize;
        }
        sync_cube();

        let mut var = if ca < nc && lane < k2 {
            su_re[ca * 65usize + 32usize + lane]
        } else {
            zero
        };
        let mut vai = if ca < nc && lane < k2 {
            su_im[ca * 65usize + 32usize + lane]
        } else {
            zero
        };
        let mut vbr = if cb < nc && lane < k2 {
            su_re[cb * 65usize + 32usize + lane]
        } else {
            zero
        };
        let mut vbi = if cb < nc && lane < k2 {
            su_im[cb * 65usize + 32usize + lane]
        } else {
            zero
        };

        let mut kk2 = 0usize;
        while kk2 < k2 {
            let vkar = plane_shuffle(var, kk2 as u32);
            let vkai = plane_shuffle(vai, kk2 as u32);
            let vkbr = plane_shuffle(vbr, kk2 as u32);
            let vkbi = plane_shuffle(vbi, kk2 as u32);
            if lane > kk2 && lane < k2 {
                let lr = sl_re[kk2 * SMALL_LU_SMEM_STRIDE + lane];
                let li = sl_im[kk2 * SMALL_LU_SMEM_STRIDE + lane];
                var = fma(-lr, vkar, fma(li, vkai, var));
                vai = fma(-lr, vkai, fma(-li, vkar, vai));
                vbr = fma(-lr, vkbr, fma(li, vkbi, vbr));
                vbi = fma(-lr, vkbi, fma(-li, vkbr, vbi));
            }
            kk2 += 1usize;
        }
        if ca < nc && lane < k2 {
            su_re[ca * 65usize + 32usize + lane] = var;
            su_im[ca * 65usize + 32usize + lane] = vai;
        }
        if cb < nc && lane < k2 {
            su_re[cb * 65usize + 32usize + lane] = vbr;
            su_im[cb * 65usize + 32usize + lane] = vbi;
        }
        sync_cube();
    }

    // 4. Coalesced linear store of solved U_12[0..k_s, col0..col0+nc].
    let mut widx = tid;
    while widx < total_u {
        let r = widx % k_s;
        let c = widx / k_s;
        u_re[base_u + widx] = su_re[c * 65usize + r];
        u_im[base_u + widx] = su_im[c * 65usize + r];
        widx += 256usize;
    }
}

/// Batched row permutation `U_12 <- P_s * U_12` for level-batched large LU supernodes (`k_s > 64`),
/// `32` columns per 1-warp CTA with SMEM-cached pivot chunks.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zlu_laswp_u12_kernel<F: Float>(
    u_re: &mut [F],
    u_im: &mut [F],
    pivots: &[i32],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let s = tiles[tidx * 2usize] as usize;
    let col0 = tiles[tidx * 2usize + 1usize] as usize;
    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let u_off = snode_meta[m + 4usize] as usize;
    let m_off = nrows - k_s;

    let mut nc = m_off - col0;
    if nc > 32usize {
        nc = 32usize;
    }
    let tid = UNIT_POS_X as usize;
    let c_base = u_off + (col0 + tid) * k_s;

    let mut spiv = Shared::<[u32]>::new_slice(256usize);
    let mut base = 0usize;
    while base < k_s {
        let rem = k_s - base;
        let chunk = if rem < 256usize { rem } else { 256usize };
        let mut i = tid;
        while i < chunk {
            spiv[i] = pivots[col_start + base + i] as u32;
            i += 32usize;
        }
        sync_cube();
        if tid < nc {
            let mut k = 0usize;
            while k < chunk {
                let step = base + k;
                let p = spiv[k] as usize;
                if p != step {
                    let g0 = c_base + step;
                    let g1 = c_base + p;
                    let tr = u_re[g0];
                    let ti = u_im[g0];
                    u_re[g0] = u_re[g1];
                    u_im[g0] = u_im[g1];
                    u_re[g1] = tr;
                    u_im[g1] = ti;
                }
                k += 1usize;
            }
        }
        sync_cube();
        base += 256usize;
    }
}

/// Batched zero-barrier warp-shuffle unit-lower TRSM step
/// `U_12[j0..j1, :] = L_11[j0..j1, j0..j1]^{-1} * U_12[j0..j1, :]` (`jb = min(k_s - j0, 64)`)
/// for level-batched large LU supernodes (`16` columns per `32x8` CTA, `33.5 KB f64 / 16.8 KB f32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zlu_trsm_u12_step_warp_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    u_re: &mut [F],
    u_im: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    j0: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let s = tiles[tidx * 2usize] as usize;
    let col0 = tiles[tidx * 2usize + 1usize] as usize;
    let m = s * 9usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let u_off = snode_meta[m + 4usize] as usize;
    let m_off = nrows - k_s;

    let j0_u = j0 as usize;
    let rem = k_s - j0_u;
    let jb = if rem < 64usize { rem } else { 64usize };
    let mut nc = m_off - col0;
    if nc > 16usize {
        nc = 16usize;
    }

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32usize + lane;
    let tx = tid & 15usize;
    let ty = tid >> 4usize;

    let mut su_re = Shared::<[F]>::new_slice(comptime!(16usize * 65usize));
    let mut su_im = Shared::<[F]>::new_slice(comptime!(16usize * 65usize));
    let mut sl_re = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K * SMALL_LU_SMEM_STRIDE));
    let mut sl_im = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K * SMALL_LU_SMEM_STRIDE));

    let zero = F::new(0.0_f32);
    let diag_off = val_off + j0_u + j0_u * nrows;

    // Coalesced load of U_12[j0..j0+jb, col0..col0+nc] along rows (lane).
    let mut c_ld = warp;
    while c_ld < nc {
        let gbase = u_off + j0_u + (col0 + c_ld) * k_s;
        if lane < jb {
            su_re[c_ld * 65usize + lane] = u_re[gbase + lane];
            su_im[c_ld * 65usize + lane] = u_im[gbase + lane];
        }
        if lane + 32usize < jb {
            su_re[c_ld * 65usize + 32usize + lane] = u_re[gbase + 32usize + lane];
            su_im[c_ld * 65usize + 32usize + lane] = u_im[gbase + 32usize + lane];
        }
        c_ld += 8usize;
    }

    let k0 = if jb < 32usize { jb } else { 32usize };
    let mut c0 = warp;
    while c0 < k0 {
        if lane > c0 && lane < k0 {
            let g = diag_off + lane + c0 * nrows;
            sl_re[c0 * SMALL_LU_SMEM_STRIDE + lane] = l_re[g];
            sl_im[c0 * SMALL_LU_SMEM_STRIDE + lane] = l_im[g];
        }
        c0 += 8usize;
    }
    sync_cube();

    // Phase A: Zero-barrier warp-shuffle unit-lower TRSM L_00 * U[0..k0, 0..nc].
    let ca = warp;
    let cb = warp + 8usize;
    let mut uar = if ca < nc && lane < k0 {
        su_re[ca * 65usize + lane]
    } else {
        zero
    };
    let mut uai = if ca < nc && lane < k0 {
        su_im[ca * 65usize + lane]
    } else {
        zero
    };
    let mut ubr = if cb < nc && lane < k0 {
        su_re[cb * 65usize + lane]
    } else {
        zero
    };
    let mut ubi = if cb < nc && lane < k0 {
        su_im[cb * 65usize + lane]
    } else {
        zero
    };

    let mut kk = 0usize;
    while kk < k0 {
        let ukar = plane_shuffle(uar, kk as u32);
        let ukai = plane_shuffle(uai, kk as u32);
        let ukbr = plane_shuffle(ubr, kk as u32);
        let ukbi = plane_shuffle(ubi, kk as u32);
        if lane > kk && lane < k0 {
            let lr = sl_re[kk * SMALL_LU_SMEM_STRIDE + lane];
            let li = sl_im[kk * SMALL_LU_SMEM_STRIDE + lane];
            uar = fma(-lr, ukar, fma(li, ukai, uar));
            uai = fma(-lr, ukai, fma(-li, ukar, uai));
            ubr = fma(-lr, ukbr, fma(li, ukbi, ubr));
            ubi = fma(-lr, ukbi, fma(-li, ukbr, ubi));
        }
        kk += 1usize;
    }
    if ca < nc && lane < k0 {
        su_re[ca * 65usize + lane] = uar;
        su_im[ca * 65usize + lane] = uai;
    }
    if cb < nc && lane < k0 {
        su_re[cb * 65usize + lane] = ubr;
        su_im[cb * 65usize + lane] = ubi;
    }
    sync_cube();

    if jb > 32usize {
        let k2 = jb - 32usize;
        let mut c20 = warp;
        while c20 < 32usize {
            if lane < k2 {
                let g = diag_off + (32usize + lane) + c20 * nrows;
                sl_re[c20 * SMALL_LU_SMEM_STRIDE + lane] = l_re[g];
                sl_im[c20 * SMALL_LU_SMEM_STRIDE + lane] = l_im[g];
            } else {
                sl_re[c20 * SMALL_LU_SMEM_STRIDE + lane] = zero;
                sl_im[c20 * SMALL_LU_SMEM_STRIDE + lane] = zero;
            }
            c20 += 8usize;
        }
        sync_cube();

        let u_col = tx * 65usize;
        let mut acc0r = if tx < nc && ty < k2 {
            su_re[u_col + 32usize + ty]
        } else {
            zero
        };
        let mut acc0i = if tx < nc && ty < k2 {
            su_im[u_col + 32usize + ty]
        } else {
            zero
        };
        let mut acc1r = if tx < nc && ty + 16usize < k2 {
            su_re[u_col + 48usize + ty]
        } else {
            zero
        };
        let mut acc1i = if tx < nc && ty + 16usize < k2 {
            su_im[u_col + 48usize + ty]
        } else {
            zero
        };

        #[unroll]
        for p in 0..32usize {
            let ur = su_re[u_col + p];
            let ui = su_im[u_col + p];
            let l0r = sl_re[p * SMALL_LU_SMEM_STRIDE + ty];
            let l0i = sl_im[p * SMALL_LU_SMEM_STRIDE + ty];
            let l1r = sl_re[p * SMALL_LU_SMEM_STRIDE + ty + 16usize];
            let l1i = sl_im[p * SMALL_LU_SMEM_STRIDE + ty + 16usize];
            acc0r = fma(-l0r, ur, fma(l0i, ui, acc0r));
            acc0i = fma(-l0r, ui, fma(-l0i, ur, acc0i));
            acc1r = fma(-l1r, ur, fma(l1i, ui, acc1r));
            acc1i = fma(-l1r, ui, fma(-l1i, ur, acc1i));
        }
        sync_cube();

        if tx < nc {
            if ty < k2 {
                su_re[u_col + 32usize + ty] = acc0r;
                su_im[u_col + 32usize + ty] = acc0i;
            }
            if ty + 16usize < k2 {
                su_re[u_col + 48usize + ty] = acc1r;
                su_im[u_col + 48usize + ty] = acc1i;
            }
        }

        let mut c22 = warp;
        while c22 < k2 {
            if lane > c22 && lane < k2 {
                let g = diag_off + (32usize + lane) + (32usize + c22) * nrows;
                sl_re[c22 * SMALL_LU_SMEM_STRIDE + lane] = l_re[g];
                sl_im[c22 * SMALL_LU_SMEM_STRIDE + lane] = l_im[g];
            }
            c22 += 8usize;
        }
        sync_cube();

        let mut var = if ca < nc && lane < k2 {
            su_re[ca * 65usize + 32usize + lane]
        } else {
            zero
        };
        let mut vai = if ca < nc && lane < k2 {
            su_im[ca * 65usize + 32usize + lane]
        } else {
            zero
        };
        let mut vbr = if cb < nc && lane < k2 {
            su_re[cb * 65usize + 32usize + lane]
        } else {
            zero
        };
        let mut vbi = if cb < nc && lane < k2 {
            su_im[cb * 65usize + 32usize + lane]
        } else {
            zero
        };

        let mut kk2 = 0usize;
        while kk2 < k2 {
            let vkar = plane_shuffle(var, kk2 as u32);
            let vkai = plane_shuffle(vai, kk2 as u32);
            let vkbr = plane_shuffle(vbr, kk2 as u32);
            let vkbi = plane_shuffle(vbi, kk2 as u32);
            if lane > kk2 && lane < k2 {
                let lr = sl_re[kk2 * SMALL_LU_SMEM_STRIDE + lane];
                let li = sl_im[kk2 * SMALL_LU_SMEM_STRIDE + lane];
                var = fma(-lr, vkar, fma(li, vkai, var));
                vai = fma(-lr, vkai, fma(-li, vkar, vai));
                vbr = fma(-lr, vkbr, fma(li, vkbi, vbr));
                vbi = fma(-lr, vkbi, fma(-li, vkbr, vbi));
            }
            kk2 += 1usize;
        }
        if ca < nc && lane < k2 {
            su_re[ca * 65usize + 32usize + lane] = var;
            su_im[ca * 65usize + 32usize + lane] = vai;
        }
        if cb < nc && lane < k2 {
            su_re[cb * 65usize + 32usize + lane] = vbr;
            su_im[cb * 65usize + 32usize + lane] = vbi;
        }
        sync_cube();
    }

    // Coalesced store of solved U_12[j0..j0+jb, col0..col0+nc].
    let mut c_st = warp;
    while c_st < nc {
        let gbase = u_off + j0_u + (col0 + c_st) * k_s;
        if lane < jb {
            u_re[gbase + lane] = su_re[c_st * 65usize + lane];
            u_im[gbase + lane] = su_im[c_st * 65usize + lane];
        }
        if lane + 32usize < jb {
            u_re[gbase + 32usize + lane] = su_re[c_st * 65usize + 32usize + lane];
            u_im[gbase + 32usize + lane] = su_im[c_st * 65usize + 32usize + lane];
        }
        c_st += 8usize;
    }
}

/// Batched trailing GEMM for blocked `U_12` left-TRSM:
/// `U_12[j1 + r, c] -= sum_{p=j0..j1} L_11[j1 + r, p] * U_12[p, c]` (`j1 = j0 + 64`).
/// `32x32` tile (`16x16` CTA, `2x2`/thread, `BK = 16`, `16.9 KB f64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zlu_u12_gemm_step_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    u_re: &mut [F],
    u_im: &mut [F],
    snode_meta: &[u32],
    tasks: &[u32],
    num_tasks: u32,
    j0: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tasks as usize {
        terminate!();
    }
    let s = tasks[tidx * 3usize] as usize;
    let r0 = (tasks[tidx * 3usize + 1usize] as usize) * ZLU_SCHUR_TILE;
    let c0 = (tasks[tidx * 3usize + 2usize] as usize) * ZLU_SCHUR_TILE;
    let m = s * 9usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let u_off = snode_meta[m + 4usize] as usize;
    let m_off = nrows - k_s;
    let j0_u = j0 as usize;
    let j1 = j0_u + 64usize;
    let k_rem = k_s - j1;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;

    let mut sa_re = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR_SMEM_STRIDE * ZLU_SCHUR_BK));
    let mut sa_im = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR_SMEM_STRIDE * ZLU_SCHUR_BK));
    let mut sb_re = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR_SMEM_STRIDE * ZLU_SCHUR_BK));
    let mut sb_im = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR_SMEM_STRIDE * ZLU_SCHUR_BK));

    let zero = F::new(0.0_f32);
    let mut r00 = zero;
    let mut i00 = zero;
    let mut r10 = zero;
    let mut i10 = zero;
    let mut r01 = zero;
    let mut i01 = zero;
    let mut r11 = zero;
    let mut i11 = zero;

    let mut kb = 0usize;
    while kb < 64usize {
        // Coalesced load of L_11[j1 + r0..r0+32, j0 + kb + ty].
        let k_a = j0_u + kb + ty;
        let col_a = val_off + j1 + k_a * nrows;
        let s_a = ty * ZLU_SCHUR_SMEM_STRIDE + tx;
        let ar0 = r0 + tx;
        let ar1 = ar0 + 16usize;
        if ar0 < k_rem {
            sa_re[s_a] = l_re[col_a + ar0];
            sa_im[s_a] = l_im[col_a + ar0];
        } else {
            sa_re[s_a] = zero;
            sa_im[s_a] = zero;
        }
        if ar1 < k_rem {
            sa_re[s_a + 16usize] = l_re[col_a + ar1];
            sa_im[s_a + 16usize] = l_im[col_a + ar1];
        } else {
            sa_re[s_a + 16usize] = zero;
            sa_im[s_a + 16usize] = zero;
        }

        // Coalesced load of U_12[j0 + kb + tx, c0 + ty / ty+16] along rows (tx).
        let k_b = j0_u + kb + tx;
        let s_b = tx * ZLU_SCHUR_SMEM_STRIDE + ty;
        let bc0 = c0 + ty;
        let bc1 = bc0 + 16usize;
        if bc0 < m_off {
            let g0 = u_off + k_b + bc0 * k_s;
            sb_re[s_b] = u_re[g0];
            sb_im[s_b] = u_im[g0];
        } else {
            sb_re[s_b] = zero;
            sb_im[s_b] = zero;
        }
        if bc1 < m_off {
            let g1 = u_off + k_b + bc1 * k_s;
            sb_re[s_b + 16usize] = u_re[g1];
            sb_im[s_b + 16usize] = u_im[g1];
        } else {
            sb_re[s_b + 16usize] = zero;
            sb_im[s_b + 16usize] = zero;
        }
        sync_cube();

        #[unroll]
        for kk in 0..ZLU_SCHUR_BK {
            let k_off = kk * ZLU_SCHUR_SMEM_STRIDE;
            let a0r = sa_re[k_off + tx];
            let a0i = sa_im[k_off + tx];
            let a1r = sa_re[k_off + tx + 16usize];
            let a1i = sa_im[k_off + tx + 16usize];
            let b0r = sb_re[k_off + ty];
            let b0i = sb_im[k_off + ty];
            let b1r = sb_re[k_off + ty + 16usize];
            let b1i = sb_im[k_off + ty + 16usize];

            r00 = fma(a0r, b0r, fma(-a0i, b0i, r00));
            i00 = fma(a0r, b0i, fma(a0i, b0r, i00));
            r10 = fma(a1r, b0r, fma(-a1i, b0i, r10));
            i10 = fma(a1r, b0i, fma(a1i, b0r, i10));
            r01 = fma(a0r, b1r, fma(-a0i, b1i, r01));
            i01 = fma(a0r, b1i, fma(a0i, b1r, i01));
            r11 = fma(a1r, b1r, fma(-a1i, b1i, r11));
            i11 = fma(a1r, b1i, fma(a1i, b1r, i11));
        }
        sync_cube();
        kb += ZLU_SCHUR_BK;
    }

    let gr0 = r0 + tx;
    let gr1 = gr0 + 16usize;
    let gc0 = c0 + ty;
    let gc1 = gc0 + 16usize;

    if gc0 < m_off {
        let cbase = u_off + j1 + gc0 * k_s;
        if gr0 < k_rem {
            let d = cbase + gr0;
            u_re[d] -= r00;
            u_im[d] -= i00;
        }
        if gr1 < k_rem {
            let d = cbase + gr1;
            u_re[d] -= r10;
            u_im[d] -= i10;
        }
    }
    if gc1 < m_off {
        let cbase = u_off + j1 + gc1 * k_s;
        if gr0 < k_rem {
            let d = cbase + gr0;
            u_re[d] -= r01;
            u_im[d] -= i01;
        }
        if gr1 < k_rem {
            let d = cbase + gr1;
            u_re[d] -= r11;
            u_im[d] -= i11;
        }
    }
}

/// Batched tiled `L_21 = F_21 U_11^{-1}` for small and medium supernodes (`k_s <= 64`).
/// Each `64`-thread CTA processes `64` coalesced rows of `L_21` using 2x2 blocked `32x33` SMEM
/// (`17.6 KB f64 / 8.8 KB f32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_trsm_l21_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let s = tiles[tidx * 2usize] as usize;
    let row0 = tiles[tidx * 2usize + 1usize] as usize;
    let m = s * 9usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let m_off = nrows - k_s;

    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let r = row0 + tid;
    let valid_row = r < m_off;
    let row_g = val_off + k_s + r;

    let mut s_re = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K * SMALL_LU_SMEM_STRIDE));
    let mut s_im = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K * SMALL_LU_SMEM_STRIDE));
    let mut inv_re = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K));
    let mut inv_im = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K));

    let k0 = if k_s < 32usize { k_s } else { 32usize };
    // Load upper triangle U_00 (k0 x k0) + diagonal inverses.
    let mut idx = tid;
    let k0_sq = k0 * k0;
    while idx < k0_sq {
        let rr = idx % k0;
        let cc = idx / k0;
        if rr <= cc {
            let g = val_off + rr + cc * nrows;
            let ur = l_re[g];
            let ui = l_im[g];
            if rr == cc {
                let mag = F::abs(ur) + F::abs(ui);
                if mag == F::new(0.0_f32) {
                    inv_re[cc] = F::new(1.0_f32);
                    inv_im[cc] = F::new(0.0_f32);
                } else {
                    inv_re[cc] = zinv_re::<F>(ur, ui);
                    inv_im[cc] = zinv_im::<F>(ur, ui);
                }
            } else {
                s_re[rr + cc * SMALL_LU_SMEM_STRIDE] = ur;
                s_im[rr + cc * SMALL_LU_SMEM_STRIDE] = ui;
            }
        }
        idx += stride;
    }
    sync_cube();

    if valid_row {
        let mut c = 0usize;
        while c < k0 {
            let mut sum_r = l_re[row_g + c * nrows];
            let mut sum_i = l_im[row_g + c * nrows];
            let mut p = 0usize;
            while p < c {
                let xr = l_re[row_g + p * nrows];
                let xi = l_im[row_g + p * nrows];
                let ur = s_re[p + c * SMALL_LU_SMEM_STRIDE];
                let ui = s_im[p + c * SMALL_LU_SMEM_STRIDE];
                sum_r -= xr * ur - xi * ui;
                sum_i -= xr * ui + xi * ur;
                p += 1usize;
            }
            let ir = inv_re[c];
            let ii = inv_im[c];
            l_re[row_g + c * nrows] = sum_r * ir - sum_i * ii;
            l_im[row_g + c * nrows] = sum_r * ii + sum_i * ir;
            c += 1usize;
        }
    }

    if k_s > 32usize {
        let k2 = k_s - 32usize;
        sync_cube();
        // Load U_02 (32 x k2) into SMEM.
        let mut idx2 = tid;
        let tot02 = 32usize * k2;
        while idx2 < tot02 {
            let rr = idx2 % 32usize;
            let dc = idx2 / 32usize;
            let g = val_off + rr + (32usize + dc) * nrows;
            s_re[rr + dc * SMALL_LU_SMEM_STRIDE] = l_re[g];
            s_im[rr + dc * SMALL_LU_SMEM_STRIDE] = l_im[g];
            idx2 += stride;
        }
        sync_cube();

        if valid_row {
            let mut dc = 0usize;
            while dc < k2 {
                let mut sum_r = l_re[row_g + (32usize + dc) * nrows];
                let mut sum_i = l_im[row_g + (32usize + dc) * nrows];
                let mut p = 0usize;
                while p < 32usize {
                    let xr = l_re[row_g + p * nrows];
                    let xi = l_im[row_g + p * nrows];
                    let ur = s_re[p + dc * SMALL_LU_SMEM_STRIDE];
                    let ui = s_im[p + dc * SMALL_LU_SMEM_STRIDE];
                    sum_r -= xr * ur - xi * ui;
                    sum_i -= xr * ui + xi * ur;
                    p += 1usize;
                }
                l_re[row_g + (32usize + dc) * nrows] = sum_r;
                l_im[row_g + (32usize + dc) * nrows] = sum_i;
                dc += 1usize;
            }
        }
        sync_cube();

        // Load U_22 (k2 x k2 upper triangle) + diagonal inverses into SMEM.
        let mut idx3 = tid;
        let k2_sq = k2 * k2;
        while idx3 < k2_sq {
            let dr = idx3 % k2;
            let dc = idx3 / k2;
            if dr <= dc {
                let g = val_off + (32usize + dr) + (32usize + dc) * nrows;
                let ur = l_re[g];
                let ui = l_im[g];
                if dr == dc {
                    let mag = F::abs(ur) + F::abs(ui);
                    if mag == F::new(0.0_f32) {
                        inv_re[dc] = F::new(1.0_f32);
                        inv_im[dc] = F::new(0.0_f32);
                    } else {
                        inv_re[dc] = zinv_re::<F>(ur, ui);
                        inv_im[dc] = zinv_im::<F>(ur, ui);
                    }
                } else {
                    s_re[dr + dc * SMALL_LU_SMEM_STRIDE] = ur;
                    s_im[dr + dc * SMALL_LU_SMEM_STRIDE] = ui;
                }
            }
            idx3 += stride;
        }
        sync_cube();

        if valid_row {
            let mut dc = 0usize;
            while dc < k2 {
                let mut sum_r = l_re[row_g + (32usize + dc) * nrows];
                let mut sum_i = l_im[row_g + (32usize + dc) * nrows];
                let mut p = 0usize;
                while p < dc {
                    let xr = l_re[row_g + (32usize + p) * nrows];
                    let xi = l_im[row_g + (32usize + p) * nrows];
                    let ur = s_re[p + dc * SMALL_LU_SMEM_STRIDE];
                    let ui = s_im[p + dc * SMALL_LU_SMEM_STRIDE];
                    sum_r -= xr * ur - xi * ui;
                    sum_i -= xr * ui + xi * ur;
                    p += 1usize;
                }
                let ir = inv_re[dc];
                let ii = inv_im[dc];
                l_re[row_g + (32usize + dc) * nrows] = sum_r * ir - sum_i * ii;
                l_im[row_g + (32usize + dc) * nrows] = sum_r * ii + sum_i * ir;
                dc += 1usize;
            }
        }
    }
}

/// Zero-barrier warp-shuffle right upper TRSM `X = F * U^{-1}` for any `1 <= jb <= 64`
/// (`16` coalesced rows per `32x8` CTA, `12.7 KB f32 / 25.3 KB f64` SMEM).
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn zlu_trsm_l21_warp_impl<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    diag_off: usize,
    row_base: usize,
    nrows: usize,
    nr: usize,
    jb: usize,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32usize + lane;
    let tx = tid & 15usize;
    let ty = tid >> 4usize;

    let mut su_re = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K * SMALL_LU_SMEM_STRIDE));
    let mut su_im = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K * SMALL_LU_SMEM_STRIDE));
    let mut sx_re = Shared::<[F]>::new_slice(comptime!(16usize * SMALL_LU_SMEM_STRIDE));
    let mut sx_im = Shared::<[F]>::new_slice(comptime!(16usize * SMALL_LU_SMEM_STRIDE));

    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    // Phase A: Solve X[:, 0..k0] = F[:, 0..k0] * U_00^{-1} (k0 = min(jb, 32)).
    let k0 = if jb < 32usize { jb } else { 32usize };
    if tx < nr {
        if ty < k0 {
            let g0 = row_base + tx + ty * nrows;
            sx_re[tx * SMALL_LU_SMEM_STRIDE + ty] = l_re[g0];
            sx_im[tx * SMALL_LU_SMEM_STRIDE + ty] = l_im[g0];
        }
        if ty + 16usize < k0 {
            let g1 = row_base + tx + (ty + 16usize) * nrows;
            sx_re[tx * SMALL_LU_SMEM_STRIDE + ty + 16usize] = l_re[g1];
            sx_im[tx * SMALL_LU_SMEM_STRIDE + ty + 16usize] = l_im[g1];
        }
    }
    let mut cc = warp;
    while cc < k0 {
        if lane <= cc {
            let g = diag_off + lane + cc * nrows;
            let ur = l_re[g];
            let ui = l_im[g];
            if lane == cc {
                let mag = F::abs(ur) + F::abs(ui);
                if mag == zero {
                    su_re[cc * SMALL_LU_SMEM_STRIDE + cc] = one;
                    su_im[cc * SMALL_LU_SMEM_STRIDE + cc] = zero;
                } else {
                    su_re[cc * SMALL_LU_SMEM_STRIDE + cc] = zinv_re::<F>(ur, ui);
                    su_im[cc * SMALL_LU_SMEM_STRIDE + cc] = zinv_im::<F>(ur, ui);
                }
            } else {
                su_re[lane * SMALL_LU_SMEM_STRIDE + cc] = ur;
                su_im[lane * SMALL_LU_SMEM_STRIDE + cc] = ui;
            }
        }
        cc += 8usize;
    }
    sync_cube();

    let ra = warp;
    let rb = warp + 8usize;
    let mut xar = if ra < nr && lane < k0 {
        sx_re[ra * SMALL_LU_SMEM_STRIDE + lane]
    } else {
        zero
    };
    let mut xai = if ra < nr && lane < k0 {
        sx_im[ra * SMALL_LU_SMEM_STRIDE + lane]
    } else {
        zero
    };
    let mut xbr = if rb < nr && lane < k0 {
        sx_re[rb * SMALL_LU_SMEM_STRIDE + lane]
    } else {
        zero
    };
    let mut xbi = if rb < nr && lane < k0 {
        sx_im[rb * SMALL_LU_SMEM_STRIDE + lane]
    } else {
        zero
    };

    let mut kk = 0usize;
    while kk < k0 {
        if lane == kk {
            let ir = su_re[kk * SMALL_LU_SMEM_STRIDE + kk];
            let ii = su_im[kk * SMALL_LU_SMEM_STRIDE + kk];
            let nar = xar * ir - xai * ii;
            let nai = xar * ii + xai * ir;
            xar = nar;
            xai = nai;
            let nbr = xbr * ir - xbi * ii;
            let nbi = xbr * ii + xbi * ir;
            xbr = nbr;
            xbi = nbi;
        }
        let xkar = plane_shuffle(xar, kk as u32);
        let xkai = plane_shuffle(xai, kk as u32);
        let xkbr = plane_shuffle(xbr, kk as u32);
        let xkbi = plane_shuffle(xbi, kk as u32);
        if lane > kk && lane < k0 {
            let ur = su_re[kk * SMALL_LU_SMEM_STRIDE + lane];
            let ui = su_im[kk * SMALL_LU_SMEM_STRIDE + lane];
            xar = fma(-xkar, ur, fma(xkai, ui, xar));
            xai = fma(-xkar, ui, fma(-xkai, ur, xai));
            xbr = fma(-xkbr, ur, fma(xkbi, ui, xbr));
            xbi = fma(-xkbr, ui, fma(-xkbi, ur, xbi));
        }
        kk += 1usize;
    }
    if ra < nr && lane < k0 {
        sx_re[ra * SMALL_LU_SMEM_STRIDE + lane] = xar;
        sx_im[ra * SMALL_LU_SMEM_STRIDE + lane] = xai;
    }
    if rb < nr && lane < k0 {
        sx_re[rb * SMALL_LU_SMEM_STRIDE + lane] = xbr;
        sx_im[rb * SMALL_LU_SMEM_STRIDE + lane] = xbi;
    }
    sync_cube();

    if tx < nr {
        if ty < k0 {
            let g0 = row_base + tx + ty * nrows;
            l_re[g0] = sx_re[tx * SMALL_LU_SMEM_STRIDE + ty];
            l_im[g0] = sx_im[tx * SMALL_LU_SMEM_STRIDE + ty];
        }
        if ty + 16usize < k0 {
            let g1 = row_base + tx + (ty + 16usize) * nrows;
            l_re[g1] = sx_re[tx * SMALL_LU_SMEM_STRIDE + ty + 16usize];
            l_im[g1] = sx_im[tx * SMALL_LU_SMEM_STRIDE + ty + 16usize];
        }
    }

    if jb > 32usize {
        let k2 = jb - 32usize;
        let mut acc0r = if tx < nr && ty < k2 {
            l_re[row_base + tx + (32usize + ty) * nrows]
        } else {
            zero
        };
        let mut acc0i = if tx < nr && ty < k2 {
            l_im[row_base + tx + (32usize + ty) * nrows]
        } else {
            zero
        };
        let mut acc1r = if tx < nr && ty + 16usize < k2 {
            l_re[row_base + tx + (48usize + ty) * nrows]
        } else {
            zero
        };
        let mut acc1i = if tx < nr && ty + 16usize < k2 {
            l_im[row_base + tx + (48usize + ty) * nrows]
        } else {
            zero
        };

        let mut dc02 = warp;
        while dc02 < 32usize {
            if dc02 < k2 {
                let g = diag_off + lane + (32usize + dc02) * nrows;
                su_re[lane * SMALL_LU_SMEM_STRIDE + dc02] = l_re[g];
                su_im[lane * SMALL_LU_SMEM_STRIDE + dc02] = l_im[g];
            } else {
                su_re[lane * SMALL_LU_SMEM_STRIDE + dc02] = zero;
                su_im[lane * SMALL_LU_SMEM_STRIDE + dc02] = zero;
            }
            dc02 += 8usize;
        }
        sync_cube();

        let x_row = tx * SMALL_LU_SMEM_STRIDE;
        #[unroll]
        for p in 0..32usize {
            let xr = sx_re[x_row + p];
            let xi = sx_im[x_row + p];
            let u0r = su_re[p * SMALL_LU_SMEM_STRIDE + ty];
            let u0i = su_im[p * SMALL_LU_SMEM_STRIDE + ty];
            let u1r = su_re[p * SMALL_LU_SMEM_STRIDE + ty + 16usize];
            let u1i = su_im[p * SMALL_LU_SMEM_STRIDE + ty + 16usize];
            acc0r = fma(-xr, u0r, fma(xi, u0i, acc0r));
            acc0i = fma(-xr, u0i, fma(-xi, u0r, acc0i));
            acc1r = fma(-xr, u1r, fma(xi, u1i, acc1r));
            acc1i = fma(-xr, u1i, fma(-xi, u1r, acc1i));
        }
        sync_cube();

        if tx < nr {
            if ty < k2 {
                sx_re[x_row + ty] = acc0r;
                sx_im[x_row + ty] = acc0i;
            }
            if ty + 16usize < k2 {
                sx_re[x_row + ty + 16usize] = acc1r;
                sx_im[x_row + ty + 16usize] = acc1i;
            }
        }
        let mut dc2 = warp;
        while dc2 < k2 {
            if lane <= dc2 {
                let g = diag_off + (32usize + lane) + (32usize + dc2) * nrows;
                let ur = l_re[g];
                let ui = l_im[g];
                if lane == dc2 {
                    let mag = F::abs(ur) + F::abs(ui);
                    if mag == zero {
                        su_re[dc2 * SMALL_LU_SMEM_STRIDE + dc2] = one;
                        su_im[dc2 * SMALL_LU_SMEM_STRIDE + dc2] = zero;
                    } else {
                        su_re[dc2 * SMALL_LU_SMEM_STRIDE + dc2] = zinv_re::<F>(ur, ui);
                        su_im[dc2 * SMALL_LU_SMEM_STRIDE + dc2] = zinv_im::<F>(ur, ui);
                    }
                } else {
                    su_re[lane * SMALL_LU_SMEM_STRIDE + dc2] = ur;
                    su_im[lane * SMALL_LU_SMEM_STRIDE + dc2] = ui;
                }
            }
            dc2 += 8usize;
        }
        sync_cube();

        let mut yar = if ra < nr && lane < k2 {
            sx_re[ra * SMALL_LU_SMEM_STRIDE + lane]
        } else {
            zero
        };
        let mut yai = if ra < nr && lane < k2 {
            sx_im[ra * SMALL_LU_SMEM_STRIDE + lane]
        } else {
            zero
        };
        let mut ybr = if rb < nr && lane < k2 {
            sx_re[rb * SMALL_LU_SMEM_STRIDE + lane]
        } else {
            zero
        };
        let mut ybi = if rb < nr && lane < k2 {
            sx_im[rb * SMALL_LU_SMEM_STRIDE + lane]
        } else {
            zero
        };

        let mut kk2 = 0usize;
        while kk2 < k2 {
            if lane == kk2 {
                let ir = su_re[kk2 * SMALL_LU_SMEM_STRIDE + kk2];
                let ii = su_im[kk2 * SMALL_LU_SMEM_STRIDE + kk2];
                let nar = yar * ir - yai * ii;
                let nai = yar * ii + yai * ir;
                yar = nar;
                yai = nai;
                let nbr = ybr * ir - ybi * ii;
                let nbi = ybr * ii + ybi * ir;
                ybr = nbr;
                ybi = nbi;
            }
            let ykar = plane_shuffle(yar, kk2 as u32);
            let ykai = plane_shuffle(yai, kk2 as u32);
            let ykbr = plane_shuffle(ybr, kk2 as u32);
            let ykbi = plane_shuffle(ybi, kk2 as u32);
            if lane > kk2 && lane < k2 {
                let ur = su_re[kk2 * SMALL_LU_SMEM_STRIDE + lane];
                let ui = su_im[kk2 * SMALL_LU_SMEM_STRIDE + lane];
                yar = fma(-ykar, ur, fma(ykai, ui, yar));
                yai = fma(-ykar, ui, fma(-ykai, ur, yai));
                ybr = fma(-ykbr, ur, fma(ykbi, ui, ybr));
                ybi = fma(-ykbr, ui, fma(-ykbi, ur, ybi));
            }
            kk2 += 1usize;
        }
        if ra < nr && lane < k2 {
            sx_re[ra * SMALL_LU_SMEM_STRIDE + lane] = yar;
            sx_im[ra * SMALL_LU_SMEM_STRIDE + lane] = yai;
        }
        if rb < nr && lane < k2 {
            sx_re[rb * SMALL_LU_SMEM_STRIDE + lane] = ybr;
            sx_im[rb * SMALL_LU_SMEM_STRIDE + lane] = ybi;
        }
        sync_cube();

        if tx < nr {
            if ty < k2 {
                let g0 = row_base + tx + (32usize + ty) * nrows;
                l_re[g0] = sx_re[x_row + ty];
                l_im[g0] = sx_im[x_row + ty];
            }
            if ty + 16usize < k2 {
                let g1 = row_base + tx + (48usize + ty) * nrows;
                l_re[g1] = sx_re[x_row + ty + 16usize];
                l_im[g1] = sx_im[x_row + ty + 16usize];
            }
        }
    }
}

/// Batched zero-barrier warp-shuffle right upper TRSM `L_21 = F_21 * U_11^{-1}` for `k_s <= 64`
/// (`16` coalesced rows per `32x8` CTA, `12.7 KB f32 / 25.3 KB f64` SMEM).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_trsm_l21_warp_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let s = tiles[tidx * 2usize] as usize;
    let row0 = tiles[tidx * 2usize + 1usize] as usize;
    let m = s * 9usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let m_off = nrows - k_s;

    let mut nr = m_off - row0;
    if nr > 16usize {
        nr = 16usize;
    }
    let row_base = val_off + k_s + row0;

    zlu_trsm_l21_warp_impl::<F>(l_re, l_im, val_off, row_base, nrows, nr, k_s);
}

/// Batched zero-barrier warp-shuffle right upper TRSM step
/// `L_21[:, j0..j1] = L_21[:, j0..j1] * U_11[j0..j1, j0..j1]^{-1}` (`jb = min(k_s - j0, 64)`)
/// for level-batched large LU supernodes (`16` rows per `32x8` CTA).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_trsm_l21_step_warp_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    j0: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let s = tiles[tidx * 2usize] as usize;
    let row0 = tiles[tidx * 2usize + 1usize] as usize;
    let m = s * 9usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let m_off = nrows - k_s;

    let j0_u = j0 as usize;
    let rem = k_s - j0_u;
    let jb = if rem < 64usize { rem } else { 64usize };
    let mut nr = m_off - row0;
    if nr > 16usize {
        nr = 16usize;
    }
    let diag_off = val_off + j0_u + j0_u * nrows;
    let row_base = val_off + k_s + row0 + j0_u * nrows;

    zlu_trsm_l21_warp_impl::<F>(l_re, l_im, diag_off, row_base, nrows, nr, jb);
}

/// Batched trailing GEMM for blocked `L_21` right-TRSM:
/// `L_21[r, j1 + c] -= sum_{p=j0..j1} L_21[r, p] * U_11[p, j1 + c]` (`j1 = j0 + 64`).
/// `32x32` tile (`16x16` CTA, `2x2`/thread, `BK = 16`, `16.9 KB f64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zlu_l21_gemm_step_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    snode_meta: &[u32],
    tasks: &[u32],
    num_tasks: u32,
    j0: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tasks as usize {
        terminate!();
    }
    let s = tasks[tidx * 3usize] as usize;
    let r0 = (tasks[tidx * 3usize + 1usize] as usize) * ZLU_SCHUR_TILE;
    let c0 = (tasks[tidx * 3usize + 2usize] as usize) * ZLU_SCHUR_TILE;
    let m = s * 9usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let m_off = nrows - k_s;
    let j0_u = j0 as usize;
    let j1 = j0_u + 64usize;
    let k_rem = k_s - j1;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;

    let mut sa_re = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR_SMEM_STRIDE * ZLU_SCHUR_BK));
    let mut sa_im = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR_SMEM_STRIDE * ZLU_SCHUR_BK));
    let mut sb_re = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR_SMEM_STRIDE * ZLU_SCHUR_BK));
    let mut sb_im = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR_SMEM_STRIDE * ZLU_SCHUR_BK));

    let zero = F::new(0.0_f32);
    let mut r00 = zero;
    let mut i00 = zero;
    let mut r10 = zero;
    let mut i10 = zero;
    let mut r01 = zero;
    let mut i01 = zero;
    let mut r11 = zero;
    let mut i11 = zero;

    let mut kb = 0usize;
    while kb < 64usize {
        // Coalesced load of L_21[r0..r0+32, j0 + kb + ty].
        let k_a = j0_u + kb + ty;
        let col_a = val_off + k_s + k_a * nrows;
        let s_a = ty * ZLU_SCHUR_SMEM_STRIDE + tx;
        let ar0 = r0 + tx;
        let ar1 = ar0 + 16usize;
        if ar0 < m_off {
            sa_re[s_a] = l_re[col_a + ar0];
            sa_im[s_a] = l_im[col_a + ar0];
        } else {
            sa_re[s_a] = zero;
            sa_im[s_a] = zero;
        }
        if ar1 < m_off {
            sa_re[s_a + 16usize] = l_re[col_a + ar1];
            sa_im[s_a + 16usize] = l_im[col_a + ar1];
        } else {
            sa_re[s_a + 16usize] = zero;
            sa_im[s_a + 16usize] = zero;
        }

        // Coalesced load of U_11[j0 + kb + tx, j1 + c0 + ty / ty+16] along rows (tx).
        let k_b = j0_u + kb + tx;
        let s_b = tx * ZLU_SCHUR_SMEM_STRIDE + ty;
        let bc0 = c0 + ty;
        let bc1 = bc0 + 16usize;
        if bc0 < k_rem {
            let g0 = val_off + k_b + (j1 + bc0) * nrows;
            sb_re[s_b] = l_re[g0];
            sb_im[s_b] = l_im[g0];
        } else {
            sb_re[s_b] = zero;
            sb_im[s_b] = zero;
        }
        if bc1 < k_rem {
            let g1 = val_off + k_b + (j1 + bc1) * nrows;
            sb_re[s_b + 16usize] = l_re[g1];
            sb_im[s_b + 16usize] = l_im[g1];
        } else {
            sb_re[s_b + 16usize] = zero;
            sb_im[s_b + 16usize] = zero;
        }
        sync_cube();

        #[unroll]
        for kk in 0..ZLU_SCHUR_BK {
            let k_off = kk * ZLU_SCHUR_SMEM_STRIDE;
            let a0r = sa_re[k_off + tx];
            let a0i = sa_im[k_off + tx];
            let a1r = sa_re[k_off + tx + 16usize];
            let a1i = sa_im[k_off + tx + 16usize];
            let b0r = sb_re[k_off + ty];
            let b0i = sb_im[k_off + ty];
            let b1r = sb_re[k_off + ty + 16usize];
            let b1i = sb_im[k_off + ty + 16usize];

            r00 = fma(a0r, b0r, fma(-a0i, b0i, r00));
            i00 = fma(a0r, b0i, fma(a0i, b0r, i00));
            r10 = fma(a1r, b0r, fma(-a1i, b0i, r10));
            i10 = fma(a1r, b0i, fma(a1i, b0r, i10));
            r01 = fma(a0r, b1r, fma(-a0i, b1i, r01));
            i01 = fma(a0r, b1i, fma(a0i, b1r, i01));
            r11 = fma(a1r, b1r, fma(-a1i, b1i, r11));
            i11 = fma(a1r, b1i, fma(a1i, b1r, i11));
        }
        sync_cube();
        kb += ZLU_SCHUR_BK;
    }

    let gr0 = r0 + tx;
    let gr1 = gr0 + 16usize;
    let gc0 = c0 + ty;
    let gc1 = gc0 + 16usize;

    if gc0 < k_rem {
        let cbase = val_off + k_s + (j1 + gc0) * nrows;
        if gr0 < m_off {
            let d = cbase + gr0;
            l_re[d] -= r00;
            l_im[d] -= i00;
        }
        if gr1 < m_off {
            let d = cbase + gr1;
            l_re[d] -= r10;
            l_im[d] -= i10;
        }
    }
    if gc1 < k_rem {
        let cbase = val_off + k_s + (j1 + gc1) * nrows;
        if gr0 < m_off {
            let d = cbase + gr0;
            l_re[d] -= r01;
            l_im[d] -= i01;
        }
        if gr1 < m_off {
            let d = cbase + gr1;
            l_re[d] -= r11;
            l_im[d] -= i11;
        }
    }
}

/// Batched register-resident tall-skinny LU panel step (`A_11[j0..k_s, j0..j0+jb]`) for
/// level-batched large LU supernodes (`CubeDim::new_1d(num_warps * 32)`). Delegates to
/// [`zgetf2_reg_panel_impl`].
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_panel_step_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    pivots: &mut [i32],
    info: &mut [u32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    j0: u32,
    jb_u32: u32,
    #[comptime] num_warps: usize,
    #[comptime] max_jb: usize,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let j0_u = j0 as usize;
    let m_rem = k_s - j0_u;

    zgetf2_reg_panel_impl::<F>(
        l_re,
        l_im,
        pivots,
        info,
        val_off + j0_u + j0_u * nrows,
        nrows,
        col_start,
        m_rem,
        jb_u32 as usize,
        j0_u,
        col_start,
        num_warps,
        max_jb,
    );
}

/// Batched 2-barrier SMEM tall-skinny LU panel step (`A_11[j0..k_s, j0..j0+jb]`) for
/// level-batched large LU supernodes (`CubeDim::new_1d(num_warps * 32)`). Delegates to
/// [`zgetf2_smem_panel_impl`].
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_smem_panel_step_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    pivots: &mut [i32],
    info: &mut [u32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    j0: u32,
    jb_u32: u32,
    #[comptime] max_m: usize,
    #[comptime] max_jb: usize,
    #[comptime] num_warps: usize,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let j0_u = j0 as usize;
    let m_rem = k_s - j0_u;

    zgetf2_smem_panel_impl::<F>(
        l_re,
        l_im,
        pivots,
        info,
        val_off + j0_u + j0_u * nrows,
        nrows,
        col_start,
        m_rem,
        jb_u32 as usize,
        j0_u,
        col_start,
        max_m,
        max_jb,
        num_warps,
    );
}

/// Batched all-in-SMEM square trailing corner LU finish (`A_11[j0..k_s, j0..k_s]`,
/// `k_s - j0 <= max_dim`) for level-batched large LU supernodes. Delegates to [`zgetrf_smem_impl`].
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_corner_step_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    pivots: &mut [i32],
    info: &mut [u32],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    j0: u32,
    #[comptime] max_dim: usize,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let s = snode_ids[bidx] as usize;
    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let j0_u = j0 as usize;
    let rem = k_s - j0_u;

    zgetrf_smem_impl::<F>(
        l_re,
        l_im,
        pivots,
        info,
        val_off + j0_u + j0_u * nrows,
        nrows,
        col_start,
        rem,
        rem,
        j0_u,
        col_start,
        max_dim,
    );
}

/// Batched fused right-panel row swaps + zero-barrier warp-shuffle unit-lower TRSM
/// `A_11[j0..j1, j1..k_s] = L_panel^{-1} * P_panel * A_11[j0..k_s, j1..k_s]` (`jb <= 32`,
/// `16` columns per `32x8` CTA, `25.3 KB f64 / 12.7 KB f32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zlu_panel_swap_trsm_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    pivots: &[i32],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    j0: u32,
    jb_u32: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let s = tiles[tidx * 2usize] as usize;
    let col0 = tiles[tidx * 2usize + 1usize] as usize;
    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let j0_u = j0 as usize;
    let jb = jb_u32 as usize;
    let j1 = j0_u + jb;
    let n_rem = k_s - j1;

    let mut nc = n_rem - col0;
    if nc > 16usize {
        nc = 16usize;
    }

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32usize + lane;

    let mut sl_re = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K * SMALL_LU_SMEM_STRIDE));
    let mut sl_im = Shared::<[F]>::new_slice(comptime!(SMALL_LU_FACTOR_K * SMALL_LU_SMEM_STRIDE));
    let mut su_re = Shared::<[F]>::new_slice(comptime!(16usize * SMALL_LU_SMEM_STRIDE));
    let mut su_im = Shared::<[F]>::new_slice(comptime!(16usize * SMALL_LU_SMEM_STRIDE));
    let mut spiv = Shared::<[u32]>::new_slice(comptime!(SMALL_LU_FACTOR_K));

    if tid < jb {
        spiv[tid] = pivots[col_start + j0_u + tid] as u32;
    }
    let diag_off = val_off + j0_u + j0_u * nrows;
    let mut c0 = warp;
    while c0 < jb {
        if lane > c0 && lane < jb {
            let g = diag_off + lane + c0 * nrows;
            sl_re[c0 * SMALL_LU_SMEM_STRIDE + lane] = l_re[g];
            sl_im[c0 * SMALL_LU_SMEM_STRIDE + lane] = l_im[g];
        }
        c0 += 8usize;
    }
    sync_cube();

    // 1. Apply row swaps j0..j1 across nc trailing columns in parallel.
    if tid < nc {
        let c_base = val_off + (j1 + col0 + tid) * nrows;
        let mut step = 0usize;
        while step < jb {
            let p = spiv[step] as usize;
            let row_k = j0_u + step;
            if p != row_k {
                let g0 = c_base + row_k;
                let g1 = c_base + p;
                let tr = l_re[g0];
                let ti = l_im[g0];
                l_re[g0] = l_re[g1];
                l_im[g0] = l_im[g1];
                l_re[g1] = tr;
                l_im[g1] = ti;
            }
            step += 1usize;
        }
    }
    sync_cube();

    // 2. Coalesced load of U_panel[0..jb, 0..nc] into SMEM.
    let mut c_ld = warp;
    while c_ld < nc {
        if lane < jb {
            let g = val_off + (j0_u + lane) + (j1 + col0 + c_ld) * nrows;
            su_re[c_ld * SMALL_LU_SMEM_STRIDE + lane] = l_re[g];
            su_im[c_ld * SMALL_LU_SMEM_STRIDE + lane] = l_im[g];
        }
        c_ld += 8usize;
    }
    sync_cube();

    // 3. Zero-barrier warp-shuffle unit-lower TRSM (jb <= 32).
    let zero = F::new(0.0_f32);
    let ca = warp;
    let cb = warp + 8usize;
    let mut uar = if ca < nc && lane < jb {
        su_re[ca * SMALL_LU_SMEM_STRIDE + lane]
    } else {
        zero
    };
    let mut uai = if ca < nc && lane < jb {
        su_im[ca * SMALL_LU_SMEM_STRIDE + lane]
    } else {
        zero
    };
    let mut ubr = if cb < nc && lane < jb {
        su_re[cb * SMALL_LU_SMEM_STRIDE + lane]
    } else {
        zero
    };
    let mut ubi = if cb < nc && lane < jb {
        su_im[cb * SMALL_LU_SMEM_STRIDE + lane]
    } else {
        zero
    };

    let mut kk = 0usize;
    while kk < jb {
        let ukar = plane_shuffle(uar, kk as u32);
        let ukai = plane_shuffle(uai, kk as u32);
        let ukbr = plane_shuffle(ubr, kk as u32);
        let ukbi = plane_shuffle(ubi, kk as u32);
        if lane > kk && lane < jb {
            let lr = sl_re[kk * SMALL_LU_SMEM_STRIDE + lane];
            let li = sl_im[kk * SMALL_LU_SMEM_STRIDE + lane];
            uar = fma(-lr, ukar, fma(li, ukai, uar));
            uai = fma(-lr, ukai, fma(-li, ukar, uai));
            ubr = fma(-lr, ukbr, fma(li, ukbi, ubr));
            ubi = fma(-lr, ukbi, fma(-li, ukbr, ubi));
        }
        kk += 1usize;
    }
    if ca < nc && lane < jb {
        let g = val_off + (j0_u + lane) + (j1 + col0 + ca) * nrows;
        l_re[g] = uar;
        l_im[g] = uai;
    }
    if cb < nc && lane < jb {
        let g = val_off + (j0_u + lane) + (j1 + col0 + cb) * nrows;
        l_re[g] = ubr;
        l_im[g] = ubi;
    }
}

/// Batched trailing GEMM for level-batched `A_11` LU factorization:
/// `A_11[j1 + r, j1 + c] -= sum_{p=0..jb} A_11[j1 + r, j0 + p] * A_11[j0 + p, j1 + c]`.
/// `32x32` tile (`16x16` CTA, `2x2`/thread, `BK = 8`, `8.4 KB f64 / 4.2 KB f32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zlu_trail_gemm_step_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    snode_meta: &[u32],
    tasks: &[u32],
    num_tasks: u32,
    j0: u32,
    jb_u32: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tasks as usize {
        terminate!();
    }
    let s = tasks[tidx * 3usize] as usize;
    let r0 = (tasks[tidx * 3usize + 1usize] as usize) * ZLU_SCHUR_TILE;
    let c0 = (tasks[tidx * 3usize + 2usize] as usize) * ZLU_SCHUR_TILE;
    let m = s * 9usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let j0_u = j0 as usize;
    let jb = jb_u32 as usize;
    let j1 = j0_u + jb;
    let m_rem = k_s - j1;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16usize + tx;
    let ld_ra = tid & 31usize;
    let ld_ka = tid >> 5usize;
    let ld_kb = tid & 7usize;
    let ld_cb = tid >> 3usize;

    let mut sa_re = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR_SMEM_STRIDE * 8usize));
    let mut sa_im = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR_SMEM_STRIDE * 8usize));
    let mut sb_re = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR_SMEM_STRIDE * 8usize));
    let mut sb_im = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR_SMEM_STRIDE * 8usize));

    let zero = F::new(0.0_f32);
    let mut r00 = zero;
    let mut i00 = zero;
    let mut r10 = zero;
    let mut i10 = zero;
    let mut r01 = zero;
    let mut i01 = zero;
    let mut r11 = zero;
    let mut i11 = zero;

    let mut kb = 0usize;
    while kb < jb {
        let ka = kb + ld_ka;
        let ar = r0 + ld_ra;
        let s_a = ld_ka * ZLU_SCHUR_SMEM_STRIDE + ld_ra;
        if ka < jb && ar < m_rem {
            let ga = val_off + (j1 + ar) + (j0_u + ka) * nrows;
            sa_re[s_a] = l_re[ga];
            sa_im[s_a] = l_im[ga];
        } else {
            sa_re[s_a] = zero;
            sa_im[s_a] = zero;
        }

        let k_b = kb + ld_kb;
        let bc = c0 + ld_cb;
        let s_b = ld_kb * ZLU_SCHUR_SMEM_STRIDE + ld_cb;
        if k_b < jb && bc < m_rem {
            let gb = val_off + (j0_u + k_b) + (j1 + bc) * nrows;
            sb_re[s_b] = l_re[gb];
            sb_im[s_b] = l_im[gb];
        } else {
            sb_re[s_b] = zero;
            sb_im[s_b] = zero;
        }
        sync_cube();

        #[unroll]
        for kk in 0..8usize {
            let k_off = kk * ZLU_SCHUR_SMEM_STRIDE;
            let a0r = sa_re[k_off + tx];
            let a0i = sa_im[k_off + tx];
            let a1r = sa_re[k_off + tx + 16usize];
            let a1i = sa_im[k_off + tx + 16usize];
            let b0r = sb_re[k_off + ty];
            let b0i = sb_im[k_off + ty];
            let b1r = sb_re[k_off + ty + 16usize];
            let b1i = sb_im[k_off + ty + 16usize];

            r00 = fma(a0r, b0r, fma(-a0i, b0i, r00));
            i00 = fma(a0r, b0i, fma(a0i, b0r, i00));
            r10 = fma(a1r, b0r, fma(-a1i, b0i, r10));
            i10 = fma(a1r, b0i, fma(a1i, b0r, i10));
            r01 = fma(a0r, b1r, fma(-a0i, b1i, r01));
            i01 = fma(a0r, b1i, fma(a0i, b1r, i01));
            r11 = fma(a1r, b1r, fma(-a1i, b1i, r11));
            i11 = fma(a1r, b1i, fma(a1i, b1r, i11));
        }
        sync_cube();
        kb += 8usize;
    }

    let gr0 = r0 + tx;
    let gr1 = gr0 + 16usize;
    let gc0 = c0 + ty;
    let gc1 = gc0 + 16usize;

    if gc0 < m_rem {
        let cbase = val_off + j1 + (j1 + gc0) * nrows;
        if gr0 < m_rem {
            let d = cbase + gr0;
            l_re[d] -= r00;
            l_im[d] -= i00;
        }
        if gr1 < m_rem {
            let d = cbase + gr1;
            l_re[d] -= r10;
            l_im[d] -= i10;
        }
    }
    if gc1 < m_rem {
        let cbase = val_off + j1 + (j1 + gc1) * nrows;
        if gr0 < m_rem {
            let d = cbase + gr0;
            l_re[d] -= r01;
            l_im[d] -= i01;
        }
        if gr1 < m_rem {
            let d = cbase + gr1;
            l_re[d] -= r11;
            l_im[d] -= i11;
        }
    }
}

/// Batched deferred left row swaps for level-batched `A_11` LU factorization.
/// Task tuple: `(s, col0, nc, start_step)` with `nc <= 32` (`CubeDim::new_1d(32)`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zlu_left_laswp_kernel<F: Float>(
    l_re: &mut [F],
    l_im: &mut [F],
    pivots: &[i32],
    snode_meta: &[u32],
    tasks: &[u32],
    num_tasks: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tasks as usize {
        terminate!();
    }
    let s = tasks[tidx * 4usize] as usize;
    let col0 = tasks[tidx * 4usize + 1usize] as usize;
    let nc = tasks[tidx * 4usize + 2usize] as usize;
    let start_step = tasks[tidx * 4usize + 3usize] as usize;
    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;

    let tid = UNIT_POS_X as usize;
    let c_base = val_off + (col0 + tid) * nrows;

    let mut spiv = Shared::<[u32]>::new_slice(256usize);
    let mut base = start_step;
    while base < k_s {
        let rem = k_s - base;
        let chunk = if rem < 256usize { rem } else { 256usize };
        let mut i = tid;
        while i < chunk {
            spiv[i] = pivots[col_start + base + i] as u32;
            i += 32usize;
        }
        sync_cube();
        if tid < nc {
            let mut k = 0usize;
            while k < chunk {
                let step = base + k;
                let p = spiv[k] as usize;
                if p != step {
                    let g0 = c_base + step;
                    let g1 = c_base + p;
                    let tr = l_re[g0];
                    let ti = l_im[g0];
                    l_re[g0] = l_re[g1];
                    l_im[g0] = l_im[g1];
                    l_re[g1] = tr;
                    l_im[g1] = ti;
                }
                k += 1usize;
            }
        }
        sync_cube();
        base += 256usize;
    }
}

/// Batched tiled `32x32` complex Schur update (`CB_s += L_21 * U_12`, full matrix) for
/// small and medium supernodes (`k_s <= 64`, `m_off <= 128`).
/// `16x16` CTA (`2x2` complex elements/thread, `BK = 16`, SMEM `17.1 KB f64 / 8.6 KB f32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_schur_tiled_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    u_re: &[F],
    u_im: &[F],
    cb_re: &mut [F],
    cb_im: &mut [F],
    snode_meta: &[u32],
    tasks: &[u32],
    num_tasks: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tasks as usize {
        terminate!();
    }
    let s = tasks[tidx * 3usize] as usize;
    let r0 = (tasks[tidx * 3usize + 1usize] as usize) * ZLU_SCHUR_TILE;
    let c0 = (tasks[tidx * 3usize + 2usize] as usize) * ZLU_SCHUR_TILE;
    let m = s * 9usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let u_off = snode_meta[m + 4usize] as usize;
    let cb_off = snode_meta[m + 5usize] as usize;
    let m_off = nrows - k_s;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let ra = r0 + tx;
    let rb = r0 + tx + 16usize;
    let ca = c0 + ty;
    let cb_c = c0 + ty + 16usize;

    // sa: 16 x 33 (k in 0..16, row in 0..32); sb: 32 x 17 (col in 0..32, k in 0..16).
    let mut sa_re = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR_BK * ZLU_SCHUR_SMEM_A_STRIDE));
    let mut sa_im = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR_BK * ZLU_SCHUR_SMEM_A_STRIDE));
    let mut sb_re = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR_TILE * ZLU_SCHUR_SMEM_B_STRIDE));
    let mut sb_im = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR_TILE * ZLU_SCHUR_SMEM_B_STRIDE));

    let zero = F::new(0.0_f32);
    let mut r00 = zero;
    let mut i00 = zero;
    let mut r10 = zero;
    let mut i10 = zero;
    let mut r01 = zero;
    let mut i01 = zero;
    let mut r11 = zero;
    let mut i11 = zero;

    let mut kb = 0usize;
    while kb < k_s {
        let kl = kb + ty;
        let kl_ok = kl < k_s;
        let l_col = val_off + k_s + kl * nrows;
        if kl_ok && ra < m_off {
            sa_re[ty * ZLU_SCHUR_SMEM_A_STRIDE + tx] = l_re[l_col + ra];
            sa_im[ty * ZLU_SCHUR_SMEM_A_STRIDE + tx] = l_im[l_col + ra];
        } else {
            sa_re[ty * ZLU_SCHUR_SMEM_A_STRIDE + tx] = zero;
            sa_im[ty * ZLU_SCHUR_SMEM_A_STRIDE + tx] = zero;
        }
        if kl_ok && rb < m_off {
            sa_re[ty * ZLU_SCHUR_SMEM_A_STRIDE + tx + 16usize] = l_re[l_col + rb];
            sa_im[ty * ZLU_SCHUR_SMEM_A_STRIDE + tx + 16usize] = l_im[l_col + rb];
        } else {
            sa_re[ty * ZLU_SCHUR_SMEM_A_STRIDE + tx + 16usize] = zero;
            sa_im[ty * ZLU_SCHUR_SMEM_A_STRIDE + tx + 16usize] = zero;
        }

        let ku = kb + tx;
        let ku_ok = ku < k_s;
        if ku_ok && ca < m_off {
            let ug = u_off + ku + ca * k_s;
            sb_re[ty * ZLU_SCHUR_SMEM_B_STRIDE + tx] = u_re[ug];
            sb_im[ty * ZLU_SCHUR_SMEM_B_STRIDE + tx] = u_im[ug];
        } else {
            sb_re[ty * ZLU_SCHUR_SMEM_B_STRIDE + tx] = zero;
            sb_im[ty * ZLU_SCHUR_SMEM_B_STRIDE + tx] = zero;
        }
        if ku_ok && cb_c < m_off {
            let ug = u_off + ku + cb_c * k_s;
            sb_re[(ty + 16usize) * ZLU_SCHUR_SMEM_B_STRIDE + tx] = u_re[ug];
            sb_im[(ty + 16usize) * ZLU_SCHUR_SMEM_B_STRIDE + tx] = u_im[ug];
        } else {
            sb_re[(ty + 16usize) * ZLU_SCHUR_SMEM_B_STRIDE + tx] = zero;
            sb_im[(ty + 16usize) * ZLU_SCHUR_SMEM_B_STRIDE + tx] = zero;
        }
        sync_cube();

        #[unroll]
        for kk in 0..ZLU_SCHUR_BK {
            let a_off = kk * ZLU_SCHUR_SMEM_A_STRIDE;
            let a0r = sa_re[a_off + tx];
            let a0i = sa_im[a_off + tx];
            let a1r = sa_re[a_off + tx + 16usize];
            let a1i = sa_im[a_off + tx + 16usize];
            let b0r = sb_re[ty * ZLU_SCHUR_SMEM_B_STRIDE + kk];
            let b0i = sb_im[ty * ZLU_SCHUR_SMEM_B_STRIDE + kk];
            let b1r = sb_re[(ty + 16usize) * ZLU_SCHUR_SMEM_B_STRIDE + kk];
            let b1i = sb_im[(ty + 16usize) * ZLU_SCHUR_SMEM_B_STRIDE + kk];

            r00 = fma(a0r, b0r, fma(-a0i, b0i, r00));
            i00 = fma(a0r, b0i, fma(a0i, b0r, i00));
            r10 = fma(a1r, b0r, fma(-a1i, b0i, r10));
            i10 = fma(a1r, b0i, fma(a1i, b0r, i10));
            r01 = fma(a0r, b1r, fma(-a0i, b1i, r01));
            i01 = fma(a0r, b1i, fma(a0i, b1r, i01));
            r11 = fma(a1r, b1r, fma(-a1i, b1i, r11));
            i11 = fma(a1r, b1i, fma(a1i, b1r, i11));
        }
        sync_cube();
        kb += ZLU_SCHUR_BK;
    }

    if ra < m_off && ca < m_off {
        let d = cb_off + ra + ca * m_off;
        cb_re[d] = cb_re[d] + r00;
        cb_im[d] = cb_im[d] + i00;
    }
    if rb < m_off && ca < m_off {
        let d = cb_off + rb + ca * m_off;
        cb_re[d] = cb_re[d] + r10;
        cb_im[d] = cb_im[d] + i10;
    }
    if ra < m_off && cb_c < m_off {
        let d = cb_off + ra + cb_c * m_off;
        cb_re[d] = cb_re[d] + r01;
        cb_im[d] = cb_im[d] + i01;
    }
    if rb < m_off && cb_c < m_off {
        let d = cb_off + rb + cb_c * m_off;
        cb_re[d] = cb_re[d] + r11;
        cb_im[d] = cb_im[d] + i11;
    }
}

/// Batched tiled `64x64` complex Schur update (`CB_s += L_21 * U_12`, full matrix) for
/// larger fronts (`96 < m_off <= 640`).
/// `16x16` CTA (`4x4` complex elements/thread, `BK = 8`, SMEM `16.6 KB f64 / 8.3 KB f32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zlu_schur_tiled64_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    u_re: &[F],
    u_im: &[F],
    cb_re: &mut [F],
    cb_im: &mut [F],
    snode_meta: &[u32],
    tasks: &[u32],
    num_tasks: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tasks as usize {
        terminate!();
    }
    let s = tasks[tidx * 3usize] as usize;
    let r0 = (tasks[tidx * 3usize + 1usize] as usize) * ZLU_SCHUR64_TILE;
    let c0 = (tasks[tidx * 3usize + 2usize] as usize) * ZLU_SCHUR64_TILE;
    let m = s * 9usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let u_off = snode_meta[m + 4usize] as usize;
    let cb_off = snode_meta[m + 5usize] as usize;
    let m_off = nrows - k_s;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16usize + tx;
    let a_row = tid & 31usize;
    let a_kk = tid >> 5usize;
    let b_kk = tid & 7usize;
    let b_col = tid >> 3usize;

    let mut sa_re = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR64_BK * ZLU_SCHUR64_SMEM_STRIDE));
    let mut sa_im = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR64_BK * ZLU_SCHUR64_SMEM_STRIDE));
    let mut sb_re = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR64_BK * ZLU_SCHUR64_SMEM_STRIDE));
    let mut sb_im = Shared::<[F]>::new_slice(comptime!(ZLU_SCHUR64_BK * ZLU_SCHUR64_SMEM_STRIDE));

    let zero = F::new(0.0_f32);
    let mut r00 = zero;
    let mut i00 = zero;
    let mut r10 = zero;
    let mut i10 = zero;
    let mut r20 = zero;
    let mut i20 = zero;
    let mut r30 = zero;
    let mut i30 = zero;
    let mut r01 = zero;
    let mut i01 = zero;
    let mut r11 = zero;
    let mut i11 = zero;
    let mut r21 = zero;
    let mut i21 = zero;
    let mut r31 = zero;
    let mut i31 = zero;
    let mut r02 = zero;
    let mut i02 = zero;
    let mut r12 = zero;
    let mut i12 = zero;
    let mut r22 = zero;
    let mut i22 = zero;
    let mut r32 = zero;
    let mut i32 = zero;
    let mut r03 = zero;
    let mut i03 = zero;
    let mut r13 = zero;
    let mut i13 = zero;
    let mut r23 = zero;
    let mut i23 = zero;
    let mut r33 = zero;
    let mut i33 = zero;

    let mut kb = 0usize;
    while kb < k_s {
        let kl = kb + a_kk;
        let kl_ok = kl < k_s;
        let l_col = val_off + k_s + kl * nrows;
        let sa_off = a_kk * ZLU_SCHUR64_SMEM_STRIDE + a_row;
        let ra0 = r0 + a_row;
        let ra1 = ra0 + 32usize;
        if kl_ok && ra0 < m_off {
            sa_re[sa_off] = l_re[l_col + ra0];
            sa_im[sa_off] = l_im[l_col + ra0];
        } else {
            sa_re[sa_off] = zero;
            sa_im[sa_off] = zero;
        }
        if kl_ok && ra1 < m_off {
            sa_re[sa_off + 32usize] = l_re[l_col + ra1];
            sa_im[sa_off + 32usize] = l_im[l_col + ra1];
        } else {
            sa_re[sa_off + 32usize] = zero;
            sa_im[sa_off + 32usize] = zero;
        }

        let ku = kb + b_kk;
        let ku_ok = ku < k_s;
        let sb_off = b_kk * ZLU_SCHUR64_SMEM_STRIDE + b_col;
        let bc0 = c0 + b_col;
        let bc1 = bc0 + 32usize;
        if ku_ok && bc0 < m_off {
            let ug = u_off + ku + bc0 * k_s;
            sb_re[sb_off] = u_re[ug];
            sb_im[sb_off] = u_im[ug];
        } else {
            sb_re[sb_off] = zero;
            sb_im[sb_off] = zero;
        }
        if ku_ok && bc1 < m_off {
            let ug = u_off + ku + bc1 * k_s;
            sb_re[sb_off + 32usize] = u_re[ug];
            sb_im[sb_off + 32usize] = u_im[ug];
        } else {
            sb_re[sb_off + 32usize] = zero;
            sb_im[sb_off + 32usize] = zero;
        }
        sync_cube();

        #[unroll]
        for kk in 0..ZLU_SCHUR64_BK {
            let k_off = kk * ZLU_SCHUR64_SMEM_STRIDE;
            let a0r = sa_re[k_off + tx];
            let a0i = sa_im[k_off + tx];
            let a1r = sa_re[k_off + tx + 16usize];
            let a1i = sa_im[k_off + tx + 16usize];
            let a2r = sa_re[k_off + tx + 32usize];
            let a2i = sa_im[k_off + tx + 32usize];
            let a3r = sa_re[k_off + tx + 48usize];
            let a3i = sa_im[k_off + tx + 48usize];

            let b0r = sb_re[k_off + ty];
            let b0i = sb_im[k_off + ty];
            r00 = fma(a0r, b0r, fma(-a0i, b0i, r00));
            i00 = fma(a0r, b0i, fma(a0i, b0r, i00));
            r10 = fma(a1r, b0r, fma(-a1i, b0i, r10));
            i10 = fma(a1r, b0i, fma(a1i, b0r, i10));
            r20 = fma(a2r, b0r, fma(-a2i, b0i, r20));
            i20 = fma(a2r, b0i, fma(a2i, b0r, i20));
            r30 = fma(a3r, b0r, fma(-a3i, b0i, r30));
            i30 = fma(a3r, b0i, fma(a3i, b0r, i30));

            let b1r = sb_re[k_off + ty + 16usize];
            let b1i = sb_im[k_off + ty + 16usize];
            r01 = fma(a0r, b1r, fma(-a0i, b1i, r01));
            i01 = fma(a0r, b1i, fma(a0i, b1r, i01));
            r11 = fma(a1r, b1r, fma(-a1i, b1i, r11));
            i11 = fma(a1r, b1i, fma(a1i, b1r, i11));
            r21 = fma(a2r, b1r, fma(-a2i, b1i, r21));
            i21 = fma(a2r, b1i, fma(a2i, b1r, i21));
            r31 = fma(a3r, b1r, fma(-a3i, b1i, r31));
            i31 = fma(a3r, b1i, fma(a3i, b1r, i31));

            let b2r = sb_re[k_off + ty + 32usize];
            let b2i = sb_im[k_off + ty + 32usize];
            r02 = fma(a0r, b2r, fma(-a0i, b2i, r02));
            i02 = fma(a0r, b2i, fma(a0i, b2r, i02));
            r12 = fma(a1r, b2r, fma(-a1i, b2i, r12));
            i12 = fma(a1r, b2i, fma(a1i, b2r, i12));
            r22 = fma(a2r, b2r, fma(-a2i, b2i, r22));
            i22 = fma(a2r, b2i, fma(a2i, b2r, i22));
            r32 = fma(a3r, b2r, fma(-a3i, b2i, r32));
            i32 = fma(a3r, b2i, fma(a3i, b2r, i32));

            let b3r = sb_re[k_off + ty + 48usize];
            let b3i = sb_im[k_off + ty + 48usize];
            r03 = fma(a0r, b3r, fma(-a0i, b3i, r03));
            i03 = fma(a0r, b3i, fma(a0i, b3r, i03));
            r13 = fma(a1r, b3r, fma(-a1i, b3i, r13));
            i13 = fma(a1r, b3i, fma(a1i, b3r, i13));
            r23 = fma(a2r, b3r, fma(-a2i, b3i, r23));
            i23 = fma(a2r, b3i, fma(a2i, b3r, i23));
            r33 = fma(a3r, b3r, fma(-a3i, b3i, r33));
            i33 = fma(a3r, b3i, fma(a3i, b3r, i33));
        }
        sync_cube();
        kb += ZLU_SCHUR64_BK;
    }

    let gr0 = r0 + tx;
    let gr1 = gr0 + 16usize;
    let gr2 = gr0 + 32usize;
    let gr3 = gr0 + 48usize;
    let gc0 = c0 + ty;
    let gc1 = gc0 + 16usize;
    let gc2 = gc0 + 32usize;
    let gc3 = gc0 + 48usize;

    if gc0 < m_off {
        let cbase = cb_off + gc0 * m_off;
        if gr0 < m_off {
            let d = cbase + gr0;
            cb_re[d] = cb_re[d] + r00;
            cb_im[d] = cb_im[d] + i00;
        }
        if gr1 < m_off {
            let d = cbase + gr1;
            cb_re[d] = cb_re[d] + r10;
            cb_im[d] = cb_im[d] + i10;
        }
        if gr2 < m_off {
            let d = cbase + gr2;
            cb_re[d] = cb_re[d] + r20;
            cb_im[d] = cb_im[d] + i20;
        }
        if gr3 < m_off {
            let d = cbase + gr3;
            cb_re[d] = cb_re[d] + r30;
            cb_im[d] = cb_im[d] + i30;
        }
    }
    if gc1 < m_off {
        let cbase = cb_off + gc1 * m_off;
        if gr0 < m_off {
            let d = cbase + gr0;
            cb_re[d] = cb_re[d] + r01;
            cb_im[d] = cb_im[d] + i01;
        }
        if gr1 < m_off {
            let d = cbase + gr1;
            cb_re[d] = cb_re[d] + r11;
            cb_im[d] = cb_im[d] + i11;
        }
        if gr2 < m_off {
            let d = cbase + gr2;
            cb_re[d] = cb_re[d] + r21;
            cb_im[d] = cb_im[d] + i21;
        }
        if gr3 < m_off {
            let d = cbase + gr3;
            cb_re[d] = cb_re[d] + r31;
            cb_im[d] = cb_im[d] + i31;
        }
    }
    if gc2 < m_off {
        let cbase = cb_off + gc2 * m_off;
        if gr0 < m_off {
            let d = cbase + gr0;
            cb_re[d] = cb_re[d] + r02;
            cb_im[d] = cb_im[d] + i02;
        }
        if gr1 < m_off {
            let d = cbase + gr1;
            cb_re[d] = cb_re[d] + r12;
            cb_im[d] = cb_im[d] + i12;
        }
        if gr2 < m_off {
            let d = cbase + gr2;
            cb_re[d] = cb_re[d] + r22;
            cb_im[d] = cb_im[d] + i22;
        }
        if gr3 < m_off {
            let d = cbase + gr3;
            cb_re[d] = cb_re[d] + r32;
            cb_im[d] = cb_im[d] + i32;
        }
    }
    if gc3 < m_off {
        let cbase = cb_off + gc3 * m_off;
        if gr0 < m_off {
            let d = cbase + gr0;
            cb_re[d] = cb_re[d] + r03;
            cb_im[d] = cb_im[d] + i03;
        }
        if gr1 < m_off {
            let d = cbase + gr1;
            cb_re[d] = cb_re[d] + r13;
            cb_im[d] = cb_im[d] + i13;
        }
        if gr2 < m_off {
            let d = cbase + gr2;
            cb_re[d] = cb_re[d] + r23;
            cb_im[d] = cb_im[d] + i23;
        }
        if gr3 < m_off {
            let d = cbase + gr3;
            cb_re[d] = cb_re[d] + r33;
            cb_im[d] = cb_im[d] + i33;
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
                let sr_idx = if row_off + k_s + r < snode_rows.len() {
                    row_off + k_s + r
                } else {
                    0usize
                };
                let glob_r = snode_rows[sr_idx] as usize;
                let y_idx = if y_col_off + glob_r < y_re.len() {
                    y_col_off + glob_r
                } else {
                    0usize
                };
                let yr = y_re[y_idx];
                let yi = y_im[y_idx];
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
                let sr_idx = if row_off + k_s + r < snode_rows.len() {
                    row_off + k_s + r
                } else {
                    0usize
                };
                let glob_r = snode_rows[sr_idx] as usize;
                let y_idx = if y_col_off + glob_r < y_re.len() {
                    y_col_off + glob_r
                } else {
                    0usize
                };
                let yr = y_re[y_idx];
                let yi = y_im[y_idx];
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

/// Fused small-supernode complex LU forward solve (`k_s <= 32`, `m_off <= 64`, `nrhs <= 4`,
/// 32 threads/CTA). Supports `op_mode = 0 (NoTrans), 1 (Trans), 2 (ConjTrans)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_fwd_small_kernel<F: Float>(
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
    num_snodes: u32,
    n_u32: u32,
    work_ld_u32: u32,
    #[comptime] op_mode: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let s = snode_ids[bidx] as usize;
    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let u_off = snode_meta[m + 4usize] as usize;
    let fwd_off = snode_meta[m + 8usize] as usize;
    let m_off = nrows - k_s;

    let tid = UNIT_POS_X as usize;
    let y_base = col_start + rhs * (n_u32 as usize);

    let mut sy_re = Shared::<[F]>::new_slice(comptime!(ZSOLVE_SMALL_K));
    let mut sy_im = Shared::<[F]>::new_slice(comptime!(ZSOLVE_SMALL_K));

    if tid < k_s {
        sy_re[tid] = y_re[y_base + tid];
        sy_im[tid] = y_im[y_base + tid];
    }
    sync_cube();

    if comptime!(op_mode == 0u32) {
        if tid == 0 {
            let mut i = 0usize;
            while i < k_s {
                let piv_idx = if col_start + i < pivots.len() {
                    col_start + i
                } else {
                    0usize
                };
                let i_safe = if i < ZSOLVE_SMALL_K { i } else { 0usize };
                let p_raw = pivots[piv_idx] as usize;
                let p = if p_raw < ZSOLVE_SMALL_K {
                    p_raw
                } else {
                    0usize
                };
                if p != i_safe {
                    let tr = sy_re[i_safe];
                    let ti = sy_im[i_safe];
                    sy_re[i_safe] = sy_re[p];
                    sy_im[i_safe] = sy_im[p];
                    sy_re[p] = tr;
                    sy_im[p] = ti;
                }
                i += 1usize;
            }
        }
        sync_cube();
        let mut c = 0usize;
        while c < k_s {
            let c_safe = if c < ZSOLVE_SMALL_K { c } else { 0usize };
            let xcr = sy_re[c_safe];
            let xci = sy_im[c_safe];
            if tid > c && tid < k_s {
                let g = val_off + tid + c * nrows;
                let lr = l_re[g];
                let li = l_im[g];
                sy_re[tid] = sy_re[tid] - (lr * xcr - li * xci);
                sy_im[tid] = sy_im[tid] - (lr * xci + li * xcr);
            }
            sync_cube();
            c += 1usize;
        }
    } else {
        let mut c = 0usize;
        while c < k_s {
            let c_safe = if c < ZSOLVE_SMALL_K { c } else { 0usize };
            if tid == 0 {
                let g_raw = val_off + c_safe + c_safe * nrows;
                let g = if g_raw < l_re.len() { g_raw } else { 0usize };
                let dr = l_re[g];
                let mut di = l_im[g];
                if comptime!(op_mode == 2u32) {
                    di = -di;
                }
                let ir = zinv_re::<F>(dr, di);
                let ii = zinv_im::<F>(dr, di);
                let xr = sy_re[c_safe];
                let xi = sy_im[c_safe];
                sy_re[c_safe] = xr * ir - xi * ii;
                sy_im[c_safe] = xr * ii + xi * ir;
            }
            sync_cube();
            let xcr = sy_re[c_safe];
            let xci = sy_im[c_safe];
            if tid > c && tid < k_s {
                let g = val_off + c + tid * nrows;
                let ur = l_re[g];
                let mut ui = l_im[g];
                if comptime!(op_mode == 2u32) {
                    ui = -ui;
                }
                sy_re[tid] = sy_re[tid] - (ur * xcr - ui * xci);
                sy_im[tid] = sy_im[tid] - (ur * xci + ui * xcr);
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
            r += ZSOLVE_SMALL_K;
        }
    }
}

/// Fused small-supernode complex LU backward solve (`k_s <= 32`, `m_off <= 64`, `nrhs <= 4`,
/// 32 threads/CTA). Supports `op_mode = 0 (NoTrans), 1 (Trans), 2 (ConjTrans)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_bwd_small_kernel<F: Float>(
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
    num_snodes: u32,
    n_u32: u32,
    #[comptime] op_mode: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let s = snode_ids[bidx] as usize;
    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let u_off = snode_meta[m + 4usize] as usize;
    let row_off = snode_meta[m + 6usize] as usize;
    let m_off = nrows - k_s;

    let tid = UNIT_POS_X as usize;
    let y_col = rhs * (n_u32 as usize);
    let y_base = col_start + y_col;

    let mut sy_re = Shared::<[F]>::new_slice(comptime!(ZSOLVE_SMALL_K));
    let mut sy_im = Shared::<[F]>::new_slice(comptime!(ZSOLVE_SMALL_K));
    let mut syo_re = Shared::<[F]>::new_slice(comptime!(ZSOLVE_SMALL_MOFF));
    let mut syo_im = Shared::<[F]>::new_slice(comptime!(ZSOLVE_SMALL_MOFF));

    if tid < k_s {
        sy_re[tid] = y_re[y_base + tid];
        sy_im[tid] = y_im[y_base + tid];
    }
    let mut gr = tid;
    while gr < m_off {
        let glob_r = snode_rows[row_off + k_s + gr] as usize;
        syo_re[gr] = y_re[y_col + glob_r];
        syo_im[gr] = y_im[y_col + glob_r];
        gr += ZSOLVE_SMALL_K;
    }
    sync_cube();

    if m_off > 0usize && tid < k_s {
        let mut acc_r = F::new(0.0_f32);
        let mut acc_i = F::new(0.0_f32);
        let mut r = 0usize;
        while r < m_off {
            let yr = syo_re[r];
            let yi = syo_im[r];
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
        sy_re[tid] = sy_re[tid] - acc_r;
        sy_im[tid] = sy_im[tid] - acc_i;
    }
    sync_cube();

    if comptime!(op_mode == 0u32) {
        let mut step = 0usize;
        while step < k_s {
            let col_raw = k_s - 1usize - step;
            let col = if step < k_s && col_raw < ZSOLVE_SMALL_K {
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
        let mut step = 0usize;
        while step < k_s {
            let col_raw = k_s - 1usize - step;
            let col = if step < k_s && col_raw < ZSOLVE_SMALL_K {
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
                let i = if step < k_s && i_raw < ZSOLVE_SMALL_K {
                    i_raw
                } else {
                    0usize
                };
                let piv_idx = if col_start + i < pivots.len() {
                    col_start + i
                } else {
                    0usize
                };
                let p_raw = pivots[piv_idx] as usize;
                let p = if p_raw < ZSOLVE_SMALL_K {
                    p_raw
                } else {
                    0usize
                };
                if p != i {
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

/// Batched medium-supernode complex LU diagonal TRSV (`k_s <= 512`, `nrhs <= 4`, 256 threads/CTA):
/// Panel-blocked 16-column coalesced triangular solve for `NoTrans` (`op_mode = 0`), `Trans` (`1`),
/// and `ConjTrans` (`2`) with warp-shuffle on 32-wide plane backends and portable SMEM fallback
/// (`<= 16.3 KB` SMEM in `f64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::manual_div_ceil)]
fn batched_zlu_med_trsv_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    pivots: &[i32],
    y_re: &mut [F],
    y_im: &mut [F],
    snode_meta: &[u32],
    snode_ids: &[u32],
    num_snodes: u32,
    n_u32: u32,
    #[comptime] is_fwd: bool,
    #[comptime] op_mode: u32,
    #[comptime] use_plane: bool,
    #[comptime] sred_len: usize,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_snodes as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let s = snode_ids[bidx] as usize;
    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let k_s = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let y_base = col_start + rhs * (n_u32 as usize);

    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;

    let mut sy_re = Shared::<[F]>::new_slice(comptime!(ZSOLVE_MED_K));
    let mut sy_im = Shared::<[F]>::new_slice(comptime!(ZSOLVE_MED_K));
    let mut sa_re =
        Shared::<[F]>::new_slice(comptime!(ZSOLVE_TRSV_PANEL * ZSOLVE_TRSV_SMEM_STRIDE));
    let mut sa_im =
        Shared::<[F]>::new_slice(comptime!(ZSOLVE_TRSV_PANEL * ZSOLVE_TRSV_SMEM_STRIDE));
    let mut sred_re = Shared::<[F]>::new_slice(sred_len);
    let mut sred_im = Shared::<[F]>::new_slice(sred_len);

    let mut idx = tid;
    while idx < k_s {
        sy_re[idx] = y_re[y_base + idx];
        sy_im[idx] = y_im[y_base + idx];
        idx += 256usize;
    }
    sync_cube();

    if comptime!(is_fwd) {
        if comptime!(op_mode == 0u32) {
            // Forward NoTrans: apply row swaps, then unit lower-triangular L_11 * x = y.
            if tid == 0 {
                let mut i = 0usize;
                while i < k_s {
                    let piv_idx = if col_start + i < pivots.len() {
                        col_start + i
                    } else {
                        0usize
                    };
                    let i_safe = if i < ZSOLVE_MED_K { i } else { 0usize };
                    let p_raw = pivots[piv_idx] as usize;
                    let p = if p_raw < ZSOLVE_MED_K { p_raw } else { 0usize };
                    if p != i_safe {
                        let tr = sy_re[i_safe];
                        let ti = sy_im[i_safe];
                        sy_re[i_safe] = sy_re[p];
                        sy_im[i_safe] = sy_im[p];
                        sy_re[p] = tr;
                        sy_im[p] = ti;
                    }
                    i += 1usize;
                }
            }
            sync_cube();

            let mut c0 = 0usize;
            while c0 < k_s {
                let rem = k_s - c0;
                let mut jb = rem;
                if jb > ZSOLVE_TRSV_PANEL {
                    jb = ZSOLVE_TRSV_PANEL;
                }

                // Load strict lower triangle: sa[c * 17 + lane] = L[c0+lane, c0+c] (c < lane).
                if lane < jb {
                    let mut c = warp;
                    while c < lane {
                        let g = val_off + (c0 + lane) + (c0 + c) * nrows;
                        sa_re[c * ZSOLVE_TRSV_SMEM_STRIDE + lane] = l_re[g];
                        sa_im[c * ZSOLVE_TRSV_SMEM_STRIDE + lane] = l_im[g];
                        c += 8usize;
                    }
                }
                sync_cube();

                if comptime!(use_plane) {
                    if warp == 0 {
                        let mut xr = if lane < jb {
                            sy_re[c0 + lane]
                        } else {
                            F::new(0.0_f32)
                        };
                        let mut xi = if lane < jb {
                            sy_im[c0 + lane]
                        } else {
                            F::new(0.0_f32)
                        };
                        let mut k = 0usize;
                        while k < jb {
                            let xkr = plane_shuffle(xr, k as u32);
                            let xki = plane_shuffle(xi, k as u32);
                            if lane > k && lane < jb {
                                let lr = sa_re[k * ZSOLVE_TRSV_SMEM_STRIDE + lane];
                                let li = sa_im[k * ZSOLVE_TRSV_SMEM_STRIDE + lane];
                                xr -= lr * xkr - li * xki;
                                xi -= lr * xki + li * xkr;
                            }
                            k += 1usize;
                        }
                        if lane < jb {
                            sy_re[c0 + lane] = xr;
                            sy_im[c0 + lane] = xi;
                        }
                    }
                    sync_cube();
                } else {
                    let mut k = 0usize;
                    while k < jb {
                        let k_safe = if k < ZSOLVE_TRSV_PANEL { k } else { 0usize };
                        let sy_idx = if c0 + k_safe < ZSOLVE_MED_K {
                            c0 + k_safe
                        } else {
                            0usize
                        };
                        let xkr = sy_re[sy_idx];
                        let xki = sy_im[sy_idx];
                        if tid > k && tid < jb {
                            let lr = sa_re[k_safe * ZSOLVE_TRSV_SMEM_STRIDE + tid];
                            let li = sa_im[k_safe * ZSOLVE_TRSV_SMEM_STRIDE + tid];
                            sy_re[c0 + tid] -= lr * xkr - li * xki;
                            sy_im[c0 + tid] -= lr * xki + li * xkr;
                        }
                        sync_cube();
                        k += 1usize;
                    }
                }

                let mut r = c0 + jb + tid;
                while r < k_s {
                    let col_base = val_off + r + c0 * nrows;
                    let mut acc_r = F::new(0.0_f32);
                    let mut acc_i = F::new(0.0_f32);
                    let mut k = 0usize;
                    while k < jb {
                        let g = col_base + k * nrows;
                        let lr = l_re[g];
                        let li = l_im[g];
                        let xkr = sy_re[c0 + k];
                        let xki = sy_im[c0 + k];
                        acc_r += lr * xkr - li * xki;
                        acc_i += lr * xki + li * xkr;
                        k += 1usize;
                    }
                    sy_re[r] -= acc_r;
                    sy_im[r] -= acc_i;
                    r += 256usize;
                }

                c0 += jb;
            }
        } else {
            // Forward Trans/ConjTrans: non-unit lower-triangular op(U_11) * x = y.
            let mut c0 = 0usize;
            while c0 < k_s {
                let rem = k_s - c0;
                let mut jb = rem;
                if jb > ZSOLVE_TRSV_PANEL {
                    jb = ZSOLVE_TRSV_PANEL;
                }

                // 1. Subtract already-solved sy[0..c0] into sy[c0..c0+jb] via coalesced column dots.
                if c0 > 0 {
                    if comptime!(use_plane) {
                        let k0 = warp * 2usize;
                        if k0 < jb {
                            let b0 = val_off + (c0 + k0) * nrows;
                            let mut ar0 = F::new(0.0_f32);
                            let mut ai0 = F::new(0.0_f32);
                            let mut r = lane;
                            while r < c0 {
                                let xr = sy_re[r];
                                let xi = sy_im[r];
                                let ur = l_re[b0 + r];
                                let mut ui = l_im[b0 + r];
                                if comptime!(op_mode == 2u32) {
                                    ui = -ui;
                                }
                                ar0 += ur * xr - ui * xi;
                                ai0 += ur * xi + ui * xr;
                                r += 32usize;
                            }
                            let d0r = plane_sum(ar0);
                            let d0i = plane_sum(ai0);
                            if lane == 0 {
                                sy_re[c0 + k0] -= d0r;
                                sy_im[c0 + k0] -= d0i;
                            }
                        }
                        if k0 + 1usize < jb {
                            let b1 = val_off + (c0 + k0 + 1usize) * nrows;
                            let mut ar1 = F::new(0.0_f32);
                            let mut ai1 = F::new(0.0_f32);
                            let mut r = lane;
                            while r < c0 {
                                let xr = sy_re[r];
                                let xi = sy_im[r];
                                let ur = l_re[b1 + r];
                                let mut ui = l_im[b1 + r];
                                if comptime!(op_mode == 2u32) {
                                    ui = -ui;
                                }
                                ar1 += ur * xr - ui * xi;
                                ai1 += ur * xi + ui * xr;
                                r += 32usize;
                            }
                            let d1r = plane_sum(ar1);
                            let d1i = plane_sum(ai1);
                            if lane == 0 {
                                sy_re[c0 + k0 + 1usize] -= d1r;
                                sy_im[c0 + k0 + 1usize] -= d1i;
                            }
                        }
                    } else {
                        let mut step = 0usize;
                        while step < 2usize {
                            let k = warp + step * 8usize;
                            let mut acc_r = F::new(0.0_f32);
                            let mut acc_i = F::new(0.0_f32);
                            if k < jb {
                                let col_base = val_off + (c0 + k) * nrows;
                                let mut r = lane;
                                while r < c0 {
                                    let ur = l_re[col_base + r];
                                    let mut ui = l_im[col_base + r];
                                    if comptime!(op_mode == 2u32) {
                                        ui = -ui;
                                    }
                                    let xr = sy_re[r];
                                    let xi = sy_im[r];
                                    acc_r += ur * xr - ui * xi;
                                    acc_i += ur * xi + ui * xr;
                                    r += 32usize;
                                }
                            }
                            let wbase = warp * 32usize;
                            sred_re[wbase + lane] = acc_r;
                            sred_im[wbase + lane] = acc_i;
                            sync_cube();
                            if lane < 16usize {
                                sred_re[wbase + lane] =
                                    sred_re[wbase + lane] + sred_re[wbase + lane + 16usize];
                                sred_im[wbase + lane] =
                                    sred_im[wbase + lane] + sred_im[wbase + lane + 16usize];
                            }
                            sync_cube();
                            if lane < 8usize {
                                sred_re[wbase + lane] =
                                    sred_re[wbase + lane] + sred_re[wbase + lane + 8usize];
                                sred_im[wbase + lane] =
                                    sred_im[wbase + lane] + sred_im[wbase + lane + 8usize];
                            }
                            sync_cube();
                            if lane < 4usize {
                                sred_re[wbase + lane] =
                                    sred_re[wbase + lane] + sred_re[wbase + lane + 4usize];
                                sred_im[wbase + lane] =
                                    sred_im[wbase + lane] + sred_im[wbase + lane + 4usize];
                            }
                            sync_cube();
                            if lane < 2usize {
                                sred_re[wbase + lane] =
                                    sred_re[wbase + lane] + sred_re[wbase + lane + 2usize];
                                sred_im[wbase + lane] =
                                    sred_im[wbase + lane] + sred_im[wbase + lane + 2usize];
                            }
                            sync_cube();
                            if k < jb && lane == 0 {
                                sy_re[c0 + k] -= sred_re[wbase] + sred_re[wbase + 1usize];
                                sy_im[c0 + k] -= sred_im[wbase] + sred_im[wbase + 1usize];
                            }
                            sync_cube();
                            step += 1usize;
                        }
                    }
                }

                // 2. Load upper triangle U_11[c0+lane, c0+c] (lane <= c) into sa[lane * 17 + c].
                if lane < jb {
                    let mut c = warp;
                    while c < jb {
                        if lane <= c {
                            let g = val_off + (c0 + lane) + (c0 + c) * nrows;
                            sa_re[lane * ZSOLVE_TRSV_SMEM_STRIDE + c] = l_re[g];
                            sa_im[lane * ZSOLVE_TRSV_SMEM_STRIDE + c] = l_im[g];
                        }
                        c += 8usize;
                    }
                }
                sync_cube();

                // 3. Solve jb x jb lower-triangular op(U_11) panel.
                if comptime!(use_plane) {
                    if warp == 0 {
                        let mut xr = if lane < jb {
                            sy_re[c0 + lane]
                        } else {
                            F::new(0.0_f32)
                        };
                        let mut xi = if lane < jb {
                            sy_im[c0 + lane]
                        } else {
                            F::new(0.0_f32)
                        };
                        let mut inv_dr = F::new(0.0_f32);
                        let mut inv_di = F::new(0.0_f32);
                        if lane < jb {
                            let dr = sa_re[lane * ZSOLVE_TRSV_SMEM_STRIDE + lane];
                            let mut di = sa_im[lane * ZSOLVE_TRSV_SMEM_STRIDE + lane];
                            if comptime!(op_mode == 2u32) {
                                di = -di;
                            }
                            inv_dr = zinv_re::<F>(dr, di);
                            inv_di = zinv_im::<F>(dr, di);
                        }
                        let mut k = 0usize;
                        while k < jb {
                            if lane == k {
                                let nr = xr * inv_dr - xi * inv_di;
                                let ni = xr * inv_di + xi * inv_dr;
                                xr = nr;
                                xi = ni;
                            }
                            let xkr = plane_shuffle(xr, k as u32);
                            let xki = plane_shuffle(xi, k as u32);
                            if lane > k && lane < jb {
                                let ur = sa_re[k * ZSOLVE_TRSV_SMEM_STRIDE + lane];
                                let mut ui = sa_im[k * ZSOLVE_TRSV_SMEM_STRIDE + lane];
                                if comptime!(op_mode == 2u32) {
                                    ui = -ui;
                                }
                                xr -= ur * xkr - ui * xki;
                                xi -= ur * xki + ui * xkr;
                            }
                            k += 1usize;
                        }
                        if lane < jb {
                            sy_re[c0 + lane] = xr;
                            sy_im[c0 + lane] = xi;
                        }
                    }
                    sync_cube();
                } else {
                    let mut k = 0usize;
                    while k < jb {
                        let k_safe = if k < ZSOLVE_TRSV_PANEL { k } else { 0usize };
                        let sy_idx = if c0 + k_safe < ZSOLVE_MED_K {
                            c0 + k_safe
                        } else {
                            0usize
                        };
                        if tid == k {
                            let dr = sa_re[k_safe * ZSOLVE_TRSV_SMEM_STRIDE + k_safe];
                            let mut di = sa_im[k_safe * ZSOLVE_TRSV_SMEM_STRIDE + k_safe];
                            if comptime!(op_mode == 2u32) {
                                di = -di;
                            }
                            let ir = zinv_re::<F>(dr, di);
                            let ii = zinv_im::<F>(dr, di);
                            let xr = sy_re[sy_idx];
                            let xi = sy_im[sy_idx];
                            sy_re[sy_idx] = xr * ir - xi * ii;
                            sy_im[sy_idx] = xr * ii + xi * ir;
                        }
                        sync_cube();
                        let xkr = sy_re[sy_idx];
                        let xki = sy_im[sy_idx];
                        if tid > k && tid < jb {
                            let ur = sa_re[k_safe * ZSOLVE_TRSV_SMEM_STRIDE + tid];
                            let mut ui = sa_im[k_safe * ZSOLVE_TRSV_SMEM_STRIDE + tid];
                            if comptime!(op_mode == 2u32) {
                                ui = -ui;
                            }
                            sy_re[c0 + tid] -= ur * xkr - ui * xki;
                            sy_im[c0 + tid] -= ur * xki + ui * xkr;
                        }
                        sync_cube();
                        k += 1usize;
                    }
                }

                c0 += jb;
            }
        }
    } else if comptime!(op_mode == 0u32) {
        // Backward NoTrans: non-unit upper-triangular U_11 * x = y in 16-col panels bottom-to-top.
        let num_panels = (k_s + ZSOLVE_TRSV_PANEL - 1usize) / ZSOLVE_TRSV_PANEL;
        let mut p_step = 0usize;
        while p_step < num_panels {
            let p = if p_step < num_panels {
                num_panels - 1usize - p_step
            } else {
                0usize
            };
            let c0 = p * ZSOLVE_TRSV_PANEL;
            let rem = k_s - c0;
            let mut jb = rem;
            if jb > ZSOLVE_TRSV_PANEL {
                jb = ZSOLVE_TRSV_PANEL;
            }

            // Load upper triangle U_11[c0+lane, c0+c] (lane <= c) into sa[c * 17 + lane].
            if lane < jb {
                let mut c = warp;
                while c < jb {
                    if lane <= c {
                        let g = val_off + (c0 + lane) + (c0 + c) * nrows;
                        sa_re[c * ZSOLVE_TRSV_SMEM_STRIDE + lane] = l_re[g];
                        sa_im[c * ZSOLVE_TRSV_SMEM_STRIDE + lane] = l_im[g];
                    }
                    c += 8usize;
                }
            }
            sync_cube();

            if comptime!(use_plane) {
                if warp == 0 {
                    let mut xr = if lane < jb {
                        sy_re[c0 + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let mut xi = if lane < jb {
                        sy_im[c0 + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let mut inv_dr = F::new(0.0_f32);
                    let mut inv_di = F::new(0.0_f32);
                    if lane < jb {
                        let dr = sa_re[lane * ZSOLVE_TRSV_SMEM_STRIDE + lane];
                        let di = sa_im[lane * ZSOLVE_TRSV_SMEM_STRIDE + lane];
                        inv_dr = zinv_re::<F>(dr, di);
                        inv_di = zinv_im::<F>(dr, di);
                    }
                    let mut step = 0usize;
                    while step < jb {
                        let k = if step < jb {
                            jb - 1usize - step
                        } else {
                            0usize
                        };
                        if lane == k {
                            let nr = xr * inv_dr - xi * inv_di;
                            let ni = xr * inv_di + xi * inv_dr;
                            xr = nr;
                            xi = ni;
                        }
                        let xkr = plane_shuffle(xr, k as u32);
                        let xki = plane_shuffle(xi, k as u32);
                        if lane < k {
                            let ur = sa_re[k * ZSOLVE_TRSV_SMEM_STRIDE + lane];
                            let ui = sa_im[k * ZSOLVE_TRSV_SMEM_STRIDE + lane];
                            xr -= ur * xkr - ui * xki;
                            xi -= ur * xki + ui * xkr;
                        }
                        step += 1usize;
                    }
                    if lane < jb {
                        sy_re[c0 + lane] = xr;
                        sy_im[c0 + lane] = xi;
                    }
                }
                sync_cube();
            } else {
                let mut step = 0usize;
                while step < jb {
                    let k_raw = jb - 1usize - step;
                    let k = if step < jb && k_raw < ZSOLVE_TRSV_PANEL {
                        k_raw
                    } else {
                        0usize
                    };
                    let sy_idx = if c0 + k < ZSOLVE_MED_K {
                        c0 + k
                    } else {
                        0usize
                    };
                    if tid == k {
                        let dr = sa_re[k * ZSOLVE_TRSV_SMEM_STRIDE + k];
                        let di = sa_im[k * ZSOLVE_TRSV_SMEM_STRIDE + k];
                        let ir = zinv_re::<F>(dr, di);
                        let ii = zinv_im::<F>(dr, di);
                        let xr = sy_re[sy_idx];
                        let xi = sy_im[sy_idx];
                        sy_re[sy_idx] = xr * ir - xi * ii;
                        sy_im[sy_idx] = xr * ii + xi * ir;
                    }
                    sync_cube();
                    let xkr = sy_re[sy_idx];
                    let xki = sy_im[sy_idx];
                    if tid < k {
                        let ur = sa_re[k * ZSOLVE_TRSV_SMEM_STRIDE + tid];
                        let ui = sa_im[k * ZSOLVE_TRSV_SMEM_STRIDE + tid];
                        sy_re[c0 + tid] -= ur * xkr - ui * xki;
                        sy_im[c0 + tid] -= ur * xki + ui * xkr;
                    }
                    sync_cube();
                    step += 1usize;
                }
            }

            // Update remaining upper rows sy[0..c0] with coalesced column reads.
            let mut r = tid;
            while r < c0 {
                let col_base = val_off + r + c0 * nrows;
                let mut acc_r = F::new(0.0_f32);
                let mut acc_i = F::new(0.0_f32);
                let mut k = 0usize;
                while k < jb {
                    let g = col_base + k * nrows;
                    let ur = l_re[g];
                    let ui = l_im[g];
                    let xkr = sy_re[c0 + k];
                    let xki = sy_im[c0 + k];
                    acc_r += ur * xkr - ui * xki;
                    acc_i += ur * xki + ui * xkr;
                    k += 1usize;
                }
                sy_re[r] -= acc_r;
                sy_im[r] -= acc_i;
                r += 256usize;
            }

            p_step += 1usize;
        }
    } else {
        // Backward Trans/ConjTrans: unit upper-triangular op(L_11) * x = y, then reverse swaps.
        let num_panels = (k_s + ZSOLVE_TRSV_PANEL - 1usize) / ZSOLVE_TRSV_PANEL;
        let mut p_step = 0usize;
        while p_step < num_panels {
            let p = if p_step < num_panels {
                num_panels - 1usize - p_step
            } else {
                0usize
            };
            let c0 = p * ZSOLVE_TRSV_PANEL;
            let rem = k_s - c0;
            let mut jb = rem;
            if jb > ZSOLVE_TRSV_PANEL {
                jb = ZSOLVE_TRSV_PANEL;
            }

            // 1. Subtract already-solved sy[c0+jb..k_s] into sy[c0..c0+jb] via coalesced column dots.
            let tail_start = c0 + jb;
            if tail_start < k_s {
                if comptime!(use_plane) {
                    let k0 = warp * 2usize;
                    let b0 = val_off + (c0 + k0) * nrows;
                    let b1 = b0 + nrows;
                    let mut ar0 = F::new(0.0_f32);
                    let mut ai0 = F::new(0.0_f32);
                    let mut ar1 = F::new(0.0_f32);
                    let mut ai1 = F::new(0.0_f32);
                    let mut r = tail_start + lane;
                    while r < k_s {
                        let xr = sy_re[r];
                        let xi = sy_im[r];
                        let l0r = l_re[b0 + r];
                        let mut l0i = l_im[b0 + r];
                        let l1r = l_re[b1 + r];
                        let mut l1i = l_im[b1 + r];
                        if comptime!(op_mode == 2u32) {
                            l0i = -l0i;
                            l1i = -l1i;
                        }
                        ar0 += l0r * xr - l0i * xi;
                        ai0 += l0r * xi + l0i * xr;
                        ar1 += l1r * xr - l1i * xi;
                        ai1 += l1r * xi + l1i * xr;
                        r += 32usize;
                    }
                    let d0r = plane_sum(ar0);
                    let d0i = plane_sum(ai0);
                    let d1r = plane_sum(ar1);
                    let d1i = plane_sum(ai1);
                    if lane == 0 {
                        sy_re[c0 + k0] -= d0r;
                        sy_im[c0 + k0] -= d0i;
                        sy_re[c0 + k0 + 1usize] -= d1r;
                        sy_im[c0 + k0 + 1usize] -= d1i;
                    }
                } else {
                    let mut step = 0usize;
                    while step < 2usize {
                        let k = warp + step * 8usize;
                        let mut acc_r = F::new(0.0_f32);
                        let mut acc_i = F::new(0.0_f32);
                        if k < jb {
                            let col_base = val_off + (c0 + k) * nrows;
                            let mut r = tail_start + lane;
                            while r < k_s {
                                let lr = l_re[col_base + r];
                                let mut li = l_im[col_base + r];
                                if comptime!(op_mode == 2u32) {
                                    li = -li;
                                }
                                let xr = sy_re[r];
                                let xi = sy_im[r];
                                acc_r += lr * xr - li * xi;
                                acc_i += lr * xi + li * xr;
                                r += 32usize;
                            }
                        }
                        let wbase = warp * 32usize;
                        sred_re[wbase + lane] = acc_r;
                        sred_im[wbase + lane] = acc_i;
                        sync_cube();
                        if lane < 16usize {
                            sred_re[wbase + lane] =
                                sred_re[wbase + lane] + sred_re[wbase + lane + 16usize];
                            sred_im[wbase + lane] =
                                sred_im[wbase + lane] + sred_im[wbase + lane + 16usize];
                        }
                        sync_cube();
                        if lane < 8usize {
                            sred_re[wbase + lane] =
                                sred_re[wbase + lane] + sred_re[wbase + lane + 8usize];
                            sred_im[wbase + lane] =
                                sred_im[wbase + lane] + sred_im[wbase + lane + 8usize];
                        }
                        sync_cube();
                        if lane < 4usize {
                            sred_re[wbase + lane] =
                                sred_re[wbase + lane] + sred_re[wbase + lane + 4usize];
                            sred_im[wbase + lane] =
                                sred_im[wbase + lane] + sred_im[wbase + lane + 4usize];
                        }
                        sync_cube();
                        if lane < 2usize {
                            sred_re[wbase + lane] =
                                sred_re[wbase + lane] + sred_re[wbase + lane + 2usize];
                            sred_im[wbase + lane] =
                                sred_im[wbase + lane] + sred_im[wbase + lane + 2usize];
                        }
                        sync_cube();
                        if k < jb && lane == 0 {
                            sy_re[c0 + k] -= sred_re[wbase] + sred_re[wbase + 1usize];
                            sy_im[c0 + k] -= sred_im[wbase] + sred_im[wbase + 1usize];
                        }
                        sync_cube();
                        step += 1usize;
                    }
                }
            }

            // 2. Load strict lower triangle L_11[c0+lane, c0+r] (r < lane) into sa[lane * 17 + r].
            if lane < jb {
                let mut r = warp;
                while r < lane {
                    let g = val_off + (c0 + lane) + (c0 + r) * nrows;
                    sa_re[lane * ZSOLVE_TRSV_SMEM_STRIDE + r] = l_re[g];
                    sa_im[lane * ZSOLVE_TRSV_SMEM_STRIDE + r] = l_im[g];
                    r += 8usize;
                }
            }
            sync_cube();

            // 3. Solve jb x jb unit upper-triangular op(L_11) panel.
            if comptime!(use_plane) {
                if warp == 0 {
                    let mut xr = if lane < jb {
                        sy_re[c0 + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let mut xi = if lane < jb {
                        sy_im[c0 + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let mut step = 0usize;
                    while step < jb {
                        let k = if step < jb {
                            jb - 1usize - step
                        } else {
                            0usize
                        };
                        let xkr = plane_shuffle(xr, k as u32);
                        let xki = plane_shuffle(xi, k as u32);
                        if lane < k {
                            let lr = sa_re[k * ZSOLVE_TRSV_SMEM_STRIDE + lane];
                            let mut li = sa_im[k * ZSOLVE_TRSV_SMEM_STRIDE + lane];
                            if comptime!(op_mode == 2u32) {
                                li = -li;
                            }
                            xr -= lr * xkr - li * xki;
                            xi -= lr * xki + li * xkr;
                        }
                        step += 1usize;
                    }
                    if lane < jb {
                        sy_re[c0 + lane] = xr;
                        sy_im[c0 + lane] = xi;
                    }
                }
                sync_cube();
            } else {
                let mut step = 0usize;
                while step < jb {
                    let k_raw = jb - 1usize - step;
                    let k = if step < jb && k_raw < ZSOLVE_TRSV_PANEL {
                        k_raw
                    } else {
                        0usize
                    };
                    let sy_idx = if c0 + k < ZSOLVE_MED_K {
                        c0 + k
                    } else {
                        0usize
                    };
                    let xkr = sy_re[sy_idx];
                    let xki = sy_im[sy_idx];
                    if tid < k {
                        let lr = sa_re[k * ZSOLVE_TRSV_SMEM_STRIDE + tid];
                        let mut li = sa_im[k * ZSOLVE_TRSV_SMEM_STRIDE + tid];
                        if comptime!(op_mode == 2u32) {
                            li = -li;
                        }
                        sy_re[c0 + tid] -= lr * xkr - li * xki;
                        sy_im[c0 + tid] -= lr * xki + li * xkr;
                    }
                    sync_cube();
                    step += 1usize;
                }
            }

            p_step += 1usize;
        }

        if tid == 0 {
            let mut step = 0usize;
            while step < k_s {
                let i_raw = k_s - 1usize - step;
                let i = if step < k_s && i_raw < ZSOLVE_MED_K {
                    i_raw
                } else {
                    0usize
                };
                let piv_idx = if col_start + i < pivots.len() {
                    col_start + i
                } else {
                    0usize
                };
                let p_raw = pivots[piv_idx] as usize;
                let p = if p_raw < ZSOLVE_MED_K { p_raw } else { 0usize };
                if p != i {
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

    let mut out = tid;
    while out < k_s {
        y_re[y_base + out] = sy_re[out];
        y_im[y_base + out] = sy_im[out];
        out += 256usize;
    }
}

/// Level-batched tiled complex LU forward GEMV (`NoTrans`: `fwd_work = L_21 * y_1`).
/// `32 x 8` CTA computes `32` coalesced rows across `8` parallel K-slices.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_fwd_gemv_nt_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    y_re: &[F],
    y_im: &[F],
    fw_re: &mut [F],
    fw_im: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    ld_y: u32,
    ld_work: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let y_base = rhs * (ld_y as usize);
    let w_base = rhs * (ld_work as usize);

    let s = tiles[bidx * 2usize] as usize;
    let r0 = tiles[bidx * 2usize + 1usize] as usize;

    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let ncols = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let fwd_off = snode_meta[m + 8usize] as usize;
    let m_off = nrows - ncols;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let row = r0 + tx;
    let valid_row = row < m_off;

    let mut p_re = Shared::<[F]>::new_slice(comptime!(ZSOLVE_GEMV_KSLICES * ZSOLVE_GEMV_STRIDE));
    let mut p_im = Shared::<[F]>::new_slice(comptime!(ZSOLVE_GEMV_KSLICES * ZSOLVE_GEMV_STRIDE));
    let zero = F::new(0.0_f32);
    let mut acc_r = zero;
    let mut acc_i = zero;

    if valid_row {
        let mut col = ty;
        let mut a_idx = val_off + (ncols + row) + ty * nrows;
        let col_step = ZSOLVE_GEMV_KSLICES * nrows;
        let y_off = y_base + col_start;
        while col < ncols {
            let lr = l_re[a_idx];
            let li = l_im[a_idx];
            let yr = y_re[y_off + col];
            let yi = y_im[y_off + col];
            acc_r += lr * yr - li * yi;
            acc_i += lr * yi + li * yr;
            a_idx += col_step;
            col += ZSOLVE_GEMV_KSLICES;
        }
    }

    p_re[ty * ZSOLVE_GEMV_STRIDE + tx] = acc_r;
    p_im[ty * ZSOLVE_GEMV_STRIDE + tx] = acc_i;
    sync_cube();

    if ty == 0 && valid_row {
        let sum_r = p_re[tx]
            + p_re[ZSOLVE_GEMV_STRIDE + tx]
            + p_re[2usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_re[3usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_re[4usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_re[5usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_re[6usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_re[7usize * ZSOLVE_GEMV_STRIDE + tx];
        let sum_i = p_im[tx]
            + p_im[ZSOLVE_GEMV_STRIDE + tx]
            + p_im[2usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_im[3usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_im[4usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_im[5usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_im[6usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_im[7usize * ZSOLVE_GEMV_STRIDE + tx];
        fw_re[w_base + fwd_off + row] = sum_r;
        fw_im[w_base + fwd_off + row] = sum_i;
    }
}

/// Level-batched tiled complex LU forward GEMV (`Trans`/`ConjTrans`: `fwd_work = op(U_12) * y_1`).
/// `256` threads (`8` warps x `2` rows = `16` rows/CTA) cache `256`-element chunks of `y_1`
/// in SMEM and stream `U_12` (`k_s x m_off` col-major) with 100% coalesced reads.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zlu_fwd_gemv_t_kernel<F: Float>(
    u_re: &[F],
    u_im: &[F],
    y_re: &[F],
    y_im: &[F],
    fw_re: &mut [F],
    fw_im: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    ld_y: u32,
    ld_work: u32,
    #[comptime] is_conj: bool,
    #[comptime] use_plane: bool,
    #[comptime] sred_len: usize,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let y_col = rhs * (ld_y as usize);
    let w_base = rhs * (ld_work as usize);

    let s = tiles[bidx * 2usize] as usize;
    let r0 = tiles[bidx * 2usize + 1usize] as usize;

    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let ncols = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let u_off = snode_meta[m + 4usize] as usize;
    let fwd_off = snode_meta[m + 8usize] as usize;
    let m_off = nrows - ncols;

    let tid = UNIT_POS_X as usize;
    let warp = tid >> 5usize;
    let lane = tid & 31usize;
    let row0 = r0 + warp * 2usize;
    let row1 = row0 + 1usize;
    let valid0 = row0 < m_off;
    let valid1 = row1 < m_off;

    let mut sy_re = Shared::<[F]>::new_slice(256usize);
    let mut sy_im = Shared::<[F]>::new_slice(256usize);
    let mut sr_re = Shared::<[F]>::new_slice(comptime!(sred_len));
    let mut sr_im = Shared::<[F]>::new_slice(comptime!(sred_len));

    let zero = F::new(0.0_f32);
    let mut acc0_r = zero;
    let mut acc0_i = zero;
    let mut acc1_r = zero;
    let mut acc1_i = zero;

    let u_col0 = u_off + row0 * ncols;
    let u_col1 = u_off + row1 * ncols;

    let mut k_base = 0usize;
    while k_base < ncols {
        let gk = k_base + tid;
        if gk < ncols {
            sy_re[tid] = y_re[y_col + col_start + gk];
            sy_im[tid] = y_im[y_col + col_start + gk];
        } else {
            sy_re[tid] = zero;
            sy_im[tid] = zero;
        }
        sync_cube();

        let rem = ncols - k_base;
        let mut chunk = 256usize;
        if rem < 256usize {
            chunk = rem;
        }
        let mut j = lane;
        while j < chunk {
            let yr = sy_re[j];
            let yi = sy_im[j];
            if valid0 {
                let ur = u_re[u_col0 + k_base + j];
                let mut ui = u_im[u_col0 + k_base + j];
                if comptime!(is_conj) {
                    ui = -ui;
                }
                acc0_r += ur * yr - ui * yi;
                acc0_i += ur * yi + ui * yr;
            }
            if valid1 {
                let ur = u_re[u_col1 + k_base + j];
                let mut ui = u_im[u_col1 + k_base + j];
                if comptime!(is_conj) {
                    ui = -ui;
                }
                acc1_r += ur * yr - ui * yi;
                acc1_i += ur * yi + ui * yr;
            }
            j += 32usize;
        }
        sync_cube();
        k_base += 256usize;
    }

    if comptime!(use_plane) {
        let sum0_r = plane_sum(acc0_r);
        let sum0_i = plane_sum(acc0_i);
        let sum1_r = plane_sum(acc1_r);
        let sum1_i = plane_sum(acc1_i);
        if lane == 0 {
            if valid0 {
                fw_re[w_base + fwd_off + row0] = sum0_r;
                fw_im[w_base + fwd_off + row0] = sum0_i;
            }
            if valid1 {
                fw_re[w_base + fwd_off + row1] = sum1_r;
                fw_im[w_base + fwd_off + row1] = sum1_i;
            }
        }
    } else {
        sr_re[tid] = acc0_r;
        sr_im[tid] = acc0_i;
        sync_cube();
        let mut stride = 16usize;
        while stride >= 1usize {
            if lane < stride {
                let or = sr_re[tid + stride];
                let oi = sr_im[tid + stride];
                sr_re[tid] = sr_re[tid] + or;
                sr_im[tid] = sr_im[tid] + oi;
            }
            sync_cube();
            stride >>= 1usize;
        }
        if lane == 0 && valid0 {
            fw_re[w_base + fwd_off + row0] = sr_re[tid];
            fw_im[w_base + fwd_off + row0] = sr_im[tid];
        }
        sync_cube();

        sr_re[tid] = acc1_r;
        sr_im[tid] = acc1_i;
        sync_cube();
        let mut stride2 = 16usize;
        while stride2 >= 1usize {
            if lane < stride2 {
                let or = sr_re[tid + stride2];
                let oi = sr_im[tid + stride2];
                sr_re[tid] = sr_re[tid] + or;
                sr_im[tid] = sr_im[tid] + oi;
            }
            sync_cube();
            stride2 >>= 1usize;
        }
        if lane == 0 && valid1 {
            fw_re[w_base + fwd_off + row1] = sr_re[tid];
            fw_im[w_base + fwd_off + row1] = sr_im[tid];
        }
    }
}

/// Level-batched tiled complex LU backward GEMV (`NoTrans`: `y_1 -= U_12 * y_off`).
/// `32 x 8` CTA computes `32` coalesced rows of `U_12` (`k_s x m_off` col-major) across `8` K-slices.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_bwd_gemv_nt_kernel<F: Float>(
    u_re: &[F],
    u_im: &[F],
    snode_rows: &[u32],
    y_re: &mut [F],
    y_im: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    ld_y: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let y_col = rhs * (ld_y as usize);

    let s = tiles[bidx * 2usize] as usize;
    let r0 = tiles[bidx * 2usize + 1usize] as usize;

    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let ncols = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let u_off = snode_meta[m + 4usize] as usize;
    let row_off = snode_meta[m + 6usize] as usize;
    let m_off = nrows - ncols;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let row = r0 + tx;
    let valid_row = row < ncols;

    let mut p_re = Shared::<[F]>::new_slice(comptime!(ZSOLVE_GEMV_KSLICES * ZSOLVE_GEMV_STRIDE));
    let mut p_im = Shared::<[F]>::new_slice(comptime!(ZSOLVE_GEMV_KSLICES * ZSOLVE_GEMV_STRIDE));
    let zero = F::new(0.0_f32);
    let mut acc_r = zero;
    let mut acc_i = zero;

    if valid_row {
        let mut col = ty;
        let mut u_idx = u_off + row + ty * ncols;
        let col_step = ZSOLVE_GEMV_KSLICES * ncols;
        while col < m_off {
            let sr_idx = if row_off + ncols + col < snode_rows.len() {
                row_off + ncols + col
            } else {
                0usize
            };
            let glob_r = snode_rows[sr_idx] as usize;
            let y_idx = if y_col + glob_r < y_re.len() {
                y_col + glob_r
            } else {
                0usize
            };
            let ur = u_re[u_idx];
            let ui = u_im[u_idx];
            let yr = y_re[y_idx];
            let yi = y_im[y_idx];
            acc_r += ur * yr - ui * yi;
            acc_i += ur * yi + ui * yr;
            u_idx += col_step;
            col += ZSOLVE_GEMV_KSLICES;
        }
    }

    p_re[ty * ZSOLVE_GEMV_STRIDE + tx] = acc_r;
    p_im[ty * ZSOLVE_GEMV_STRIDE + tx] = acc_i;
    sync_cube();

    if ty == 0 && valid_row {
        let sum_r = p_re[tx]
            + p_re[ZSOLVE_GEMV_STRIDE + tx]
            + p_re[2usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_re[3usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_re[4usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_re[5usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_re[6usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_re[7usize * ZSOLVE_GEMV_STRIDE + tx];
        let sum_i = p_im[tx]
            + p_im[ZSOLVE_GEMV_STRIDE + tx]
            + p_im[2usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_im[3usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_im[4usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_im[5usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_im[6usize * ZSOLVE_GEMV_STRIDE + tx]
            + p_im[7usize * ZSOLVE_GEMV_STRIDE + tx];
        let dst = y_col + col_start + row;
        y_re[dst] = y_re[dst] - sum_r;
        y_im[dst] = y_im[dst] - sum_i;
    }
}

/// Level-batched tiled complex LU backward GEMV (`Trans`/`ConjTrans`: `y_1 -= op(L_21) * y_off`).
/// `256` threads (`8` warps x `2` cols = `16` cols/CTA) cooperatively gather `256`-element
/// chunks of `y_off` into SMEM and stream `L_21` with 100% coalesced reads.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_zlu_bwd_gemv_t_kernel<F: Float>(
    l_re: &[F],
    l_im: &[F],
    snode_rows: &[u32],
    y_re: &mut [F],
    y_im: &mut [F],
    snode_meta: &[u32],
    tiles: &[u32],
    num_tiles: u32,
    ld_y: u32,
    #[comptime] is_conj: bool,
    #[comptime] use_plane: bool,
    #[comptime] sred_len: usize,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_tiles as usize {
        terminate!();
    }
    let rhs = CUBE_POS_Z as usize;
    let y_col = rhs * (ld_y as usize);

    let s = tiles[bidx * 2usize] as usize;
    let c0 = tiles[bidx * 2usize + 1usize] as usize;

    let m = s * 9usize;
    let col_start = snode_meta[m] as usize;
    let ncols = snode_meta[m + 1usize] as usize;
    let nrows = snode_meta[m + 2usize] as usize;
    let val_off = snode_meta[m + 3usize] as usize;
    let row_off = snode_meta[m + 6usize] as usize;
    let m_off = nrows - ncols;

    let tid = UNIT_POS_X as usize;
    let warp = tid >> 5usize;
    let lane = tid & 31usize;
    let col0 = c0 + warp * 2usize;
    let col1 = col0 + 1usize;
    let valid0 = col0 < ncols;
    let valid1 = col1 < ncols;

    let mut sy_re = Shared::<[F]>::new_slice(256usize);
    let mut sy_im = Shared::<[F]>::new_slice(256usize);
    let mut sr_re = Shared::<[F]>::new_slice(comptime!(sred_len));
    let mut sr_im = Shared::<[F]>::new_slice(comptime!(sred_len));

    let zero = F::new(0.0_f32);
    let mut acc0_r = zero;
    let mut acc0_i = zero;
    let mut acc1_r = zero;
    let mut acc1_i = zero;

    let l_col0 = val_off + ncols + col0 * nrows;
    let l_col1 = val_off + ncols + col1 * nrows;

    let mut r_base = 0usize;
    while r_base < m_off {
        let gr = r_base + tid;
        if gr < m_off {
            let glob_r = snode_rows[row_off + ncols + gr] as usize;
            sy_re[tid] = y_re[y_col + glob_r];
            sy_im[tid] = y_im[y_col + glob_r];
        } else {
            sy_re[tid] = zero;
            sy_im[tid] = zero;
        }
        sync_cube();

        let rem = m_off - r_base;
        let mut chunk = 256usize;
        if rem < 256usize {
            chunk = rem;
        }
        let mut j = lane;
        while j < chunk {
            let yr = sy_re[j];
            let yi = sy_im[j];
            if valid0 {
                let lr = l_re[l_col0 + r_base + j];
                let mut li = l_im[l_col0 + r_base + j];
                if comptime!(is_conj) {
                    li = -li;
                }
                acc0_r += lr * yr - li * yi;
                acc0_i += lr * yi + li * yr;
            }
            if valid1 {
                let lr = l_re[l_col1 + r_base + j];
                let mut li = l_im[l_col1 + r_base + j];
                if comptime!(is_conj) {
                    li = -li;
                }
                acc1_r += lr * yr - li * yi;
                acc1_i += lr * yi + li * yr;
            }
            j += 32usize;
        }
        sync_cube();
        r_base += 256usize;
    }

    if comptime!(use_plane) {
        let sum0_r = plane_sum(acc0_r);
        let sum0_i = plane_sum(acc0_i);
        let sum1_r = plane_sum(acc1_r);
        let sum1_i = plane_sum(acc1_i);
        if lane == 0 {
            if valid0 {
                let dst = y_col + col_start + col0;
                y_re[dst] = y_re[dst] - sum0_r;
                y_im[dst] = y_im[dst] - sum0_i;
            }
            if valid1 {
                let dst = y_col + col_start + col1;
                y_re[dst] = y_re[dst] - sum1_r;
                y_im[dst] = y_im[dst] - sum1_i;
            }
        }
    } else {
        sr_re[tid] = acc0_r;
        sr_im[tid] = acc0_i;
        sync_cube();
        let mut stride = 16usize;
        while stride >= 1usize {
            if lane < stride {
                let or = sr_re[tid + stride];
                let oi = sr_im[tid + stride];
                sr_re[tid] = sr_re[tid] + or;
                sr_im[tid] = sr_im[tid] + oi;
            }
            sync_cube();
            stride >>= 1usize;
        }
        if lane == 0 && valid0 {
            let dst = y_col + col_start + col0;
            y_re[dst] = y_re[dst] - sr_re[tid];
            y_im[dst] = y_im[dst] - sr_im[tid];
        }
        sync_cube();

        sr_re[tid] = acc1_r;
        sr_im[tid] = acc1_i;
        sync_cube();
        let mut stride2 = 16usize;
        while stride2 >= 1usize {
            if lane < stride2 {
                let or = sr_re[tid + stride2];
                let oi = sr_im[tid + stride2];
                sr_re[tid] = sr_re[tid] + or;
                sr_im[tid] = sr_im[tid] + oi;
            }
            sync_cube();
            stride2 >>= 1usize;
        }
        if lane == 0 && valid1 {
            let dst = y_col + col_start + col1;
            y_re[dst] = y_re[dst] - sr_re[tid];
            y_im[dst] = y_im[dst] - sr_im[tid];
        }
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
    graph_capture: bool,
    // Declared BEFORE all device buffers so cached CUDA/HIP graphs and streams are destroyed
    // while referenced device memory is still valid.
    factorize_graph: CachedGraph,
    solve_graphs: [Mutex<CachedGraph>; 3],
    streams: StreamPool,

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
    level_zero_chunks_dev: Vec<(DeviceVec<u32>, usize)>,
    level_extend_chunks_dev: Vec<Vec<(DeviceVec<u32>, usize)>>,
    level_small_factor_dev: Vec<(DeviceVec<u32>, usize)>,
    level_med_factor_dev: Vec<(DeviceVec<u32>, usize)>,
    level_u12_tiles_dev: Vec<(DeviceVec<u32>, usize)>,
    level_l21_tiles_dev: Vec<(DeviceVec<u32>, usize)>,
    level_schur_tasks_dev: Vec<(DeviceVec<u32>, usize)>,
    level_schur64_tasks_dev: Vec<(DeviceVec<u32>, usize)>,
    level_large_schur: Vec<Vec<usize>>,
    level_large_factor: Vec<Vec<usize>>,
    level_large_plans: Vec<ZluLargeLevelPlan>,
    use_warp_u12: bool,
    use_warp_l21: bool,
    use_med_smem: bool,
    level_solve_small_dev: Vec<(DeviceVec<u32>, usize)>,
    level_solve_med_trsv_dev: Vec<(DeviceVec<u32>, usize)>,
    level_solve_huge_trsv: Vec<Vec<usize>>,
    level_solve_fwd_nt_tiles_dev: Vec<(DeviceVec<u32>, usize)>,
    level_solve_fwd_t_tiles_dev: Vec<(DeviceVec<u32>, usize)>,
    level_solve_bwd_nt_tiles_dev: Vec<(DeviceVec<u32>, usize)>,
    level_solve_bwd_t_tiles_dev: Vec<(DeviceVec<u32>, usize)>,
    level_small_solve_dev: Vec<(DeviceVec<u32>, usize)>,
    level_large_solve: Vec<Vec<usize>>,

    // Preallocated single-RHS solve workspace (avoids per-solve GPU allocations).
    solve_y_re: DeviceVec<F>,
    solve_y_im: DeviceVec<F>,
    solve_fw_re: DeviceVec<F>,
    solve_fw_im: DeviceVec<F>,
}

#[derive(Clone, Copy)]
enum ZluPanelMode {
    /// 2-barrier SMEM panel (`m_rem <= 176`, `jb <= 32` f32 / `<= 16` f64, `CubeDim(192)`).
    Smem176,
    /// 2-barrier SMEM panel (`m_rem <= 368`, `jb <= 16` f32 only, `CubeDim(256)`).
    Smem368,
    /// Register-resident panel (`m_rem <= 256`, `jb <= 32` f32 / `<= 16` f64, `CubeDim(256)`).
    Reg256,
    /// Register-resident panel (`m_rem <= 512`, `jb <= 16`, `CubeDim(512)`).
    Reg512,
}

struct ZluA11StepPlan {
    j0: usize,
    jb: usize,
    panel_mode: ZluPanelMode,
    corner_snodes: Option<(DeviceVec<u32>, usize)>,
    panel_snodes: Option<(DeviceVec<u32>, usize)>,
    swap_trsm_tiles: Option<(DeviceVec<u32>, usize)>,
    trail_gemm_tasks: Option<(DeviceVec<u32>, usize)>,
}

struct ZluOffDiagStepPlan {
    j0: usize,
    u12_trsm_tiles: Option<(DeviceVec<u32>, usize)>,
    u12_gemm_tasks: Option<(DeviceVec<u32>, usize)>,
    l21_trsm_tiles: Option<(DeviceVec<u32>, usize)>,
    l21_gemm_tasks: Option<(DeviceVec<u32>, usize)>,
}

struct ZluLargeLevelPlan {
    active: bool,
    a11_steps: Vec<ZluA11StepPlan>,
    left_laswp_tasks: Option<(DeviceVec<u32>, usize)>,
    a11_fallback: Vec<usize>,
    u12_laswp_tiles: Option<(DeviceVec<u32>, usize)>,
    offdiag_steps: Vec<ZluOffDiagStepPlan>,
    cb_schur_tasks: Option<(DeviceVec<u32>, usize)>,
    cb_schur_use_64: bool,
    cb_schur_fallback: Vec<usize>,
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

    /// Enable or disable GPU graph capture/replay for repeated [`factorize`](Self::factorize) and
    /// single-RHS [`solve`](Self::solve) / [`solve_op`](Self::solve_op) calls.
    pub fn set_graph_capture(&mut self, enable: bool) {
        self.graph_capture = enable;
        if !enable {
            self.factorize_graph.invalidate();
            for slot in &self.solve_graphs {
                if let Ok(mut g) = slot.lock() {
                    g.invalidate();
                }
            }
        }
    }

    /// Return whether GPU graph capture/replay is currently enabled on this solver.
    pub fn graph_capture(&self) -> bool {
        self.graph_capture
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
        let mut level_zero_chunks_dev = Vec::with_capacity(num_levels);
        let mut level_extend_chunks_dev = Vec::with_capacity(num_levels);
        let mut level_small_factor_dev = Vec::with_capacity(num_levels);
        let mut level_med_factor_dev = Vec::with_capacity(num_levels);
        let (use_plane_raw, num_warps) = plane_reduce_params(client);
        let use_plane = use_plane_raw && num_warps == 8;
        let hw = &client.properties().hardware;
        let max_smem = hw.max_shared_memory_size;
        let elem_bytes = core::mem::size_of::<F>();
        let is_f32 = elem_bytes == 4;
        let use_warp_l21 = use_plane && (is_f32 || max_smem >= 28_672);
        let use_warp_u12 = use_plane && max_smem >= if is_f32 { 20_480 } else { 36_864 };
        let use_med_smem = use_plane && max_smem >= if is_f32 { 36_864 } else { 45_056 };
        let can_large_offdiag = use_warp_u12 && use_warp_l21;
        let corner_dim = if is_f32 { 64usize } else { 32usize };
        let can_corner =
            use_plane && 2 * corner_dim * (corner_dim + 1) * elem_bytes + 256 <= max_smem;
        let can_reg_256 = use_plane;
        let can_reg_512 = use_plane && hw.max_units_per_cube >= 512 && hw.max_cube_dim.0 >= 512;
        let can_smem_176 = use_plane && max_smem >= 46_080;
        let can_smem_368 = use_plane && is_f32 && max_smem >= 48_128;
        let can_swap_trsm = use_plane && max_smem >= if is_f32 { 16_384 } else { 28_672 };
        let can_batched_a11 = can_corner && can_swap_trsm && can_reg_256;
        let max_batched_k = if !can_batched_a11 {
            0usize
        } else if can_reg_512 {
            512
        } else if can_smem_368 {
            368
        } else {
            256
        };
        let u12_tile_cols = if use_warp_u12 { 16usize } else { 64usize };
        let l21_tile_rows = if use_warp_l21 { 16usize } else { 64usize };

        let mut level_u12_tiles_dev = Vec::with_capacity(num_levels);
        let mut level_l21_tiles_dev = Vec::with_capacity(num_levels);
        let mut level_schur_tasks_dev = Vec::with_capacity(num_levels);
        let mut level_schur64_tasks_dev = Vec::with_capacity(num_levels);
        let mut level_large_schur = Vec::with_capacity(num_levels);
        let mut level_large_factor = Vec::with_capacity(num_levels);
        let mut level_large_plans = Vec::with_capacity(num_levels);
        let mut level_solve_small_dev = Vec::with_capacity(num_levels);
        let mut level_solve_med_trsv_dev = Vec::with_capacity(num_levels);
        let mut level_solve_huge_trsv = Vec::with_capacity(num_levels);
        let mut level_solve_fwd_nt_tiles_dev = Vec::with_capacity(num_levels);
        let mut level_solve_fwd_t_tiles_dev = Vec::with_capacity(num_levels);
        let mut level_solve_bwd_nt_tiles_dev = Vec::with_capacity(num_levels);
        let mut level_solve_bwd_t_tiles_dev = Vec::with_capacity(num_levels);
        let mut level_small_solve_dev = Vec::with_capacity(num_levels);
        let mut level_large_solve = Vec::with_capacity(num_levels);
        let mut has_parallel_large = false;

        for (lvl, snodes_in_lvl) in symbolic.sym.level_snodes.iter().enumerate() {
            let mut zchunks = Vec::new();
            let mut sf = Vec::new();
            let mut mf = Vec::new();
            let mut u12_tiles = Vec::new();
            let mut l21_tiles = Vec::new();
            let mut schur_tasks = Vec::new();
            let mut schur64_tasks = Vec::new();
            let mut lschur = Vec::new();
            let mut lf = Vec::new();
            let mut solve_small = Vec::new();
            let mut solve_med_trsv = Vec::new();
            let mut solve_huge_trsv = Vec::new();
            let mut fwd_nt_tiles = Vec::new();
            let mut fwd_t_tiles = Vec::new();
            let mut bwd_nt_tiles = Vec::new();
            let mut bwd_t_tiles = Vec::new();
            let mut ss = Vec::new();
            let mut ls = Vec::new();

            for &s in snodes_in_lvl {
                let meta = &symbolic.sym.snodes[s];
                let k_s = meta.ncols;
                let m_off = meta.nrows - k_s;

                if m_off > 0 {
                    let total = m_off * m_off;
                    let mut off = 0usize;
                    while off < total {
                        let len = (total - off).min(Z_ZERO_CHUNK_ELEMS);
                        zchunks.push((meta.cb_offset + off) as u32);
                        zchunks.push(len as u32);
                        off += len;
                    }
                }

                if k_s <= SMALL_LU_FACTOR_K {
                    sf.push(s as u32);
                    if m_off > ZLU_FUSED_TRSM_MAX_MOFF {
                        let mut c0 = 0usize;
                        while c0 < m_off {
                            u12_tiles.push(s as u32);
                            u12_tiles.push(c0 as u32);
                            c0 += u12_tile_cols;
                        }
                        let mut r0 = 0usize;
                        while r0 < m_off {
                            l21_tiles.push(s as u32);
                            l21_tiles.push(r0 as u32);
                            r0 += l21_tile_rows;
                        }
                    }
                    if m_off > ZLU_FUSED_CB_MAX_MOFF {
                        if m_off < ZLU_SCHUR64_MIN_MOFF {
                            let ntiles = m_off.div_ceil(ZLU_SCHUR_TILE);
                            for bi in 0..ntiles {
                                for bj in 0..ntiles {
                                    schur_tasks.push(s as u32);
                                    schur_tasks.push(bi as u32);
                                    schur_tasks.push(bj as u32);
                                }
                            }
                        } else if m_off <= ZLU_BATCHED_SCHUR_MAX_MOFF {
                            let ntiles = m_off.div_ceil(ZLU_SCHUR64_TILE);
                            for bi in 0..ntiles {
                                for bj in 0..ntiles {
                                    schur64_tasks.push(s as u32);
                                    schur64_tasks.push(bi as u32);
                                    schur64_tasks.push(bj as u32);
                                }
                            }
                        } else {
                            lschur.push(s);
                        }
                    }
                } else if k_s <= MED_LU_FACTOR_K {
                    mf.push(s as u32);
                    if m_off > 0 {
                        let mut c0 = 0usize;
                        while c0 < m_off {
                            u12_tiles.push(s as u32);
                            u12_tiles.push(c0 as u32);
                            c0 += u12_tile_cols;
                        }
                        let mut r0 = 0usize;
                        while r0 < m_off {
                            l21_tiles.push(s as u32);
                            l21_tiles.push(r0 as u32);
                            r0 += l21_tile_rows;
                        }
                        if m_off < ZLU_SCHUR64_MIN_MOFF {
                            let ntiles = m_off.div_ceil(ZLU_SCHUR_TILE);
                            for bi in 0..ntiles {
                                for bj in 0..ntiles {
                                    schur_tasks.push(s as u32);
                                    schur_tasks.push(bi as u32);
                                    schur_tasks.push(bj as u32);
                                }
                            }
                        } else if m_off <= ZLU_BATCHED_SCHUR_MAX_MOFF {
                            let ntiles = m_off.div_ceil(ZLU_SCHUR64_TILE);
                            for bi in 0..ntiles {
                                for bj in 0..ntiles {
                                    schur64_tasks.push(s as u32);
                                    schur64_tasks.push(bi as u32);
                                    schur64_tasks.push(bj as u32);
                                }
                            }
                        } else {
                            lschur.push(s);
                        }
                    }
                } else {
                    lf.push(s);
                }

                // Multi-CTA coalesced solve bucketing (for nrhs <= ZSOLVE_BATCHED_MAX_NRHS).
                if k_s <= ZSOLVE_SMALL_K && m_off <= ZSOLVE_SMALL_MOFF {
                    solve_small.push(s as u32);
                } else {
                    if k_s <= ZSOLVE_MED_K {
                        solve_med_trsv.push(s as u32);
                    } else {
                        solve_huge_trsv.push(s);
                    }
                    if m_off > 0 {
                        let mut r0 = 0usize;
                        while r0 < m_off {
                            fwd_nt_tiles.push(s as u32);
                            fwd_nt_tiles.push(r0 as u32);
                            r0 += ZSOLVE_GEMV_ROWS;
                        }
                        let mut r0_t = 0usize;
                        while r0_t < m_off {
                            fwd_t_tiles.push(s as u32);
                            fwd_t_tiles.push(r0_t as u32);
                            r0_t += 16;
                        }
                        let mut c0_nt = 0usize;
                        while c0_nt < k_s {
                            bwd_nt_tiles.push(s as u32);
                            bwd_nt_tiles.push(c0_nt as u32);
                            c0_nt += ZSOLVE_GEMV_ROWS;
                        }
                        let mut c0_t = 0usize;
                        while c0_t < k_s {
                            bwd_t_tiles.push(s as u32);
                            bwd_t_tiles.push(c0_t as u32);
                            c0_t += 16;
                        }
                    }
                }

                // Multi-RHS fallback solve bucketing (nrhs > ZSOLVE_BATCHED_MAX_NRHS).
                if k_s <= SMALL_SOLVE_K {
                    ss.push(s as u32);
                } else {
                    ls.push(s);
                }
            }

            let mut large_plan = ZluLargeLevelPlan {
                active: false,
                a11_steps: Vec::new(),
                left_laswp_tasks: None,
                a11_fallback: Vec::new(),
                u12_laswp_tiles: None,
                offdiag_steps: Vec::new(),
                cb_schur_tasks: None,
                cb_schur_use_64: false,
                cb_schur_fallback: Vec::new(),
            };
            if can_large_offdiag && !lf.is_empty() {
                const ZLU_LARGE_TILE64_MIN_CTAS: usize = 48;
                large_plan.active = true;

                // 1. Level-batched A_11 LU factorization steps (k_s <= max_batched_k) + fallback.
                let mut active_a11 = Vec::new();
                for &s in &lf {
                    if symbolic.sym.snodes[s].ncols <= max_batched_k {
                        active_a11.push(s);
                    } else {
                        large_plan.a11_fallback.push(s);
                    }
                }
                let mut left_laswp = Vec::new();
                let mut j0 = 0usize;
                while !active_a11.is_empty() {
                    let mut corner_ids = Vec::new();
                    let mut panel_ids = Vec::new();
                    let mut next_active = Vec::new();
                    let mut max_panel_rem = 0usize;
                    for &s in &active_a11 {
                        let rem = symbolic.sym.snodes[s].ncols - j0;
                        if rem <= corner_dim {
                            corner_ids.push(s as u32);
                        } else {
                            panel_ids.push(s as u32);
                            next_active.push(s);
                            max_panel_rem = max_panel_rem.max(rem);
                        }
                    }
                    let (jb, panel_mode) = if panel_ids.is_empty() {
                        (0usize, ZluPanelMode::Smem176)
                    } else if max_panel_rem <= 176 {
                        (
                            if is_f32 { 32usize } else { 16usize },
                            if can_smem_176 {
                                ZluPanelMode::Smem176
                            } else {
                                ZluPanelMode::Reg256
                            },
                        )
                    } else if is_f32 && can_smem_368 && max_panel_rem <= 368 {
                        (16usize, ZluPanelMode::Smem368)
                    } else if max_panel_rem <= 256 {
                        (if is_f32 { 32usize } else { 16usize }, ZluPanelMode::Reg256)
                    } else {
                        (16usize, ZluPanelMode::Reg512)
                    };

                    let mut swap_trsm = Vec::new();
                    let mut trail_gemm = Vec::new();
                    if !panel_ids.is_empty() {
                        let j1 = j0 + jb;
                        for &s in &next_active {
                            let k_s = symbolic.sym.snodes[s].ncols;
                            debug_assert!(k_s > j1);
                            let rem_after = k_s - j1;
                            let mut col0 = 0usize;
                            while col0 < rem_after {
                                swap_trsm.push(s as u32);
                                swap_trsm.push(col0 as u32);
                                col0 += 16;
                            }
                            let ntiles = rem_after.div_ceil(ZLU_SCHUR_TILE);
                            for bi in 0..ntiles {
                                for bj in 0..ntiles {
                                    trail_gemm.push(s as u32);
                                    trail_gemm.push(bi as u32);
                                    trail_gemm.push(bj as u32);
                                }
                            }
                            left_laswp.push(s as u32);
                            left_laswp.push(j0 as u32);
                            left_laswp.push(jb as u32);
                            left_laswp.push(j1 as u32);
                        }
                    }

                    let corner_cnt = corner_ids.len();
                    let panel_cnt = panel_ids.len();
                    let swap_cnt = swap_trsm.len() / 2;
                    let trail_cnt = trail_gemm.len() / 3;
                    large_plan.a11_steps.push(ZluA11StepPlan {
                        j0,
                        jb,
                        panel_mode,
                        corner_snodes: if corner_cnt > 0 {
                            Some((DeviceVec::from_slice(client, &corner_ids), corner_cnt))
                        } else {
                            None
                        },
                        panel_snodes: if panel_cnt > 0 {
                            Some((DeviceVec::from_slice(client, &panel_ids), panel_cnt))
                        } else {
                            None
                        },
                        swap_trsm_tiles: if swap_cnt > 0 {
                            Some((DeviceVec::from_slice(client, &swap_trsm), swap_cnt))
                        } else {
                            None
                        },
                        trail_gemm_tasks: if trail_cnt > 0 {
                            Some((DeviceVec::from_slice(client, &trail_gemm), trail_cnt))
                        } else {
                            None
                        },
                    });

                    active_a11 = next_active;
                    if jb == 0 {
                        break;
                    }
                    j0 += jb;
                }
                let left_cnt = left_laswp.len() / 4;
                if left_cnt > 0 {
                    large_plan.left_laswp_tasks =
                        Some((DeviceVec::from_slice(client, &left_laswp), left_cnt));
                }

                // 2. Level-batched U_12 laswp + blocked U_12 / L_21 TRSM + GEMM (step 64).
                let mut u12_laswp = Vec::new();
                let mut max_k_moff = 0usize;
                for &s in &lf {
                    let meta = &symbolic.sym.snodes[s];
                    let k_s = meta.ncols;
                    let m_off = meta.nrows - k_s;
                    if m_off == 0 {
                        continue;
                    }
                    max_k_moff = max_k_moff.max(k_s);
                    let mut col0 = 0usize;
                    while col0 < m_off {
                        u12_laswp.push(s as u32);
                        u12_laswp.push(col0 as u32);
                        col0 += 32;
                    }
                }
                let u12_laswp_cnt = u12_laswp.len() / 2;
                if u12_laswp_cnt > 0 {
                    large_plan.u12_laswp_tiles =
                        Some((DeviceVec::from_slice(client, &u12_laswp), u12_laswp_cnt));
                }

                let mut oj0 = 0usize;
                while oj0 < max_k_moff {
                    let mut u12_trsm = Vec::new();
                    let mut u12_gemm = Vec::new();
                    let mut l21_trsm = Vec::new();
                    let mut l21_gemm = Vec::new();
                    let oj1 = oj0 + 64;
                    for &s in &lf {
                        let meta = &symbolic.sym.snodes[s];
                        let k_s = meta.ncols;
                        let m_off = meta.nrows - k_s;
                        if m_off == 0 || k_s <= oj0 {
                            continue;
                        }
                        let mut col0 = 0usize;
                        while col0 < m_off {
                            u12_trsm.push(s as u32);
                            u12_trsm.push(col0 as u32);
                            col0 += 16;
                        }
                        let mut row0 = 0usize;
                        while row0 < m_off {
                            l21_trsm.push(s as u32);
                            l21_trsm.push(row0 as u32);
                            row0 += 16;
                        }
                        if k_s > oj1 {
                            let k_rem = k_s - oj1;
                            let nr_u = k_rem.div_ceil(ZLU_SCHUR_TILE);
                            let nc_u = m_off.div_ceil(ZLU_SCHUR_TILE);
                            for bi in 0..nr_u {
                                for bj in 0..nc_u {
                                    u12_gemm.push(s as u32);
                                    u12_gemm.push(bi as u32);
                                    u12_gemm.push(bj as u32);
                                }
                            }
                            let nr_l = m_off.div_ceil(ZLU_SCHUR_TILE);
                            let nc_l = k_rem.div_ceil(ZLU_SCHUR_TILE);
                            for bi in 0..nr_l {
                                for bj in 0..nc_l {
                                    l21_gemm.push(s as u32);
                                    l21_gemm.push(bi as u32);
                                    l21_gemm.push(bj as u32);
                                }
                            }
                        }
                    }
                    let u12_tc = u12_trsm.len() / 2;
                    let u12_gc = u12_gemm.len() / 3;
                    let l21_tc = l21_trsm.len() / 2;
                    let l21_gc = l21_gemm.len() / 3;
                    large_plan.offdiag_steps.push(ZluOffDiagStepPlan {
                        j0: oj0,
                        u12_trsm_tiles: if u12_tc > 0 {
                            Some((DeviceVec::from_slice(client, &u12_trsm), u12_tc))
                        } else {
                            None
                        },
                        u12_gemm_tasks: if u12_gc > 0 {
                            Some((DeviceVec::from_slice(client, &u12_gemm), u12_gc))
                        } else {
                            None
                        },
                        l21_trsm_tiles: if l21_tc > 0 {
                            Some((DeviceVec::from_slice(client, &l21_trsm), l21_tc))
                        } else {
                            None
                        },
                        l21_gemm_tasks: if l21_gc > 0 {
                            Some((DeviceVec::from_slice(client, &l21_gemm), l21_gc))
                        } else {
                            None
                        },
                    });
                    oj0 += 64;
                }

                // 3. Level-batched Schur update CB += L_21 * U_12 (m_off <= 640) + fallback.
                let mut total_cb64 = 0usize;
                for &s in &lf {
                    let meta = &symbolic.sym.snodes[s];
                    let m_off = meta.nrows - meta.ncols;
                    if m_off == 0 {
                        continue;
                    }
                    if m_off <= ZLU_BATCHED_SCHUR_MAX_MOFF {
                        let nt = m_off.div_ceil(ZLU_SCHUR64_TILE);
                        total_cb64 += nt * nt;
                    } else {
                        large_plan.cb_schur_fallback.push(s);
                    }
                }
                if total_cb64 > 0 {
                    let cb_use_64 = total_cb64 >= ZLU_LARGE_TILE64_MIN_CTAS;
                    let t_sz = if cb_use_64 {
                        ZLU_SCHUR64_TILE
                    } else {
                        ZLU_SCHUR_TILE
                    };
                    let mut cb_t = Vec::new();
                    for &s in &lf {
                        let meta = &symbolic.sym.snodes[s];
                        let m_off = meta.nrows - meta.ncols;
                        if m_off > 0 && m_off <= ZLU_BATCHED_SCHUR_MAX_MOFF {
                            let nt = m_off.div_ceil(t_sz);
                            for bi in 0..nt {
                                for bj in 0..nt {
                                    cb_t.push(s as u32);
                                    cb_t.push(bi as u32);
                                    cb_t.push(bj as u32);
                                }
                            }
                        }
                    }
                    let cb_cnt = cb_t.len() / 3;
                    large_plan.cb_schur_tasks =
                        Some((DeviceVec::from_slice(client, &cb_t), cb_cnt));
                    large_plan.cb_schur_use_64 = cb_use_64;
                }
            }

            if (!large_plan.active && lf.len() >= 2)
                || large_plan.a11_fallback.len() >= 2
                || large_plan.cb_schur_fallback.len() >= 2
                || lschur.len() >= 2
            {
                has_parallel_large = true;
            }

            let zc_n = zchunks.len() / 2;
            level_zero_chunks_dev.push((DeviceVec::from_slice(client, &zchunks), zc_n));
            let sf_n = sf.len();
            level_small_factor_dev.push((DeviceVec::from_slice(client, &sf), sf_n));
            let mf_n = mf.len();
            level_med_factor_dev.push((DeviceVec::from_slice(client, &mf), mf_n));
            let u12_n = u12_tiles.len() / 2;
            level_u12_tiles_dev.push((DeviceVec::from_slice(client, &u12_tiles), u12_n));
            let l21_n = l21_tiles.len() / 2;
            level_l21_tiles_dev.push((DeviceVec::from_slice(client, &l21_tiles), l21_n));
            let st_n = schur_tasks.len() / 3;
            level_schur_tasks_dev.push((DeviceVec::from_slice(client, &schur_tasks), st_n));
            let st64_n = schur64_tasks.len() / 3;
            level_schur64_tasks_dev.push((DeviceVec::from_slice(client, &schur64_tasks), st64_n));
            level_large_schur.push(lschur);
            level_large_factor.push(lf);
            level_large_plans.push(large_plan);

            let ssm_n = solve_small.len();
            level_solve_small_dev.push((DeviceVec::from_slice(client, &solve_small), ssm_n));
            let smt_n = solve_med_trsv.len();
            level_solve_med_trsv_dev.push((DeviceVec::from_slice(client, &solve_med_trsv), smt_n));
            level_solve_huge_trsv.push(solve_huge_trsv);
            let fnt_n = fwd_nt_tiles.len() / 2;
            level_solve_fwd_nt_tiles_dev
                .push((DeviceVec::from_slice(client, &fwd_nt_tiles), fnt_n));
            let ft_n = fwd_t_tiles.len() / 2;
            level_solve_fwd_t_tiles_dev.push((DeviceVec::from_slice(client, &fwd_t_tiles), ft_n));
            let bnt_n = bwd_nt_tiles.len() / 2;
            level_solve_bwd_nt_tiles_dev
                .push((DeviceVec::from_slice(client, &bwd_nt_tiles), bnt_n));
            let bt_n = bwd_t_tiles.len() / 2;
            level_solve_bwd_t_tiles_dev.push((DeviceVec::from_slice(client, &bwd_t_tiles), bt_n));

            let ss_n = ss.len();
            level_small_solve_dev.push((DeviceVec::from_slice(client, &ss), ss_n));
            level_large_solve.push(ls);

            let mut ext_batches = Vec::new();
            for batch in &symbolic.sym.level_extend_batches[lvl] {
                let mut tasks = Vec::new();
                for (&c_u32, &p_u32) in batch.children.iter().zip(batch.parents.iter()) {
                    let c_meta = &symbolic.sym.snodes[c_u32 as usize];
                    let m_off = c_meta.nrows - c_meta.ncols;
                    if m_off > 0 {
                        let total = m_off * m_off;
                        let mut s_off = 0usize;
                        while s_off < total {
                            let e_off = (s_off + Z_EXTEND_CHUNK_ELEMS).min(total);
                            tasks.push(c_u32);
                            tasks.push(p_u32);
                            tasks.push(s_off as u32);
                            tasks.push(e_off as u32);
                            s_off = e_off;
                        }
                    }
                }
                let cnt = tasks.len() / 4;
                if cnt > 0 {
                    ext_batches.push((DeviceVec::from_slice(client, &tasks), cnt));
                }
            }
            level_extend_chunks_dev.push(ext_batches);
        }

        let streams = if has_parallel_large {
            StreamPool::new(client, 7)
        } else {
            StreamPool::new(client, 0)
        };

        let y_len = symbolic.sym.n.max(1);
        let fw_len = symbolic.sym.max_fwd_work_len.max(1);
        let solve_y_re = DeviceVec::<F>::zeros(client, y_len);
        let solve_y_im = DeviceVec::<F>::zeros(client, y_len);
        let solve_fw_re = DeviceVec::<F>::zeros(client, fw_len);
        let solve_fw_im = DeviceVec::<F>::zeros(client, fw_len);

        Self {
            symbolic,
            factorized: false,
            graph_capture: default_graph_capture(client),
            factorize_graph: CachedGraph::Cold,
            solve_graphs: [
                Mutex::new(CachedGraph::Cold),
                Mutex::new(CachedGraph::Cold),
                Mutex::new(CachedGraph::Cold),
            ],
            streams,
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
            level_zero_chunks_dev,
            level_extend_chunks_dev,
            level_small_factor_dev,
            level_med_factor_dev,
            level_u12_tiles_dev,
            level_l21_tiles_dev,
            level_schur_tasks_dev,
            level_schur64_tasks_dev,
            level_large_schur,
            level_large_factor,
            level_large_plans,
            use_warp_u12,
            use_warp_l21,
            use_med_smem,
            level_solve_small_dev,
            level_solve_med_trsv_dev,
            level_solve_huge_trsv,
            level_solve_fwd_nt_tiles_dev,
            level_solve_fwd_t_tiles_dev,
            level_solve_bwd_nt_tiles_dev,
            level_solve_bwd_t_tiles_dev,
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

    fn stage_a_into_lu(&mut self, client: &Client, a: &ComplexCsrMatrix<F>) {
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
    }

    fn factorize_interior(&self, client: &Client) {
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
        let can_stream = self.streams.is_multi_stream() && !client.is_capturing();

        for lvl in 0..self.symbolic.sym.level_snodes.len() {
            // 1. Multi-CTA chunked CB zeroing.
            let (ref zc_dev, zc_n) = self.level_zero_chunks_dev[lvl];
            if zc_n > 0 {
                let cc = grid_2d_for_blocks(zc_n, 1);
                unsafe {
                    batched_zero_complex_cb_chunks_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        self.cb_re.as_arg(),
                        self.cb_im.as_arg(),
                        zc_dev.as_arg(),
                        zc_n as u32,
                    );
                }
            }

            // 2. Multi-CTA chunked conflict-free extend-add.
            for &(ref tasks_dev, cnt) in &self.level_extend_chunks_dev[lvl] {
                if cnt > 0 {
                    let cc = grid_2d_for_blocks(cnt, 1);
                    unsafe {
                        batched_extend_add_lu_cb_chunks_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            self.cb_re.as_arg(),
                            self.cb_im.as_arg(),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            self.u_re.as_arg(),
                            self.u_im.as_arg(),
                            self.rel_maps_dev.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            tasks_dev.as_arg(),
                            cnt as u32,
                        );
                    }
                }
            }

            // 3. Batched small-supernode panel factorization (k_s <= 32; fuses U_12/L_21 for
            //    m_off <= 64 and CB for m_off <= 32).
            let (ref sf_dev, sf_n) = self.level_small_factor_dev[lvl];
            if sf_n > 0 {
                let cc = grid_2d_for_blocks(sf_n, 1);
                unsafe {
                    batched_zlu_small_panel_kernel::launch_unchecked::<F>(
                        client,
                        cc,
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
                        sf_n as u32,
                    );
                }
            }

            // 4. Batched medium-supernode panel factorization (32 < k_s <= 64).
            let (ref mf_dev, mf_n) = self.level_med_factor_dev[lvl];
            if mf_n > 0 {
                let cc = grid_2d_for_blocks(mf_n, 1);
                if self.use_med_smem {
                    if core::mem::size_of::<F>() == 4 {
                        unsafe {
                            batched_zlu_med_64_smem_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_2d(64, 4),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.pivots_dev.as_arg(),
                                self.info_dev.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                mf_dev.as_arg(),
                                mf_n as u32,
                            );
                        }
                    } else {
                        unsafe {
                            batched_zlu_med_32x2_smem_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_2d(64, 4),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.pivots_dev.as_arg(),
                                self.info_dev.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                mf_dev.as_arg(),
                                mf_n as u32,
                            );
                        }
                    }
                } else {
                    unsafe {
                        batched_zlu_med_panel_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(64),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            self.pivots_dev.as_arg(),
                            self.info_dev.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            mf_dev.as_arg(),
                            mf_n as u32,
                        );
                    }
                }
            }

            // 5. Batched U_12 (zlaswp + left unit lower TRSM) for k_s <= 64 tiles.
            let (ref u12_dev, u12_n) = self.level_u12_tiles_dev[lvl];
            if u12_n > 0 {
                let cc = grid_2d_for_blocks(u12_n, 1);
                if self.use_warp_u12 {
                    unsafe {
                        batched_zlu_trsm_u12_warp_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_2d(32, 8),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            self.u_re.as_arg(),
                            self.u_im.as_arg(),
                            self.pivots_dev.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            u12_dev.as_arg(),
                            u12_n as u32,
                        );
                    }
                } else {
                    unsafe {
                        batched_zlu_trsm_u12_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(64),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            self.u_re.as_arg(),
                            self.u_im.as_arg(),
                            self.pivots_dev.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            u12_dev.as_arg(),
                            u12_n as u32,
                        );
                    }
                }
            }

            // 6. Batched coalesced L_21 (right upper TRSM) for k_s <= 64 tiles.
            let (ref l21_dev, l21_n) = self.level_l21_tiles_dev[lvl];
            if l21_n > 0 {
                let cc = grid_2d_for_blocks(l21_n, 1);
                if self.use_warp_l21 {
                    unsafe {
                        batched_zlu_trsm_l21_warp_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_2d(32, 8),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            l21_dev.as_arg(),
                            l21_n as u32,
                        );
                    }
                } else {
                    unsafe {
                        batched_zlu_trsm_l21_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(64),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            l21_dev.as_arg(),
                            l21_n as u32,
                        );
                    }
                }
            }

            // 7. Batched tiled 32x32 and 64x64 Schur update (CB += L_21 * U_12) for m_off <= 640.
            let (ref st_dev, st_n) = self.level_schur_tasks_dev[lvl];
            if st_n > 0 {
                let cc = grid_2d_for_blocks(st_n, 1);
                unsafe {
                    batched_zlu_schur_tiled_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_2d(16, 16),
                        self.l_re.as_arg(),
                        self.l_im.as_arg(),
                        self.u_re.as_arg(),
                        self.u_im.as_arg(),
                        self.cb_re.as_arg(),
                        self.cb_im.as_arg(),
                        self.snode_meta_dev.as_arg(),
                        st_dev.as_arg(),
                        st_n as u32,
                    );
                }
            }
            let (ref st64_dev, st64_n) = self.level_schur64_tasks_dev[lvl];
            if st64_n > 0 {
                let cc = grid_2d_for_blocks(st64_n, 1);
                unsafe {
                    batched_zlu_schur_tiled64_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        CubeDim::new_2d(16, 16),
                        self.l_re.as_arg(),
                        self.l_im.as_arg(),
                        self.u_re.as_arg(),
                        self.u_im.as_arg(),
                        self.cb_re.as_arg(),
                        self.cb_im.as_arg(),
                        self.snode_meta_dev.as_arg(),
                        st64_dev.as_arg(),
                        st64_n as u32,
                    );
                }
            }

            // 8. Tier-2 zgemm Schur update for k_s <= 64 fronts with m_off > 128.
            let large_schurs = &self.level_large_schur[lvl];
            let run_schur = |c: &Client, s: usize| {
                let meta = &self.symbolic.sym.snodes[s];
                let k_s = meta.ncols;
                let nrows = meta.nrows;
                let m_off = nrows - k_s;
                let u_off = self.symbolic.u_offsets[s];
                zgemm_submatrix(
                    c,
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
            };
            if large_schurs.len() >= 2 && can_stream {
                self.streams
                    .fork_join_indexed(large_schurs.len(), |c, idx| {
                        run_schur(c, large_schurs[idx]);
                    });
            } else {
                for &s in large_schurs {
                    run_schur(client, s);
                }
            }

            // 9. Large supernodes (k_s > 64): level-batched SMEM panel / warp-shuffle TRSM /
            //    tiled Schur path when supported, falling back to per-supernode BLAS-3 otherwise.
            let large_snodes = &self.level_large_factor[lvl];
            let large_plan = &self.level_large_plans[lvl];

            if large_plan.active {
                let is_f32 = core::mem::size_of::<F>() == 4;
                // 9a. Batched A_11 LU factorization across all fronts at this level + fallback.
                for step in &large_plan.a11_steps {
                    if let Some((ref ids_dev, cnt)) = step.corner_snodes {
                        let cc = grid_2d_for_blocks(cnt, 1);
                        if is_f32 {
                            unsafe {
                                batched_zlu_corner_step_kernel::launch_unchecked::<F>(
                                    client,
                                    cc,
                                    CubeDim::new_2d(64, 4),
                                    self.l_re.as_arg(),
                                    self.l_im.as_arg(),
                                    self.pivots_dev.as_arg(),
                                    self.info_dev.as_arg(),
                                    self.snode_meta_dev.as_arg(),
                                    ids_dev.as_arg(),
                                    cnt as u32,
                                    step.j0 as u32,
                                    64usize,
                                );
                            }
                        } else {
                            unsafe {
                                batched_zlu_corner_step_kernel::launch_unchecked::<F>(
                                    client,
                                    cc,
                                    CubeDim::new_2d(32, 8),
                                    self.l_re.as_arg(),
                                    self.l_im.as_arg(),
                                    self.pivots_dev.as_arg(),
                                    self.info_dev.as_arg(),
                                    self.snode_meta_dev.as_arg(),
                                    ids_dev.as_arg(),
                                    cnt as u32,
                                    step.j0 as u32,
                                    32usize,
                                );
                            }
                        }
                    }
                    if let Some((ref ids_dev, cnt)) = step.panel_snodes {
                        let cc = grid_2d_for_blocks(cnt, 1);
                        match step.panel_mode {
                            ZluPanelMode::Smem176 => {
                                let max_jb = if is_f32 { 32usize } else { 16usize };
                                unsafe {
                                    batched_zlu_smem_panel_step_kernel::launch_unchecked::<F>(
                                        client,
                                        cc,
                                        CubeDim::new_1d(192),
                                        self.l_re.as_arg(),
                                        self.l_im.as_arg(),
                                        self.pivots_dev.as_arg(),
                                        self.info_dev.as_arg(),
                                        self.snode_meta_dev.as_arg(),
                                        ids_dev.as_arg(),
                                        cnt as u32,
                                        step.j0 as u32,
                                        step.jb as u32,
                                        176usize,
                                        max_jb,
                                        6usize,
                                    );
                                }
                            }
                            ZluPanelMode::Smem368 => unsafe {
                                batched_zlu_smem_panel_step_kernel::launch_unchecked::<F>(
                                    client,
                                    cc,
                                    CubeDim::new_1d(WORKGROUP_SIZE),
                                    self.l_re.as_arg(),
                                    self.l_im.as_arg(),
                                    self.pivots_dev.as_arg(),
                                    self.info_dev.as_arg(),
                                    self.snode_meta_dev.as_arg(),
                                    ids_dev.as_arg(),
                                    cnt as u32,
                                    step.j0 as u32,
                                    step.jb as u32,
                                    368usize,
                                    16usize,
                                    8usize,
                                );
                            },
                            ZluPanelMode::Reg256 => {
                                let max_jb = if is_f32 { 32usize } else { 16usize };
                                unsafe {
                                    batched_zlu_panel_step_kernel::launch_unchecked::<F>(
                                        client,
                                        cc,
                                        CubeDim::new_1d(WORKGROUP_SIZE),
                                        self.l_re.as_arg(),
                                        self.l_im.as_arg(),
                                        self.pivots_dev.as_arg(),
                                        self.info_dev.as_arg(),
                                        self.snode_meta_dev.as_arg(),
                                        ids_dev.as_arg(),
                                        cnt as u32,
                                        step.j0 as u32,
                                        step.jb as u32,
                                        8usize,
                                        max_jb,
                                    );
                                }
                            }
                            ZluPanelMode::Reg512 => unsafe {
                                batched_zlu_panel_step_kernel::launch_unchecked::<F>(
                                    client,
                                    cc,
                                    CubeDim::new_1d(512),
                                    self.l_re.as_arg(),
                                    self.l_im.as_arg(),
                                    self.pivots_dev.as_arg(),
                                    self.info_dev.as_arg(),
                                    self.snode_meta_dev.as_arg(),
                                    ids_dev.as_arg(),
                                    cnt as u32,
                                    step.j0 as u32,
                                    step.jb as u32,
                                    16usize,
                                    16usize,
                                );
                            },
                        }
                    }
                    if let Some((ref tiles_dev, cnt)) = step.swap_trsm_tiles {
                        let cc = grid_2d_for_blocks(cnt, 1);
                        unsafe {
                            batched_zlu_panel_swap_trsm_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_2d(32, 8),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.pivots_dev.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                tiles_dev.as_arg(),
                                cnt as u32,
                                step.j0 as u32,
                                step.jb as u32,
                            );
                        }
                    }
                    if let Some((ref tasks_dev, cnt)) = step.trail_gemm_tasks {
                        let cc = grid_2d_for_blocks(cnt, 1);
                        unsafe {
                            batched_zlu_trail_gemm_step_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_2d(16, 16),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                tasks_dev.as_arg(),
                                cnt as u32,
                                step.j0 as u32,
                                step.jb as u32,
                            );
                        }
                    }
                }
                if let Some((ref tasks_dev, cnt)) = large_plan.left_laswp_tasks {
                    let cc = grid_2d_for_blocks(cnt, 1);
                    unsafe {
                        batched_zlu_left_laswp_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(32),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            self.pivots_dev.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            tasks_dev.as_arg(),
                            cnt as u32,
                        );
                    }
                }
                let run_a11_fb = |c: &Client, s: usize| {
                    let meta = &self.symbolic.sym.snodes[s];
                    let k_s = meta.ncols;
                    let nrows = meta.nrows;
                    zgetrf_submatrix_device_status::<F>(
                        c,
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
                };
                if large_plan.a11_fallback.len() >= 2 && can_stream {
                    self.streams
                        .fork_join_indexed(large_plan.a11_fallback.len(), |c, idx| {
                            run_a11_fb(c, large_plan.a11_fallback[idx]);
                        });
                } else {
                    for &s in &large_plan.a11_fallback {
                        run_a11_fb(client, s);
                    }
                }

                // 9b. Batched U_12 laswp + blocked U_12 / L_21 warp-shuffle TRSM + GEMM.
                if let Some((ref tiles_dev, cnt)) = large_plan.u12_laswp_tiles {
                    let cc = grid_2d_for_blocks(cnt, 1);
                    unsafe {
                        batched_zlu_laswp_u12_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(32),
                            self.u_re.as_arg(),
                            self.u_im.as_arg(),
                            self.pivots_dev.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            tiles_dev.as_arg(),
                            cnt as u32,
                        );
                    }
                }
                for ostep in &large_plan.offdiag_steps {
                    if let Some((ref tiles_dev, cnt)) = ostep.u12_trsm_tiles {
                        let cc = grid_2d_for_blocks(cnt, 1);
                        unsafe {
                            batched_zlu_trsm_u12_step_warp_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_2d(32, 8),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.u_re.as_arg(),
                                self.u_im.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                tiles_dev.as_arg(),
                                cnt as u32,
                                ostep.j0 as u32,
                            );
                        }
                    }
                    if let Some((ref tasks_dev, cnt)) = ostep.u12_gemm_tasks {
                        let cc = grid_2d_for_blocks(cnt, 1);
                        unsafe {
                            batched_zlu_u12_gemm_step_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_2d(16, 16),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.u_re.as_arg(),
                                self.u_im.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                tasks_dev.as_arg(),
                                cnt as u32,
                                ostep.j0 as u32,
                            );
                        }
                    }
                    if let Some((ref tiles_dev, cnt)) = ostep.l21_trsm_tiles {
                        let cc = grid_2d_for_blocks(cnt, 1);
                        unsafe {
                            batched_zlu_trsm_l21_step_warp_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_2d(32, 8),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                tiles_dev.as_arg(),
                                cnt as u32,
                                ostep.j0 as u32,
                            );
                        }
                    }
                    if let Some((ref tasks_dev, cnt)) = ostep.l21_gemm_tasks {
                        let cc = grid_2d_for_blocks(cnt, 1);
                        unsafe {
                            batched_zlu_l21_gemm_step_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_2d(16, 16),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                tasks_dev.as_arg(),
                                cnt as u32,
                                ostep.j0 as u32,
                            );
                        }
                    }
                }

                // 9c. Batched Schur update CB += L_21 * U_12 + fallback.
                if let Some((ref tasks_dev, cnt)) = large_plan.cb_schur_tasks {
                    let cc = grid_2d_for_blocks(cnt, 1);
                    if large_plan.cb_schur_use_64 {
                        unsafe {
                            batched_zlu_schur_tiled64_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_2d(16, 16),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.u_re.as_arg(),
                                self.u_im.as_arg(),
                                self.cb_re.as_arg(),
                                self.cb_im.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                tasks_dev.as_arg(),
                                cnt as u32,
                            );
                        }
                    } else {
                        unsafe {
                            batched_zlu_schur_tiled_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_2d(16, 16),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.u_re.as_arg(),
                                self.u_im.as_arg(),
                                self.cb_re.as_arg(),
                                self.cb_im.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                tasks_dev.as_arg(),
                                cnt as u32,
                            );
                        }
                    }
                }
                if large_plan.cb_schur_fallback.len() >= 2 && can_stream {
                    self.streams
                        .fork_join_indexed(large_plan.cb_schur_fallback.len(), |c, idx| {
                            run_schur(c, large_plan.cb_schur_fallback[idx]);
                        });
                } else {
                    for &s in &large_plan.cb_schur_fallback {
                        run_schur(client, s);
                    }
                }
            } else if !large_snodes.is_empty() {
                let run_large = |c: &Client, s: usize| {
                    let meta = &self.symbolic.sym.snodes[s];
                    let k_s = meta.ncols;
                    let nrows = meta.nrows;
                    let m_off = nrows - k_s;
                    let u_off = self.symbolic.u_offsets[s];

                    zgetrf_submatrix_device_status::<F>(
                        c,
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
                            c,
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
                            c,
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
                            c,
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
                            c,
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
                };
                if large_snodes.len() >= 2 && can_stream {
                    self.streams
                        .fork_join_indexed(large_snodes.len(), |c, idx| {
                            run_large(c, large_snodes[idx]);
                        });
                } else {
                    for &s in large_snodes {
                        run_large(client, s);
                    }
                }
            }
        }
    }

    /// Run numeric GPU supernodal multifrontal complex LU factorization (`P_r A P_c = L U`)
    /// with intra-supernode partial pivoting and zero per-supernode host synchronizations.
    ///
    /// # Algorithm
    ///
    /// 1. Clears `L`, `U`, and the device status flag, and scatters `a`'s values into the
    ///    supernodal lower (`L`) and upper (`U`) panels.
    /// 2. Sweeps bottom-up across elimination-tree levels:
    ///    - Zeroes contribution blocks (`CB`) and executes conflict-free multi-CTA chunked
    ///      child-to-parent extend-add kernels updating `L`, `U`, and parent `CB`.
    ///    - Factors small (`k_s ≤ 32`) and medium (`32 < k_s ≤ 64`) supernodes via decoupled
    ///      batched panel LU, coalesced `U₁₂`/`L₂₁` triangular solves, and tiled `32 × 32`
    ///      Schur-complement updates (`CB += L₂₁ U₁₂`).
    ///    - Factors large supernodes (`k_s > 64`) via blocked GPU BLAS-3 (`zgetrf`, `zlaswp`,
    ///      `ztrsm`, `zgemm`) with multi-stream concurrency across independent fronts.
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

        self.stage_a_into_lu(client, a);

        let mut graph = core::mem::replace(&mut self.factorize_graph, CachedGraph::Cold);
        let needs_retry = graph.execute_or_replay(client, self.graph_capture, || {
            self.factorize_interior(client);
        });
        self.factorize_graph = graph;
        if needs_retry {
            self.stage_a_into_lu(client, a);
            self.factorize_interior(client);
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
    fn solve_interior(
        &self,
        client: &Client,
        op: ComplexOp,
        op_mode: u32,
        nrhs: usize,
        y_re: RawBuf<'_>,
        y_im: RawBuf<'_>,
        fw_re: RawBuf<'_>,
        fw_im: RawBuf<'_>,
    ) {
        let n = self.symbolic.sym.n;
        let work_ld = self.symbolic.sym.max_fwd_work_len.max(1);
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

        if nrhs <= ZSOLVE_BATCHED_MAX_NRHS {
            let (use_plane_raw, num_warps) = plane_reduce_params(client);
            let use_plane = use_plane_raw && num_warps == 8;
            let sred_len = if use_plane { 1usize } else { 256usize };
            let is_conj = op_mode == 2;

            // 2. Forward solve (bottom-up: L for NoTrans, op(U) for Trans/ConjTrans).
            for lvl in 0..self.symbolic.sym.level_snodes.len() {
                let (ref ss_dev, ss_n) = self.level_solve_small_dev[lvl];
                if ss_n > 0 {
                    let cc = grid_2d_for_blocks(ss_n, nrhs);
                    unsafe {
                        batched_zlu_fwd_small_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(ZSOLVE_SMALL_K as u32),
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
                            ss_n as u32,
                            n as u32,
                            work_ld as u32,
                            op_mode,
                        );
                    }
                }

                let (ref mt_dev, mt_n) = self.level_solve_med_trsv_dev[lvl];
                if mt_n > 0 {
                    let cc = grid_2d_for_blocks(mt_n, nrhs);
                    unsafe {
                        batched_zlu_med_trsv_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            self.pivots_dev.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            mt_dev.as_arg(),
                            mt_n as u32,
                            n as u32,
                            true,
                            op_mode,
                            use_plane,
                            sred_len,
                        );
                    }
                }

                for &s in &self.level_solve_huge_trsv[lvl] {
                    let meta = &self.symbolic.sym.snodes[s];
                    let k_s = meta.ncols;
                    let nrows = meta.nrows;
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
                    }
                }

                if op_mode == 0 {
                    let (ref fg_dev, fg_n) = self.level_solve_fwd_nt_tiles_dev[lvl];
                    if fg_n > 0 {
                        let cc = grid_2d_for_blocks(fg_n, nrhs);
                        unsafe {
                            batched_zlu_fwd_gemv_nt_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_2d(
                                    ZSOLVE_GEMV_ROWS as u32,
                                    ZSOLVE_GEMV_KSLICES as u32,
                                ),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                y_re.as_arg(),
                                y_im.as_arg(),
                                fw_re.as_arg(),
                                fw_im.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                fg_dev.as_arg(),
                                fg_n as u32,
                                n as u32,
                                work_ld as u32,
                            );
                        }
                    }
                } else {
                    let (ref fg_dev, fg_n) = self.level_solve_fwd_t_tiles_dev[lvl];
                    if fg_n > 0 {
                        let cc = grid_2d_for_blocks(fg_n, nrhs);
                        unsafe {
                            batched_zlu_fwd_gemv_t_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_1d(WORKGROUP_SIZE),
                                self.u_re.as_arg(),
                                self.u_im.as_arg(),
                                y_re.as_arg(),
                                y_im.as_arg(),
                                fw_re.as_arg(),
                                fw_im.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                fg_dev.as_arg(),
                                fg_n as u32,
                                n as u32,
                                work_ld as u32,
                                is_conj,
                                use_plane,
                                sred_len,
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
                let (ref ss_dev, ss_n) = self.level_solve_small_dev[lvl];
                if ss_n > 0 {
                    let cc = grid_2d_for_blocks(ss_n, nrhs);
                    unsafe {
                        batched_zlu_bwd_small_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(ZSOLVE_SMALL_K as u32),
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
                            ss_n as u32,
                            n as u32,
                            op_mode,
                        );
                    }
                }

                if op_mode == 0 {
                    let (ref bg_dev, bg_n) = self.level_solve_bwd_nt_tiles_dev[lvl];
                    if bg_n > 0 {
                        let cc = grid_2d_for_blocks(bg_n, nrhs);
                        unsafe {
                            batched_zlu_bwd_gemv_nt_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_2d(
                                    ZSOLVE_GEMV_ROWS as u32,
                                    ZSOLVE_GEMV_KSLICES as u32,
                                ),
                                self.u_re.as_arg(),
                                self.u_im.as_arg(),
                                self.snode_rows_dev.as_arg(),
                                y_re.as_arg(),
                                y_im.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                bg_dev.as_arg(),
                                bg_n as u32,
                                n as u32,
                            );
                        }
                    }
                } else {
                    let (ref bg_dev, bg_n) = self.level_solve_bwd_t_tiles_dev[lvl];
                    if bg_n > 0 {
                        let cc = grid_2d_for_blocks(bg_n, nrhs);
                        unsafe {
                            batched_zlu_bwd_gemv_t_kernel::launch_unchecked::<F>(
                                client,
                                cc,
                                CubeDim::new_1d(WORKGROUP_SIZE),
                                self.l_re.as_arg(),
                                self.l_im.as_arg(),
                                self.snode_rows_dev.as_arg(),
                                y_re.as_arg(),
                                y_im.as_arg(),
                                self.snode_meta_dev.as_arg(),
                                bg_dev.as_arg(),
                                bg_n as u32,
                                n as u32,
                                is_conj,
                                use_plane,
                                sred_len,
                            );
                        }
                    }
                }

                let (ref mt_dev, mt_n) = self.level_solve_med_trsv_dev[lvl];
                if mt_n > 0 {
                    let cc = grid_2d_for_blocks(mt_n, nrhs);
                    unsafe {
                        batched_zlu_med_trsv_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            self.l_re.as_arg(),
                            self.l_im.as_arg(),
                            self.pivots_dev.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            self.snode_meta_dev.as_arg(),
                            mt_dev.as_arg(),
                            mt_n as u32,
                            n as u32,
                            false,
                            op_mode,
                            use_plane,
                            sred_len,
                        );
                    }
                }

                for &s in &self.level_solve_huge_trsv[lvl] {
                    let meta = &self.symbolic.sym.snodes[s];
                    let k_s = meta.ncols;
                    let nrows = meta.nrows;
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
            return;
        }

        // Multi-RHS fallback (nrhs > ZSOLVE_BATCHED_MAX_NRHS): BLAS-3 path for large supernodes.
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
        let permute_in = || unsafe {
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
        };
        permute_in();

        // 2 & 3. Forward and backward solve sweeps (with lazy graph capture for nrhs == 1).
        if nrhs == 1 && self.graph_capture {
            if let Ok(mut g) = self.solve_graphs[op_mode as usize].lock() {
                let needs_retry = g.execute_or_replay(client, self.graph_capture, || {
                    self.solve_interior(client, op, op_mode, 1, y_re, y_im, fw_re, fw_im);
                });
                if needs_retry {
                    permute_in();
                    self.solve_interior(client, op, op_mode, 1, y_re, y_im, fw_re, fw_im);
                }
            } else {
                self.solve_interior(client, op, op_mode, 1, y_re, y_im, fw_re, fw_im);
            }
        } else {
            self.solve_interior(client, op, op_mode, nrhs, y_re, y_im, fw_re, fw_im);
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
            let sc_idx = if row_off + k_s + q < snode_cols.len() {
                row_off + k_s + q
            } else {
                0usize
            };
            let glob_col = snode_cols[sc_idx] as usize;
            let y_idx = if glob_col + y_col_off < y_re.len() {
                glob_col + y_col_off
            } else {
                0usize
            };
            let yr = y_re[y_idx];
            let yi = y_im[y_idx];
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
        let j_raw = k_s - 1usize - jj;
        let j = if jj < k_s && j_raw < SMALL_QR_BWD_K {
            j_raw
        } else {
            0usize
        };
        if tid == j {
            let d_pos_raw = front_off + j + j * h_s;
            let d_pos = if d_pos_raw < front_re.len() {
                d_pos_raw
            } else {
                0usize
            };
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
