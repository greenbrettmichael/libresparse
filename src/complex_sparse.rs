//! Complex sparse direct solvers reusing `libresparse`'s fill-reducing orderings (`Ordering::Amd`,
//! `Ordering::NestedDissection`, `Ordering::Natural`) and symbolic analyzers:
//! - [`ComplexSparseCholesky`]: Hermitian SPD supernodal multifrontal $P A P^T = L L^H$
//! - [`ComplexSparseLdlt`]: Hermitian indefinite ($P A P^T = L D L^H$, exact [`Inertia`]) and
//!   complex-symmetric ($P A P^T = L D L^T$, Helmholtz / EM / RF) multifrontal Bunch–Kaufman solver
//! - [`ComplexSparseLu`]: General unsymmetric complex supernodal multifrontal $P_r A P_c = L U$
//! - [`ComplexSparseQr`]: General square / rectangular complex multifrontal $A P_c = Q R$

use core::marker::PhantomData;

use cubecl::prelude::*;

use crate::complex::{
    Complex, ComplexCsrMatrix, ComplexDenseMatrix, ComplexDeviceVec, ComplexOp, ComplexSymmetry,
    zgemm_submatrix, zherk_submatrix, ztrsm_submatrix,
};
use crate::complex_dense::{
    zgeqrf_submatrix, zgetrf_submatrix_device_status, zlaswp_submatrix_raw,
    zpotrf_submatrix_device_status, zunmqr_submatrix,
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
    val_re: &Array<F>,
    val_im: &Array<F>,
    src_idx: &Array<u32>,
    dst_idx: &Array<u32>,
    conj_flag: &Array<u32>,
    l_re: &mut Array<F>,
    l_im: &mut Array<F>,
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
    val_re: &Array<F>,
    val_im: &Array<F>,
    src_idx: &Array<u32>,
    dst_idx: &Array<u32>,
    dst_re: &mut Array<F>,
    dst_im: &mut Array<F>,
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
    src_re: &Array<F>,
    src_im: &Array<F>,
    dst_re: &mut Array<F>,
    dst_im: &mut Array<F>,
    perm: &Array<u32>,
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
    target_rows: &Array<u32>,
    row_ptr: &Array<u32>,
    src_indices: &Array<u32>,
    fwd_re: &Array<F>,
    fwd_im: &Array<F>,
    y_re: &mut Array<F>,
    y_im: &mut Array<F>,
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
        let mut sum_r = F::new(0.0);
        let mut sum_i = F::new(0.0);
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
    snode_rows: &Array<u32>,
    y_re: &Array<F>,
    y_im: &Array<F>,
    work_re: &mut Array<F>,
    work_im: &mut Array<F>,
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
// Batched Supernode Kernels (Cholesky & Shared)
// ============================================================================

const CHOL_META_STRIDE: usize = 8;
const SMALL_CHOL_FACTOR_K: usize = 16;
const SMALL_SOLVE_K: usize = 64;
const MAX_BATCH_GRID_X: usize = 65535;

/// Batched zeroing of contribution blocks for all supernodes in a level (`1 CTA / snode`).
/// `snode_meta` layout (stride `meta_stride`): `[..., nrows at +2, ncols at +1, cb_offset at cb_off_field]`.
#[cube(launch_unchecked)]
fn batched_zero_complex_cb_kernel<F: Float>(
    cb_re: &mut Array<F>,
    cb_im: &mut Array<F>,
    snode_meta: &Array<u32>,
    snode_ids: &Array<u32>,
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
        cb_re[cb_off + idx] = F::new(0.0);
        cb_im[cb_off + idx] = F::new(0.0);
        idx += stride;
    }
}

/// Batched conflict-free Hermitian extend-add (`1 CTA / (child, parent)` pair).
/// `snode_meta` stride 8: `[col_start, ncols, nrows, val_offset, cb_offset, row_offset, rel_map_offset, fwd_work_offset]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_extend_add_hermitian_cb_kernel<F: Float>(
    cb_re: &mut Array<F>,
    cb_im: &mut Array<F>,
    l_re: &mut Array<F>,
    l_im: &mut Array<F>,
    rel_maps: &Array<u32>,
    snode_meta: &Array<u32>,
    children: &Array<u32>,
    parents: &Array<u32>,
    base_idx_u32: u32,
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
                if pr == pc {
                    l_im[l_idx] = F::new(0.0);
                } else {
                    l_im[l_idx] = l_im[l_idx] - vi;
                }
            } else {
                let cb_idx = p_cb_off + (pr - p_ncols) + (pc - p_ncols) * p_m_off;
                cb_re[cb_idx] = cb_re[cb_idx] + vr;
                if pr == pc {
                    cb_im[cb_idx] = F::new(0.0);
                } else {
                    cb_im[cb_idx] = cb_im[cb_idx] + vi;
                }
            }
        }
        idx += stride;
    }
}

/// Batched small-supernode Hermitian Cholesky factorization (`k_s <= 16`, `1 CTA / snode`):
/// Runs `zpotrf(L_11)` in SMEM (`2.24 KB f32 / 4.48 KB f64`), `L_21 = F_21 * L_11^{-H}`,
/// and `CB_s += L_21 * L_21^H` in a single launch with zero host synchronization.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_small_snode_kernel<F: Float>(
    l_re: &mut Array<F>,
    l_im: &mut Array<F>,
    cb_re: &mut Array<F>,
    cb_im: &mut Array<F>,
    info: &mut Array<u32>,
    snode_meta: &Array<u32>,
    snode_ids: &Array<u32>,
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

    // Padded 16x17 SMEM for L_11 + reciprocal real diagonal.
    let mut s_re = SharedMemory::<F>::new(272usize);
    let mut s_im = SharedMemory::<F>::new(272usize);
    let mut inv_d = SharedMemory::<F>::new(16usize);

    // 1. Load lower triangle of L_11 into SMEM.
    let kk = k_s * k_s;
    if tid < kk {
        let r = tid % k_s;
        let c = tid / k_s;
        let g = val_off + r + c * nrows;
        s_re[r + c * 17usize] = l_re[g];
        s_im[r + c * 17usize] = l_im[g];
    }
    sync_cube();

    // 2. Unblocked Hermitian Cholesky of L_11 in SMEM.
    let mut j = 0usize;
    while j < k_s {
        if tid == 0 {
            let d = s_re[j + j * 17usize];
            if d > F::new(0.0) {
                let sq = F::sqrt(d);
                s_re[j + j * 17usize] = sq;
                s_im[j + j * 17usize] = F::new(0.0);
                inv_d[j] = F::new(1.0) / sq;
            } else {
                info[0] = (col_start + j + 1usize) as u32;
                s_re[j + j * 17usize] = F::new(1.0);
                s_im[j + j * 17usize] = F::new(0.0);
                inv_d[j] = F::new(1.0);
            }
        }
        sync_cube();

        let inv_jj = inv_d[j];
        let rem = k_s - (j + 1usize);
        if tid < rem {
            let r = j + 1usize + tid;
            let idx = r + j * 17usize;
            s_re[idx] = s_re[idx] * inv_jj;
            s_im[idx] = s_im[idx] * inv_jj;
        }
        sync_cube();

        if tid < rem * rem {
            let dr = tid % rem;
            let dc = tid / rem;
            if dr >= dc {
                let r = j + 1usize + dr;
                let c = j + 1usize + dc;
                let lr = s_re[r + j * 17usize];
                let li = s_im[r + j * 17usize];
                let cr = s_re[c + j * 17usize];
                let ci = s_im[c + j * 17usize];
                let dst = r + c * 17usize;
                // L[r, c] -= L[r, j] * conj(L[c, j])
                s_re[dst] = s_re[dst] - (lr * cr + li * ci);
                if r == c {
                    s_im[dst] = F::new(0.0);
                } else {
                    s_im[dst] = s_im[dst] - (li * cr - lr * ci);
                }
            }
        }
        sync_cube();
        j += 1usize;
    }

    // 3. Write L_11 back to global memory.
    if tid < kk {
        let r = tid % k_s;
        let c = tid / k_s;
        if r >= c {
            let g = val_off + r + c * nrows;
            l_re[g] = s_re[r + c * 17usize];
            l_im[g] = s_im[r + c * 17usize];
        }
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
                    let lr = s_re[c + p * 17usize];
                    let li = s_im[c + p * 17usize];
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
        let mut idx = tid;
        while idx < cb_total {
            let r = idx % m_off;
            let c = idx / m_off;
            if r >= c {
                let mut acc_r = F::new(0.0);
                let mut acc_i = F::new(0.0);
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
                    cb_im[dst] = F::new(0.0);
                } else {
                    cb_im[dst] = cb_im[dst] + acc_i;
                }
            }
            idx += stride;
        }
    }
}

/// Batched small-supernode Cholesky forward solve (`k_s <= 64`, grid `(num_small, nrhs, 1)`):
/// Solves `L_11 * y_s = y_s` in SMEM and computes `fwd_work[fwd_off..fwd_off+m_off, rhs] = L_21 * y_s`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_fwd_snode_kernel<F: Float>(
    l_re: &Array<F>,
    l_im: &Array<F>,
    y_re: &mut Array<F>,
    y_im: &mut Array<F>,
    fw_re: &mut Array<F>,
    fw_im: &mut Array<F>,
    snode_meta: &Array<u32>,
    snode_ids: &Array<u32>,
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

    let mut sy_re = SharedMemory::<F>::new(64usize);
    let mut sy_im = SharedMemory::<F>::new(64usize);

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
            let mut acc_r = F::new(0.0);
            let mut acc_i = F::new(0.0);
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

/// Batched small-supernode Cholesky backward solve (`k_s <= 64`, grid `(num_small, nrhs, 1)`):
/// Directly subtracts `L_21^H * y[snode_rows[k_s..]]` (zero gather kernel) and solves `L_11^H * z = y` in SMEM.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zchol_bwd_snode_kernel<F: Float>(
    l_re: &Array<F>,
    l_im: &Array<F>,
    snode_rows: &Array<u32>,
    y_re: &mut Array<F>,
    y_im: &mut Array<F>,
    snode_meta: &Array<u32>,
    snode_ids: &Array<u32>,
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

    let mut sy_re = SharedMemory::<F>::new(64usize);
    let mut sy_im = SharedMemory::<F>::new(64usize);
    let mut s_re = SharedMemory::<F>::new(256usize);
    let mut s_im = SharedMemory::<F>::new(256usize);

    // 1. Subtract L_21^H * y_off directly (4 threads per column c in 0..k_s).
    let c_idx = tid >> 2usize; // 0..63
    let lane = tid & 3usize; // 0..3
    let mut acc_r = F::new(0.0);
    let mut acc_i = F::new(0.0);
    if c_idx < k_s && m_off > 0usize {
        let l_col = val_off + k_s + c_idx * nrows;
        let mut r = lane;
        while r < m_off {
            let glob_r = snode_rows[row_off + k_s + r] as usize;
            let yr = y_re[y_col_off + glob_r];
            let yi = y_im[y_col_off + glob_r];
            let lr = l_re[l_col + r];
            let li = l_im[l_col + r];
            // conj(L_21[r, c]) * y[glob_r]
            acc_r += lr * yr + li * yi;
            acc_i += lr * yi - li * yr;
            r += 4usize;
        }
    }
    s_re[tid] = acc_r;
    s_im[tid] = acc_i;
    sync_cube();

    if tid < k_s {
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

/// GPU supernodal multifrontal Hermitian Positive Definite Cholesky solver ($P A P^T = L L^H$).
///
/// Reuses [`SymbolicCholesky`] across arbitrarily many numeric factorizations with the same
/// sparsity pattern (e.g. frequency sweeps or nonlinear iterations). Accepts full Hermitian CSR,
/// lower-triangular CSR, or upper-triangular CSR.
pub struct ComplexSparseCholesky<R: Runtime, F: Float> {
    symbolic: SymbolicCholesky,
    pattern_id: Option<u64>,
    factorized: bool,

    // Numeric factor & contribution-block workspaces (SoA).
    l_re: DeviceVec<R, F>,
    l_im: DeviceVec<R, F>,
    cb_re: DeviceVec<R, F>,
    cb_im: DeviceVec<R, F>,
    info_dev: DeviceVec<R, u32>,

    // Static symbolic & level-batch tables on device.
    snode_meta_dev: DeviceVec<R, u32>,
    snode_rows_dev: DeviceVec<R, u32>,
    rel_maps_dev: DeviceVec<R, u32>,
    perm_dev: DeviceVec<R, u32>,
    a_to_l_src_dev: DeviceVec<R, u32>,
    a_to_l_dst_dev: DeviceVec<R, u32>,
    a_to_l_conj_dev: DeviceVec<R, u32>,
    level_gathers_dev: Vec<GatherTriple<R>>,
    level_zero_cb_dev: Vec<(DeviceVec<R, u32>, usize)>,
    level_extend_dev: LevelExtendBatches<R>,
    level_small_factor_dev: Vec<(DeviceVec<R, u32>, usize)>,
    level_large_factor: Vec<Vec<usize>>,
    level_small_solve_dev: Vec<(DeviceVec<R, u32>, usize)>,
    level_large_solve: Vec<Vec<usize>>,
}

type GatherTriple<R> = (DeviceVec<R, u32>, DeviceVec<R, u32>, DeviceVec<R, u32>);
type LevelExtendBatches<R> = Vec<Vec<(DeviceVec<R, u32>, DeviceVec<R, u32>, usize)>>;

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexSparseCholesky<R, F> {
    /// Run symbolic analysis on a square 0-based CSR pattern `(n, row_ptr, col_ind)`.
    pub fn analyze(
        client: &ComputeClient<R>,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        let sym = SymbolicCholesky::analyze(n, row_ptr, col_ind, ordering)?;
        Ok(Self::from_symbolic(client, sym))
    }

    /// Run symbolic analysis on a device [`ComplexCsrMatrix`].
    pub fn analyze_csr(
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix<R, F>,
        ordering: Ordering,
    ) -> Result<Self> {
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

    /// Build from a precomputed [`SymbolicCholesky`] plan.
    pub fn from_symbolic(client: &ComputeClient<R>, symbolic: SymbolicCholesky) -> Self {
        let l_len = symbolic.l_total_elems.max(1);
        let cb_len = symbolic.cb_workspace_elems.max(1);
        let l_re = DeviceVec::<R, F>::zeros(client, l_len);
        let l_im = DeviceVec::<R, F>::zeros(client, l_len);
        let cb_re = DeviceVec::<R, F>::zeros(client, cb_len);
        let cb_im = DeviceVec::<R, F>::zeros(client, cb_len);
        let info_dev = DeviceVec::<R, u32>::from_slice(client, &[0u32]);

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
                if meta.ncols <= SMALL_CHOL_FACTOR_K {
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
        }
    }

    /// One-shot analyze + factorize a Hermitian SPD [`ComplexCsrMatrix`].
    pub fn factorize_csr(
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix<R, F>,
        ordering: Ordering,
    ) -> Result<Self> {
        let mut solver = Self::analyze_csr(client, a, ordering)?;
        solver.factorize(client, a)?;
        Ok(solver)
    }

    /// Underlying [`SymbolicCholesky`] plan.
    pub fn symbolic(&self) -> &SymbolicCholesky {
        &self.symbolic
    }

    /// Run numeric Hermitian Cholesky factorization $P A P^T = L L^H$ on GPU.
    pub fn factorize(
        &mut self,
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix<R, F>,
    ) -> Result<()> {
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
                scatter_complex_a_to_l_kernel::launch_unchecked::<F, R>(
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
                    batched_zero_complex_cb_kernel::launch_unchecked::<F, R>(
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
                        batched_extend_add_hermitian_cb_kernel::launch_unchecked::<F, R>(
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
                        );
                    }
                    eb += chunk;
                }
            }

            // 2c. Batched small-supernode factorization (k_s <= 16): 1 launch for entire level.
            let (ref sf_dev, sf_n) = self.level_small_factor_dev[lvl];
            let mut sb = 0usize;
            while sb < sf_n {
                let chunk = (sf_n - sb).min(MAX_BATCH_GRID_X);
                unsafe {
                    batched_zchol_small_snode_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(chunk as u32, 1, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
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

            // 2d. Large supernodes (k_s > 16): zero-sync BLAS-3 path.
            for &s in &self.level_large_factor[lvl] {
                let meta = &self.symbolic.snodes[s];
                let k_s = meta.ncols;
                let nrows = meta.nrows;
                let m_off = nrows - k_s;

                zpotrf_submatrix_device_status::<R, F>(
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
        client: &ComputeClient<R>,
        nrhs: usize,
        b_re: RawBuf<'_>,
        b_im: RawBuf<'_>,
        ldb: usize,
        x_re: RawBuf<'_>,
        x_im: RawBuf<'_>,
        ldx: usize,
    ) -> Result<()> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("ComplexSparseCholesky::solve"));
        }
        let n = self.symbolic.n;
        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        let y = ComplexDenseMatrix::<R, F>::uninit(client, n, nrhs);
        let work_ld = self.symbolic.max_fwd_work_len.max(1);
        let fwd_work = ComplexDenseMatrix::<R, F>::uninit(client, work_ld, nrhs);
        let (y_re, y_im) = y.raw_bufs();
        let (fw_re, fw_im) = fwd_work.raw_bufs();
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
            permute_complex_rows_kernel::launch_unchecked::<F, R>(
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
                    batched_zchol_fwd_snode_kernel::launch_unchecked::<F, R>(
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
                    level_fwd_gather_sub_complex_kernel::launch_unchecked::<F, R>(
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
                    batched_zchol_bwd_snode_kernel::launch_unchecked::<F, R>(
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
                        gather_snode_rows_complex_kernel::launch_unchecked::<F, R>(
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
            permute_complex_rows_kernel::launch_unchecked::<F, R>(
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

    /// Solve $A x = b$ for a single complex vector.
    pub fn solve(
        &self,
        client: &ComputeClient<R>,
        b: &ComplexDeviceVec<R, F>,
        x: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()> {
        if b.len() != self.symbolic.n || x.len() != self.symbolic.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseCholesky::solve",
                expected: self.symbolic.n,
                actual: b.len(),
            });
        }
        let (b_re, b_im) = b.raw_bufs();
        let (x_re, x_im) = x.raw_bufs();
        self.solve_raw(client, 1, b_re, b_im, self.symbolic.n, x_re, x_im, self.symbolic.n)
    }

    /// Solve $A X = B$ for multiple right-hand sides.
    pub fn solve_mat(
        &self,
        client: &ComputeClient<R>,
        b: &ComplexDenseMatrix<R, F>,
        x: &mut ComplexDenseMatrix<R, F>,
    ) -> Result<()> {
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

#[derive(Clone)]
struct LdltFrontFactor {
    /// Global ordered row indices of this front (`f_dim = k_factored + m_off`).
    rows: Vec<usize>,
    /// Number of eliminated columns in this front (`k_factored <= rows.len()`).
    k_factored: usize,
    /// Column-major unit-lower factor `L` (`rows.len() x k_factored`).
    l_panel: Vec<Complex<f64>>,
    /// Block diagonal `D` (`1x1` or `2x2` blocks covering `0..k_factored`).
    blocks: Vec<LdltPivotBlock>,
}

#[derive(Clone, Copy)]
enum LdltPivotBlock {
    OneByOne {
        d: Complex<f64>,
    },
    TwoByTwo {
        d11: Complex<f64>,
        d21: Complex<f64>, // lower-left entry; upper-right is conj(d21) if Hermitian else d21
        d22: Complex<f64>,
    },
}

/// Multifrontal supernodal complex sparse $L D L^*$ solver supporting both:
/// - [`ComplexSymmetry::Hermitian`]: $P A P^T = L D L^H$ with Bunch–Kaufman $1\times 1$ / $2\times 2$
///   Hermitian pivots and exact [`Inertia`] (`positive`, `negative`, `zero` eigenvalue counts)
/// - [`ComplexSymmetry::Symmetric`]: $P A P^T = L D L^T$ (unconjugated transpose) for complex-symmetric
///   frequency-domain Helmholtz, electromagnetics/RF, and acoustics systems.
pub struct ComplexSparseLdlt<R: Runtime, F: Float> {
    symbolic: SymbolicCholesky,
    symmetry: ComplexSymmetry,
    config: LdltConfig,
    parent_snode: Vec<usize>,
    children_of: Vec<Vec<usize>>,
    factors: Vec<LdltFrontFactor>,
    inertia: Option<Inertia>,
    factorized: bool,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexSparseLdlt<R, F> {
    /// Run symbolic analysis on a square 0-based CSR sparsity pattern.
    pub fn analyze(
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        symmetry: ComplexSymmetry,
        ordering: Ordering,
        config: LdltConfig,
    ) -> Result<Self> {
        let sym = SymbolicCholesky::analyze(n, row_ptr, col_ind, ordering)?;
        Ok(Self::from_symbolic(sym, symmetry, config))
    }

    /// Run symbolic analysis on a device [`ComplexCsrMatrix`].
    pub fn analyze_csr(
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix<R, F>,
        symmetry: ComplexSymmetry,
        ordering: Ordering,
        config: LdltConfig,
    ) -> Result<Self> {
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseLdlt::analyze_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let (rp, ci) = a.pattern_to_host(client)?;
        Self::analyze(a.nrows(), &rp, &ci, symmetry, ordering, config)
    }

    /// Build from a precomputed [`SymbolicCholesky`] plan.
    pub fn from_symbolic(
        symbolic: SymbolicCholesky,
        symmetry: ComplexSymmetry,
        config: LdltConfig,
    ) -> Self {
        let ns = symbolic.snodes.len();
        let mut parent_snode = vec![usize::MAX; ns];
        let mut children_of = vec![Vec::new(); ns];
        for batches in &symbolic.level_extend_batches {
            for batch in batches {
                for (&c, &p) in batch.children.iter().zip(batch.parents.iter()) {
                    parent_snode[c as usize] = p as usize;
                    children_of[p as usize].push(c as usize);
                }
            }
        }
        Self {
            symbolic,
            symmetry,
            config,
            parent_snode,
            children_of,
            factors: Vec::new(),
            inertia: None,
            factorized: false,
            _marker: PhantomData,
        }
    }

    /// One-shot analyze + factorize a Hermitian or complex-symmetric [`ComplexCsrMatrix`].
    pub fn factorize_csr(
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix<R, F>,
        symmetry: ComplexSymmetry,
        ordering: Ordering,
        config: LdltConfig,
    ) -> Result<Self> {
        let mut solver = Self::analyze_csr(client, a, symmetry, ordering, config)?;
        solver.factorize(client, a)?;
        Ok(solver)
    }

    /// Exact matrix inertia `(positive, negative, zero)` for [`ComplexSymmetry::Hermitian`]
    /// factorizations (`None` for [`ComplexSymmetry::Symmetric`] or before factorization).
    pub fn inertia(&self) -> Option<Inertia> {
        self.inertia
    }

    /// Symmetry mode (`Hermitian` or `Symmetric`).
    pub fn symmetry(&self) -> ComplexSymmetry {
        self.symmetry
    }

    /// Run numeric multifrontal Bunch–Kaufman factorization ($L D L^H$ or $L D L^T$).
    pub fn factorize(
        &mut self,
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix<R, F>,
    ) -> Result<()> {
        let n = self.symbolic.n;
        if a.nrows() != n || a.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseLdlt::factorize",
                expected: n,
                actual: a.nrows(),
            });
        }
        if n == 0 {
            self.factors.clear();
            self.inertia = if self.symmetry == ComplexSymmetry::Hermitian {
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

        let (_, _, val_re_f, val_im_f) = a.to_host_real_imag(client)?;
        let ns = self.symbolic.snodes.len();
        let is_herm = self.symmetry == ComplexSymmetry::Hermitian;

        // Scatter original lower-triangle entries into per-supernode sparse-to-panel storage.
        let mut l_orig = vec![Complex::<f64>::zero(); self.symbolic.l_total_elems];
        for idx in 0..self.symbolic.a_to_l_src.len() {
            let s = self.symbolic.a_to_l_src[idx] as usize;
            let d = self.symbolic.a_to_l_dst[idx] as usize;
            let re = val_re_f[s].to_f64().unwrap_or(0.0);
            let mut im = val_im_f[s].to_f64().unwrap_or(0.0);
            if is_herm && self.symbolic.a_to_l_conj[idx] != 0 {
                im = -im;
            }
            l_orig[d] = Complex::new(re, im);
        }

        // Per-supernode contribution blocks (rows, lower-or-full col-major values) passed to parent.
        type FrontCb = (Vec<usize>, Vec<Complex<f64>>);
        let mut child_cbs: Vec<Option<FrontCb>> = vec![None; ns];
        let mut factors: Vec<Option<LdltFrontFactor>> = vec![None; ns];
        let mut pos_count = 0usize;
        let mut neg_count = 0usize;
        let mut zero_count = 0usize;

        let alpha_bk = self.config.pivot_threshold.clamp(0.001, 0.5);
        let static_piv = self.config.static_reg;

        for snodes_in_lvl in &self.symbolic.level_snodes {
            for &s in snodes_in_lvl {
                let meta = &self.symbolic.snodes[s];
                let k_own = meta.ncols;
                let orig_rows: Vec<usize> = self.symbolic.snode_rows_flat
                    [meta.row_offset..meta.row_offset + meta.nrows]
                    .iter()
                    .map(|&r| r as usize)
                    .collect();

                // Collect any delayed pivot rows from children + own pivot rows + off-diag rows.
                let mut front_rows: Vec<usize> = Vec::new();
                let mut delayed_rows: Vec<usize> = Vec::new();
                for &ch in &self.children_of[s] {
                    if let Some((ref cb_rows, _)) = child_cbs[ch] {
                        for &r in cb_rows {
                            if !orig_rows.contains(&r) && !delayed_rows.contains(&r) {
                                delayed_rows.push(r);
                            }
                        }
                    }
                }
                // Order front_rows: [own pivot cols, delayed pivot cols, off-diagonal cols].
                front_rows.extend_from_slice(&orig_rows[..k_own]);
                front_rows.extend_from_slice(&delayed_rows);
                let k_elim = front_rows.len();
                front_rows.extend_from_slice(&orig_rows[k_own..]);
                let f_dim = front_rows.len();

                let mut row_to_loc = std::collections::HashMap::with_capacity(f_dim * 2);
                for (loc, &g) in front_rows.iter().enumerate() {
                    row_to_loc.insert(g, loc);
                }

                // Assemble full symmetric/Hermitian front F (f_dim x f_dim, col-major).
                let mut front = vec![Complex::<f64>::zero(); f_dim * f_dim];
                // 1. Original supernode entries from l_orig (lower triangle of orig_rows x orig_rows[..k_own]).
                for c_orig in 0..k_own {
                    let lc = row_to_loc[&orig_rows[c_orig]];
                    for r_orig in c_orig..meta.nrows {
                        let lr = row_to_loc[&orig_rows[r_orig]];
                        let val = l_orig[meta.val_offset + r_orig + c_orig * meta.nrows];
                        if lr == lc {
                            front[lr + lc * f_dim] = if is_herm {
                                Complex::from_real(val.re)
                            } else {
                                val
                            };
                        } else {
                            let (r_hi, c_lo, v_lo) = if lr > lc {
                                (lr, lc, val)
                            } else {
                                (lc, lr, if is_herm { val.conj() } else { val })
                            };
                            front[r_hi + c_lo * f_dim] += v_lo;
                            front[c_lo + r_hi * f_dim] += if is_herm { v_lo.conj() } else { v_lo };
                        }
                    }
                }
                // 2. Extend-add children contribution blocks.
                for &ch in &self.children_of[s] {
                    if let Some((cb_rows, cb_vals)) = child_cbs[ch].take() {
                        let cd = cb_rows.len();
                        let locs: Vec<usize> = cb_rows.iter().map(|r| row_to_loc[r]).collect();
                        for cc in 0..cd {
                            let lc = locs[cc];
                            for cr in 0..cd {
                                let lr = locs[cr];
                                front[lr + lc * f_dim] += cb_vals[cr + cc * cd];
                            }
                        }
                    }
                }
                if is_herm {
                    for i in 0..f_dim {
                        front[i + i * f_dim].im = 0.0;
                    }
                }

                // 3. Partial Bunch-Kaufman factorization of first k_elim columns.
                let has_parent = self.parent_snode[s] != usize::MAX;
                let mut blocks = Vec::new();
                let mut k = 0usize;
                let mut limit = k_elim;
                while k < limit {
                    let akk = front[k + k * f_dim];
                    let akk_abs = akk.norm();

                    // Find largest off-diagonal in column k across rows k+1..f_dim.
                    let mut omega_k = 0.0f64;
                    let mut r_max = k;
                    for r in (k + 1)..f_dim {
                        let v = front[r + k * f_dim].norm();
                        if v > omega_k {
                            omega_k = v;
                            r_max = r;
                        }
                    }

                    // Check if 1x1 pivot at k is acceptable.
                    let mut use_1x1 = false;
                    let mut use_2x2 = false;
                    let mut swap_r = k;

                    if omega_k == 0.0 {
                        if akk_abs > 0.0 || !has_parent {
                            use_1x1 = true;
                        }
                    } else if akk_abs >= alpha_bk * omega_k {
                        use_1x1 = true;
                    } else if r_max < limit {
                        // Candidate 2x2 partner inside eliminable set: compute max in column r_max.
                        let arr_abs = front[r_max + r_max * f_dim].norm();
                        let mut omega_r = 0.0f64;
                        for i in k..f_dim {
                            if i != r_max {
                                let v = front[i + r_max * f_dim].norm();
                                if v > omega_r {
                                    omega_r = v;
                                }
                            }
                        }
                        if arr_abs >= alpha_bk * omega_r {
                            // Swap k and r_max and take 1x1 pivot.
                            swap_r = r_max;
                            use_1x1 = true;
                        } else {
                            // Take 2x2 pivot (k, r_max) -> swap k+1 and r_max.
                            swap_r = r_max;
                            use_2x2 = true;
                        }
                    } else {
                        // r_max is in the off-diagonal (delayed) zone: delay column k if parent exists!
                        if !has_parent {
                            // At root: find best remaining pivot in k..limit.
                            let mut best_p = k;
                            let mut best_v = akk_abs;
                            for p in (k + 1)..limit {
                                let v = front[p + p * f_dim].norm();
                                if v > best_v {
                                    best_v = v;
                                    best_p = p;
                                }
                            }
                            if best_v > 0.0 {
                                swap_r = best_p;
                                use_1x1 = true;
                            } else if k + 1 < limit {
                                // Try 2x2 inside k..limit.
                                let mut best_q = k + 1;
                                let mut best_off = 0.0;
                                for q in (k + 1)..limit {
                                    let v = front[q + k * f_dim].norm();
                                    if v > best_off {
                                        best_off = v;
                                        best_q = q;
                                    }
                                }
                                if best_off > 0.0 {
                                    swap_r = best_q;
                                    use_2x2 = true;
                                } else {
                                    use_1x1 = true;
                                }
                            } else {
                                use_1x1 = true;
                            }
                        }
                    }

                    if !use_1x1 && !use_2x2 {
                        // Delay column k to end of eliminable set (index limit - 1).
                        let dst = limit - 1;
                        if k != dst {
                            front_rows.swap(k, dst);
                            sym_swap_front(&mut front, f_dim, k, dst);
                        }
                        limit -= 1;
                        continue;
                    }

                    if use_1x1 {
                        if swap_r != k {
                            front_rows.swap(k, swap_r);
                            sym_swap_front(&mut front, f_dim, k, swap_r);
                        }
                        let mut d = front[k + k * f_dim];
                        if is_herm {
                            d.im = 0.0;
                            if d.re.abs() <= static_piv {
                                if static_piv > 0.0 {
                                    d.re = if d.re >= 0.0 { static_piv } else { -static_piv };
                                } else if d.re == 0.0 {
                                    return Err(LibreSparseError::SingularMatrix {
                                        pivot: front_rows[k] + 1,
                                    });
                                }
                            }
                            if d.re > 0.0 {
                                pos_count += 1;
                            } else if d.re < 0.0 {
                                neg_count += 1;
                            } else {
                                zero_count += 1;
                            }
                        } else if d.norm() <= static_piv {
                            if static_piv > 0.0 {
                                d = Complex::from_real(static_piv);
                            } else if d.norm() == 0.0 {
                                return Err(LibreSparseError::SingularMatrix {
                                    pivot: front_rows[k] + 1,
                                });
                            }
                        }

                        // Compute column L[k+1..f_dim, k] = F[k+1..f_dim, k] / d,
                        // and rank-1 update trailing F[k+1.., k+1..] -= L * d * L^*.
                        let inv_d = d.inv();
                        for r in (k + 1)..f_dim {
                            let l_rk = front[r + k * f_dim] * inv_d;
                            front[r + k * f_dim] = l_rk;
                        }
                        for c in (k + 1)..f_dim {
                            let l_ck = front[c + k * f_dim];
                            let d_lck_star = d * if is_herm { l_ck.conj() } else { l_ck };
                            for r in c..f_dim {
                                let l_rk = front[r + k * f_dim];
                                let upd = l_rk * d_lck_star;
                                front[r + c * f_dim] -= upd;
                                if r == c {
                                    if is_herm {
                                        front[r + c * f_dim].im = 0.0;
                                    }
                                } else {
                                    front[c + r * f_dim] = if is_herm {
                                        front[r + c * f_dim].conj()
                                    } else {
                                        front[r + c * f_dim]
                                    };
                                }
                            }
                        }
                        blocks.push(LdltPivotBlock::OneByOne { d });
                        k += 1;
                    } else {
                        // 2x2 pivot block on (k, k+1) after swapping k+1 with swap_r.
                        if swap_r != k + 1 {
                            front_rows.swap(k + 1, swap_r);
                            sym_swap_front(&mut front, f_dim, k + 1, swap_r);
                        }
                        let mut d11 = front[k + k * f_dim];
                        let d21 = front[(k + 1) + k * f_dim];
                        let d12 = if is_herm { d21.conj() } else { d21 };
                        let mut d22 = front[(k + 1) + (k + 1) * f_dim];
                        if is_herm {
                            d11.im = 0.0;
                            d22.im = 0.0;
                        }
                        let det = d11 * d22 - d12 * d21;
                        if det.norm() == 0.0 {
                            return Err(LibreSparseError::SingularMatrix {
                                pivot: front_rows[k] + 1,
                            });
                        }
                        if is_herm {
                            // 2x2 Hermitian matrix with det = d11*d22 - |d21|^2 (real):
                            // If det < 0 => 1 positive, 1 negative!
                            // If det > 0 => both match sign(d11 + d22)!
                            if det.re < 0.0 {
                                pos_count += 1;
                                neg_count += 1;
                            } else if d11.re + d22.re >= 0.0 {
                                pos_count += 2;
                            } else {
                                neg_count += 2;
                            }
                        }

                        // Solve [L_r1, L_r2] * D = [F_r1, F_r2] for r = k+2..f_dim:
                        // [L_r1, L_r2] = [F_r1, F_r2] * D^{-1},
                        // where D^{-1} = (1/det) * [[d22, -d12], [-d21, d11]].
                        let inv_det = det.inv();
                        for r in (k + 2)..f_dim {
                            let f1 = front[r + k * f_dim];
                            let f2 = front[r + (k + 1) * f_dim];
                            let l1 = (f1 * d22 - f2 * d21) * inv_det;
                            let l2 = (f2 * d11 - f1 * d12) * inv_det;
                            front[r + k * f_dim] = l1;
                            front[r + (k + 1) * f_dim] = l2;
                        }
                        // Rank-2 trailing update: F[r, c] -= [l_r1, l_r2] * D * [l_c1, l_c2]^*.
                        for c in (k + 2)..f_dim {
                            let lc1 = front[c + k * f_dim];
                            let lc2 = front[c + (k + 1) * f_dim];
                            let sc1 = if is_herm { lc1.conj() } else { lc1 };
                            let sc2 = if is_herm { lc2.conj() } else { lc2 };
                            let w1 = d11 * sc1 + d12 * sc2;
                            let w2 = d21 * sc1 + d22 * sc2;
                            for r in c..f_dim {
                                let lr1 = front[r + k * f_dim];
                                let lr2 = front[r + (k + 1) * f_dim];
                                let upd = lr1 * w1 + lr2 * w2;
                                front[r + c * f_dim] -= upd;
                                if r == c {
                                    if is_herm {
                                        front[r + c * f_dim].im = 0.0;
                                    }
                                } else {
                                    front[c + r * f_dim] = if is_herm {
                                        front[r + c * f_dim].conj()
                                    } else {
                                        front[r + c * f_dim]
                                    };
                                }
                            }
                        }
                        front[(k + 1) + k * f_dim] = Complex::zero();
                        blocks.push(LdltPivotBlock::TwoByTwo { d11, d21, d22 });
                        k += 2;
                    }
                }

                let k_factored = k;
                // Extract L panel (f_dim x k_factored, unit diagonal, 0 above).
                let mut l_panel = vec![Complex::<f64>::zero(); f_dim * k_factored];
                for c in 0..k_factored {
                    l_panel[c + c * f_dim] = Complex::one();
                    for r in (c + 1)..f_dim {
                        l_panel[r + c * f_dim] = front[r + c * f_dim];
                    }
                }

                // Extract contribution block (rows k_factored..f_dim) if parent exists.
                let m_rem = f_dim - k_factored;
                if has_parent && m_rem > 0 {
                    let cb_rows = front_rows[k_factored..].to_vec();
                    let mut cb_vals = vec![Complex::<f64>::zero(); m_rem * m_rem];
                    for cc in 0..m_rem {
                        for cr in 0..m_rem {
                            cb_vals[cr + cc * m_rem] =
                                front[(k_factored + cr) + (k_factored + cc) * f_dim];
                        }
                    }
                    child_cbs[s] = Some((cb_rows, cb_vals));
                }

                factors[s] = Some(LdltFrontFactor {
                    rows: front_rows,
                    k_factored,
                    l_panel,
                    blocks,
                });
            }
        }

        self.factors = factors.into_iter().map(|f| f.unwrap()).collect();
        self.inertia = if is_herm {
            Some(Inertia {
                positive: pos_count,
                negative: neg_count,
                zero: zero_count,
            })
        } else {
            None
        };
        self.factorized = true;
        Ok(())
    }

    fn solve_host_multi(&self, nrhs: usize, b_col: &[Complex<f64>]) -> Vec<Complex<f64>> {
        let n = self.symbolic.n;
        let is_herm = self.symmetry == ComplexSymmetry::Hermitian;

        // 1. Permute y = P b (col-major n x nrhs).
        let mut y = vec![Complex::<f64>::zero(); n * nrhs];
        for rhs in 0..nrhs {
            for i in 0..n {
                y[i + rhs * n] = b_col[self.symbolic.perm[i] + rhs * n];
            }
        }

        // 2. Forward solve L y = P b (bottom-up over levels).
        for snodes_in_lvl in &self.symbolic.level_snodes {
            for &s in snodes_in_lvl {
                let f = &self.factors[s];
                let kf = f.k_factored;
                let fd = f.rows.len();
                if kf == 0 {
                    continue;
                }
                for rhs in 0..nrhs {
                    let off = rhs * n;
                    // Solve unit lower L_11 and update off-diagonal L_21 in one sweep.
                    for c in 0..kf {
                        let yc = y[f.rows[c] + off];
                        for r in (c + 1)..fd {
                            y[f.rows[r] + off] -= f.l_panel[r + c * fd] * yc;
                        }
                    }
                }
            }
        }

        // 3. Diagonal block solve D w = y.
        for f in &self.factors {
            if f.k_factored == 0 {
                continue;
            }
            let mut k = 0usize;
            for &blk in &f.blocks {
                match blk {
                    LdltPivotBlock::OneByOne { d } => {
                        let inv_d = d.inv();
                        let r0 = f.rows[k];
                        for rhs in 0..nrhs {
                            y[r0 + rhs * n] *= inv_d;
                        }
                        k += 1;
                    }
                    LdltPivotBlock::TwoByTwo { d11, d21, d22 } => {
                        let d12 = if is_herm { d21.conj() } else { d21 };
                        let inv_det = (d11 * d22 - d12 * d21).inv();
                        let r0 = f.rows[k];
                        let r1 = f.rows[k + 1];
                        for rhs in 0..nrhs {
                            let y0 = y[r0 + rhs * n];
                            let y1 = y[r1 + rhs * n];
                            y[r0 + rhs * n] = (d22 * y0 - d12 * y1) * inv_det;
                            y[r1 + rhs * n] = (d11 * y1 - d21 * y0) * inv_det;
                        }
                        k += 2;
                    }
                }
            }
        }

        // 4. Backward solve L^* z = w (top-down over levels).
        for snodes_in_lvl in self.symbolic.level_snodes.iter().rev() {
            for &s in snodes_in_lvl {
                let f = &self.factors[s];
                let kf = f.k_factored;
                let fd = f.rows.len();
                if kf == 0 {
                    continue;
                }
                for rhs in 0..nrhs {
                    let off = rhs * n;
                    for c in (0..kf).rev() {
                        let mut sum = y[f.rows[c] + off];
                        for r in (c + 1)..fd {
                            let l_rc = f.l_panel[r + c * fd];
                            let l_star = if is_herm { l_rc.conj() } else { l_rc };
                            sum -= l_star * y[f.rows[r] + off];
                        }
                        y[f.rows[c] + off] = sum;
                    }
                }
            }
        }

        // 5. Unpermute x = P^T z.
        let mut x = vec![Complex::<f64>::zero(); n * nrhs];
        for rhs in 0..nrhs {
            for i in 0..n {
                x[self.symbolic.perm[i] + rhs * n] = y[i + rhs * n];
            }
        }
        x
    }

    /// Solve $A x = b$ for a single complex vector.
    pub fn solve(
        &self,
        client: &ComputeClient<R>,
        b: &ComplexDeviceVec<R, F>,
        x: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("ComplexSparseLdlt::solve"));
        }
        let n = self.symbolic.n;
        if b.len() != n || x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseLdlt::solve",
                expected: n,
                actual: b.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let b_host: Vec<Complex<f64>> = b.to_vec(client)?.into_iter().map(|z| z.to_c64()).collect();
        let x_f64 = self.solve_host_multi(1, &b_host);
        let x_f: Vec<Complex<F>> = x_f64.into_iter().map(Complex::from_c64).collect();
        let x_dev = ComplexDeviceVec::from_slice(client, &x_f);
        x.copy_from(client, &x_dev)
    }

    /// Solve $A X = B$ for multiple right-hand sides.
    pub fn solve_mat(
        &self,
        client: &ComputeClient<R>,
        b: &ComplexDenseMatrix<R, F>,
        x: &mut ComplexDenseMatrix<R, F>,
    ) -> Result<()> {
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("ComplexSparseLdlt::solve_mat"));
        }
        let n = self.symbolic.n;
        if b.nrows() != n || x.nrows() != n || x.ncols() != b.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexSparseLdlt::solve_mat",
                expected: n * b.ncols(),
                actual: x.nrows() * x.ncols(),
            });
        }
        if n == 0 || b.ncols() == 0 {
            return Ok(());
        }
        let b_host: Vec<Complex<f64>> = b
            .to_col_major(client)?
            .into_iter()
            .map(|z| z.to_c64())
            .collect();
        let x_f64 = self.solve_host_multi(b.ncols(), &b_host);
        let x_f: Vec<Complex<F>> = x_f64.into_iter().map(Complex::from_c64).collect();
        let x_dev = ComplexDenseMatrix::from_col_major(client, n, b.ncols(), &x_f)?;
        x.copy_from(client, &x_dev)
    }
}

fn sym_swap_front(front: &mut [Complex<f64>], ld: usize, a: usize, b: usize) {
    if a == b {
        return;
    }
    for c in 0..ld {
        front.swap(a + c * ld, b + c * ld);
    }
    for r in 0..ld {
        front.swap(r + a * ld, r + b * ld);
    }
}

// ============================================================================
// 3. ComplexSparseLu (General Unsymmetric Complex: P_r A P_c = L U)
// ============================================================================

const LU_META_STRIDE: usize = 9;
const SMALL_LU_FACTOR_K: usize = 16;

#[cube]
fn zinv_re<F: Float>(ar: F, ai: F) -> F {
    let aa = F::abs(ar);
    let bb = F::abs(ai);
    if aa >= bb {
        let r = ai / ar;
        F::new(1.0) / (ar + ai * r)
    } else {
        let r = ar / ai;
        r / (ai + ar * r)
    }
}

#[cube]
fn zinv_im<F: Float>(ar: F, ai: F) -> F {
    let aa = F::abs(ar);
    let bb = F::abs(ai);
    if aa >= bb {
        let r = ai / ar;
        -r / (ar + ai * r)
    } else {
        let r = ar / ai;
        F::new(-1.0) / (ai + ar * r)
    }
}

/// Batched conflict-free LU extend-add (`1 CTA / (child, parent)` pair).
/// `snode_meta` stride 9: `[col_start, ncols, nrows, val_offset, u_offset, cb_offset, row_offset, rel_map_offset, fwd_work_offset]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_extend_add_lu_cb_kernel<F: Float>(
    cb_re: &mut Array<F>,
    cb_im: &mut Array<F>,
    l_re: &mut Array<F>,
    l_im: &mut Array<F>,
    u_re: &mut Array<F>,
    u_im: &mut Array<F>,
    rel_maps: &Array<u32>,
    snode_meta: &Array<u32>,
    children: &Array<u32>,
    parents: &Array<u32>,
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

/// Batched small-supernode complex LU factorization (`k_s <= 16`, `1 CTA / snode`):
/// Runs partial-pivoting `zgetrf(LU_11)` in SMEM (`2.4 KB f32`), applies row pivots & solves
/// `L_11 * U_12 = P_s * F_12` and `L_21 * U_11 = F_21`, and accumulates `CB_s += L_21 * U_12`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_small_snode_kernel<F: Float>(
    l_re: &mut Array<F>,
    l_im: &mut Array<F>,
    u_re: &mut Array<F>,
    u_im: &mut Array<F>,
    cb_re: &mut Array<F>,
    cb_im: &mut Array<F>,
    pivots: &mut Array<i32>,
    info: &mut Array<u32>,
    snode_meta: &Array<u32>,
    snode_ids: &Array<u32>,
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

    let mut s_re = SharedMemory::<F>::new(272usize);
    let mut s_im = SharedMemory::<F>::new(272usize);
    let mut inv_re = SharedMemory::<F>::new(16usize);
    let mut inv_im = SharedMemory::<F>::new(16usize);
    let mut spiv = SharedMemory::<u32>::new(16usize);

    // 1. Load diagonal block A_11 (k_s x k_s) into padded SMEM.
    let kk = k_s * k_s;
    if tid < kk {
        let r = tid % k_s;
        let c = tid / k_s;
        let g = val_off + r + c * nrows;
        s_re[r + c * 17usize] = l_re[g];
        s_im[r + c * 17usize] = l_im[g];
    }
    sync_cube();

    // 2. Partial-pivoting LU of A_11 in SMEM.
    let mut j = 0usize;
    while j < k_s {
        if tid == 0 {
            let mut best_r = j;
            let mut best_v = F::abs(s_re[j + j * 17usize]) + F::abs(s_im[j + j * 17usize]);
            let mut r = j + 1usize;
            while r < k_s {
                let v = F::abs(s_re[r + j * 17usize]) + F::abs(s_im[r + j * 17usize]);
                if v > best_v {
                    best_v = v;
                    best_r = r;
                }
                r += 1usize;
            }
            spiv[j] = best_r as u32;
            pivots[col_start + j] = best_r as i32;
            if best_v == F::new(0.0) {
                info[0] = (col_start + j + 1usize) as u32;
                inv_re[j] = F::new(1.0);
                inv_im[j] = F::new(0.0);
            } else {
                let pr = s_re[best_r + j * 17usize];
                let pi = s_im[best_r + j * 17usize];
                inv_re[j] = zinv_re::<F>(pr, pi);
                inv_im[j] = zinv_im::<F>(pr, pi);
            }
        }
        sync_cube();

        let p = spiv[j] as usize;
        if p != j && tid < k_s {
            let i1 = j + tid * 17usize;
            let i2 = p + tid * 17usize;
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
            let idx = r + j * 17usize;
            let ar = s_re[idx];
            let ai = s_im[idx];
            s_re[idx] = ar * ir - ai * ii;
            s_im[idx] = ar * ii + ai * ir;
        }
        sync_cube();

        if tid < rem * rem {
            let dr = tid % rem;
            let dc = tid / rem;
            let r = j + 1usize + dr;
            let c = j + 1usize + dc;
            let lr = s_re[r + j * 17usize];
            let li = s_im[r + j * 17usize];
            let ur = s_re[j + c * 17usize];
            let ui = s_im[j + c * 17usize];
            let dst = r + c * 17usize;
            s_re[dst] = s_re[dst] - (lr * ur - li * ui);
            s_im[dst] = s_im[dst] - (lr * ui + li * ur);
        }
        sync_cube();
        j += 1usize;
    }

    // 3. Write LU_11 back to global memory.
    if tid < kk {
        let r = tid % k_s;
        let c = tid / k_s;
        let g = val_off + r + c * nrows;
        l_re[g] = s_re[r + c * 17usize];
        l_im[g] = s_im[r + c * 17usize];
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
                    let lr = s_re[r + col_j * 17usize];
                    let li = s_im[r + col_j * 17usize];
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
                    let ur = s_re[p + col_c * 17usize];
                    let ui = s_im[p + col_c * 17usize];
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

        // 6. Accumulate CB_s += L_21 * U_12.
        let cb_total = m_off * m_off;
        let mut idx = tid;
        while idx < cb_total {
            let row = idx % m_off;
            let col = idx / m_off;
            let col_u = u_off + col * k_s;
            let mut acc_r = F::new(0.0);
            let mut acc_i = F::new(0.0);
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

/// Batched small-supernode LU forward solve (`k_s <= 64`, grid `(num_small, nrhs, 1)`):
/// - `op_mode == 0` (`NoTrans`): apply `P_s`, solve unit-lower `L_11`, compute `fwd_work = L_21 * y`
/// - `op_mode == 1` (`Trans`):   solve `U_11^T`, compute `fwd_work = U_12^T * y`
/// - `op_mode == 2` (`ConjTrans`): solve `U_11^H`, compute `fwd_work = U_12^H * y`
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_fwd_snode_kernel<F: Float>(
    l_re: &Array<F>,
    l_im: &Array<F>,
    u_re: &Array<F>,
    u_im: &Array<F>,
    pivots: &Array<i32>,
    y_re: &mut Array<F>,
    y_im: &mut Array<F>,
    fw_re: &mut Array<F>,
    fw_im: &mut Array<F>,
    snode_meta: &Array<u32>,
    snode_ids: &Array<u32>,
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

    let mut sy_re = SharedMemory::<F>::new(64usize);
    let mut sy_im = SharedMemory::<F>::new(64usize);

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
                let p = pivots[col_start + i] as usize;
                if p != i {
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
                let g = val_off + c + c * nrows;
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
            let mut acc_r = F::new(0.0);
            let mut acc_i = F::new(0.0);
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

/// Batched small-supernode LU backward solve (`k_s <= 64`, grid `(num_small, nrhs, 1)`):
/// - `op_mode == 0` (`NoTrans`): subtract `U_12 * y_off`, solve `U_11`
/// - `op_mode == 1` (`Trans`):   subtract `L_21^T * y_off`, solve `L_11^T`, apply `P_s^T`
/// - `op_mode == 2` (`ConjTrans`): subtract `L_21^H * y_off`, solve `L_11^H`, apply `P_s^T`
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zlu_bwd_snode_kernel<F: Float>(
    l_re: &Array<F>,
    l_im: &Array<F>,
    u_re: &Array<F>,
    u_im: &Array<F>,
    pivots: &Array<i32>,
    snode_rows: &Array<u32>,
    y_re: &mut Array<F>,
    y_im: &mut Array<F>,
    snode_meta: &Array<u32>,
    snode_ids: &Array<u32>,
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

    let mut sy_re = SharedMemory::<F>::new(64usize);
    let mut sy_im = SharedMemory::<F>::new(64usize);
    let mut s_re = SharedMemory::<F>::new(256usize);
    let mut s_im = SharedMemory::<F>::new(256usize);

    // 1. Subtract off-diagonal block * y_off directly (4 threads per row c in 0..k_s).
    let c_idx = tid >> 2usize;
    let lane = tid & 3usize;
    let mut acc_r = F::new(0.0);
    let mut acc_i = F::new(0.0);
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
    sync_cube();

    if tid < k_s {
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
            let col = k_s - 1usize - step;
            if tid == 0 {
                let g = val_off + col + col * nrows;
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
            let col = k_s - 1usize - step;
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
                let i = k_s - 1usize - step;
                let p = pivots[col_start + i] as usize;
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

/// GPU supernodal multifrontal general unsymmetric complex sparse LU solver ($P_r A P_c = L U$).
///
/// Reuses [`SymbolicLu`] across repeated numeric factorizations and supports `NoTrans`, `Trans`,
/// and `ConjTrans` solves.
pub struct ComplexSparseLu<R: Runtime, F: Float> {
    symbolic: SymbolicLu,
    factorized: bool,

    l_re: DeviceVec<R, F>,
    l_im: DeviceVec<R, F>,
    u_re: DeviceVec<R, F>,
    u_im: DeviceVec<R, F>,
    cb_re: DeviceVec<R, F>,
    cb_im: DeviceVec<R, F>,
    pivots_dev: DeviceVec<R, i32>,
    info_dev: DeviceVec<R, u32>,

    snode_meta_dev: DeviceVec<R, u32>,
    snode_rows_dev: DeviceVec<R, u32>,
    rel_maps_dev: DeviceVec<R, u32>,
    row_perm_dev: DeviceVec<R, u32>,
    col_perm_dev: DeviceVec<R, u32>,
    a_to_l_src_dev: DeviceVec<R, u32>,
    a_to_l_dst_dev: DeviceVec<R, u32>,
    a_to_u_src_dev: DeviceVec<R, u32>,
    a_to_u_dst_dev: DeviceVec<R, u32>,
    level_gathers_dev: Vec<GatherTriple<R>>,
    level_zero_cb_dev: Vec<(DeviceVec<R, u32>, usize)>,
    level_extend_dev: LevelExtendBatches<R>,
    level_small_factor_dev: Vec<(DeviceVec<R, u32>, usize)>,
    level_large_factor: Vec<Vec<usize>>,
    level_small_solve_dev: Vec<(DeviceVec<R, u32>, usize)>,
    level_large_solve: Vec<Vec<usize>>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexSparseLu<R, F> {
    /// Run symbolic LU analysis on a square 0-based CSR pattern.
    pub fn analyze(
        client: &ComputeClient<R>,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        let cfg = SparseLuConfig {
            ordering,
            ..Default::default()
        };
        let sym = SymbolicLu::analyze_with_config(n, row_ptr, col_ind, &cfg)?;
        Ok(Self::from_symbolic(client, sym))
    }

    /// Run symbolic LU analysis on a device [`ComplexCsrMatrix`].
    pub fn analyze_csr(
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix<R, F>,
        ordering: Ordering,
    ) -> Result<Self> {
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

    /// Build from a precomputed [`SymbolicLu`] plan.
    pub fn from_symbolic(client: &ComputeClient<R>, symbolic: SymbolicLu) -> Self {
        let l_len = symbolic.sym.l_total_elems.max(1);
        let u_len = symbolic.u_total_elems.max(1);
        let cb_len = symbolic.sym.cb_workspace_elems.max(1);
        let piv_len = symbolic.sym.n.max(1);

        let l_re = DeviceVec::<R, F>::zeros(client, l_len);
        let l_im = DeviceVec::<R, F>::zeros(client, l_len);
        let u_re = DeviceVec::<R, F>::zeros(client, u_len);
        let u_im = DeviceVec::<R, F>::zeros(client, u_len);
        let cb_re = DeviceVec::<R, F>::zeros(client, cb_len);
        let cb_im = DeviceVec::<R, F>::zeros(client, cb_len);
        let pivots_dev = DeviceVec::<R, i32>::zeros(client, piv_len);
        let info_dev = DeviceVec::<R, u32>::from_slice(client, &[0u32]);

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
                if meta.ncols <= SMALL_LU_FACTOR_K {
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
        }
    }

    /// One-shot analyze + factorize a general complex [`ComplexCsrMatrix`].
    pub fn factorize_csr(
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix<R, F>,
        ordering: Ordering,
    ) -> Result<Self> {
        let mut solver = Self::analyze_csr(client, a, ordering)?;
        solver.factorize(client, a)?;
        Ok(solver)
    }

    /// Underlying [`SymbolicLu`] plan.
    pub fn symbolic(&self) -> &SymbolicLu {
        &self.symbolic
    }

    /// Run numeric GPU supernodal complex LU factorization (zero per-supernode syncs).
    pub fn factorize(
        &mut self,
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix<R, F>,
    ) -> Result<()> {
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
                scatter_complex_raw_kernel::launch_unchecked::<F, R>(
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
                scatter_complex_raw_kernel::launch_unchecked::<F, R>(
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
                    batched_zero_complex_cb_kernel::launch_unchecked::<F, R>(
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
                        batched_extend_add_lu_cb_kernel::launch_unchecked::<F, R>(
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

            // 3. Batched small-supernode LU factorization (k_s <= 16).
            let (ref sf_dev, sf_n) = self.level_small_factor_dev[lvl];
            let mut sb = 0usize;
            while sb < sf_n {
                let chunk = (sf_n - sb).min(MAX_BATCH_GRID_X);
                unsafe {
                    batched_zlu_small_snode_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(chunk as u32, 1, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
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

            // 4. Large supernodes (k_s > 16): zero-sync BLAS-3 path.
            for &s in &self.level_large_factor[lvl] {
                let meta = &self.symbolic.sym.snodes[s];
                let k_s = meta.ncols;
                let nrows = meta.nrows;
                let m_off = nrows - k_s;
                let u_off = self.symbolic.u_offsets[s];

                zgetrf_submatrix_device_status::<R, F>(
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
                    zlaswp_submatrix_raw::<R, F>(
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
        client: &ComputeClient<R>,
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

        let y = ComplexDenseMatrix::<R, F>::uninit(client, n, nrhs);
        let work_ld = self.symbolic.sym.max_fwd_work_len.max(1);
        let fwd_work = ComplexDenseMatrix::<R, F>::uninit(client, work_ld, nrhs);
        let (y_re, y_im) = y.raw_bufs();
        let (fw_re, fw_im) = fwd_work.raw_bufs();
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
            permute_complex_rows_kernel::launch_unchecked::<F, R>(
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
                    batched_zlu_fwd_snode_kernel::launch_unchecked::<F, R>(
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
                    zlaswp_submatrix_raw::<R, F>(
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
                    level_fwd_gather_sub_complex_kernel::launch_unchecked::<F, R>(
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
                    batched_zlu_bwd_snode_kernel::launch_unchecked::<F, R>(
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
                        gather_snode_rows_complex_kernel::launch_unchecked::<F, R>(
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
                    zlaswp_submatrix_raw::<R, F>(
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
            permute_complex_rows_kernel::launch_unchecked::<F, R>(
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

    /// Solve $A x = b$ for a single complex vector.
    pub fn solve(
        &self,
        client: &ComputeClient<R>,
        b: &ComplexDeviceVec<R, F>,
        x: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()> {
        self.solve_op(client, ComplexOp::NoTrans, b, x)
    }

    /// Solve $\operatorname{op}(A) x = b$ (`NoTrans`, `Trans`, or `ConjTrans`).
    pub fn solve_op(
        &self,
        client: &ComputeClient<R>,
        op: ComplexOp,
        b: &ComplexDeviceVec<R, F>,
        x: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()> {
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

    /// Solve $A X = B$ for multiple right-hand sides.
    pub fn solve_mat(
        &self,
        client: &ComputeClient<R>,
        b: &ComplexDenseMatrix<R, F>,
        x: &mut ComplexDenseMatrix<R, F>,
    ) -> Result<()> {
        self.solve_mat_op(client, ComplexOp::NoTrans, b, x)
    }

    /// Solve $\operatorname{op}(A) X = B$ for multiple right-hand sides.
    pub fn solve_mat_op(
        &self,
        client: &ComputeClient<R>,
        op: ComplexOp,
        b: &ComplexDenseMatrix<R, F>,
        x: &mut ComplexDenseMatrix<R, F>,
    ) -> Result<()> {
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
        self.solve_raw(client, op, b.ncols(), b_re, b_im, b.ld(), x_re, x_im, x.ld())
    }
}

// ============================================================================
// 4. ComplexSparseQr (Multifrontal Complex Sparse QR: A P_c = Q R)
// ============================================================================

const QR_META_STRIDE: usize = 15;
const SMALL_QR_FACTOR_H: usize = 256;
const SMALL_QR_FACTOR_W: usize = 48;
const SMALL_QR_APPLY_H: usize = 256;
const SMALL_QR_APPLY_P: usize = 48;
const SMALL_QR_BWD_K: usize = 64;

/// Single-launch flat scatter of original RHS rows `B[orig_src[i], col]` into
/// `rhs_front[orig_dst[i], col]` across all fronts.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn scatter_qr_rhs_orig_flat_kernel<F: Float>(
    orig_src: &Array<u32>,
    orig_dst: &Array<u32>,
    b_re: &Array<F>,
    b_im: &Array<F>,
    rhs_re: &mut Array<F>,
    rhs_im: &mut Array<F>,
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
/// (`1 CTA of 128 threads / front`, `h_s <= 256`, `w_s <= 48`, 3 KB SMEM f32).
///
/// `front_meta` stride 15:
/// `[col_start, k_s, w_s, h_s, p_s, eff_r_cb, front_off, tau_off, rhs_off, row_off, rel_off,
///   p_front_off, p_h, child_row_start, p_rhs_off]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zqr_small_front_kernel<F: Float>(
    front_re: &mut Array<F>,
    front_im: &mut Array<F>,
    tau_re: &mut Array<F>,
    tau_im: &mut Array<F>,
    rel_maps: &Array<u32>,
    front_meta: &Array<u32>,
    batch_snodes: &Array<u32>,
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

    let tid = UNIT_POS_X as usize; // 0..128
    let warp = tid >> 5usize; // 0..4
    let lane = tid & 31usize; // 0..32
    let w_base = warp * 32usize;

    let mut s_re = SharedMemory::<F>::new(128usize);
    let mut s_im = SharedMemory::<F>::new(128usize);
    let mut s_vr = SharedMemory::<F>::new(256usize);
    let mut s_vi = SharedMemory::<F>::new(256usize);
    let mut s_scalars = SharedMemory::<F>::new(4usize);

    let mut k = 0usize;
    while k < p_s {
        let col_k = front_off + k * h_s;
        let mut acc = F::new(0.0);
        let mut r = k + 1usize + tid;
        while r < h_s {
            let ar = front_re[col_k + r];
            let ai = front_im[col_k + r];
            acc += ar * ar + ai * ai;
            r += 128usize;
        }
        s_re[tid] = acc;
        sync_cube();
        #[unroll]
        for step in 0..7usize {
            let st = 64usize >> step;
            if tid < st {
                s_re[tid] = s_re[tid] + s_re[tid + st];
            }
            sync_cube();
        }

        if tid == 0 {
            let sigma = s_re[0];
            let x0r = front_re[col_k + k];
            let x0i = front_im[col_k + k];
            if sigma == F::new(0.0) && x0i == F::new(0.0) {
                tau_re[tau_off + k] = F::new(0.0);
                tau_im[tau_off + k] = F::new(0.0);
                s_scalars[0] = F::new(0.0);
                s_scalars[1] = F::new(0.0);
                s_scalars[2] = F::new(0.0);
                s_scalars[3] = F::new(0.0);
            } else {
                let norm = F::sqrt(x0r * x0r + x0i * x0i + sigma);
                let beta = if x0r >= F::new(0.0) { -norm } else { norm };
                let tr = (beta - x0r) / beta;
                let ti = -x0i / beta;
                let dr = x0r - beta;
                let di = x0i;
                let sr = zinv_re::<F>(dr, di);
                let si = zinv_im::<F>(dr, di);
                front_re[col_k + k] = beta;
                front_im[col_k + k] = F::new(0.0);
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

        if tr != F::new(0.0) || ti != F::new(0.0) {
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
                rr += 128usize;
            }
            sync_cube();

            let ctau_r = tr;
            let ctau_i = -ti;
            let mut c_base = k + 1usize;
            while c_base < w_s {
                let c = c_base + warp;
                let mut dot_r = F::new(0.0);
                let mut dot_i = F::new(0.0);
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
                        r2 += 32usize;
                    }
                }
                s_re[w_base + lane] = dot_r;
                s_im[w_base + lane] = dot_i;
                sync_cube();
                #[unroll]
                for step in 0..5usize {
                    let st = 16usize >> step;
                    if lane < st {
                        s_re[w_base + lane] = s_re[w_base + lane] + s_re[w_base + lane + st];
                        s_im[w_base + lane] = s_im[w_base + lane] + s_im[w_base + lane + st];
                    }
                    sync_cube();
                }
                if c < w_s {
                    let dr = s_re[w_base];
                    let di = s_im[w_base];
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
                        r2 += 32usize;
                    }
                }
                c_base += 4usize;
            }
            sync_cube();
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
            idx += 128usize;
        }
    }
}

/// Batched small-front bottom-up `Q_s^H` application + fused CB RHS propagation to parent
/// (`grid (batch, nrhs, 1)`, 128 threads/CTA, `h_s <= 256`, `p_s <= 48`, 3 KB SMEM f32).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zqr_apply_qh_small_kernel<F: Float>(
    front_re: &Array<F>,
    front_im: &Array<F>,
    tau_re: &Array<F>,
    tau_im: &Array<F>,
    rhs_re: &mut Array<F>,
    rhs_im: &mut Array<F>,
    front_meta: &Array<u32>,
    batch_snodes: &Array<u32>,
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
    let mut sx_re = SharedMemory::<F>::new(256usize);
    let mut sx_im = SharedMemory::<F>::new(256usize);
    let mut s_re = SharedMemory::<F>::new(128usize);
    let mut s_im = SharedMemory::<F>::new(128usize);

    let col_rhs = col * rhs_ld;
    let mut r = tid;
    while r < h_s {
        let idx = rhs_off + r + col_rhs;
        sx_re[r] = rhs_re[idx];
        sx_im[r] = rhs_im[idx];
        r += 128usize;
    }
    sync_cube();

    let mut k = 0usize;
    while k < p_s {
        let tr = tau_re[tau_off + k];
        let ti = tau_im[tau_off + k];
        if tr != F::new(0.0) || ti != F::new(0.0) {
            let col_k = front_off + k * h_s;
            let mut dot_r = F::new(0.0);
            let mut dot_i = F::new(0.0);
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
                rr += 128usize;
            }
            s_re[tid] = dot_r;
            s_im[tid] = dot_i;
            sync_cube();
            #[unroll]
            for step in 0..7usize {
                let st = 64usize >> step;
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
                r2 += 128usize;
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
        r_out += 128usize;
    }
    // Directly propagate CB rows to parent front RHS (disjoint per child -> race-free).
    if eff_r_cb > 0 {
        let mut r_cb = tid;
        while r_cb < eff_r_cb {
            let dst = p_rhs_off + child_row_start + r_cb + col_rhs;
            rhs_re[dst] = sx_re[k_s + r_cb];
            rhs_im[dst] = sx_im[k_s + r_cb];
            r_cb += 128usize;
        }
    }
}

/// Batched small-front top-down back-substitution (`grid (batch, nrhs, 1)`, 64 threads/CTA,
/// `k_s <= 64`, 512 B SMEM f32): `R_11 y_s = rhs_s - R_12 y_off`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_zqr_bwd_small_kernel<F: Float>(
    front_re: &Array<F>,
    front_im: &Array<F>,
    rhs_re: &Array<F>,
    rhs_im: &Array<F>,
    y_re: &mut Array<F>,
    y_im: &mut Array<F>,
    snode_cols: &Array<u32>,
    front_meta: &Array<u32>,
    batch_snodes: &Array<u32>,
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
    let mut sy_re = SharedMemory::<F>::new(64usize);
    let mut sy_im = SharedMemory::<F>::new(64usize);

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
    front_re: &mut Array<F>,
    front_im: &mut Array<F>,
    rel_maps: &Array<u32>,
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
    rhs_re: &mut Array<F>,
    rhs_im: &mut Array<F>,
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
    rhs_re: &Array<F>,
    rhs_im: &Array<F>,
    y_re: &mut Array<F>,
    y_im: &mut Array<F>,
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

/// GPU multifrontal complex sparse QR solver ($A P_c = Q R$) for square and overdetermined
/// rectangular (`nrows >= ncols`) complex sparse systems $\min_x \|A x - b\|_2$.
pub struct ComplexSparseQr<R: Runtime, F: Float> {
    symbolic: SymbolicQr,
    factorized: bool,

    front_re: DeviceVec<R, F>,
    front_im: DeviceVec<R, F>,
    tau_re: DeviceVec<R, F>,
    tau_im: DeviceVec<R, F>,

    snode_cols_dev: DeviceVec<R, u32>,
    rel_maps_dev: DeviceVec<R, u32>,
    col_perm_dev: DeviceVec<R, u32>,
    a_to_front_src_dev: DeviceVec<R, u32>,
    a_to_front_dst_dev: DeviceVec<R, u32>,
    orig_rhs_src_dev: DeviceVec<R, u32>,
    orig_rhs_dst_dev: DeviceVec<R, u32>,
    orig_rhs_count: usize,

    front_meta_dev: DeviceVec<R, u32>,
    small_factor_snodes_dev: DeviceVec<R, u32>,
    small_apply_snodes_dev: DeviceVec<R, u32>,
    small_bwd_snodes_dev: DeviceVec<R, u32>,
    level_plans: Vec<QrLevelPlan>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexSparseQr<R, F> {
    /// Run symbolic QR analysis on a rectangular (`nrows >= ncols`) 0-based CSR pattern.
    pub fn analyze(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        let sym = SymbolicQr::analyze(nrows, ncols, row_ptr, col_ind, ordering)?;
        Ok(Self::from_symbolic(client, sym))
    }

    /// Run symbolic QR analysis with custom [`SupernodeConfig`].
    pub fn analyze_with_config(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
        config: SupernodeConfig,
    ) -> Result<Self> {
        let sym = SymbolicQr::analyze_with_config(nrows, ncols, row_ptr, col_ind, ordering, config)?;
        Ok(Self::from_symbolic(client, sym))
    }

    /// Run symbolic QR analysis on a device [`ComplexCsrMatrix`] (`nrows >= ncols`).
    pub fn analyze_csr(
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix<R, F>,
        ordering: Ordering,
    ) -> Result<Self> {
        let (rp, ci) = a.pattern_to_host(client)?;
        Self::analyze(client, a.nrows(), a.ncols(), &rp, &ci, ordering)
    }

    /// Build from a precomputed [`SymbolicQr`] plan.
    pub fn from_symbolic(client: &ComputeClient<R>, symbolic: SymbolicQr) -> Self {
        let f_len = symbolic.total_front_elems.max(1);
        let t_len = symbolic.total_tau_elems.max(1);
        let front_re = DeviceVec::<R, F>::zeros(client, f_len);
        let front_im = DeviceVec::<R, F>::zeros(client, f_len);
        let tau_re = DeviceVec::<R, F>::zeros(client, t_len);
        let tau_im = DeviceVec::<R, F>::zeros(client, t_len);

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
        }
    }

    /// One-shot analyze + factorize a [`ComplexCsrMatrix`].
    pub fn factorize_csr(
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix<R, F>,
        ordering: Ordering,
    ) -> Result<Self> {
        let mut solver = Self::analyze_csr(client, a, ordering)?;
        solver.factorize(client, a)?;
        Ok(solver)
    }

    /// Underlying [`SymbolicQr`] plan.
    pub fn symbolic(&self) -> &SymbolicQr {
        &self.symbolic
    }

    /// Run numeric GPU multifrontal complex QR factorization.
    pub fn factorize(
        &mut self,
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix<R, F>,
    ) -> Result<()> {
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
                scatter_complex_raw_kernel::launch_unchecked::<F, R>(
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
                        batched_zqr_small_front_kernel::launch_unchecked::<F, R>(
                            client,
                            CubeCount::Static(chunk as u32, 1, 1),
                            CubeDim::new_1d(128),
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

            // 2. Large fronts via blocked BLAS-3 zgeqrf_submatrix + CB scatter.
            for &s in &plan.large_factor {
                let f = &self.symbolic.fronts[s];
                zgeqrf_submatrix::<R, F>(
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
                );
                if f.parent != usize::MAX && f.r_cb > 0 {
                    let m_off = f.front_width - f.ncols;
                    let p = &self.symbolic.fronts[f.parent];
                    let (cc, cd) = launch_config_1d(f.r_cb * m_off);
                    unsafe {
                        scatter_qr_cb_complex_kernel::launch_unchecked::<F, R>(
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

        self.factorized = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_raw(
        &self,
        client: &ComputeClient<R>,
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
        let rhs_front = ComplexDenseMatrix::<R, F>::zeros(client, rhs_ld, nrhs);
        let y = ComplexDenseMatrix::<R, F>::zeros(client, ncols, nrhs);

        let has_large_bwd = self.level_plans.iter().any(|p| !p.large_bwd.is_empty());
        let max_moff = if has_large_bwd {
            self.symbolic
                .fronts
                .iter()
                .map(|f| f.front_width.saturating_sub(f.ncols))
                .max()
                .unwrap_or(1)
                .max(1)
        } else {
            1
        };
        let off_work = ComplexDenseMatrix::<R, F>::uninit(client, max_moff, nrhs);

        let (rf_re, rf_im) = rhs_front.raw_bufs();
        let (y_re, y_im) = y.raw_bufs();
        let (ow_re, ow_im) = off_work.raw_bufs();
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
                scatter_qr_rhs_orig_flat_kernel::launch_unchecked::<F, R>(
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
                        batched_zqr_apply_qh_small_kernel::launch_unchecked::<F, R>(
                            client,
                            CubeCount::Static(chunk as u32, nrhs as u32, 1),
                            CubeDim::new_1d(128),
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
                    zunmqr_submatrix::<R, F>(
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
                        copy_qr_rhs_cb_kernel::launch_unchecked::<F, R>(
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
                        batched_zqr_bwd_small_kernel::launch_unchecked::<F, R>(
                            client,
                            CubeCount::Static(chunk as u32, nrhs as u32, 1),
                            CubeDim::new_1d(64),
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
                    copy_qr_rhs_to_y_kernel::launch_unchecked::<F, R>(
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
                        gather_snode_rows_complex_kernel::launch_unchecked::<F, R>(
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
            permute_complex_rows_kernel::launch_unchecked::<F, R>(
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

    /// Solve $\min_x \|A x - b\|_2$ for a single complex right-hand side.
    pub fn solve(
        &self,
        client: &ComputeClient<R>,
        b: &ComplexDeviceVec<R, F>,
        x: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()> {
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

    /// Solve $\min_X \|A X - B\|_F$ for multiple complex right-hand sides.
    pub fn solve_mat(
        &self,
        client: &ComputeClient<R>,
        b: &ComplexDenseMatrix<R, F>,
        x: &mut ComplexDenseMatrix<R, F>,
    ) -> Result<()> {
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

#[allow(dead_code)]
fn _keep_f64_scalar_import<F: Float + num_traits::Float>(v: f64) -> F {
    f64_to_scalar::<F>(v)
}
