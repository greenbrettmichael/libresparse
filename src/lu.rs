//! Blocked dense LU factorization with partial pivoting (`getrf`, `getrf_device_status`) and
//! triangular solves (`getrs`, `getrs_vec`, `lu_solve`, `lu_solve_mat`).
//!
//! Computes $P A = L U$ in-place on a column-major `m x n` [`DenseMatrix`] (unit lower $L$,
//! upper $U$, 0-based row-interchange pivots [`LuPivots`]), with zero-sync device-resident
//! singularity status reporting ([`LuStatus`]) matching LAPACK / cuSOLVER `info` semantics.

use core::marker::PhantomData;
use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::plane_reduce_params;
use crate::blas2::trsv;
use crate::blas3::{gemm_submatrix, trsm_submatrix};
use crate::dense::{DenseMatrix, Diag, RawBuf, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::types::{DeviceVec, WORKGROUP_SIZE, launch_config_1d};

/// Outer macro-panel width for two-level blocked right-looking LU (saturates Tier 2 BLAS-3
/// `trsm_submatrix` and `gemm_submatrix`).
const GETRF_NB_F64: usize = 128;
const GETRF_NB_F32: usize = 128;
/// Inner micro-panel width (`16` keeps CALU local/reduce SMEM compact and fast while minimizing
/// per-chunk GEPP work).
const GETRF_IB_F64: usize = 16;
const GETRF_IB_F32: usize = 16;
const PANEL_THREADS: usize = 256;

/// Device-resident LAPACK/cuSOLVER-style status buffer returned by [`getrf_device_status`].
///
/// - `0`: factorization succeeded ($U$ has all nonzero diagonal pivots).
/// - `k > 0`: $U_{k-1, k-1}$ (1-based index `k`) is exactly zero (matrix is singular).
pub struct LuStatus<R: Runtime> {
    handle: Handle,
    _marker: PhantomData<R>,
}

impl<R: Runtime> LuStatus<R> {
    pub fn zero(client: &ComputeClient<R>) -> Self {
        let handle = client.create_from_slice(i32::as_bytes(&[0i32]));
        Self {
            handle,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn handle(&self) -> &Handle {
        &self.handle
    }

    /// Read the raw `i32` status value back to the host.
    pub fn read_info(&self, client: &ComputeClient<R>) -> Result<i32> {
        let bytes = client
            .read_one(self.handle.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let slice = i32::from_bytes(&bytes);
        slice
            .first()
            .copied()
            .ok_or_else(|| LibreSparseError::DeviceError("short LuStatus read".to_string()))
    }

    /// Read status from device and return [`LibreSparseError::NumericalBreakdown`] if singular.
    pub fn check(&self, client: &ComputeClient<R>) -> Result<()> {
        let info = self.read_info(client)?;
        if info == 0 {
            Ok(())
        } else {
            Err(LibreSparseError::NumericalBreakdown {
                iteration: info as usize,
                reason: format!("matrix is singular (zero U diagonal pivot at column {info})"),
            })
        }
    }
}

/// Device-resident partial-pivoting row interchange array produced by [`getrf`] /
/// [`getrf_device_status`].
///
/// Entry `ipiv[k]` (`0 <= k < min(m, n)`) stores the **0-based** row index swapped with row `k`
/// at elimination step `k`.
pub struct LuPivots<R: Runtime> {
    handle: Handle,
    len: usize,
    _marker: PhantomData<R>,
}

impl<R: Runtime> LuPivots<R> {
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn handle(&self) -> &Handle {
        &self.handle
    }

    /// Download the 0-based pivot array to the host.
    pub fn to_vec(&self, client: &ComputeClient<R>) -> Result<Vec<i32>> {
        if self.len == 0 {
            return Ok(Vec::new());
        }
        let bytes = client
            .read_one(self.handle.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        Ok(i32::from_bytes(&bytes)[..self.len].to_vec())
    }
}

// ============================================================================
// GPU Kernels
// ============================================================================

/// Single-CTA (256 threads) L1-resident unblocked micro-panel LU (`getf2`) on columns
/// `j0..j0+jb` (`jb <= 32`) and rows `j0..m`, with warp-shuffle argmax pivot selection.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn getf2_panel_kernel<F: Float>(
    a: &mut Array<F>,
    ipiv: &mut Array<i32>,
    info: &mut Array<i32>,
    m_u32: u32,
    lda_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
    #[comptime] ib: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let m = m_u32 as usize;
    let lda = lda_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;

    let mut s_max_val = SharedMemory::<F>::new(PANEL_THREADS);
    let mut s_max_idx = SharedMemory::<u32>::new(PANEL_THREADS);
    let mut s_urow = SharedMemory::<F>::new(ib);
    let mut s_piv_row = SharedMemory::<u32>::new(1usize);
    let mut s_inv_piv = SharedMemory::<F>::new(1usize);
    let mut s_is_zero = SharedMemory::<u32>::new(1usize);

    let mut k = 0usize;
    while k < jb {
        let col = j0 + k;
        let row_start = j0 + k;

        // 1. Parallel max-abs pivot search over rows `row_start..m` with deterministic tie-break.
        let mut best_v = F::new(-1.0);
        let mut best_r = row_start as u32;
        let mut r = row_start + tid;
        while r < m {
            let v = F::abs(a[r + col * lda]);
            if v > best_v || (v == best_v && (r as u32) < best_r) {
                best_v = v;
                best_r = r as u32;
            }
            r += PANEL_THREADS;
        }

        if comptime!(use_plane) {
            let lane = tid & 31usize;
            let warp = tid >> 5usize;

            let ov16 = plane_shuffle_xor(best_v, 16u32);
            let oi16 = plane_shuffle_xor(best_r, 16u32);
            if ov16 > best_v || (ov16 == best_v && oi16 < best_r) {
                best_v = ov16;
                best_r = oi16;
            }
            let ov8 = plane_shuffle_xor(best_v, 8u32);
            let oi8 = plane_shuffle_xor(best_r, 8u32);
            if ov8 > best_v || (ov8 == best_v && oi8 < best_r) {
                best_v = ov8;
                best_r = oi8;
            }
            let ov4 = plane_shuffle_xor(best_v, 4u32);
            let oi4 = plane_shuffle_xor(best_r, 4u32);
            if ov4 > best_v || (ov4 == best_v && oi4 < best_r) {
                best_v = ov4;
                best_r = oi4;
            }
            let ov2 = plane_shuffle_xor(best_v, 2u32);
            let oi2 = plane_shuffle_xor(best_r, 2u32);
            if ov2 > best_v || (ov2 == best_v && oi2 < best_r) {
                best_v = ov2;
                best_r = oi2;
            }
            let ov1 = plane_shuffle_xor(best_v, 1u32);
            let oi1 = plane_shuffle_xor(best_r, 1u32);
            if ov1 > best_v || (ov1 == best_v && oi1 < best_r) {
                best_v = ov1;
                best_r = oi1;
            }

            if lane == 0 {
                s_max_val[warp] = best_v;
                s_max_idx[warp] = best_r;
            }
            sync_cube();
            if warp == 0 {
                let mut wv = F::new(-1.0);
                let mut wi = m as u32;
                if lane < num_warps {
                    wv = s_max_val[lane];
                    wi = s_max_idx[lane];
                }
                if comptime!(num_warps >= 8) {
                    let ov = plane_shuffle_xor(wv, 4u32);
                    let oi = plane_shuffle_xor(wi, 4u32);
                    if ov > wv || (ov == wv && oi < wi) {
                        wv = ov;
                        wi = oi;
                    }
                }
                if comptime!(num_warps >= 4) {
                    let ov = plane_shuffle_xor(wv, 2u32);
                    let oi = plane_shuffle_xor(wi, 2u32);
                    if ov > wv || (ov == wv && oi < wi) {
                        wv = ov;
                        wi = oi;
                    }
                }
                if comptime!(num_warps >= 2) {
                    let ov = plane_shuffle_xor(wv, 1u32);
                    let oi = plane_shuffle_xor(wi, 1u32);
                    if ov > wv || (ov == wv && oi < wi) {
                        wv = ov;
                        wi = oi;
                    }
                }
                if lane == 0 {
                    let piv_r = wi as usize;
                    s_piv_row[0] = wi;
                    ipiv[col] = piv_r as i32;
                    if wv == F::new(0.0) {
                        s_is_zero[0] = 1u32;
                        if info[0] == 0i32 {
                            info[0] = (col + 1) as i32;
                        }
                    } else {
                        s_is_zero[0] = 0u32;
                    }
                }
            }
            sync_cube();
        } else {
            s_max_val[tid] = best_v;
            s_max_idx[tid] = best_r;
            sync_cube();

            let mut stride = (CUBE_DIM_X as usize) >> 1;
            while stride > 0 {
                if tid < stride {
                    let va = s_max_val[tid];
                    let ia = s_max_idx[tid];
                    let vb = s_max_val[tid + stride];
                    let ib = s_max_idx[tid + stride];
                    if vb > va || (vb == va && ib < ia) {
                        s_max_val[tid] = vb;
                        s_max_idx[tid] = ib;
                    }
                }
                sync_cube();
                stride >>= 1;
            }

            if tid == 0 {
                let piv_r = s_max_idx[0] as usize;
                let piv_abs = s_max_val[0];
                s_piv_row[0] = piv_r as u32;
                ipiv[col] = piv_r as i32;
                if piv_abs == F::new(0.0) {
                    s_is_zero[0] = 1u32;
                    if info[0] == 0i32 {
                        info[0] = (col + 1) as i32;
                    }
                } else {
                    s_is_zero[0] = 0u32;
                }
            }
            sync_cube();
        }

        let piv_r = s_piv_row[0] as usize;

        // 2. Swap rows `row_start` and `piv_r` across the `jb` micro-panel columns.
        if piv_r != row_start && tid < jb {
            let pc = j0 + tid;
            let p0 = row_start + pc * lda;
            let p1 = piv_r + pc * lda;
            let tmp = a[p0];
            a[p0] = a[p1];
            a[p1] = tmp;
        }
        sync_cube();

        if s_is_zero[0] == 0u32 {
            if tid == 0 {
                s_inv_piv[0] = F::new(1.0) / a[row_start + col * lda];
            }
            if tid > k && tid < jb {
                s_urow[tid] = a[row_start + (j0 + tid) * lda];
            }
            sync_cube();

            let inv_piv = s_inv_piv[0];
            // 3. Scale column k below diagonal and apply rank-1 update to micro-panel cols k+1..jb.
            let mut rr = row_start + 1 + tid;
            while rr < m {
                let l_rk = a[rr + col * lda] * inv_piv;
                a[rr + col * lda] = l_rk;
                let mut c = k + 1;
                while c < jb {
                    let pos = rr + (j0 + c) * lda;
                    a[pos] -= l_rk * s_urow[c];
                    c += 1;
                }
                rr += PANEL_THREADS;
            }
        }
        sync_cube();
        k += 1;
    }
}

/// Maximum parallel row-partition CTAs in multi-CTA Tournament Pivoting (`CALU`).
const CALU_MAX_BLOCKS: usize = 32;
/// Streaming tile height per CTA in `calu_local_lu_kernel` (`64 * 17 * 8 B = 8.7 KB` SMEM in `f64`).
const CALU_CHUNK_H: usize = 64;
const CALU_CHUNK_STRIDE: usize = CALU_CHUNK_H + 1;
/// Minimum remaining panel height to dispatch multi-CTA CALU over single-CTA `getf2`.
const CALU_MIN_M: usize = 512;
/// Columns handled per CTA in `panel_laswp_trsm_kernel` (spreads up to 112 cols across 56 CTAs).
const PTRS_COLS_PER_CTA: usize = 2;

/// Stage 1 of Multi-CTA Tournament Pivoting (CALU): partitions rows `[col_q, m)` across up to
/// `CALU_MAX_BLOCKS` CTAs running across all SMs. Each 64-thread CTA streams through its row
/// range in 64-row SMEM chunks (`<= 9.5 KB` SMEM in `f64`), selecting `cb` local pivot rows via
/// local GEPP and emitting their **original** unfactored values into contiguous `cand_vals`
/// (`cand_ld x cb`) and row indices into `cand_rows`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn calu_local_lu_kernel<F: Float>(
    a: &Array<F>,
    cand_vals: &mut Array<F>,
    cand_rows: &mut Array<u32>,
    m_u32: u32,
    lda_u32: u32,
    col_q_u32: u32,
    cb_u32: u32,
    num_blocks_u32: u32,
    cand_ld_u32: u32,
    #[comptime] ib: usize,
    #[comptime] use_plane: bool,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let m = m_u32 as usize;
    let lda = lda_u32 as usize;
    let col_q = col_q_u32 as usize;
    let cb = cb_u32 as usize;
    let num_blocks = num_blocks_u32 as usize;
    let cand_ld = cand_ld_u32 as usize;

    let m_rem = m - col_q;
    #[allow(clippy::manual_div_ceil)]
    let rows_per = (m_rem + num_blocks - 1) / num_blocks;
    let r_begin = col_q + b * rows_per;
    let mut r_end = r_begin + rows_per;
    if r_end > m {
        r_end = m;
    }

    let mut s_work = SharedMemory::<F>::new(comptime!(ib * CALU_CHUNK_STRIDE));
    let mut s_idx = SharedMemory::<u32>::new(CALU_CHUNK_H);
    let mut s_win = SharedMemory::<u32>::new(ib);
    let mut s_max_v = SharedMemory::<F>::new(CALU_CHUNK_H);
    let mut s_max_i = SharedMemory::<u32>::new(CALU_CHUNK_H);
    let mut s_piv = SharedMemory::<u32>::new(1usize);
    let mut s_inv_piv = SharedMemory::<F>::new(1usize);

    let mut cur = r_begin;
    let mut is_first = true;

    while cur < r_end || is_first {
        let mut h = r_end - cur;
        if is_first {
            if h > CALU_CHUNK_H {
                h = CALU_CHUNK_H;
            }
            if tid < h {
                let gr = cur + tid;
                s_idx[tid] = gr as u32;
                let mut c = 0usize;
                while c < cb {
                    s_work[c * CALU_CHUNK_STRIDE + tid] = a[gr + (col_q + c) * lda];
                    c += 1;
                }
            }
            cur += h;
            is_first = false;
        } else {
            let cap = CALU_CHUNK_H - cb;
            let mut take = h;
            if take > cap {
                take = cap;
            }
            h = cb + take;
            if tid < cb {
                let gr = s_win[tid] as usize;
                s_idx[tid] = gr as u32;
                let mut c = 0usize;
                while c < cb {
                    s_work[c * CALU_CHUNK_STRIDE + tid] = a[gr + (col_q + c) * lda];
                    c += 1;
                }
            } else if tid < h {
                let gr = cur + (tid - cb);
                s_idx[tid] = gr as u32;
                let mut c = 0usize;
                while c < cb {
                    s_work[c * CALU_CHUNK_STRIDE + tid] = a[gr + (col_q + c) * lda];
                    c += 1;
                }
            }
            cur += take;
        }
        sync_cube();

        // Local GEPP on s_work[0..h, 0..cb] in SMEM to choose `cb` pivot rows.
        let mut k = 0usize;
        while k < cb && k < h {
            let mut best_v = F::new(-1.0);
            let mut best_i = tid as u32;
            if tid >= k && tid < h {
                best_v = F::abs(s_work[k * CALU_CHUNK_STRIDE + tid]);
            } else {
                best_i = CALU_CHUNK_H as u32;
            }

            if comptime!(use_plane) {
                let lane = tid & 31usize;
                let warp = tid >> 5usize;
                let ov16 = plane_shuffle_xor(best_v, 16u32);
                let oi16 = plane_shuffle_xor(best_i, 16u32);
                if ov16 > best_v || (ov16 == best_v && oi16 < best_i) {
                    best_v = ov16;
                    best_i = oi16;
                }
                let ov8 = plane_shuffle_xor(best_v, 8u32);
                let oi8 = plane_shuffle_xor(best_i, 8u32);
                if ov8 > best_v || (ov8 == best_v && oi8 < best_i) {
                    best_v = ov8;
                    best_i = oi8;
                }
                let ov4 = plane_shuffle_xor(best_v, 4u32);
                let oi4 = plane_shuffle_xor(best_i, 4u32);
                if ov4 > best_v || (ov4 == best_v && oi4 < best_i) {
                    best_v = ov4;
                    best_i = oi4;
                }
                let ov2 = plane_shuffle_xor(best_v, 2u32);
                let oi2 = plane_shuffle_xor(best_i, 2u32);
                if ov2 > best_v || (ov2 == best_v && oi2 < best_i) {
                    best_v = ov2;
                    best_i = oi2;
                }
                let ov1 = plane_shuffle_xor(best_v, 1u32);
                let oi1 = plane_shuffle_xor(best_i, 1u32);
                if ov1 > best_v || (ov1 == best_v && oi1 < best_i) {
                    best_v = ov1;
                    best_i = oi1;
                }
                if lane == 0 {
                    s_max_v[warp] = best_v;
                    s_max_i[warp] = best_i;
                }
                sync_cube();
                if tid == 0 {
                    let v0 = s_max_v[0];
                    let i0 = s_max_i[0];
                    let v1 = s_max_v[1];
                    let i1 = s_max_i[1];
                    if v1 > v0 || (v1 == v0 && i1 < i0) {
                        s_piv[0] = i1;
                    } else {
                        s_piv[0] = i0;
                    }
                }
                sync_cube();
            } else {
                s_max_v[tid] = best_v;
                s_max_i[tid] = best_i;
                sync_cube();
                let mut stride = CALU_CHUNK_H >> 1;
                while stride > 0 {
                    if tid < stride {
                        let va = s_max_v[tid];
                        let ia = s_max_i[tid];
                        let vb = s_max_v[tid + stride];
                        let ib = s_max_i[tid + stride];
                        if vb > va || (vb == va && ib < ia) {
                            s_max_v[tid] = vb;
                            s_max_i[tid] = ib;
                        }
                    }
                    sync_cube();
                    stride >>= 1;
                }
                if tid == 0 {
                    s_piv[0] = s_max_i[0];
                }
                sync_cube();
            }

            let piv = s_piv[0] as usize;
            if piv != k {
                if tid < cb {
                    let p0 = tid * CALU_CHUNK_STRIDE + k;
                    let p1 = tid * CALU_CHUNK_STRIDE + piv;
                    let tmp = s_work[p0];
                    s_work[p0] = s_work[p1];
                    s_work[p1] = tmp;
                }
                if tid == 0 {
                    let ti = s_idx[k];
                    s_idx[k] = s_idx[piv];
                    s_idx[piv] = ti;
                }
                sync_cube();
            }

            if tid == 0 {
                let pv = s_work[k * CALU_CHUNK_STRIDE + k];
                s_inv_piv[0] = if pv != F::new(0.0) {
                    F::new(1.0) / pv
                } else {
                    F::new(0.0)
                };
            }
            sync_cube();

            let inv_piv = s_inv_piv[0];
            if inv_piv != F::new(0.0) && tid > k && tid < h {
                let l_rk = s_work[k * CALU_CHUNK_STRIDE + tid] * inv_piv;
                let mut c = k + 1;
                while c < cb {
                    let uk = s_work[c * CALU_CHUNK_STRIDE + k];
                    let pos = c * CALU_CHUNK_STRIDE + tid;
                    s_work[pos] -= l_rk * uk;
                    c += 1;
                }
            }
            sync_cube();

            k += 1;
        }

        if tid < cb {
            s_win[tid] = s_idx[tid];
        }
        sync_cube();
    }

    // Emit the `cb` winning row indices and their ORIGINAL unfactored rows into contiguous scratch.
    let out_row_base = b * cb;
    if tid < cb {
        cand_rows[out_row_base + tid] = s_win[tid];
    }
    let total = cb * cb;
    let mut idx = tid;
    while idx < total {
        let r = idx % cb;
        let c = idx / cb;
        let gr = s_win[r] as usize;
        cand_vals[(out_row_base + r) + c * cand_ld] = a[gr + (col_q + c) * lda];
        idx += CALU_CHUNK_H;
    }
}

/// Stage 2 of Multi-CTA Tournament Pivoting (CALU): single 256-thread CTA factors the tiny
/// L2-resident `n_cand x cb` (`n_cand <= 512`) candidate matrix with exact partial pivoting,
/// converts the `cb` winning global row indices into sequential LAPACK `ipiv[col_q..col_q+cb]`,
/// applies those `cb` swaps to `A[:, col_q..col_q+cb]`, and writes the factored `L11`/`U11` block
/// into `A[col_q..col_q+cb, col_q..col_q+cb]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn calu_reduce_lu_kernel<F: Float>(
    a: &mut Array<F>,
    cand_vals: &mut Array<F>,
    cand_rows: &mut Array<u32>,
    ipiv: &mut Array<i32>,
    info: &mut Array<i32>,
    lda_u32: u32,
    col_q_u32: u32,
    cb_u32: u32,
    n_cand_u32: u32,
    cand_ld_u32: u32,
    #[comptime] ib: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lda = lda_u32 as usize;
    let col_q = col_q_u32 as usize;
    let cb = cb_u32 as usize;
    let n_cand = n_cand_u32 as usize;
    let cand_ld = cand_ld_u32 as usize;

    let mut s_max_val = SharedMemory::<F>::new(PANEL_THREADS);
    let mut s_max_idx = SharedMemory::<u32>::new(PANEL_THREADS);
    let mut s_urow = SharedMemory::<F>::new(ib);
    let mut s_ipiv = SharedMemory::<u32>::new(ib);
    let mut s_piv_row = SharedMemory::<u32>::new(1usize);
    let mut s_inv_piv = SharedMemory::<F>::new(1usize);
    let mut s_is_zero = SharedMemory::<u32>::new(1usize);

    // 1. Partial-pivoting LU on `cand_vals[0..n_cand, 0..cb]`, permuting `cand_rows`.
    let mut k = 0usize;
    while k < cb {
        let mut best_v = F::new(-1.0);
        let mut best_r = k as u32;
        let mut r = k + tid;
        while r < n_cand {
            let v = F::abs(cand_vals[r + k * cand_ld]);
            if v > best_v || (v == best_v && (r as u32) < best_r) {
                best_v = v;
                best_r = r as u32;
            }
            r += PANEL_THREADS;
        }

        if comptime!(use_plane) {
            let lane = tid & 31usize;
            let warp = tid >> 5usize;

            let ov16 = plane_shuffle_xor(best_v, 16u32);
            let oi16 = plane_shuffle_xor(best_r, 16u32);
            if ov16 > best_v || (ov16 == best_v && oi16 < best_r) {
                best_v = ov16;
                best_r = oi16;
            }
            let ov8 = plane_shuffle_xor(best_v, 8u32);
            let oi8 = plane_shuffle_xor(best_r, 8u32);
            if ov8 > best_v || (ov8 == best_v && oi8 < best_r) {
                best_v = ov8;
                best_r = oi8;
            }
            let ov4 = plane_shuffle_xor(best_v, 4u32);
            let oi4 = plane_shuffle_xor(best_r, 4u32);
            if ov4 > best_v || (ov4 == best_v && oi4 < best_r) {
                best_v = ov4;
                best_r = oi4;
            }
            let ov2 = plane_shuffle_xor(best_v, 2u32);
            let oi2 = plane_shuffle_xor(best_r, 2u32);
            if ov2 > best_v || (ov2 == best_v && oi2 < best_r) {
                best_v = ov2;
                best_r = oi2;
            }
            let ov1 = plane_shuffle_xor(best_v, 1u32);
            let oi1 = plane_shuffle_xor(best_r, 1u32);
            if ov1 > best_v || (ov1 == best_v && oi1 < best_r) {
                best_v = ov1;
                best_r = oi1;
            }

            if lane == 0 {
                s_max_val[warp] = best_v;
                s_max_idx[warp] = best_r;
            }
            sync_cube();
            if warp == 0 {
                let mut wv = F::new(-1.0);
                let mut wi = n_cand as u32;
                if lane < num_warps {
                    wv = s_max_val[lane];
                    wi = s_max_idx[lane];
                }
                if comptime!(num_warps >= 8) {
                    let ov = plane_shuffle_xor(wv, 4u32);
                    let oi = plane_shuffle_xor(wi, 4u32);
                    if ov > wv || (ov == wv && oi < wi) {
                        wv = ov;
                        wi = oi;
                    }
                }
                if comptime!(num_warps >= 4) {
                    let ov = plane_shuffle_xor(wv, 2u32);
                    let oi = plane_shuffle_xor(wi, 2u32);
                    if ov > wv || (ov == wv && oi < wi) {
                        wv = ov;
                        wi = oi;
                    }
                }
                if comptime!(num_warps >= 2) {
                    let ov = plane_shuffle_xor(wv, 1u32);
                    let oi = plane_shuffle_xor(wi, 1u32);
                    if ov > wv || (ov == wv && oi < wi) {
                        wv = ov;
                        wi = oi;
                    }
                }
                if lane == 0 {
                    s_piv_row[0] = wi;
                    if wv == F::new(0.0) {
                        s_is_zero[0] = 1u32;
                        if info[0] == 0i32 {
                            info[0] = (col_q + k + 1) as i32;
                        }
                    } else {
                        s_is_zero[0] = 0u32;
                    }
                }
            }
            sync_cube();
        } else {
            s_max_val[tid] = best_v;
            s_max_idx[tid] = best_r;
            sync_cube();

            let mut stride = (CUBE_DIM_X as usize) >> 1;
            while stride > 0 {
                if tid < stride {
                    let va = s_max_val[tid];
                    let ia = s_max_idx[tid];
                    let vb = s_max_val[tid + stride];
                    let ib = s_max_idx[tid + stride];
                    if vb > va || (vb == va && ib < ia) {
                        s_max_val[tid] = vb;
                        s_max_idx[tid] = ib;
                    }
                }
                sync_cube();
                stride >>= 1;
            }
            if tid == 0 {
                s_piv_row[0] = s_max_idx[0];
                if s_max_val[0] == F::new(0.0) {
                    s_is_zero[0] = 1u32;
                    if info[0] == 0i32 {
                        info[0] = (col_q + k + 1) as i32;
                    }
                } else {
                    s_is_zero[0] = 0u32;
                }
            }
            sync_cube();
        }

        let piv_r = s_piv_row[0] as usize;
        if piv_r != k {
            if tid < cb {
                let p0 = k + tid * cand_ld;
                let p1 = piv_r + tid * cand_ld;
                let tmp = cand_vals[p0];
                cand_vals[p0] = cand_vals[p1];
                cand_vals[p1] = tmp;
            }
            if tid == 0 {
                let ti = cand_rows[k];
                cand_rows[k] = cand_rows[piv_r];
                cand_rows[piv_r] = ti;
            }
        }
        sync_cube();

        if s_is_zero[0] == 0u32 {
            if tid == 0 {
                s_inv_piv[0] = F::new(1.0) / cand_vals[k + k * cand_ld];
            }
            if tid > k && tid < cb {
                s_urow[tid] = cand_vals[k + tid * cand_ld];
            }
            sync_cube();

            let inv_piv = s_inv_piv[0];
            let mut rr = k + 1 + tid;
            while rr < n_cand {
                let l_rk = cand_vals[rr + k * cand_ld] * inv_piv;
                cand_vals[rr + k * cand_ld] = l_rk;
                let mut c = k + 1;
                while c < cb {
                    let pos = rr + c * cand_ld;
                    cand_vals[pos] -= l_rk * s_urow[c];
                    c += 1;
                }
                rr += PANEL_THREADS;
            }
        }
        sync_cube();
        k += 1;
    }

    // 2. Convert ordered global winning rows `cand_rows[0..cb]` into sequential LAPACK `ipiv`.
    if tid == 0 {
        let mut s = 0usize;
        while s < cb {
            let target = col_q + s;
            let pk = cand_rows[s] as usize;
            s_ipiv[s] = pk as u32;
            ipiv[target] = pk as i32;
            let mut t = s + 1;
            while t < cb {
                if (cand_rows[t] as usize) == target {
                    cand_rows[t] = pk as u32;
                }
                t += 1;
            }
            s += 1;
        }
    }
    sync_cube();

    // 3. Apply the `cb` sequential row swaps to panel columns `col_q..col_q+cb` of `A`.
    if tid < cb {
        let col_off = (col_q + tid) * lda;
        let mut s = 0usize;
        while s < cb {
            let row_s = col_q + s;
            let piv = s_ipiv[s] as usize;
            if piv != row_s {
                let va = a[col_off + row_s];
                let vb = a[col_off + piv];
                a[col_off + row_s] = vb;
                a[col_off + piv] = va;
            }
            s += 1;
        }
    }
    sync_cube();

    // 4. Write the already-factored `cb x cb` block `L11`/`U11` into `A[col_q..col_q+cb, col_q..col_q+cb]`.
    let total_lu = cb * cb;
    let mut ui = tid;
    while ui < total_lu {
        let r = ui % cb;
        let c = ui / cb;
        a[(col_q + r) + (col_q + c) * lda] = cand_vals[r + c * cand_ld];
        ui += PANEL_THREADS;
    }
}

/// Stage 3 of Multi-CTA Tournament Pivoting (CALU): solves `L21 = A21 * U11^{-1}` across all SMs
/// in a single coalesced pass (`64` rows per CTA, `<= 12.4 KB` SMEM).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn calu_trsm_panel_kernel<F: Float>(
    a: &mut Array<F>,
    m_u32: u32,
    lda_u32: u32,
    col_q_u32: u32,
    cb_u32: u32,
    #[comptime] ib: usize,
) {
    let tid = UNIT_POS_X as usize;
    let m = m_u32 as usize;
    let lda = lda_u32 as usize;
    let col_q = col_q_u32 as usize;
    let cb = cb_u32 as usize;
    let ib_stride = comptime!(ib + 1);

    let mut s_u = SharedMemory::<F>::new(comptime!(ib * (ib + 1)));
    let mut s_inv_u = SharedMemory::<F>::new(ib);
    let mut s_row = SharedMemory::<F>::new(comptime!(ib * CALU_CHUNK_STRIDE));

    // Load upper-triangular U11 into padded SMEM and pre-invert its diagonal.
    let total_u = cb * cb;
    let mut ui = tid;
    while ui < total_u {
        let p = ui % cb;
        let c = ui / cb;
        let val = if p <= c {
            a[(col_q + p) + (col_q + c) * lda]
        } else {
            F::new(0.0)
        };
        s_u[c * ib_stride + p] = val;
        if p == c {
            s_inv_u[c] = if val != F::new(0.0) {
                F::new(1.0) / val
            } else {
                F::new(0.0)
            };
        }
        ui += CALU_CHUNK_H;
    }
    sync_cube();

    let row = col_q + cb + (CUBE_POS_X as usize) * CALU_CHUNK_H + tid;
    if row < m {
        let mut c = 0usize;
        while c < cb {
            let mut val = a[row + (col_q + c) * lda];
            let mut p = 0usize;
            while p < c {
                val -= s_row[p * CALU_CHUNK_STRIDE + tid] * s_u[c * ib_stride + p];
                p += 1;
            }
            let l_val = val * s_inv_u[c];
            s_row[c * CALU_CHUNK_STRIDE + tid] = l_val;
            a[row + (col_q + c) * lda] = l_val;
            c += 1;
        }
    }
}

/// Multi-CTA fused intra-panel row-swap + unit-lower triangular solve (`L11 * U12 = P * A12`) for
/// the remaining columns of a macro-panel after factoring a `cb <= ib` micro-panel.
/// Distributes `PTRS_COLS_PER_CTA = 2` columns per 32-thread CTA across SMs.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn panel_laswp_trsm_kernel<F: Float>(
    a: &mut Array<F>,
    ipiv: &Array<i32>,
    lda_u32: u32,
    col_q_u32: u32,
    cb_u32: u32,
    rem_p_u32: u32,
    #[comptime] ib: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lda = lda_u32 as usize;
    let col_q = col_q_u32 as usize;
    let cb = cb_u32 as usize;
    let rem_p = rem_p_u32 as usize;
    let ib_stride = comptime!(ib + 1);

    let mut s_ipiv = SharedMemory::<u32>::new(ib);
    let mut s_l = SharedMemory::<F>::new(comptime!(ib * (ib + 1)));
    let mut s_x = SharedMemory::<F>::new(comptime!(PTRS_COLS_PER_CTA * (ib + 1)));

    if tid < cb {
        s_ipiv[tid] = ipiv[col_q + tid] as u32;
    }
    // Load strictly-lower triangle of L11 (`cb x cb`) into padded SMEM across 32 threads.
    let total_l = cb * cb;
    let mut li = tid;
    while li < total_l {
        let r = li % cb;
        let c = li / cb;
        s_l[c * ib_stride + r] = if r > c {
            a[(col_q + r) + (col_q + c) * lda]
        } else {
            F::new(0.0)
        };
        li += 32;
    }
    sync_cube();

    if tid < PTRS_COLS_PER_CTA {
        let lc = (CUBE_POS_X as usize) * PTRS_COLS_PER_CTA + tid;
        if lc < rem_p {
            let col_off = (col_q + cb + lc) * lda;

            // 1. Forward row interchanges for micro-panel `col_q..col_q+cb`.
            let mut k = 0usize;
            while k < cb {
                let row_k = col_q + k;
                let piv = s_ipiv[k] as usize;
                if piv != row_k {
                    let va = a[col_off + row_k];
                    let vb = a[col_off + piv];
                    a[col_off + row_k] = vb;
                    a[col_off + piv] = va;
                }
                k += 1;
            }

            // 2. Unit-lower forward substitution on rows `col_q..col_q+cb` in SMEM.
            let x_base = tid * ib_stride;
            let mut r = 0usize;
            while r < cb {
                let mut val = a[col_off + col_q + r];
                let mut p = 0usize;
                while p < r {
                    val -= s_l[p * ib_stride + r] * s_x[x_base + p];
                    p += 1;
                }
                s_x[x_base + r] = val;
                if r > 0 {
                    a[col_off + col_q + r] = val;
                }
                r += 1;
            }
        }
    }
}

/// Apply row interchanges `ipiv[k_start..k_end]` to a contiguous column range `[c_start, c_end)`
/// of a column-major matrix `(a, lda)`, caching chunks of `ipiv` in shared memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn laswp_cols_kernel<F: Float>(
    a: &mut Array<F>,
    ipiv: &Array<i32>,
    lda_u32: u32,
    c_start_u32: u32,
    num_cols_u32: u32,
    k_start_u32: u32,
    k_end_u32: u32,
    #[comptime] reverse: bool,
) {
    let tid = UNIT_POS_X as usize;
    let lda = lda_u32 as usize;
    let c_start = c_start_u32 as usize;
    let num_cols = num_cols_u32 as usize;
    let k_start = k_start_u32 as usize;
    let k_end = k_end_u32 as usize;

    let mut s_ipiv = SharedMemory::<u32>::new(128usize);

    let mut base_col = (CUBE_POS_X as usize) * (CUBE_DIM_X as usize);
    let grid_stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;

    while base_col < num_cols {
        let lc = base_col + tid;
        let active = lc < num_cols;
        let col_off = (c_start + lc) * lda;

        if comptime!(!reverse) {
            let mut ks = k_start;
            while ks < k_end {
                let mut chunk = k_end - ks;
                if chunk > 128 {
                    chunk = 128;
                }
                if tid < chunk {
                    s_ipiv[tid] = ipiv[ks + tid] as u32;
                }
                sync_cube();
                if active {
                    let mut dk = 0usize;
                    while dk < chunk {
                        let k = ks + dk;
                        let piv = s_ipiv[dk] as usize;
                        if piv != k {
                            let va = a[col_off + k];
                            let vb = a[col_off + piv];
                            a[col_off + k] = vb;
                            a[col_off + piv] = va;
                        }
                        dk += 1;
                    }
                }
                sync_cube();
                ks += 128;
            }
        } else {
            let mut ke = k_end;
            while ke > k_start {
                let mut chunk = ke - k_start;
                if chunk > 128 {
                    chunk = 128;
                }
                let ks = ke - chunk;
                if tid < chunk {
                    s_ipiv[tid] = ipiv[ks + tid] as u32;
                }
                sync_cube();
                if active {
                    let mut dk = chunk;
                    while dk > 0 {
                        dk -= 1;
                        let k = ks + dk;
                        let piv = s_ipiv[dk] as usize;
                        if piv != k {
                            let va = a[col_off + k];
                            let vb = a[col_off + piv];
                            a[col_off + k] = vb;
                            a[col_off + piv] = va;
                        }
                    }
                }
                sync_cube();
                ke = ks;
            }
        }

        base_col += grid_stride;
    }
}

/// Apply deferred left-column row interchanges across `[col_start, col_start + num_cols)`:
/// each column `col = col_start + lc` receives swaps `ipiv[k]` for
/// `k = col_start + ((lc / ib) + 1) * ib .. col_start + num_cols`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn laswp_left_deferred_kernel<F: Float>(
    a: &mut Array<F>,
    ipiv: &Array<i32>,
    lda_u32: u32,
    col_start_u32: u32,
    num_cols_u32: u32,
    ib_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let lda = lda_u32 as usize;
    let col_start = col_start_u32 as usize;
    let num_cols = num_cols_u32 as usize;
    let k_end = col_start + num_cols;
    let ib = ib_u32 as usize;

    let mut s_ipiv = SharedMemory::<u32>::new(128usize);

    let mut base_lc = (CUBE_POS_X as usize) * (CUBE_DIM_X as usize);
    let grid_stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;

    while base_lc < num_cols {
        let lc = base_lc + tid;
        let col_k_start = col_start + ((lc / ib) + 1) * ib;
        let active = lc < num_cols && col_k_start < k_end;
        let col_off = (col_start + lc) * lda;
        // Minimum starting k for any thread in this workgroup.
        let wg_k_start = col_start + ((base_lc / ib) + 1) * ib;

        let mut ks = wg_k_start;
        while ks < k_end {
            let mut chunk = k_end - ks;
            if chunk > 128 {
                chunk = 128;
            }
            if tid < chunk {
                s_ipiv[tid] = ipiv[ks + tid] as u32;
            }
            sync_cube();
            if active && ks + chunk > col_k_start {
                let mut dk = 0usize;
                if col_k_start > ks {
                    dk = col_k_start - ks;
                }
                while dk < chunk {
                    let k = ks + dk;
                    let piv = s_ipiv[dk] as usize;
                    if piv != k {
                        let va = a[col_off + k];
                        let vb = a[col_off + piv];
                        a[col_off + k] = vb;
                        a[col_off + piv] = va;
                    }
                    dk += 1;
                }
            }
            sync_cube();
            ks += 128;
        }

        base_lc += grid_stride;
    }
}

/// Apply row interchanges `ipiv[0..n]` to a single vector `x` on device (single-thread sequential
/// swap — avoids any host transfer while costing ~1 µs).
#[cube(launch_unchecked)]
fn laswp_vec_kernel<F: Float>(
    x: &mut Array<F>,
    ipiv: &Array<i32>,
    n_u32: u32,
    #[comptime] reverse: bool,
) {
    if ABSOLUTE_POS != 0 {
        terminate!();
    }
    let n = n_u32 as usize;
    if comptime!(!reverse) {
        let mut k = 0usize;
        while k < n {
            let piv = ipiv[k] as usize;
            if piv != k {
                let va = x[k];
                let vb = x[piv];
                x[k] = vb;
                x[piv] = va;
            }
            k += 1;
        }
    } else {
        let mut k = n;
        while k > 0 {
            k -= 1;
            let piv = ipiv[k] as usize;
            if piv != k {
                let va = x[k];
                let vb = x[piv];
                x[k] = vb;
                x[piv] = va;
            }
        }
    }
}

// ============================================================================
// Public API
// ============================================================================

/// Blocked right-looking dense LU factorization with partial pivoting ($P A = L U$) and **zero
/// host synchronization**.
///
/// Uses a two-level blocked schedule (`NB = 128` outer macro-panels, `ib = 16` L1-resident
/// micro-panels with fused intra-panel `laswp + trsm`, and a single deferred left-column `laswp`
/// pass at the end) to maximize BLAS-3 GPU utilization across all SMs.
///
/// Overwrites `a` in-place with unit-lower $L$ (strictly below diagonal) and upper $U$ (on and
/// above diagonal), returning `(LuPivots, LuStatus)`.
pub fn getrf_device_status<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut DenseMatrix<R, F>,
) -> Result<(LuPivots<R>, LuStatus<R>)> {
    let m = a.nrows();
    let n = a.ncols();
    let k_min = m.min(n);
    let lda = a.ld();

    let status = LuStatus::zero(client);
    let ipiv_handle = client.empty(k_min.max(1) * size_of::<i32>());
    let ipiv = LuPivots {
        handle: ipiv_handle,
        len: k_min,
        _marker: PhantomData,
    };

    if k_min == 0 {
        return Ok((ipiv, status));
    }

    let (nb, ib) = if size_of::<F>() == 4 {
        (GETRF_NB_F32, GETRF_IB_F32)
    } else {
        (GETRF_NB_F64, GETRF_IB_F64)
    };
    let calu_max_blocks = if ib <= 16 { 48usize } else { CALU_MAX_BLOCKS };
    let (use_plane, num_warps) = plane_reduce_params(client);
    let a_buf = a.raw_buf();
    let status_buf = RawBuf::new(status.handle(), 1);

    // Pre-allocate small reusable L2-resident scratch for multi-CTA Tournament Pivoting (CALU).
    let calu_scratch = if m >= CALU_MIN_M {
        let max_cand_rows = calu_max_blocks * ib;
        let max_cand_ld = max_cand_rows + 1;
        let vals_len = max_cand_ld * ib;
        let cand_vals = client.empty(vals_len * size_of::<F>());
        let cand_rows = client.empty(max_cand_rows * size_of::<u32>());
        Some((cand_vals, vals_len, cand_rows, max_cand_rows))
    } else {
        None
    };

    let mut j0 = 0usize;
    while j0 < k_min {
        let jb = (k_min - j0).min(nb);

        // 1. Two-level panel LU on A[j0..m, j0..j0+jb] using `ib` micro-panels.
        let mut c0 = 0usize;
        while c0 < jb {
            let cb = (jb - c0).min(ib);
            let col_q = j0 + c0;
            let m_rem = m - col_q;

            if let Some((ref cand_vals, vals_len, ref cand_rows, rows_len)) = calu_scratch
                && m_rem >= CALU_MIN_M
            {
                // Multi-CTA Tournament Pivoting (CALU) across up to 32-48 SMs.
                let num_blocks = (m_rem / 128).clamp(2, calu_max_blocks);
                let n_cand = num_blocks * cb;
                let cand_ld = n_cand | 1; // odd stride prevents power-of-2 L1 set aliasing
                unsafe {
                    calu_local_lu_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(num_blocks as u32, 1, 1),
                        CubeDim::new_1d(CALU_CHUNK_H as u32),
                        a_buf.as_arg(),
                        ArrayArg::from_raw_parts(cand_vals.clone(), vals_len),
                        ArrayArg::from_raw_parts(cand_rows.clone(), rows_len),
                        m as u32,
                        lda as u32,
                        col_q as u32,
                        cb as u32,
                        num_blocks as u32,
                        cand_ld as u32,
                        ib,
                        use_plane,
                    );
                    calu_reduce_lu_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(PANEL_THREADS as u32),
                        a_buf.as_arg(),
                        ArrayArg::from_raw_parts(cand_vals.clone(), vals_len),
                        ArrayArg::from_raw_parts(cand_rows.clone(), rows_len),
                        ArrayArg::from_raw_parts(ipiv.handle().clone(), k_min),
                        status_buf.as_arg(),
                        lda as u32,
                        col_q as u32,
                        cb as u32,
                        n_cand as u32,
                        cand_ld as u32,
                        ib,
                        use_plane,
                        num_warps,
                    );
                }
                let trsm_rows = m - (col_q + cb);
                if trsm_rows > 0 {
                    let trsm_blocks = trsm_rows.div_ceil(CALU_CHUNK_H) as u32;
                    unsafe {
                        calu_trsm_panel_kernel::launch_unchecked::<F, R>(
                            client,
                            CubeCount::Static(trsm_blocks, 1, 1),
                            CubeDim::new_1d(CALU_CHUNK_H as u32),
                            a_buf.as_arg(),
                            m as u32,
                            lda as u32,
                            col_q as u32,
                            cb as u32,
                            ib,
                        );
                    }
                }
            } else {
                unsafe {
                    getf2_panel_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(PANEL_THREADS as u32),
                        a_buf.as_arg(),
                        ArrayArg::from_raw_parts(ipiv.handle().clone(), k_min),
                        status_buf.as_arg(),
                        m as u32,
                        lda as u32,
                        col_q as u32,
                        cb as u32,
                        ib,
                        use_plane,
                        num_warps,
                    );
                }
            }

            let rem_p = jb - (c0 + cb);
            if rem_p > 0 {
                // Multi-CTA fused intra-panel laswp + unit-lower trsm on remaining panel columns.
                let ptrs_blocks = rem_p.div_ceil(PTRS_COLS_PER_CTA) as u32;
                unsafe {
                    panel_laswp_trsm_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(ptrs_blocks, 1, 1),
                        CubeDim::new_1d(32),
                        a_buf.as_arg(),
                        ArrayArg::from_raw_parts(ipiv.handle().clone(), k_min),
                        lda as u32,
                        col_q as u32,
                        cb as u32,
                        rem_p as u32,
                        ib,
                    );
                }

                let rem_rows_p = m - (col_q + cb);
                if rem_rows_p > 0 {
                    gemm_submatrix(
                        client,
                        Transpose::NoTrans,
                        Transpose::NoTrans,
                        rem_rows_p,
                        rem_p,
                        cb,
                        F::new(-1.0),
                        a_buf,
                        (col_q + cb) + col_q * lda,
                        lda,
                        a_buf,
                        col_q + (col_q + cb) * lda,
                        lda,
                        F::new(1.0),
                        a_buf,
                        (col_q + cb) + (col_q + cb) * lda,
                        lda,
                    );
                }
            }

            c0 += cb;
        }

        // Complete intra-panel left-column row interchanges within `[j0, j0 + jb)` so both
        // `L11` (used by `trsm_submatrix`) and `L21` (used by `gemm_submatrix`) reflect all
        // pivots from this macro-panel before updating the trailing submatrix.
        if jb > ib {
            let (cc, cd) = launch_config_1d(jb);
            unsafe {
                laswp_left_deferred_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    a_buf.as_arg(),
                    ArrayArg::from_raw_parts(ipiv.handle().clone(), k_min),
                    lda as u32,
                    j0 as u32,
                    jb as u32,
                    ib as u32,
                );
            }
        }

        // 2. Apply macro-panel swaps to right columns [j0 + jb, n), solve U12, and update A22.
        let right_cols = n - (j0 + jb);
        if right_cols > 0 {
            let (cc, cd) = launch_config_1d(right_cols);
            unsafe {
                laswp_cols_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    a_buf.as_arg(),
                    ArrayArg::from_raw_parts(ipiv.handle().clone(), k_min),
                    lda as u32,
                    (j0 + jb) as u32,
                    right_cols as u32,
                    j0 as u32,
                    (j0 + jb) as u32,
                    false,
                );
            }

            let a11_off = j0 + j0 * lda;
            let a12_off = j0 + (j0 + jb) * lda;
            trsm_submatrix(
                client,
                Side::Left,
                Uplo::Lower,
                Transpose::NoTrans,
                Diag::Unit,
                jb,
                right_cols,
                F::new(1.0),
                a_buf,
                a11_off,
                lda,
                a_buf,
                a12_off,
                lda,
            );

            let rem_rows = m - (j0 + jb);
            if rem_rows > 0 {
                let a21_off = (j0 + jb) + j0 * lda;
                let a22_off = (j0 + jb) + (j0 + jb) * lda;
                gemm_submatrix(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    rem_rows,
                    right_cols,
                    jb,
                    F::new(-1.0),
                    a_buf,
                    a21_off,
                    lda,
                    a_buf,
                    a12_off,
                    lda,
                    F::new(1.0),
                    a_buf,
                    a22_off,
                    lda,
                );
            }
        }

        j0 += jb;
    }

    // 3. Apply all deferred cross-macro-panel left-column row interchanges in a single pass.
    if k_min > nb {
        let (cc, cd) = launch_config_1d(k_min);
        unsafe {
            laswp_left_deferred_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                a_buf.as_arg(),
                ArrayArg::from_raw_parts(ipiv.handle().clone(), k_min),
                lda as u32,
                0u32,
                k_min as u32,
                nb as u32,
            );
        }
    }

    Ok((ipiv, status))
}

/// Blocked dense LU factorization with partial pivoting ($P A = L U$), checking singularity on host.
pub fn getrf<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut DenseMatrix<R, F>,
) -> Result<LuPivots<R>> {
    let (ipiv, status) = getrf_device_status(client, a)?;
    status.check(client)?;
    Ok(ipiv)
}

/// Solve $\operatorname{op}(A) X = B$ for a matrix of right-hand sides `b` given the LU factors
/// `(lu, ipiv)` produced by [`getrf`], overwriting `b` with $X$.
pub fn getrs<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans: Transpose,
    lu: &DenseMatrix<R, F>,
    ipiv: &LuPivots<R>,
    b: &mut DenseMatrix<R, F>,
) -> Result<()> {
    let n = lu.nrows();
    if lu.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "getrs (LU must be square)",
            expected: n,
            actual: lu.ncols(),
        });
    }
    if ipiv.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "getrs (ipiv length)",
            expected: n,
            actual: ipiv.len(),
        });
    }
    if b.nrows() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "getrs (B nrows)",
            expected: n,
            actual: b.nrows(),
        });
    }
    let nrhs = b.ncols();
    if n == 0 || nrhs == 0 {
        return Ok(());
    }

    let one = F::new(1.0);
    let (cc, cd) = launch_config_1d(nrhs);

    match trans {
        Transpose::NoTrans => {
            unsafe {
                laswp_cols_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    b.raw_buf().as_arg(),
                    ArrayArg::from_raw_parts(ipiv.handle().clone(), n),
                    b.ld() as u32,
                    0u32,
                    nrhs as u32,
                    0u32,
                    n as u32,
                    false,
                );
            }
            trsm_submatrix(
                client,
                Side::Left,
                Uplo::Lower,
                Transpose::NoTrans,
                Diag::Unit,
                n,
                nrhs,
                one,
                lu.raw_buf(),
                0,
                lu.ld(),
                b.raw_buf(),
                0,
                b.ld(),
            );
            trsm_submatrix(
                client,
                Side::Left,
                Uplo::Upper,
                Transpose::NoTrans,
                Diag::NonUnit,
                n,
                nrhs,
                one,
                lu.raw_buf(),
                0,
                lu.ld(),
                b.raw_buf(),
                0,
                b.ld(),
            );
        }
        Transpose::Trans => {
            trsm_submatrix(
                client,
                Side::Left,
                Uplo::Upper,
                Transpose::Trans,
                Diag::NonUnit,
                n,
                nrhs,
                one,
                lu.raw_buf(),
                0,
                lu.ld(),
                b.raw_buf(),
                0,
                b.ld(),
            );
            trsm_submatrix(
                client,
                Side::Left,
                Uplo::Lower,
                Transpose::Trans,
                Diag::Unit,
                n,
                nrhs,
                one,
                lu.raw_buf(),
                0,
                lu.ld(),
                b.raw_buf(),
                0,
                b.ld(),
            );
            unsafe {
                laswp_cols_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    b.raw_buf().as_arg(),
                    ArrayArg::from_raw_parts(ipiv.handle().clone(), n),
                    b.ld() as u32,
                    0u32,
                    nrhs as u32,
                    0u32,
                    n as u32,
                    true,
                );
            }
        }
    }
    Ok(())
}

/// Solve $\operatorname{op}(A) x = b$ for a single vector right-hand side `x` given `(lu, ipiv)`
/// produced by [`getrf`], overwriting `x` in-place.
pub fn getrs_vec<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans: Transpose,
    lu: &DenseMatrix<R, F>,
    ipiv: &LuPivots<R>,
    x: &mut DeviceVec<R, F>,
) -> Result<()> {
    let n = lu.nrows();
    if lu.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "getrs_vec (LU must be square)",
            expected: n,
            actual: lu.ncols(),
        });
    }
    if ipiv.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "getrs_vec (ipiv length)",
            expected: n,
            actual: ipiv.len(),
        });
    }
    if x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "getrs_vec (x length)",
            expected: n,
            actual: x.len(),
        });
    }
    if n == 0 {
        return Ok(());
    }

    match trans {
        Transpose::NoTrans => {
            unsafe {
                laswp_vec_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(1),
                    x.as_array_arg(),
                    ArrayArg::from_raw_parts(ipiv.handle().clone(), n),
                    n as u32,
                    false,
                );
            }
            trsv(client, Uplo::Lower, Transpose::NoTrans, Diag::Unit, lu, x)?;
            trsv(
                client,
                Uplo::Upper,
                Transpose::NoTrans,
                Diag::NonUnit,
                lu,
                x,
            )?;
        }
        Transpose::Trans => {
            trsv(
                client,
                Uplo::Upper,
                Transpose::Trans,
                Diag::NonUnit,
                lu,
                x,
            )?;
            trsv(client, Uplo::Lower, Transpose::Trans, Diag::Unit, lu, x)?;
            unsafe {
                laswp_vec_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(1),
                    x.as_array_arg(),
                    ArrayArg::from_raw_parts(ipiv.handle().clone(), n),
                    n as u32,
                    true,
                );
            }
        }
    }
    Ok(())
}

/// Convenience one-shot solver for $A x = b$ via LU with partial pivoting (overwrites `a` with LU
/// factors and overwrites `x` with the solution).
pub fn lu_solve<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut DenseMatrix<R, F>,
    x: &mut DeviceVec<R, F>,
) -> Result<()> {
    let ipiv = getrf(client, a)?;
    getrs_vec(client, Transpose::NoTrans, a, &ipiv, x)
}

/// Convenience one-shot multi-RHS solver for $A X = B$ via LU with partial pivoting (overwrites
/// `a` with LU factors and overwrites `b` with $X$).
pub fn lu_solve_mat<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut DenseMatrix<R, F>,
    b: &mut DenseMatrix<R, F>,
) -> Result<()> {
    let ipiv = getrf(client, a)?;
    getrs(client, Transpose::NoTrans, a, &ipiv, b)
}

#[allow(dead_code)]
const _ASSERT_WG: u32 = WORKGROUP_SIZE;
