//! Blocked dense LU factorization with partial pivoting ([`getrf`], [`getrf_device_status`]),
//! triangular solves ([`getrs`], [`getrs_vec`], [`lu_solve`], [`lu_solve_mat`]), and the
//! stateful [`DenseLu`] direct solver.
//!
//! Computes `P A = L U` in place on a column-major `m × n` [`DenseMatrix`], storing unit lower
//! triangular `L` strictly below the diagonal, upper triangular `U` on and above the diagonal,
//! 0-based row-interchange pivots in [`LuPivots`], and device-resident singularity status in
//! [`LuStatus`].
//!
//! # Algorithm
//! Uses a two-level blocked right-looking LU factorization:
//! - Outer macro-panels (`NB = 256` for `f32`, `NB = 128` for `f64`) are partitioned into
//!   inner L1-resident micro-panels (`ib = 16`).
//! - Tall panels (`m - j ≥ 512`) use multi-CTA Communication-Avoiding Tournament Pivoting
//!   (CALU) across up to 32 SMs to find strong pivots in parallel, while smaller panels run a
//!   single-CTA warp-shuffle partial-pivoting kernel (`getf2`).
//! - Intra-panel row swaps and triangular solves are fused (`laswp + trsm`), trailing Schur
//!   complements (`A₂₂ ← A₂₂ - L₂₁ U₁₂`) run on BLAS-3 tiled `GEMM`, and left-panel row
//!   interchanges are deferred into a single coalesced `laswp` pass.
//!
//! # High-Level vs Low-Level API
//! - Use [`DenseLu`] for reusable factorization handles with buffer reuse, out-of-place solves
//!   (including transpose solves), and [`DirectSolver`](crate::DirectSolver) integration.
//! - Use [`getrf`] / [`getrs`] / [`getrs_vec`] for LAPACK-style in-place control, or
//!   [`getrf_device_status`] to defer singularity checks without host synchronization.
//!
//! # References
//! - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §3.4. Johns
//!   Hopkins University Press.
//! - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
//!   `xGETRF` / `xGETRS`. SIAM.
//! - Grigori, L., Demmel, J. W., & Xiang, H. (2011). *CALU: A Communication Optimal LU
//!   Factorization Algorithm*. SIAM J. Matrix Anal. Appl. 32(4), 1317–1350.

use core::marker::PhantomData;
use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::plane_reduce_params;
use crate::blas2::trsv;
use crate::blas3::{gemm_submatrix, trsm_submatrix};
use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::{Diag, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::stream::StreamPool;
use crate::tensor_core::{LowPrecision, gemm_submatrix_lowp};
use crate::types::DeviceVec;

/// Outer macro-panel width for two-level blocked right-looking LU (saturates blocked BLAS-3
/// `trsm_submatrix` and `gemm_submatrix`).
const GETRF_NB_F64: usize = 128;
const GETRF_NB_F32: usize = 256;
/// Inner micro-panel width (`16` keeps register pressure zero-spill and minimizes unrolled code size).
const GETRF_IB_F64: usize = 16;
const GETRF_IB_F32: usize = 16;
const PANEL_THREADS: usize = 256;

/// Device-resident LAPACK/cuSOLVER-style singularity status buffer returned by
/// [`getrf_device_status`].
///
/// Enables zero-sync GPU failure reporting in batched or asynchronous pipelines: the LU
/// factorization kernels record the first zero diagonal pivot directly in GPU memory without
/// stalling the host. Inspect the result later via [`LuStatus::read_info`] or
/// [`LuStatus::check`].
///
/// Contains a single `i32` (`info`):
/// - `0`: factorization succeeded (`U` has all nonzero diagonal pivots).
/// - `k > 0`: `U[k - 1, k - 1]` (1-based index `k`) is exactly zero, so `A` is singular.
#[derive(Debug)]
pub struct LuStatus {
    handle: Handle,
    _marker: PhantomData<()>,
}

impl LuStatus {
    /// Allocate a zero-initialized (`info = 0`) device status buffer.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to allocate and initialize the `1 × i32` GPU
    ///   buffer.
    ///
    /// # Returns
    /// A [`LuStatus`] handle initialized to `0` (nonsingular).
    pub fn zero(client: &Client) -> Self {
        let handle = client.create_from_slice(i32::as_bytes(&[0i32]));
        Self {
            handle,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn from_handle(handle: Handle) -> Self {
        Self {
            handle,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn handle(&self) -> &Handle {
        &self.handle
    }

    /// Synchronize and read the raw LAPACK-style `i32` status code back to the host.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to transfer the status word from device to host.
    ///
    /// # Returns
    /// `0` if all pivots of `U` are nonzero, or a 1-based index `k > 0` of the first zero
    /// pivot `U[k - 1, k - 1]`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if the device read fails or returns fewer than 4
    ///   bytes.
    pub fn read_info(&self, client: &Client) -> Result<i32> {
        let bytes = client
            .read_one(self.handle.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let slice = i32::from_bytes(&bytes);
        slice
            .first()
            .copied()
            .ok_or_else(|| LibreSparseError::DeviceError("short LuStatus read".to_string()))
    }

    /// Synchronize, read the device status, and return [`LibreSparseError::SingularMatrix`] if
    /// any diagonal pivot of `U` was zero.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to read the status word from device memory.
    ///
    /// # Returns
    /// `Ok(())` when `info == 0`.
    ///
    /// # Errors
    /// - [`LibreSparseError::SingularMatrix`] with `pivot = info as usize` (1-based) if the
    ///   matrix is singular.
    /// - [`LibreSparseError::DeviceError`] if reading from the device fails.
    pub fn check(&self, client: &Client) -> Result<()> {
        let info = self.read_info(client)?;
        if info == 0 {
            Ok(())
        } else {
            Err(LibreSparseError::SingularMatrix {
                pivot: info as usize,
            })
        }
    }
}

/// Device-resident partial-pivoting row interchange array produced by [`getrf`] and
/// [`getrf_device_status`].
///
/// Represents the permutation matrix `P` in `P A = L U` as a sequence of `min(m, n)`
/// elementary row transpositions stored directly in GPU memory so [`getrs`] and [`getrs_vec`]
/// can permute right-hand sides without host-device transfers.
///
/// Entry `ipiv[k]` (`0 ≤ k < min(m, n)`) stores the **0-based** row index swapped with row `k`
/// at elimination step `k` (note: 0-based, unlike Fortran LAPACK's 1-based `IPIV`).
#[derive(Debug)]
pub struct LuPivots {
    handle: Handle,
    len: usize,
    _marker: PhantomData<()>,
}

impl LuPivots {
    /// Return the number of pivot entries (`min(m, n)`).
    ///
    /// # Returns
    /// Length of the pivot array.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Return `true` if the pivot array has length `0`.
    ///
    /// # Returns
    /// `true` when `self.len() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(crate) fn handle(&self) -> &Handle {
        &self.handle
    }

    /// Download the 0-based pivot interchange array from GPU memory to a host `Vec<i32>`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to read back the device buffer.
    ///
    /// # Returns
    /// A host `Vec<i32>` of length `self.len()` where entry `k` is the 0-based row swapped
    /// with row `k`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if reading from the device fails.
    pub fn to_vec(&self, client: &Client) -> Result<Vec<i32>> {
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
    a: &mut [F],
    ipiv: &mut [i32],
    info: &mut [i32],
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

    let mut s_max_val = Shared::<[F]>::new_slice(PANEL_THREADS);
    let mut s_max_idx = Shared::<[u32]>::new_slice(PANEL_THREADS);
    let mut s_urow = Shared::<[F]>::new_slice(ib);
    let mut s_piv_row = Shared::<[u32]>::new_slice(1usize);
    let mut s_inv_piv = Shared::<[F]>::new_slice(1usize);
    let mut s_is_zero = Shared::<[u32]>::new_slice(1usize);

    let mut k = 0usize;
    while k < jb {
        let col = j0 + k;
        let row_start = j0 + k;

        // 1. Parallel max-abs pivot search over rows `row_start..m` with deterministic tie-break.
        let mut best_v = F::new(-1.0_f32);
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
                let mut wv = F::new(-1.0_f32);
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
                    if wv == F::new(0.0_f32) {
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
                if piv_abs == F::new(0.0_f32) {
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
        sync_storage();

        if s_is_zero[0] == 0u32 {
            if tid == 0 {
                s_inv_piv[0] = F::new(1.0_f32) / a[row_start + col * lda];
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
        sync_storage();
        k += 1;
    }
}

/// Single-CTA 100%-SMEM dense LU with partial pivoting on `A[j0..j0+pm, j0..j0+pn]`
/// (`pm <= max_m`, `pn <= max_n`, `use_plane == true`, `CubeDim = (32, 8)`).
///
/// Handles small matrices (`n <= 96` in `f32`, `n <= 64` in `f64`), bottom-right corners of
/// larger blocked factorizations, and small macro-panels (`<= 128 x 64` in `f32`) in a single
/// kernel launch with zero global memory traffic during elimination and only 3 barriers/step.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn getrf_small_smem_kernel<F: Float>(
    a: &mut [F],
    ipiv: &mut [i32],
    info: &mut [i32],
    pm_u32: u32,
    pn_u32: u32,
    lda_u32: u32,
    j0_u32: u32,
    #[comptime] max_m: usize,
    #[comptime] max_n: usize,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;
    let pm = pm_u32 as usize;
    let pn = pn_u32 as usize;
    let lda = lda_u32 as usize;
    let j0 = j0_u32 as usize;
    let ld_s = comptime!(max_m + 1);
    let k_rem = if pm < pn { pm } else { pn };

    let mut s_a = Shared::<[F]>::new_slice(comptime!((max_m + 1) * max_n));
    let mut s_max_v = Shared::<[F]>::new_slice(8usize);
    let mut s_max_i = Shared::<[u32]>::new_slice(8usize);

    // 1. Coalesced load of A[j0..j0+pm, j0..j0+pn] into padded SMEM.
    let mut c_ld = ty;
    while c_ld < pn {
        let col_off = (j0 + c_ld) * lda + j0;
        let s_col_off = c_ld * ld_s;
        let mut r_ld = tx;
        while r_ld < pm {
            s_a[s_col_off + r_ld] = a[col_off + r_ld];
            r_ld += 32usize;
        }
        c_ld += 8usize;
    }
    sync_cube();

    // 2. Unblocked GEPP entirely inside SMEM.
    let mut k = 0usize;
    while k < k_rem {
        // 2a. Warp-shuffle argmax over column `k`, rows `k..pm`.
        let mut best_v = F::new(-1.0_f32);
        let mut best_r = pm as u32;
        let mut r_p = k + tid;
        while r_p < pm {
            let v = F::abs(s_a[k * ld_s + r_p]);
            if v > best_v || (v == best_v && (r_p as u32) < best_r) {
                best_v = v;
                best_r = r_p as u32;
            }
            r_p += 256usize;
        }
        let wmax = plane_max(best_v);
        let cand_r = if best_v == wmax { best_r } else { pm as u32 };
        let widx = plane_min(cand_r);
        if tx == 0 {
            s_max_v[ty] = wmax;
            s_max_i[ty] = widx;
        }
        sync_cube();

        let mut mv = s_max_v[0];
        let mut mi = s_max_i[0];
        #[unroll]
        for w in 1..8usize {
            let wv = s_max_v[w];
            let wi = s_max_i[w];
            if wv > mv || (wv == mv && wi < mi) {
                mv = wv;
                mi = wi;
            }
        }
        let piv_local = mi as usize;
        if tid == 0 {
            ipiv[j0 + k] = (j0 + piv_local) as i32;
            if mv == F::new(0.0_f32) && info[0] == 0i32 {
                info[0] = (j0 + k + 1) as i32;
            }
        }

        // 2b. Swap rows `k` and `piv_local` across all `pn` columns in SMEM.
        if piv_local != k {
            let mut cs = tid;
            while cs < pn {
                let off = cs * ld_s;
                let tmp = s_a[off + k];
                s_a[off + k] = s_a[off + piv_local];
                s_a[off + piv_local] = tmp;
                cs += 256usize;
            }
            sync_cube();
        }

        // 2c. Rank-1 trailing update (reading unscaled col `k`) then write scaled col `k`.
        if mv != F::new(0.0_f32) {
            let inv_piv_lane0 = if tx == 0 {
                F::new(1.0_f32) / s_a[k * ld_s + k]
            } else {
                F::new(0.0_f32)
            };
            let inv_piv = plane_broadcast(inv_piv_lane0, 0u32);
            let mut r_u = k + 1 + tx;
            while r_u < pm {
                let neg_l_rk = -(s_a[k * ld_s + r_u] * inv_piv);
                let mut c_u = k + 1 + ty;
                while c_u < pn {
                    let pos = c_u * ld_s + r_u;
                    s_a[pos] = fma(neg_l_rk, s_a[c_u * ld_s + k], s_a[pos]);
                    c_u += 8usize;
                }
                r_u += 32usize;
            }
            sync_cube();

            // Write scaled multipliers into col `k` (disjoint from col `k+1` read by the next
            // iteration's pivot search, which syncs before the next row swap).
            if ty == 0 {
                let mut r_s = k + 1 + tx;
                while r_s < pm {
                    s_a[k * ld_s + r_s] *= inv_piv;
                    r_s += 32usize;
                }
            }
        }
        k += 1;
    }
    sync_cube();

    // 3. Coalesced store of factored L/U back to global memory.
    let mut c_st = ty;
    while c_st < pn {
        let col_off = (j0 + c_st) * lda + j0;
        let s_col_off = c_st * ld_s;
        let mut r_st = tx;
        while r_st < pm {
            a[col_off + r_st] = s_a[s_col_off + r_st];
            r_st += 32usize;
        }
        c_st += 8usize;
    }
}

/// Single-CTA (`threads` ∈ {256, 512, 1024}) 100%-register-resident micro-panel LU (`getf2`) for
/// panels with `m - col_q <= (if two_rows { 2 * threads } else { threads })`, zero global memory
/// traffic during elimination, and exact LAPACK pivot replay on writeback.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn getf2_panel_reg_kernel<F: Float>(
    a: &mut [F],
    ipiv: &mut [i32],
    info: &mut [i32],
    m_u32: u32,
    lda_u32: u32,
    col_q_u32: u32,
    cb_u32: u32,
    #[comptime] ib: usize,
    #[comptime] threads: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] two_rows: bool,
) {
    let tid = UNIT_POS_X as usize;
    let m = m_u32 as usize;
    let lda = lda_u32 as usize;
    let col_q = col_q_u32 as usize;
    let cb = cb_u32 as usize;
    let m_rem = m - col_q;

    let red_len = comptime!(if use_plane { num_warps } else { threads });
    let mut s_max_val = Shared::<[F]>::new_slice(red_len);
    let mut s_max_idx = Shared::<[u32]>::new_slice(red_len);
    let mut s_urow = Shared::<[F]>::new_slice(ib);
    let mut s_win_rows = Shared::<[u32]>::new_slice(ib);
    let mut s_ipiv_local = Shared::<[u32]>::new_slice(ib);
    let mut s_inv_piv = Shared::<[F]>::new_slice(1usize);

    let mut va = Array::<F>::new(ib);
    let mut vb = Array::<F>::new(comptime!(if two_rows { ib } else { 1usize }));

    let has0 = tid < m_rem;
    let mut alive0 = has0;
    if has0 {
        let gr0 = col_q + tid;
        #[unroll]
        for c in 0..ib {
            if c < cb {
                va[c] = a[gr0 + (col_q + c) * lda];
            }
        }
    }

    let tid1 = tid + threads;
    let has1 = comptime!(two_rows) && tid1 < m_rem;
    let mut alive1 = has1;
    if comptime!(two_rows) {
        if has1 {
            let gr1 = col_q + tid1;
            #[unroll]
            for c in 0..ib {
                if c < cb {
                    vb[c] = a[gr1 + (col_q + c) * lda];
                }
            }
        }
    }

    // 1. Register-resident no-swap GEPP (2 barriers per pivot step).
    #[unroll]
    for k in 0..ib {
        if k < cb {
            let mut best_v = F::new(-1.0_f32);
            let mut best_r = m_rem as u32;
            if alive0 {
                best_v = F::abs(va[k]);
                best_r = tid as u32;
            }
            if comptime!(two_rows) {
                if alive1 {
                    let v1 = F::abs(vb[k]);
                    if v1 > best_v || (v1 == best_v && (tid1 as u32) < best_r) {
                        best_v = v1;
                        best_r = tid1 as u32;
                    }
                }
            }

            let (max_v, piv_r) = if comptime!(use_plane) {
                let lane = tid & 31usize;
                let warp = tid >> 5usize;
                let wmax = plane_max(best_v);
                let cand_r = if best_v == wmax { best_r } else { m_rem as u32 };
                let widx = plane_min(cand_r);
                if lane == 0 {
                    s_max_val[warp] = wmax;
                    s_max_idx[warp] = widx;
                }
                sync_cube();
                let mut mv = s_max_val[0];
                let mut mi = s_max_idx[0];
                #[unroll]
                for w in 1..num_warps {
                    let wv = s_max_val[w];
                    let wi = s_max_idx[w];
                    if wv > mv || (wv == mv && wi < mi) {
                        mv = wv;
                        mi = wi;
                    }
                }
                (mv, mi as usize)
            } else {
                s_max_val[tid] = best_v;
                s_max_idx[tid] = best_r;
                sync_cube();
                #[unroll]
                for shift in 0..8usize {
                    let stride = comptime!(threads >> (shift + 1));
                    if tid < stride {
                        let va_s = s_max_val[tid];
                        let ia_s = s_max_idx[tid];
                        let vb_s = s_max_val[tid + stride];
                        let ib_s = s_max_idx[tid + stride];
                        if vb_s > va_s || (vb_s == va_s && ib_s < ia_s) {
                            s_max_val[tid] = vb_s;
                            s_max_idx[tid] = ib_s;
                        }
                    }
                    sync_cube();
                }
                (s_max_val[0], s_max_idx[0] as usize)
            };

            if tid == 0 && max_v == F::new(0.0_f32) {
                if info[0] == 0i32 {
                    info[0] = (col_q + k + 1) as i32;
                }
            }

            if has0 && tid == piv_r {
                alive0 = false;
                s_win_rows[k] = tid as u32;
                let pv = va[k];
                s_inv_piv[0] = if pv != F::new(0.0_f32) {
                    F::new(1.0_f32) / pv
                } else {
                    F::new(0.0_f32)
                };
                #[unroll]
                for c in (k + 1)..ib {
                    s_urow[c] = va[c];
                }
            } else if comptime!(two_rows) {
                if has1 && tid1 == piv_r {
                    alive1 = false;
                    s_win_rows[k] = tid1 as u32;
                    let pv = vb[k];
                    s_inv_piv[0] = if pv != F::new(0.0_f32) {
                        F::new(1.0_f32) / pv
                    } else {
                        F::new(0.0_f32)
                    };
                    #[unroll]
                    for c in (k + 1)..ib {
                        s_urow[c] = vb[c];
                    }
                }
            }
            sync_cube();

            let inv_piv = s_inv_piv[0];
            if inv_piv != F::new(0.0_f32) {
                if alive0 {
                    let l0 = va[k] * inv_piv;
                    va[k] = l0;
                    let neg_l0 = -l0;
                    #[unroll]
                    for c in (k + 1)..ib {
                        va[c] = fma(neg_l0, s_urow[c], va[c]);
                    }
                }
                if comptime!(two_rows) {
                    if alive1 {
                        let l1 = vb[k] * inv_piv;
                        vb[k] = l1;
                        let neg_l1 = -l1;
                        #[unroll]
                        for c in (k + 1)..ib {
                            vb[c] = fma(neg_l1, s_urow[c], vb[c]);
                        }
                    }
                }
            }
        }
    }

    // 2. Convert local winning row indices `s_win_rows[0..cb]` into sequential LAPACK `ipiv`.
    if tid == 0 {
        let mut s = 0usize;
        while s < cb {
            let pk = s_win_rows[s] as usize;
            s_ipiv_local[s] = pk as u32;
            ipiv[col_q + s] = (col_q + pk) as i32;
            let mut t = s + 1;
            while t < cb {
                if (s_win_rows[t] as usize) == s {
                    s_win_rows[t] = pk as u32;
                }
                t += 1;
            }
            s += 1;
        }
    }
    sync_cube();

    // 3. Replay `s_ipiv_local[0..cb]` on each thread's original row index and scatter directly to
    // its exact final LAPACK row in `A[col_q..m, col_q..col_q+cb]` (zero aliasing).
    if has0 {
        let mut pos0 = tid;
        let mut s = 0usize;
        while s < cb {
            let p = s_ipiv_local[s] as usize;
            if pos0 == s {
                pos0 = p;
            } else if pos0 == p {
                pos0 = s;
            }
            s += 1;
        }
        let dst0 = col_q + pos0;
        #[unroll]
        for c in 0..ib {
            if c < cb {
                a[dst0 + (col_q + c) * lda] = va[c];
            }
        }
    }
    if comptime!(two_rows) {
        if has1 {
            let mut pos1 = tid1;
            let mut s = 0usize;
            while s < cb {
                let p = s_ipiv_local[s] as usize;
                if pos1 == s {
                    pos1 = p;
                } else if pos1 == p {
                    pos1 = s;
                }
                s += 1;
            }
            let dst1 = col_q + pos1;
            #[unroll]
            for c in 0..ib {
                if c < cb {
                    a[dst1 + (col_q + c) * lda] = vb[c];
                }
            }
        }
    }
}

/// Maximum parallel row-partition CTAs in multi-CTA Tournament Pivoting (`CALU`).
/// `32 * 16 = 512` (or `16 * 32 = 512`) candidates fit in 2 rows/thread inside 256-thread
/// `calu_reduce_lu_kernel`.
const CALU_MAX_BLOCKS: usize = 32;
/// Threads per CTA in `calu_local_lu_kernel` (`256` = WGSL max workgroup size; handles up to
/// `32 * 256 = 8192` rows in a single pass with zero winner reloads).
const CALU_LOCAL_THREADS: usize = 256;
/// Streaming tile height per CTA in `calu_trsm_panel_kernel`.
const CALU_CHUNK_H: usize = 64;
const CALU_CHUNK_STRIDE: usize = CALU_CHUNK_H + 1;
/// Minimum remaining panel height to dispatch multi-CTA CALU over single-CTA `getf2`.
const CALU_MIN_M: usize = 512;
/// Columns handled per CTA in `calu_trsm_and_laswp_kernel` (1 full warp = 32 threads active).
const PTRS_COLS_PER_CTA: usize = 32;

/// Stage 1 of Multi-CTA Tournament Pivoting (CALU): partitions rows `[col_q, m)` across up to
/// `CALU_MAX_BLOCKS = 32` CTAs running across SMs. Each 256-thread CTA holds 1 row of `ib = 16`
/// columns in thread-local registers (processing up to `8192` rows in 1 single pass with zero
/// winner reloads, zero row swaps, and only 2 barriers per pivot step), emitting the `cb` winning
/// original rows into `cand_vals` (`cand_ld x cb`) and `cand_rows`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn calu_local_lu_kernel<F: Float>(
    a: &[F],
    cand_vals: &mut [F],
    cand_rows: &mut [u32],
    m_u32: u32,
    lda_u32: u32,
    col_q_u32: u32,
    cb_u32: u32,
    num_blocks_u32: u32,
    cand_ld_u32: u32,
    #[comptime] ib: usize,
    #[comptime] local_threads: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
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
    let base_rows = m_rem / num_blocks;
    let extra_rows = m_rem % num_blocks;
    let r_begin = if b < extra_rows {
        col_q + b * (base_rows + 1)
    } else {
        col_q + extra_rows * (base_rows + 1) + (b - extra_rows) * base_rows
    };
    let r_end = if b < extra_rows {
        r_begin + base_rows + 1
    } else {
        r_begin + base_rows
    };

    let red_len = comptime!(if use_plane { num_warps } else { local_threads });
    let mut s_urow = Shared::<[F]>::new_slice(ib);
    let mut s_win = Shared::<[u32]>::new_slice(ib);
    let mut s_max_v = Shared::<[F]>::new_slice(red_len);
    let mut s_max_i = Shared::<[u32]>::new_slice(red_len);
    let mut s_inv_piv = Shared::<[F]>::new_slice(1usize);

    let mut v = Array::<F>::new(ib);
    let mut my_gr = r_begin as u32;
    let mut cur = r_begin;
    let mut is_first = true;

    while cur < r_end || is_first {
        let mut h = r_end - cur;
        let mut alive = false;
        if is_first {
            if h > local_threads {
                h = local_threads;
            }
            if tid < h {
                let gr = cur + tid;
                my_gr = gr as u32;
                alive = true;
                #[unroll]
                for c in 0..ib {
                    if c < cb {
                        v[c] = a[gr + (col_q + c) * lda];
                    }
                }
            }
            cur += h;
            is_first = false;
        } else {
            let cap = local_threads - cb;
            let mut take = h;
            if take > cap {
                take = cap;
            }
            h = cb + take;
            if tid < cb {
                let gr = s_win[tid] as usize;
                my_gr = gr as u32;
                alive = true;
                #[unroll]
                for c in 0..ib {
                    if c < cb {
                        v[c] = a[gr + (col_q + c) * lda];
                    }
                }
            } else if tid < h {
                let gr = cur + (tid - cb);
                my_gr = gr as u32;
                alive = true;
                #[unroll]
                for c in 0..ib {
                    if c < cb {
                        v[c] = a[gr + (col_q + c) * lda];
                    }
                }
            }
            cur += take;
            sync_cube();
        }

        // Register-resident no-swap GEPP over `h <= local_threads` rows (2 barriers per pivot step).
        #[unroll]
        for k in 0..ib {
            if k < cb && k < h {
                let mut best_v = F::new(-1.0_f32);
                let mut best_i = (tid + local_threads) as u32;
                if alive {
                    best_v = F::abs(v[k]);
                    best_i = tid as u32;
                }

                let piv = if comptime!(use_plane) {
                    let lane = tid & 31usize;
                    let warp = tid >> 5usize;
                    let wmax = plane_max(best_v);
                    let cand_i = if best_v == wmax {
                        best_i
                    } else {
                        (tid + local_threads) as u32
                    };
                    let widx = plane_min(cand_i);
                    if lane == 0 {
                        s_max_v[warp] = wmax;
                        s_max_i[warp] = widx;
                    }
                    sync_cube();
                    let mut mv = s_max_v[0];
                    let mut mi = s_max_i[0];
                    #[unroll]
                    for w in 1..num_warps {
                        let wv = s_max_v[w];
                        let wi = s_max_i[w];
                        if wv > mv || (wv == mv && wi < mi) {
                            mv = wv;
                            mi = wi;
                        }
                    }
                    mi as usize
                } else {
                    s_max_v[tid] = best_v;
                    s_max_i[tid] = best_i;
                    sync_cube();
                    #[unroll]
                    for shift in 0..8usize {
                        let stride = comptime!(local_threads >> (shift + 1));
                        if tid < stride {
                            let va = s_max_v[tid];
                            let ia = s_max_i[tid];
                            let vb = s_max_v[tid + stride];
                            let ib_idx = s_max_i[tid + stride];
                            if vb > va || (vb == va && ib_idx < ia) {
                                s_max_v[tid] = vb;
                                s_max_i[tid] = ib_idx;
                            }
                        }
                        sync_cube();
                    }
                    s_max_i[0] as usize
                };

                if tid == piv {
                    alive = false;
                    s_win[k] = my_gr;
                    let pv = v[k];
                    s_inv_piv[0] = if pv != F::new(0.0_f32) {
                        F::new(1.0_f32) / pv
                    } else {
                        F::new(0.0_f32)
                    };
                    #[unroll]
                    for c in (k + 1)..ib {
                        s_urow[c] = v[c];
                    }
                }
                sync_cube();

                let inv_piv = s_inv_piv[0];
                if alive && inv_piv != F::new(0.0_f32) {
                    let neg_l_rk = -(v[k] * inv_piv);
                    #[unroll]
                    for c in (k + 1)..ib {
                        v[c] = fma(neg_l_rk, s_urow[c], v[c]);
                    }
                }
            }
        }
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
        idx += local_threads;
    }
}

/// Stage 2 of Multi-CTA Tournament Pivoting (CALU): single 256-thread CTA factors the
/// `n_cand x cb` (`n_cand <= 512`) candidate matrix entirely in thread-local registers (2 rows per
/// thread, zero global-memory GEPP traffic, 2 barriers per pivot step), converts the `cb` winning
/// global row indices into sequential LAPACK `ipiv[col_q..col_q+cb]`, applies those `cb` swaps to
/// `A[:, col_q..col_q+cb]`, and writes the factored `L11`/`U11` block into `A`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn calu_reduce_lu_kernel<F: Float>(
    a: &mut [F],
    cand_vals: &[F],
    cand_rows: &[u32],
    ipiv: &mut [i32],
    info: &mut [i32],
    lda_u32: u32,
    col_q_u32: u32,
    cb_u32: u32,
    n_cand_u32: u32,
    cand_ld_u32: u32,
    #[comptime] ib: usize,
    #[comptime] reduce_threads: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] two_rows: bool,
) {
    let tid = UNIT_POS_X as usize;
    let lda = lda_u32 as usize;
    let col_q = col_q_u32 as usize;
    let cb = cb_u32 as usize;
    let n_cand = n_cand_u32 as usize;
    let cand_ld = cand_ld_u32 as usize;
    let ib_stride = comptime!(ib + 1);

    let red_len = comptime!(if use_plane { num_warps } else { reduce_threads });
    let mut s_max_val = Shared::<[F]>::new_slice(red_len);
    let mut s_max_idx = Shared::<[u32]>::new_slice(red_len);
    let mut s_urow = Shared::<[F]>::new_slice(ib);
    let mut s_lu = Shared::<[F]>::new_slice(comptime!(ib * (ib + 1)));
    let mut s_win_rows = Shared::<[u32]>::new_slice(ib);
    let mut s_ipiv = Shared::<[u32]>::new_slice(ib);
    let mut s_top_val = Shared::<[u32]>::new_slice(ib);
    let mut s_ext_dst = Shared::<[u32]>::new_slice(ib);
    let mut s_ext_src = Shared::<[u32]>::new_slice(ib);
    let mut s_n_ext = Shared::<[u32]>::new_slice(1usize);
    let mut s_inv_piv = Shared::<[F]>::new_slice(1usize);

    let mut va = Array::<F>::new(ib);
    let mut vb = Array::<F>::new(comptime!(if two_rows { ib } else { 1usize }));

    let mut alive0 = tid < n_cand;
    let mut gr0 = col_q_u32;
    if alive0 {
        gr0 = cand_rows[tid];
        #[unroll]
        for c in 0..ib {
            if c < cb {
                va[c] = cand_vals[tid + c * cand_ld];
            }
        }
    }

    let tid1 = tid + reduce_threads;
    let mut alive1 = false;
    let mut gr1 = col_q_u32;
    if comptime!(two_rows) {
        alive1 = tid1 < n_cand;
        if alive1 {
            gr1 = cand_rows[tid1];
            #[unroll]
            for c in 0..ib {
                if c < cb {
                    vb[c] = cand_vals[tid1 + c * cand_ld];
                }
            }
        }
    }

    // 1. Register-resident partial-pivoting LU on `cand_vals[0..n_cand, 0..cb]`.
    #[unroll]
    for k in 0..ib {
        if k < cb {
            let mut best_v = F::new(-1.0_f32);
            let mut best_r = n_cand as u32;
            if alive0 {
                best_v = F::abs(va[k]);
                best_r = tid as u32;
            }
            if comptime!(two_rows) {
                if alive1 {
                    let v1 = F::abs(vb[k]);
                    if v1 > best_v || (v1 == best_v && (tid1 as u32) < best_r) {
                        best_v = v1;
                        best_r = tid1 as u32;
                    }
                }
            }

            let (max_v, piv_r) = if comptime!(use_plane) {
                let lane = tid & 31usize;
                let warp = tid >> 5usize;
                let wmax = plane_max(best_v);
                let cand_r = if best_v == wmax {
                    best_r
                } else {
                    n_cand as u32
                };
                let widx = plane_min(cand_r);
                if lane == 0 {
                    s_max_val[warp] = wmax;
                    s_max_idx[warp] = widx;
                }
                sync_cube();
                let mut mv = s_max_val[0];
                let mut mi = s_max_idx[0];
                #[unroll]
                for w in 1..num_warps {
                    let wv = s_max_val[w];
                    let wi = s_max_idx[w];
                    if wv > mv || (wv == mv && wi < mi) {
                        mv = wv;
                        mi = wi;
                    }
                }
                (mv, mi as usize)
            } else {
                s_max_val[tid] = best_v;
                s_max_idx[tid] = best_r;
                sync_cube();
                #[unroll]
                for shift in 0..8usize {
                    let stride = comptime!(reduce_threads >> (shift + 1));
                    if tid < stride {
                        let va_s = s_max_val[tid];
                        let ia_s = s_max_idx[tid];
                        let vb_s = s_max_val[tid + stride];
                        let ib_s = s_max_idx[tid + stride];
                        if vb_s > va_s || (vb_s == va_s && ib_s < ia_s) {
                            s_max_val[tid] = vb_s;
                            s_max_idx[tid] = ib_s;
                        }
                    }
                    sync_cube();
                }
                (s_max_val[0], s_max_idx[0] as usize)
            };

            if tid == 0 && max_v == F::new(0.0_f32) {
                if info[0] == 0i32 {
                    info[0] = (col_q + k + 1) as i32;
                }
            }

            if alive0 && tid == piv_r {
                alive0 = false;
                s_win_rows[k] = gr0;
                let pv = va[k];
                s_inv_piv[0] = if pv != F::new(0.0_f32) {
                    F::new(1.0_f32) / pv
                } else {
                    F::new(0.0_f32)
                };
                #[unroll]
                for c in 0..ib {
                    s_lu[c * ib_stride + k] = va[c];
                }
                #[unroll]
                for c in (k + 1)..ib {
                    s_urow[c] = va[c];
                }
            } else if comptime!(two_rows) {
                if alive1 && tid1 == piv_r {
                    alive1 = false;
                    s_win_rows[k] = gr1;
                    let pv = vb[k];
                    s_inv_piv[0] = if pv != F::new(0.0_f32) {
                        F::new(1.0_f32) / pv
                    } else {
                        F::new(0.0_f32)
                    };
                    #[unroll]
                    for c in 0..ib {
                        s_lu[c * ib_stride + k] = vb[c];
                    }
                    #[unroll]
                    for c in (k + 1)..ib {
                        s_urow[c] = vb[c];
                    }
                }
            }
            sync_cube();

            let inv_piv = s_inv_piv[0];
            if inv_piv != F::new(0.0_f32) {
                if alive0 {
                    let l0 = va[k] * inv_piv;
                    va[k] = l0;
                    let neg_l0 = -l0;
                    #[unroll]
                    for c in (k + 1)..ib {
                        va[c] = fma(neg_l0, s_urow[c], va[c]);
                    }
                }
                if comptime!(two_rows) {
                    if alive1 {
                        let l1 = vb[k] * inv_piv;
                        vb[k] = l1;
                        let neg_l1 = -l1;
                        #[unroll]
                        for c in (k + 1)..ib {
                            vb[c] = fma(neg_l1, s_urow[c], vb[c]);
                        }
                    }
                }
            }
        }
    }

    // 2. Convert ordered global winning rows `s_win_rows[0..cb]` into sequential LAPACK `ipiv`,
    // and symbolically replay those `cb` swaps to compute the exact original top row
    // `s_ext_src[e] in 0..cb` landing in each distinct external row `s_ext_dst[e] >= col_q + cb`.
    if tid == 0 {
        let mut s = 0usize;
        while s < cb {
            let target = col_q + s;
            let pk = s_win_rows[s] as usize;
            s_ipiv[s] = pk as u32;
            ipiv[target] = pk as i32;
            s_top_val[s] = s as u32;
            let mut t = s + 1;
            while t < cb {
                if (s_win_rows[t] as usize) == target {
                    s_win_rows[t] = pk as u32;
                }
                t += 1;
            }
            s += 1;
        }
        let mut n_ext = 0usize;
        let mut s2 = 0usize;
        while s2 < cb {
            let target = col_q + s2;
            let piv = s_ipiv[s2] as usize;
            if piv != target {
                if piv < col_q + cb {
                    let other = piv - col_q;
                    let tmp = s_top_val[s2];
                    s_top_val[s2] = s_top_val[other];
                    s_top_val[other] = tmp;
                } else {
                    let mut found = n_ext;
                    let mut e = 0usize;
                    while e < n_ext {
                        if (s_ext_dst[e] as usize) == piv {
                            found = e;
                        }
                        e += 1;
                    }
                    if found == n_ext {
                        s_ext_dst[n_ext] = piv as u32;
                        s_ext_src[n_ext] = cb as u32;
                        n_ext += 1;
                    }
                    let tmp = s_top_val[s2];
                    s_top_val[s2] = s_ext_src[found];
                    s_ext_src[found] = tmp;
                }
            }
            s2 += 1;
        }
        s_n_ext[0] = n_ext as u32;
    }
    sync_cube();

    // 3. Copy all displaced top rows to their final external destinations in 1 parallel shot
    // (top `cb x cb` block is overwritten by `s_lu` in Step 4, so no read/write aliasing).
    let n_ext = s_n_ext[0] as usize;
    if n_ext > 0 {
        let total_copy = n_ext * cb;
        let mut ci = tid;
        while ci < total_copy {
            let e = ci % n_ext;
            let c = ci / n_ext;
            let src_r = col_q + (s_ext_src[e] as usize);
            let dst_r = s_ext_dst[e] as usize;
            let col_off = (col_q + c) * lda;
            a[col_off + dst_r] = a[col_off + src_r];
            ci += reduce_threads;
        }
    }
    // Pure single-workgroup WAR execution barrier: Step 3 only reads `a[col_q..col_q+cb]` and
    // writes strictly disjoint rows `>= col_q+cb`, while Step 4 only writes `a[col_q..col_q+cb]`
    // from shared memory `s_lu` (no global RAW dependency). Using `sync_cube()` avoids Metal's
    // double `atomic_thread_fence(seq_cst, thread_scope_device)` emitted by `sync_storage()`.
    sync_cube();

    // 4. Write the already-factored `cb x cb` block `L11`/`U11` into `A[col_q..col_q+cb, col_q..col_q+cb]`.
    let total_lu = cb * cb;
    let mut ui = tid;
    while ui < total_lu {
        let r = ui % cb;
        let c = ui / cb;
        a[(col_q + r) + (col_q + c) * lda] = s_lu[c * ib_stride + r];
        ui += reduce_threads;
    }
}

/// Fused Stage 3 of Multi-CTA Tournament Pivoting (CALU) + intra-panel LASWP/TRSM:
/// - Blocks `0..trsm_blocks` solve `L21 = A21 * U11^{-1}` (`64` rows/CTA, coalesced).
/// - Blocks `trsm_blocks..trsm_blocks+ptrs_blocks` apply forward row interchanges `ipiv[col_q..col_q+cb]`
///   and solve `L11 * U12 = P * A12` on remaining panel columns `col_q+cb..j0+jb` (`PTRS_COLS_PER_CTA` cols/CTA).
///
/// Because `L21` (columns `col_q..col_q+cb`) and `U12` (columns `col_q+cb..j0+jb`) are disjoint in
/// memory and only read the already-factored `cb x cb` diagonal block `L11`/`U11`, fusing them
/// eliminates 1 kernel launch + implicit stream barrier per micro-panel and executes both phases
/// concurrently across SMs (`<= 10.5 KB` SMEM in `f64`, uniform CTA-level branch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn calu_trsm_and_laswp_kernel<F: Float>(
    a: &mut [F],
    ipiv: &[i32],
    m_u32: u32,
    lda_u32: u32,
    col_q_u32: u32,
    cb_u32: u32,
    rem_p_u32: u32,
    trsm_blocks_u32: u32,
    #[comptime] ib: usize,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let m = m_u32 as usize;
    let lda = lda_u32 as usize;
    let col_q = col_q_u32 as usize;
    let cb = cb_u32 as usize;
    let rem_p = rem_p_u32 as usize;
    let trsm_blocks = trsm_blocks_u32 as usize;
    let ib_stride = comptime!(ib + 1);

    let mut s_lu = Shared::<[F]>::new_slice(comptime!(ib * (ib + 1)));
    let mut s_inv_u = Shared::<[F]>::new_slice(ib);
    let mut s_ipiv = Shared::<[u32]>::new_slice(ib);
    let mut s_row = Shared::<[F]>::new_slice(comptime!(ib * CALU_CHUNK_STRIDE));

    if b < trsm_blocks {
        // Load upper-triangular U11 into padded SMEM and pre-invert its diagonal.
        let total_u = cb * cb;
        let mut ui = tid;
        while ui < total_u {
            let p = ui % cb;
            let c = ui / cb;
            let val = if p <= c {
                a[(col_q + p) + (col_q + c) * lda]
            } else {
                F::new(0.0_f32)
            };
            s_lu[c * ib_stride + p] = val;
            if p == c {
                s_inv_u[c] = if val != F::new(0.0_f32) {
                    F::new(1.0_f32) / val
                } else {
                    F::new(0.0_f32)
                };
            }
            ui += CALU_CHUNK_H;
        }
        sync_cube();

        let row = col_q + cb + b * CALU_CHUNK_H + tid;
        if row < m {
            let mut c = 0usize;
            while c < cb {
                let mut val = a[row + (col_q + c) * lda];
                let mut p = 0usize;
                while p < c {
                    val = fma(
                        -s_row[p * CALU_CHUNK_STRIDE + tid],
                        s_lu[c * ib_stride + p],
                        val,
                    );
                    p += 1;
                }
                let l_val = val * s_inv_u[c];
                s_row[c * CALU_CHUNK_STRIDE + tid] = l_val;
                a[row + (col_q + c) * lda] = l_val;
                c += 1;
            }
        }
    } else {
        let pb = b - trsm_blocks;
        if tid < cb {
            s_ipiv[tid] = ipiv[col_q + tid] as u32;
        }
        let total_l = cb * cb;
        let mut li = tid;
        while li < total_l {
            let r = li % cb;
            let c = li / cb;
            s_lu[c * ib_stride + r] = if r > c {
                a[(col_q + r) + (col_q + c) * lda]
            } else {
                F::new(0.0_f32)
            };
            li += CALU_CHUNK_H;
        }
        sync_cube();

        if tid < PTRS_COLS_PER_CTA {
            let lc = pb * PTRS_COLS_PER_CTA + tid;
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

                // 2. Unit-lower forward substitution on rows `col_q..col_q+cb` in registers.
                let mut x = Array::<F>::new(ib);
                #[unroll]
                for r in 0..ib {
                    if r < cb {
                        let mut val = a[col_off + col_q + r];
                        #[unroll]
                        for p in 0..r {
                            val = fma(-s_lu[p * ib_stride + r], x[p], val);
                        }
                        x[r] = val;
                        if comptime!(r > 0) {
                            a[col_off + col_q + r] = val;
                        }
                    }
                }
            }
        }
    }
}

/// Lightweight 1-warp (32-thread) fused intra-panel `LASWP + unit-lower TRSM` kernel for
/// non-CALU micro-panels: applies `ipiv[col_q..col_q+cb]` and solves `L11 * U12 = P * A12` on
/// remaining macro-panel columns `col_q+cb..j0+jb` with `<= 2.2 KB` SMEM and 100% warp activity.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn panel_laswp_trsm_kernel<F: Float>(
    a: &mut [F],
    ipiv: &[i32],
    lda_u32: u32,
    col_q_u32: u32,
    cb_u32: u32,
    rem_p_u32: u32,
    #[comptime] ib: usize,
) {
    let pb = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let lda = lda_u32 as usize;
    let col_q = col_q_u32 as usize;
    let cb = cb_u32 as usize;
    let rem_p = rem_p_u32 as usize;
    let ib_stride = comptime!(ib + 1);

    let mut s_lu = Shared::<[F]>::new_slice(comptime!(ib * (ib + 1)));
    let mut s_ipiv = Shared::<[u32]>::new_slice(ib);

    if tid < cb {
        s_ipiv[tid] = ipiv[col_q + tid] as u32;
    }
    let total_l = cb * cb;
    let mut li = tid;
    while li < total_l {
        let r = li % cb;
        let c = li / cb;
        s_lu[c * ib_stride + r] = if r > c {
            a[(col_q + r) + (col_q + c) * lda]
        } else {
            F::new(0.0_f32)
        };
        li += PTRS_COLS_PER_CTA;
    }
    sync_cube();

    let lc = pb * PTRS_COLS_PER_CTA + tid;
    if lc < rem_p {
        let col_off = (col_q + cb + lc) * lda;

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

        let mut x = Array::<F>::new(ib);
        #[unroll]
        for r in 0..ib {
            if r < cb {
                let mut val = a[col_off + col_q + r];
                #[unroll]
                for p in 0..r {
                    val = fma(-s_lu[p * ib_stride + r], x[p], val);
                }
                x[r] = val;
                if comptime!(r > 0) {
                    a[col_off + col_q + r] = val;
                }
            }
        }
    }
}

/// Apply row interchanges `ipiv[k_start..k_end]` to a contiguous column range `[c_start, c_end)`
/// of a column-major matrix `(a, lda)`, caching chunks of `ipiv` in shared memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn laswp_cols_kernel<F: Float>(
    a: &mut [F],
    ipiv: &[i32],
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

    let mut s_ipiv = Shared::<[u32]>::new_slice(128usize);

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
                let mut li = tid;
                while li < chunk {
                    s_ipiv[li] = ipiv[ks + li] as u32;
                    li += CUBE_DIM_X as usize;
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
                let mut li = tid;
                while li < chunk {
                    s_ipiv[li] = ipiv[ks + li] as u32;
                    li += CUBE_DIM_X as usize;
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
    a: &mut [F],
    ipiv: &[i32],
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

    let mut s_ipiv = Shared::<[u32]>::new_slice(128usize);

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
            let mut li = tid;
            while li < chunk {
                s_ipiv[li] = ipiv[ks + li] as u32;
                li += CUBE_DIM_X as usize;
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

/// 1-warp (32-column) CTA launch configuration for column-parallel `laswp` kernels, spreading
/// strided column swaps across 8× more SMs than 256-thread CTAs.
#[inline]
fn laswp_launch_config(num_cols: usize) -> (CubeCount, CubeDim) {
    let blocks = num_cols.div_ceil(32).clamp(1, 65_535) as u32;
    (CubeCount::Static(blocks, 1, 1), CubeDim::new_1d(32))
}

/// Apply row interchanges `ipiv[0..n]` to a single vector `x` on device (single-thread sequential
/// swap — avoids any host transfer while costing ~1 µs).
#[cube(launch_unchecked)]
fn laswp_vec_kernel<F: Float>(x: &mut [F], ipiv: &[i32], n_u32: u32, #[comptime] reverse: bool) {
    if ABSOLUTE_POS != 0 {
        terminate!();
    }
    let n = n_u32 as usize;
    if comptime!(!reverse) {
        let mut k = 0usize;
        while k < n {
            // Guard against Mesa Lavapipe gallivm executing UniformId scalar loads on dead
            // exit iterations (`k == n` -> OOB).
            let k_safe = if k < ipiv.len() { k } else { 0usize };
            let piv_raw = ipiv[k_safe] as usize;
            let piv = if piv_raw < x.len() { piv_raw } else { 0usize };
            if piv != k_safe && k_safe < x.len() {
                let va = x[k_safe];
                let vb = x[piv];
                x[k_safe] = vb;
                x[piv] = va;
            }
            k += 1;
        }
    } else {
        let mut k = n;
        while k > 0 {
            k -= 1;
            // Guard against Mesa Lavapipe gallivm executing UniformId scalar loads on dead
            // exit iterations (`k == 0` -> `k - 1` wraps to `u32::MAX` -> +4 GiB OOB).
            let k_safe = if k < ipiv.len() { k } else { 0usize };
            let piv_raw = ipiv[k_safe] as usize;
            let piv = if piv_raw < x.len() { piv_raw } else { 0usize };
            if piv != k_safe && k_safe < x.len() {
                let va = x[k_safe];
                let vb = x[piv];
                x[k_safe] = vb;
                x[piv] = va;
            }
        }
    }
}

// ============================================================================
// Public API
// ============================================================================

/// Blocked right-looking dense LU factorization with partial pivoting (`P A = L U`, LAPACK
/// `GETRF`) and **zero host synchronization**.
///
/// Overwrites the column-major `m × n` matrix `a` in place with unit-lower triangular `L`
/// (strictly below the diagonal; unit diagonal is implicit) and upper triangular `U` (on and
/// above the diagonal), returning device-resident `(LuPivots, LuStatus)`. Call
/// [`LuStatus::check`] (or use [`getrf`]) to synchronize and verify nonsingularity on the host.
///
/// # Algorithm
/// Uses a two-level blocked right-looking schedule (`NB = 256` for `f32`, `NB = 128` for `f64`
/// outer macro-panels; `ib = 16` L1-resident inner micro-panels):
/// - Tall panels (`m - j ≥ 512`) run multi-CTA Communication-Avoiding Tournament Pivoting
///   (CALU) across up to 32 SMs; shorter panels run a single-CTA warp-shuffle `getf2` kernel.
/// - Intra-panel swaps and triangular solves are fused (`laswp + trsm`), trailing Schur
///   complements (`A₂₂ ← A₂₂ - L₂₁ U₁₂`) run on BLAS-3 tiled `GEMM`, and left-panel row swaps
///   are deferred into a single coalesced pass at the end.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the factorization kernels are enqueued.
/// - `a`: Column-major `m × n` [`DenseMatrix`] overwritten in place with packed `L` and `U`.
///   Rectangular matrices (`m ≠ n`) are supported.
///
/// # Returns
/// A tuple `(pivots, status)` where `pivots` is a [`LuPivots`] of length `min(m, n)` storing
/// 0-based row interchanges and `status` is a [`LuStatus`] recording the first zero diagonal
/// pivot of `U` (or `0` if nonsingular).
///
/// # Errors
/// This function is currently infallible for valid `DenseMatrix` inputs (singularity is
/// reported asynchronously through the returned [`LuStatus`]).
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §3.4. Johns
///   Hopkins University Press.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `xGETRF`. SIAM.
/// - Grigori, L., Demmel, J. W., & Xiang, H. (2011). *CALU: A Communication Optimal LU
///   Factorization Algorithm*. SIAM J. Matrix Anal. Appl. 32(4), 1317–1350.
pub fn getrf_device_status<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &mut DenseMatrix<F>,
) -> Result<(LuPivots, LuStatus)> {
    crate::context::require_float_support::<F>(client, "getrf_device_status")?;
    getrf_device_status_impl(client, a, None)
}

/// Internal `f32` dense LU factorization with optional low-precision Tensor Core trailing GEMM.
pub(crate) fn getrf_f32_with_lowp(
    client: &Client,
    a: &mut DenseMatrix<f32>,
    lowp: Option<LowPrecision>,
) -> Result<(LuPivots, LuStatus)> {
    getrf_device_status_impl(client, a, lowp)
}

fn getrf_device_status_impl<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &mut DenseMatrix<F>,
    lowp: Option<LowPrecision>,
) -> Result<(LuPivots, LuStatus)> {
    let active_lowp = if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>() {
        lowp
    } else {
        None
    };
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

    let is_f32 = size_of::<F>() == 4;
    let (nb, ib) = if is_f32 {
        let nb_f32 = if k_min <= 512 {
            64
        } else if k_min <= 2048 {
            128
        } else {
            GETRF_NB_F32
        };
        (nb_f32, GETRF_IB_F32)
    } else {
        let nb_f64 = if k_min <= 512 { 64 } else { GETRF_NB_F64 };
        (nb_f64, GETRF_IB_F64)
    };
    let calu_max_blocks = if ib >= 32 { 16 } else { CALU_MAX_BLOCKS };
    let (use_plane_raw, num_warps) = plane_reduce_params(client);
    let use_plane = use_plane_raw && num_warps == 8;
    let hw = &client.properties().hardware;
    // On non-Apple `wgpu<wgsl>`, CubeCL's WGSL backend + Naga emits no SSA mem2reg for the
    // 16x-unrolled `getf2_panel_reg_kernel`, producing a >10K-line SPIR-V shader (~160
    // `OpVariable Function` slots). At `@workgroup_size(512)` (128 regs/thread cap on Ada SM 8.9),
    // this forces heavy spilling and triggers an NVIDIA Vulkan shader-compiler miscompilation of
    // `subgroupMin` (`OpGroupNonUniformUMin` returning `u32::MAX` / `m_rem`). Keep non-Apple WGSL
    // at `<= 256` threads (routing `m_rem >= 513` through the `<= 256`-thread CALU path) while
    // preserving the 512-thread path on CUDA, direct SPIR-V (`wgpu-spirv`), and Apple Metal/WGSL.
    let disable_512_wgsl = cfg!(not(target_vendor = "apple")) && client.name().contains("wgsl");
    let can_512 =
        use_plane && !disable_512_wgsl && hw.max_units_per_cube >= 512 && hw.max_cube_dim.0 >= 512;
    let reg_max_m = if is_f32 && can_512 {
        1024usize
    } else {
        2 * PANEL_THREADS
    };
    let calu_min_m = if use_plane {
        if is_f32 { reg_max_m + 1 } else { 257 }
    } else {
        CALU_MIN_M
    };
    let a_buf = a.raw_buf();
    let status_buf = RawBuf::new(status.handle(), 1);

    let max_smem = client.properties().hardware.max_shared_memory_size;
    let smem_bytes = |mm: usize, mn: usize| -> usize {
        ((mm + 1) * mn + 8) * size_of::<F>() + size_of::<[u32; 8]>()
    };
    let can_smem_64x64 = use_plane && smem_bytes(64, 64) <= max_smem;
    let can_smem_96x96 = use_plane && is_f32 && smem_bytes(96, 96) <= max_smem;
    let can_smem_128x64 = use_plane && is_f32 && smem_bytes(128, 64) <= max_smem;

    // Single-launch 100%-SMEM fast path for small matrices (eliminates all blocking/laswp overhead).
    if can_smem_64x64 && m <= 64 && n <= 64 {
        unsafe {
            getrf_small_smem_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_2d(32, 8),
                a_buf.as_arg(),
                BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                status_buf.as_arg(),
                m as u32,
                n as u32,
                lda as u32,
                0u32,
                64usize,
                64usize,
            );
        }
        return Ok((ipiv, status));
    } else if can_smem_96x96 && m <= 96 && n <= 96 {
        unsafe {
            getrf_small_smem_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_2d(32, 8),
                a_buf.as_arg(),
                BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                status_buf.as_arg(),
                m as u32,
                n as u32,
                lda as u32,
                0u32,
                96usize,
                96usize,
            );
        }
        return Ok((ipiv, status));
    } else if can_smem_128x64 && m <= 128 && n <= 64 {
        unsafe {
            getrf_small_smem_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_2d(32, 8),
                a_buf.as_arg(),
                BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                status_buf.as_arg(),
                m as u32,
                n as u32,
                lda as u32,
                0u32,
                128usize,
                64usize,
            );
        }
        return Ok((ipiv, status));
    }

    // Enable 2-stream lookahead for f64 (where trailing GEMM dominates and hides the panel).
    // On f32, CubeCL 0.10 lacks stream priorities (`cuStreamCreateWithPriority`), so equal-priority
    // trailing GEMM waves can delay the many small sequential micro-panel kernels.
    let use_lookahead = !is_f32 && k_min > nb * 2 && n > nb * 2;
    let streams = StreamPool::new(client, if use_lookahead { 1 } else { 0 });
    let panel_client = streams.worker(0);
    let trail_client = streams.primary();

    // Pre-allocate small reusable L2-resident scratch for multi-CTA Tournament Pivoting (CALU)
    // on `panel_client` so CALU kernels never trigger cross-stream scratch synchronization.
    let calu_scratch = if m >= calu_min_m {
        let max_cand_rows = calu_max_blocks * ib;
        let max_cand_ld = max_cand_rows + 1;
        let vals_len = max_cand_ld * ib;
        let cand_vals = panel_client.empty(vals_len * size_of::<F>());
        let cand_rows = panel_client.empty(max_cand_rows * size_of::<u32>());
        Some((cand_vals, vals_len, cand_rows, max_cand_rows))
    } else {
        None
    };

    let factor_panel = |c: &Client, j0: usize, jb: usize| {
        let pm = m - j0;
        if can_smem_64x64 && pm <= 64 && jb <= 64 {
            unsafe {
                getrf_small_smem_kernel::launch_unchecked::<F>(
                    c,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(32, 8),
                    a_buf.as_arg(),
                    BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                    status_buf.as_arg(),
                    pm as u32,
                    jb as u32,
                    lda as u32,
                    j0 as u32,
                    64usize,
                    64usize,
                );
            }
            return;
        } else if can_smem_128x64 && pm <= 128 && jb <= 64 {
            unsafe {
                getrf_small_smem_kernel::launch_unchecked::<F>(
                    c,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(32, 8),
                    a_buf.as_arg(),
                    BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                    status_buf.as_arg(),
                    pm as u32,
                    jb as u32,
                    lda as u32,
                    j0 as u32,
                    128usize,
                    64usize,
                );
            }
            return;
        } else if can_smem_96x96 && pm <= 96 && jb <= 96 {
            unsafe {
                getrf_small_smem_kernel::launch_unchecked::<F>(
                    c,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(32, 8),
                    a_buf.as_arg(),
                    BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                    status_buf.as_arg(),
                    pm as u32,
                    jb as u32,
                    lda as u32,
                    j0 as u32,
                    96usize,
                    96usize,
                );
            }
            return;
        }

        // Two-level panel LU on A[j0..m, j0..j0+jb] using `ib` micro-panels.
        let mut c0 = 0usize;
        while c0 < jb {
            let cb = (jb - c0).min(ib);
            let col_q = j0 + c0;
            let m_rem = m - col_q;

            let rem_p = jb - (c0 + cb);
            let mut need_calu_trsm = false;
            if let Some((ref cand_vals, vals_len, ref cand_rows, rows_len)) = calu_scratch
                && m_rem >= calu_min_m
            {
                let local_threads = if use_plane {
                    if m_rem <= 512 {
                        64usize
                    } else if m_rem <= 1024 {
                        128usize
                    } else {
                        CALU_LOCAL_THREADS
                    }
                } else {
                    CALU_LOCAL_THREADS
                };
                let local_warps = if use_plane {
                    local_threads / 32
                } else {
                    num_warps
                };
                let num_blocks = m_rem.div_ceil(local_threads).clamp(2, calu_max_blocks);
                let n_cand = num_blocks * cb;
                let cand_ld = n_cand | 1;
                let (reduce_threads, two_rows) = if use_plane {
                    if n_cand <= 64 {
                        (64usize, false)
                    } else if n_cand <= 128 {
                        (128usize, false)
                    } else if n_cand <= PANEL_THREADS {
                        (PANEL_THREADS, false)
                    } else {
                        (PANEL_THREADS, true)
                    }
                } else {
                    (PANEL_THREADS, n_cand > PANEL_THREADS)
                };
                let reduce_warps = if use_plane {
                    reduce_threads / 32
                } else {
                    num_warps
                };
                unsafe {
                    calu_local_lu_kernel::launch_unchecked::<F>(
                        c,
                        CubeCount::Static(num_blocks as u32, 1, 1),
                        CubeDim::new_1d(local_threads as u32),
                        a_buf.as_arg(),
                        BufferArg::from_raw_parts(cand_vals.clone(), vals_len),
                        BufferArg::from_raw_parts(cand_rows.clone(), rows_len),
                        m as u32,
                        lda as u32,
                        col_q as u32,
                        cb as u32,
                        num_blocks as u32,
                        cand_ld as u32,
                        ib,
                        local_threads,
                        use_plane,
                        local_warps,
                    );
                    calu_reduce_lu_kernel::launch_unchecked::<F>(
                        c,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(reduce_threads as u32),
                        a_buf.as_arg(),
                        BufferArg::from_raw_parts(cand_vals.clone(), vals_len),
                        BufferArg::from_raw_parts(cand_rows.clone(), rows_len),
                        BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                        status_buf.as_arg(),
                        lda as u32,
                        col_q as u32,
                        cb as u32,
                        n_cand as u32,
                        cand_ld as u32,
                        ib,
                        reduce_threads,
                        use_plane,
                        reduce_warps,
                        two_rows,
                    );
                }
                need_calu_trsm = true;
            } else if m_rem <= reg_max_m {
                let (reg_threads, two_rows) = if use_plane {
                    if m_rem <= 64 {
                        (64usize, false)
                    } else if m_rem <= 128 {
                        (128usize, false)
                    } else if m_rem <= PANEL_THREADS {
                        (PANEL_THREADS, false)
                    } else if m_rem <= 2 * PANEL_THREADS {
                        (PANEL_THREADS, true)
                    } else {
                        (512usize, true)
                    }
                } else {
                    (PANEL_THREADS, m_rem > PANEL_THREADS)
                };
                let reg_warps = if use_plane {
                    reg_threads / 32
                } else {
                    num_warps
                };
                unsafe {
                    getf2_panel_reg_kernel::launch_unchecked::<F>(
                        c,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(reg_threads as u32),
                        a_buf.as_arg(),
                        BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                        status_buf.as_arg(),
                        m as u32,
                        lda as u32,
                        col_q as u32,
                        cb as u32,
                        ib,
                        reg_threads,
                        use_plane,
                        reg_warps,
                        two_rows,
                    );
                }
            } else {
                unsafe {
                    getf2_panel_kernel::launch_unchecked::<F>(
                        c,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(PANEL_THREADS as u32),
                        a_buf.as_arg(),
                        BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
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

            let trsm_rows = m - (col_q + cb);
            let trsm_blocks = if need_calu_trsm && trsm_rows > 0 {
                trsm_rows.div_ceil(CALU_CHUNK_H) as u32
            } else {
                0u32
            };
            let ptrs_blocks = if rem_p > 0 {
                rem_p.div_ceil(PTRS_COLS_PER_CTA) as u32
            } else {
                0u32
            };
            if trsm_blocks > 0 {
                let total_fused_blocks = trsm_blocks + ptrs_blocks;
                unsafe {
                    calu_trsm_and_laswp_kernel::launch_unchecked::<F>(
                        c,
                        CubeCount::Static(total_fused_blocks, 1, 1),
                        CubeDim::new_1d(CALU_CHUNK_H as u32),
                        a_buf.as_arg(),
                        BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                        m as u32,
                        lda as u32,
                        col_q as u32,
                        cb as u32,
                        rem_p as u32,
                        trsm_blocks,
                        ib,
                    );
                }
            } else if ptrs_blocks > 0 {
                unsafe {
                    panel_laswp_trsm_kernel::launch_unchecked::<F>(
                        c,
                        CubeCount::Static(ptrs_blocks, 1, 1),
                        CubeDim::new_1d(PTRS_COLS_PER_CTA as u32),
                        a_buf.as_arg(),
                        BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                        lda as u32,
                        col_q as u32,
                        cb as u32,
                        rem_p as u32,
                        ib,
                    );
                }
            }

            if rem_p > 0 {
                let rem_rows_p = m - (col_q + cb);
                if rem_rows_p > 0 {
                    gemm_submatrix(
                        c,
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
            let (cc, cd) = laswp_launch_config(jb);
            unsafe {
                laswp_left_deferred_kernel::launch_unchecked::<F>(
                    c,
                    cc,
                    cd,
                    a_buf.as_arg(),
                    BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                    lda as u32,
                    j0 as u32,
                    jb as u32,
                    ib as u32,
                );
            }
        }
    };

    let update_cols = |c: &Client, j0: usize, jb: usize, col_start: usize, ncols: usize| {
        let (cc, cd) = laswp_launch_config(ncols);
        unsafe {
            laswp_cols_kernel::launch_unchecked::<F>(
                c,
                cc,
                cd,
                a_buf.as_arg(),
                BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                lda as u32,
                col_start as u32,
                ncols as u32,
                j0 as u32,
                (j0 + jb) as u32,
                false,
            );
        }

        let a11_off = j0 + j0 * lda;
        let a12_off = j0 + col_start * lda;
        trsm_submatrix(
            c,
            Side::Left,
            Uplo::Lower,
            Transpose::NoTrans,
            Diag::Unit,
            jb,
            ncols,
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
            let a22_off = (j0 + jb) + col_start * lda;
            if let Some(prec) = active_lowp {
                gemm_submatrix_lowp(
                    c,
                    prec,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    rem_rows,
                    ncols,
                    jb,
                    -1.0f32,
                    a_buf,
                    a21_off,
                    lda,
                    a_buf,
                    a12_off,
                    lda,
                    1.0f32,
                    a_buf,
                    a22_off,
                    lda,
                );
            } else {
                gemm_submatrix(
                    c,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    rem_rows,
                    ncols,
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
    };

    if streams.is_multi_stream() {
        // 2-stream lookahead: overlap panel j1 (low-SM-count, latency-bound on `panel_client`)
        // with trailing BLAS-3 update of columns `[j1 + next_jb, n)` on `trail_client`.
        streams.wait_worker_on_primary(0);
        factor_panel(panel_client, 0, k_min.min(nb));

        let mut j0 = 0usize;
        while j0 < k_min {
            let jb = (k_min - j0).min(nb);
            let j1 = j0 + jb;
            let right_cols = n - j1;
            if right_cols == 0 {
                break;
            }
            let next_jb = k_min.saturating_sub(j1).min(nb);
            let rest_cols = right_cols.saturating_sub(next_jb);
            if next_jb > 0 && rest_cols > 0 {
                streams.wait_primary_on_worker(0);
                if j0 > 0 {
                    streams.wait_worker_on_primary(0);
                }
                // Enqueue the narrow next-panel update + panel factorization FIRST so its
                // low-SM-count CTAs grab SMs ahead of the saturating trailing GEMM.
                update_cols(panel_client, j0, jb, j1, next_jb);
                factor_panel(panel_client, j1, next_jb);
                // Concurrently update the disjoint remaining columns `[j1 + next_jb, n)`.
                update_cols(trail_client, j0, jb, j1 + next_jb, rest_cols);
            } else {
                streams.wait_primary_on_worker(0);
                update_cols(trail_client, j0, jb, j1, right_cols);
                if next_jb > 0 {
                    streams.wait_worker_on_primary(0);
                    factor_panel(panel_client, j1, next_jb);
                }
            }
            j0 = j1;
        }
        streams.join_all();
    } else {
        let mut j0 = 0usize;
        while j0 < k_min {
            let rem_m = m - j0;
            let rem_n = n - j0;
            // Terminate bottom-right corner in 1–2 SMEM launches when it fits inside a macro-panel.
            if rem_m <= nb && rem_n <= nb {
                if can_smem_64x64 && rem_m <= 64 && rem_n <= 64 {
                    unsafe {
                        getrf_small_smem_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(1, 1, 1),
                            CubeDim::new_2d(32, 8),
                            a_buf.as_arg(),
                            BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                            status_buf.as_arg(),
                            rem_m as u32,
                            rem_n as u32,
                            lda as u32,
                            j0 as u32,
                            64usize,
                            64usize,
                        );
                    }
                    break;
                } else if can_smem_96x96 && rem_m <= 96 && rem_n <= 96 {
                    unsafe {
                        getrf_small_smem_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(1, 1, 1),
                            CubeDim::new_2d(32, 8),
                            a_buf.as_arg(),
                            BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                            status_buf.as_arg(),
                            rem_m as u32,
                            rem_n as u32,
                            lda as u32,
                            j0 as u32,
                            96usize,
                            96usize,
                        );
                    }
                    break;
                } else if can_smem_128x64
                    && can_smem_64x64
                    && rem_m <= 128
                    && rem_n <= 128
                    && k_min - j0 > 64
                {
                    unsafe {
                        getrf_small_smem_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(1, 1, 1),
                            CubeDim::new_2d(32, 8),
                            a_buf.as_arg(),
                            BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                            status_buf.as_arg(),
                            rem_m as u32,
                            64u32,
                            lda as u32,
                            j0 as u32,
                            128usize,
                            64usize,
                        );
                    }
                    update_cols(client, j0, 64, j0 + 64, rem_n - 64);
                    unsafe {
                        getrf_small_smem_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(1, 1, 1),
                            CubeDim::new_2d(32, 8),
                            a_buf.as_arg(),
                            BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                            status_buf.as_arg(),
                            (rem_m - 64) as u32,
                            (rem_n - 64) as u32,
                            lda as u32,
                            (j0 + 64) as u32,
                            64usize,
                            64usize,
                        );
                    }
                    let (cc, cd) = laswp_launch_config(64);
                    unsafe {
                        laswp_cols_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            cd,
                            a_buf.as_arg(),
                            BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                            lda as u32,
                            j0 as u32,
                            64u32,
                            (j0 + 64) as u32,
                            k_min as u32,
                            false,
                        );
                    }
                    break;
                }
            }
            let jb = (k_min - j0).min(nb);
            factor_panel(client, j0, jb);
            let right_cols = n - (j0 + jb);
            if right_cols > 0 {
                update_cols(client, j0, jb, j0 + jb, right_cols);
            }
            j0 += jb;
        }
    }

    // 3. Apply all deferred cross-macro-panel left-column row interchanges in a single pass.
    if k_min > nb {
        let (cc, cd) = laswp_launch_config(k_min);
        unsafe {
            laswp_left_deferred_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a_buf.as_arg(),
                BufferArg::from_raw_parts(ipiv.handle().clone(), k_min),
                lda as u32,
                0u32,
                k_min as u32,
                nb as u32,
            );
        }
    }

    Ok((ipiv, status))
}

/// Blocked dense LU factorization with partial pivoting (`P A = L U`, LAPACK `GETRF`),
/// synchronizing to check for singularity on the host.
///
/// Calls [`getrf_device_status`] and immediately validates the returned [`LuStatus`] via
/// [`LuStatus::check`], returning [`LibreSparseError::SingularMatrix`] if any diagonal entry
/// of `U` is exactly zero. Overwrites `a` in place with packed unit-lower `L` and upper `U`.
///
/// # Parameters
/// - `client`: CubeCL compute client used to run the factorization and read back status.
/// - `a`: Column-major `m × n` [`DenseMatrix`] overwritten in place with `L` (strictly below
///   diagonal) and `U` (on and above diagonal).
///
/// # Returns
/// A GPU-resident [`LuPivots`] handle storing `min(m, n)` 0-based row interchanges.
///
/// # Errors
/// - [`LibreSparseError::SingularMatrix`] with the 1-based index of the first zero diagonal
///   pivot of `U` if `a` is singular.
/// - [`LibreSparseError::DeviceError`] if reading the device status fails.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §3.4. Johns
///   Hopkins University Press.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `xGETRF`. SIAM.
pub fn getrf<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &mut DenseMatrix<F>,
) -> Result<LuPivots> {
    crate::context::require_float_support::<F>(client, "getrf")?;
    let (ipiv, status) = getrf_device_status(client, a)?;
    status.check(client)?;
    Ok(ipiv)
}

/// Solve `op(A) X = B` in place for multiple column-major right-hand sides `b` given LU
/// factors `(lu, ipiv)` produced by [`getrf`] (LAPACK `GETRS`).
///
/// # Algorithm
/// - [`Transpose::NoTrans`] (`A X = B`, i.e., `L U X = P B`): applies forward row permutations
///   `B ← P B` via `laswp`, solves unit-lower `L Y = P B` via BLAS-3 `TRSM`, and solves upper
///   `U X = Y` via BLAS-3 `TRSM`.
/// - [`Transpose::Trans`] (`Aᵀ X = B`, i.e., `Pᵀ Uᵀ Lᵀ X = B`): solves `Uᵀ Y = B` via `TRSM`,
///   solves unit-lower-transposed `Lᵀ Z = Y` via `TRSM`, and applies inverse row permutations
///   `X ← Pᵀ Z` via reverse `laswp`.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the permutation and solve kernels are enqueued.
/// - `trans`: [`Transpose::NoTrans`] to solve `A X = B`, or [`Transpose::Trans`] to solve
///   `Aᵀ X = B`.
/// - `lu`: Square `n × n` column-major [`DenseMatrix`] containing packed `L` and `U` from
///   [`getrf`].
/// - `ipiv`: Device-resident [`LuPivots`] of length `n` from [`getrf`].
/// - `b`: Column-major `n × nrhs` [`DenseMatrix`] holding `B` on entry and overwritten in
///   place with `X` on exit.
///
/// # Returns
/// `Ok(())` once all permutation and triangular solve kernels are enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `lu` is not square, `ipiv.len() != lu.nrows()`,
///   or `b.nrows() != lu.nrows()`.
///
/// # References
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `xGETRS`. SIAM.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §3.4.
pub fn getrs<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans: Transpose,
    lu: &DenseMatrix<F>,
    ipiv: &LuPivots,
    b: &mut DenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "getrs")?;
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
    let (cc, cd) = laswp_launch_config(nrhs);

    match trans {
        Transpose::NoTrans => {
            unsafe {
                laswp_cols_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    b.raw_buf().as_arg(),
                    BufferArg::from_raw_parts(ipiv.handle().clone(), n),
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
                laswp_cols_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    b.raw_buf().as_arg(),
                    BufferArg::from_raw_parts(ipiv.handle().clone(), n),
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

/// Solve `op(A) x = b` in place for a single right-hand side vector `x` given `(lu, ipiv)`
/// produced by [`getrf`].
///
/// Applies the device-resident row permutation `P` (or `Pᵀ`) and two blocked BLAS-2
/// triangular solves ([`trsv`]) with unit-lower `L` and upper `U`.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the permutation and triangular solves are
///   enqueued.
/// - `trans`: [`Transpose::NoTrans`] to solve `A x = b`, or [`Transpose::Trans`] to solve
///   `Aᵀ x = b`.
/// - `lu`: Square `n × n` column-major [`DenseMatrix`] holding packed `L` and `U` from
///   [`getrf`].
/// - `ipiv`: Device-resident [`LuPivots`] of length `n` from [`getrf`].
/// - `x`: Length-`n` [`DeviceVec`] containing `b` on entry and overwritten in place with `x`.
///
/// # Returns
/// `Ok(())` once the permutation and triangular solves are enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `lu` is not square, `ipiv.len() != lu.nrows()`,
///   or `x.len() != lu.nrows()`.
///
/// # References
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `xGETRS`. SIAM.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §3.4.
pub fn getrs_vec<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans: Transpose,
    lu: &DenseMatrix<F>,
    ipiv: &LuPivots,
    x: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "getrs_vec")?;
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
                laswp_vec_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(1),
                    x.as_array_arg(),
                    BufferArg::from_raw_parts(ipiv.handle().clone(), n),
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
            trsv(client, Uplo::Upper, Transpose::Trans, Diag::NonUnit, lu, x)?;
            trsv(client, Uplo::Lower, Transpose::Trans, Diag::Unit, lu, x)?;
            unsafe {
                laswp_vec_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(1),
                    x.as_array_arg(),
                    BufferArg::from_raw_parts(ipiv.handle().clone(), n),
                    n as u32,
                    true,
                );
            }
        }
    }
    Ok(())
}

/// One-shot convenience solver for a general square linear system `A x = b` via LU
/// factorization with partial pivoting (LAPACK `GESV` for a single RHS).
///
/// Factorizes `a` in place via [`getrf`] and immediately solves for `x` in place via
/// [`getrs_vec`]. For solving multiple right-hand sides sequentially against the same matrix,
/// prefer [`DenseLu`] or call [`getrf`] once followed by repeated [`getrs_vec`] calls.
///
/// # Parameters
/// - `client`: CubeCL compute client used for factorization and solve.
/// - `a`: Square `n × n` column-major [`DenseMatrix`] overwritten in place with packed `L / U`.
/// - `x`: Length-`n` [`DeviceVec`] containing `b` on entry and overwritten in place with `x`.
///
/// # Returns
/// `Ok(())` once the solution has been computed in `x`.
///
/// # Errors
/// - [`LibreSparseError::SingularMatrix`] if `a` is singular.
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `x.len() != a.nrows()`.
/// - [`LibreSparseError::DeviceError`] if reading the factorization status fails.
///
/// # References
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `xGESV`. SIAM.
pub fn lu_solve<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &mut DenseMatrix<F>,
    x: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "lu_solve")?;
    let ipiv = getrf(client, a)?;
    getrs_vec(client, Transpose::NoTrans, a, &ipiv, x)
}

/// One-shot convenience solver for a general square multi-RHS linear system `A X = B` via LU
/// factorization with partial pivoting (LAPACK `GESV`).
///
/// Factorizes `a` in place via [`getrf`] and solves `A X = B` in place via [`getrs`].
///
/// # Parameters
/// - `client`: CubeCL compute client used for factorization and solve.
/// - `a`: Square `n × n` column-major [`DenseMatrix`] overwritten in place with packed `L / U`.
/// - `b`: Column-major `n × nrhs` [`DenseMatrix`] containing `B` on entry and overwritten in
///   place with `X` on exit.
///
/// # Returns
/// `Ok(())` once the solution has been computed in `b`.
///
/// # Errors
/// - [`LibreSparseError::SingularMatrix`] if `a` is singular.
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `b.nrows() != a.nrows()`.
/// - [`LibreSparseError::DeviceError`] if reading the factorization status fails.
///
/// # References
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `xGESV`. SIAM.
pub fn lu_solve_mat<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &mut DenseMatrix<F>,
    b: &mut DenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "lu_solve_mat")?;
    let ipiv = getrf(client, a)?;
    getrs(client, Transpose::NoTrans, a, &ipiv, b)
}

/// Reusable stateful dense LU direct solver (`P A = L U` with partial pivoting) implementing
/// [`DirectSolver`](crate::DirectSolver).
///
/// Designed for repeated solves (including adjoint/transpose solves `Aᵀ x = b`) against a
/// general nonsymmetric square matrix and repeated refactorizations of same-sized matrices
/// (e.g., implicit ODE/DAE time-stepping, nonlinear Newton-Raphson iterations, and dense
/// Schur-complement solves). Unlike the low-level in-place [`getrf`]/[`getrs`] routines,
/// `DenseLu` owns and reuses its GPU factor buffer across same-dimension
/// [`factorize`](DenseLu::factorize) calls, preserves right-hand side buffers via out-of-place
/// solves, and prevents use of invalid factors via [`LibreSparseError::NotFactorized`].
pub struct DenseLu<F: Float> {
    dim: usize,
    factor: Option<DenseMatrix<F>>,
    pivots: Option<LuPivots>,
    factorized: bool,
}

impl<F: Float> Default for DenseLu<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: Float> DenseLu<F> {
    /// Create an empty, unfactorized dense LU solver handle.
    ///
    /// # Returns
    /// An unfactorized [`DenseLu`] with `dim() == 0`.
    pub fn new() -> Self {
        Self {
            dim: 0,
            factor: None,
            pivots: None,
            factorized: false,
        }
    }

    /// Return the dimension `n` of the most recently factorized `n × n` matrix (`0` if never
    /// factorized).
    ///
    /// # Returns
    /// Matrix order `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Return `true` if valid LU factors and pivots are currently stored and ready for solves.
    ///
    /// # Returns
    /// `true` after a successful factorization, `false` initially or after a failed
    /// factorization.
    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.factorized
    }

    /// Borrow the packed column-major `L / U` factor matrix if a valid factorization is stored.
    ///
    /// # Returns
    /// `Some(&DenseMatrix)` when [`is_factorized`](DenseLu::is_factorized) is `true`, or
    /// `None` otherwise.
    #[inline]
    pub fn factor(&self) -> Option<&DenseMatrix<F>> {
        if self.factorized {
            self.factor.as_ref()
        } else {
            None
        }
    }

    /// Borrow the device-resident partial-pivoting row interchange array if a valid
    /// factorization is stored.
    ///
    /// # Returns
    /// `Some(&LuPivots)` when [`is_factorized`](DenseLu::is_factorized) is `true`, or `None`
    /// otherwise.
    #[inline]
    pub fn pivots(&self) -> Option<&LuPivots> {
        if self.factorized {
            self.pivots.as_ref()
        } else {
            None
        }
    }
}

impl<F: Float + CubeElement + num_traits::Float> DenseLu<F> {
    /// Convenience constructor that clones `a` on the device and immediately computes its LU
    /// factorization with partial pivoting (`P A = L U`).
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used for cloning and factorization.
    /// - `a`: Square `n × n` column-major [`DenseMatrix`] (left unmodified).
    ///
    /// # Returns
    /// A factorized [`DenseLu`] ready for solves.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::SingularMatrix`] if `a` is singular.
    /// - [`LibreSparseError::DeviceError`] if reading the factorization status fails.
    ///
    /// # References
    /// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §3.4.
    pub fn factorize_new(client: &Client, a: &DenseMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "factorize_new")?;
        let mut solver = Self::new();
        solver.factorize(client, a)?;
        Ok(solver)
    }

    /// Copy `a` into internal device storage (reusing the existing GPU allocation when the
    /// dimension matches) and compute its partial-pivoting LU factorization via [`getrf`].
    ///
    /// If `a` is singular, `self.is_factorized()` is reset to `false` and
    /// [`LibreSparseError::SingularMatrix`] is returned.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used for device copies and factorization.
    /// - `a`: Square `n × n` column-major [`DenseMatrix`] (left unmodified).
    ///
    /// # Returns
    /// `Ok(())` once the factorization succeeds.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::SingularMatrix`] if `a` is singular.
    /// - [`LibreSparseError::DeviceError`] if reading the factorization status fails.
    ///
    /// # References
    /// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §3.4.
    pub fn factorize(&mut self, client: &Client, a: &DenseMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseLu::factorize (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let n = a.nrows();
        self.factorized = false;
        self.pivots = None;
        self.dim = n;

        let reuse = self
            .factor
            .as_ref()
            .is_some_and(|f| f.nrows() == n && f.ncols() == n);
        if reuse {
            let f = self.factor.as_mut().expect("checked reuse");
            f.as_view_mut().copy_from(client, a.as_view())?;
        } else {
            self.factor = Some(a.clone_device(client));
        }

        let f = self.factor.as_mut().expect("factor initialized");
        let ipiv = getrf(client, f)?;
        self.pivots = Some(ipiv);
        self.factorized = true;
        Ok(())
    }

    /// Factorize `a` in place without an extra device copy, taking ownership of its GPU buffer.
    ///
    /// Overwrites `a` with packed `L / U` via [`getrf`] and stores it inside `self`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used for factorization.
    /// - `a`: Owned square `n × n` column-major [`DenseMatrix`] consumed and factored in place.
    ///
    /// # Returns
    /// `Ok(())` once the factorization succeeds.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::SingularMatrix`] if `a` is singular.
    /// - [`LibreSparseError::DeviceError`] if reading the factorization status fails.
    ///
    /// # References
    /// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §3.4.
    pub fn factorize_in_place(&mut self, client: &Client, mut a: DenseMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize_in_place")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseLu::factorize_in_place (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        self.factorized = false;
        self.pivots = None;
        self.dim = a.nrows();
        let ipiv = getrf(client, &mut a)?;
        self.factor = Some(a);
        self.pivots = Some(ipiv);
        self.factorized = true;
        Ok(())
    }

    /// Solve `op(A) x = b` out of place for a single right-hand side vector, writing the
    /// solution into `x` (leaving `b` unmodified).
    ///
    /// Copies `b` into `x` on the device and delegates to [`getrs_vec`].
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client on which the copy, permutation, and solves are
    ///   enqueued.
    /// - `trans`: [`Transpose::NoTrans`] to solve `A x = b`, or [`Transpose::Trans`] to solve
    ///   `Aᵀ x = b`.
    /// - `b`: Right-hand side [`DeviceVec`] of length `self.dim()`.
    /// - `x`: Output [`DeviceVec`] of length `self.dim()`, overwritten with `op(A)⁻¹ b`.
    ///
    /// # Returns
    /// `Ok(())` once the solve kernels are enqueued.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if no valid factorization is currently stored.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != self.dim()` or
    ///   `x.len() != self.dim()`.
    ///
    /// # References
    /// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
    ///   `xGETRS`. SIAM.
    pub fn solve_op(
        &mut self,
        client: &Client,
        trans: Transpose,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_op")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("DenseLu"));
        }
        let factor = self
            .factor
            .as_ref()
            .ok_or(LibreSparseError::NotFactorized("DenseLu"))?;
        let ipiv = self
            .pivots
            .as_ref()
            .ok_or(LibreSparseError::NotFactorized("DenseLu"))?;
        let n = self.dim;
        if b.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseLu::solve (vector b)",
                expected: n,
                actual: b.len(),
            });
        }
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseLu::solve (vector x)",
                expected: n,
                actual: x.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        x.copy_from(client, b)?;
        getrs_vec(client, trans, factor, ipiv, x)
    }

    /// Solve `A x = b` out of place for a single right-hand side vector, writing the solution
    /// into `x` (leaving `b` unmodified).
    ///
    /// Shorthand for `self.solve_op(client, Transpose::NoTrans, b, x)`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client on which the solve kernels are enqueued.
    /// - `b`: Right-hand side [`DeviceVec`] of length `self.dim()`.
    /// - `x`: Output [`DeviceVec`] of length `self.dim()`, overwritten with `A⁻¹ b`.
    ///
    /// # Returns
    /// `Ok(())` once the solve kernels are enqueued.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if no valid factorization is currently stored.
    /// - [`LibreSparseError::DimensionMismatch`] if `b` or `x` has length `!= self.dim()`.
    ///
    /// # References
    /// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
    ///   `xGETRS`. SIAM.
    pub fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        self.solve_op(client, Transpose::NoTrans, b, x)
    }

    /// Solve `op(A) X = B` out of place for multiple column-major right-hand sides `b`, writing
    /// `X` into `x` (leaving `b` unmodified).
    ///
    /// Copies `b` into `x` on the device and delegates to [`getrs`].
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client on which the copy, permutation, and solves are
    ///   enqueued.
    /// - `trans`: [`Transpose::NoTrans`] to solve `A X = B`, or [`Transpose::Trans`] to solve
    ///   `Aᵀ X = B`.
    /// - `b`: Column-major `n × nrhs` right-hand side [`DenseMatrix`].
    /// - `x`: Column-major `n × nrhs` output [`DenseMatrix`], overwritten with `op(A)⁻¹ B`.
    ///
    /// # Returns
    /// `Ok(())` once the solve kernels are enqueued.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if no valid factorization is currently stored.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != self.dim()`,
    ///   `x.nrows() != self.dim()`, or `b.ncols() != x.ncols()`.
    ///
    /// # References
    /// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
    ///   `xGETRS`. SIAM.
    pub fn solve_mat_op(
        &mut self,
        client: &Client,
        trans: Transpose,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat_op")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("DenseLu"));
        }
        let factor = self
            .factor
            .as_ref()
            .ok_or(LibreSparseError::NotFactorized("DenseLu"))?;
        let ipiv = self
            .pivots
            .as_ref()
            .ok_or(LibreSparseError::NotFactorized("DenseLu"))?;
        let n = self.dim;
        if b.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseLu::solve_mat (B rows)",
                expected: n,
                actual: b.nrows(),
            });
        }
        if x.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseLu::solve_mat (X rows)",
                expected: n,
                actual: x.nrows(),
            });
        }
        if b.ncols() != x.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseLu::solve_mat (RHS count)",
                expected: b.ncols(),
                actual: x.ncols(),
            });
        }
        if n == 0 || b.ncols() == 0 {
            return Ok(());
        }
        x.as_view_mut().copy_from(client, b.as_view())?;
        getrs(client, trans, factor, ipiv, x)
    }

    /// Solve `A X = B` out of place for multiple column-major right-hand sides `b`, writing `X`
    /// into `x` (leaving `b` unmodified).
    ///
    /// Shorthand for `self.solve_mat_op(client, Transpose::NoTrans, b, x)`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client on which the solve kernels are enqueued.
    /// - `b`: Column-major `n × nrhs` right-hand side [`DenseMatrix`].
    /// - `x`: Column-major `n × nrhs` output [`DenseMatrix`], overwritten with `A⁻¹ B`.
    ///
    /// # Returns
    /// `Ok(())` once the solve kernels are enqueued.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotFactorized`] if no valid factorization is currently stored.
    /// - [`LibreSparseError::DimensionMismatch`] if `b` and `x` dimensions are incompatible
    ///   with `self.dim()`.
    ///
    /// # References
    /// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
    ///   `xGETRS`. SIAM.
    pub fn solve_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        self.solve_mat_op(client, Transpose::NoTrans, b, x)
    }
}

impl<F: Float + CubeElement + num_traits::Float> crate::traits::DirectSolver<F> for DenseLu<F> {
    #[inline]
    fn dim(&self) -> usize {
        self.dim()
    }

    #[inline]
    fn is_factorized(&self) -> bool {
        self.is_factorized()
    }

    fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        DenseLu::solve(self, client, b, x)
    }

    fn solve_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        DenseLu::solve_mat(self, client, b, x)
    }
}
