//! Blocked dense Cholesky factorization ([`potrf`], [`potrf_uplo`], [`potrf_device_status`],
//! [`potrf_uplo_device_status`]), triangular solves ([`potrs`], [`potrs_vec`], [`potrs_uplo`],
//! [`potrs_vec_uplo`]), and the stateful [`DenseCholesky`] direct solver.
//!
//! Computes `A = L Lᵀ` ([`Uplo::Lower`]) or `A = Uᵀ U` ([`Uplo::Upper`]) in place on the
//! active triangle of a column-major symmetric positive definite (SPD) [`DenseMatrix`] while
//! leaving the opposite strict triangle untouched.
//!
//! # Algorithm
//! Uses a blocked right-looking Cholesky factorization:
//! - Small matrices (`n ≤ 64`) factor entirely inside shared memory in a single CTA using
//!   register-resident 32×32 warp-shuffle kernels (or a portable 8-warp shared-memory kernel on
//!   WebGPU/WGSL).
//! - Larger matrices iterate over macro-panels, factoring each diagonal block in a single CTA,
//!   updating the sub-diagonal/super-diagonal panel via blocked `TRSM`, and updating the
//!   trailing Schur complement via compact triangular `SYRK` (`A₂₂ ← A₂₂ - L₂₁ L₂₁ᵀ`).
//! - Positive-definiteness failures are recorded directly on the device in a LAPACK/cuSOLVER
//!   `info`-compatible [`CholeskyStatus`] buffer, enabling asynchronous pipelines without
//!   mid-factorization host synchronization.
//!
//! # High-Level vs Low-Level API
//! - Use [`DenseCholesky`] for reusable factorization handles that own/reuse GPU buffers and
//!   implement [`DirectSolver`](crate::DirectSolver).
//! - Use [`potrf`]/[`potrf_uplo`] and [`potrs`]/[`potrs_vec`] for in-place LAPACK-style
//!   control, or [`potrf_device_status`]/[`potrf_uplo_device_status`] when deferring status
//!   checks to avoid GPU-host stalls.
//!
//! # References
//! - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §4.2. Johns
//!   Hopkins University Press.
//! - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
//!   `xPOTRF` / `xPOTRS`. SIAM.

use core::marker::PhantomData;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::plane_reduce_params;
use crate::blas2::trsv;
use crate::blas3::{gemm_submatrix, gemm_submatrix_tri_a, syrk_submatrix, trsm_submatrix};
use crate::dense::{DenseMatrix, RawBuf, copy_submatrix_2d};
use crate::descriptors::{Diag, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::tensor_core::{LowPrecision, gemm_submatrix_lowp, syrk_submatrix_lowp};
use crate::types::DeviceVec;

/// Sub-panel tile size inside the single-CTA Cholesky kernel (`32 * 33 * 8 = 8.4 KB` in `f64`).
pub(crate) const POTRF_BLOCK_SIZE: usize = 32;
pub(crate) const POTRF_SMEM_STRIDE: usize = POTRF_BLOCK_SIZE + 1;
const POTRF_SYRK_HALF: usize = 16 * POTRF_SMEM_STRIDE; // 528 elements (32 x 16 padded)

/// Outer macro-panel sizes for multi-SM blocked `potrf_submatrix`.
const POTRF_MACRO_F32: usize = 64;
const POTRF_SINGLE_CTA_MAX_F32: usize = 64;
const POTRF_MACRO_F64: usize = 64;
const POTRF_SINGLE_CTA_MAX_F64: usize = 64;

/// Device-resident LAPACK/cuSOLVER-style status buffer returned by [`potrf_device_status`] and
/// [`potrf_uplo_device_status`].
///
/// Used for zero-sync GPU failure reporting in batched, asynchronous, or mixed-precision
/// pipelines: the factorization kernels write the status directly to GPU memory without
/// stalling the host, and callers inspect it later via [`CholeskyStatus::read_info`] or
/// [`CholeskyStatus::check`].
///
/// Contains a single `i32` (`info`):
/// - `0`: factorization succeeded (`A` is symmetric positive definite).
/// - `k > 0`: the leading principal minor of order `k` (1-based) is not positive definite
///   (a non-positive or `NaN` diagonal pivot was encountered at 0-based index `k - 1`).
pub struct CholeskyStatus {
    handle: Handle,
    _marker: PhantomData<()>,
}

impl CholeskyStatus {
    /// Allocate a zero-initialized (`info = 0`) device status buffer.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to allocate and initialize the `1 × i32` GPU
    ///   buffer.
    ///
    /// # Returns
    /// A [`CholeskyStatus`] handle initialized to `0` (success).
    pub fn zero(client: &Client) -> Self {
        let handle = client.create_from_slice(i32::as_bytes(&[0i32]));
        Self {
            handle,
            _marker: PhantomData,
        }
    }

    /// Wrap an existing device status handle (`1 x i32`).
    #[inline]
    pub(crate) fn from_handle(handle: Handle) -> Self {
        Self {
            handle,
            _marker: PhantomData,
        }
    }

    /// Underlying CubeCL buffer handle (`1 x i32`).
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
    /// `0` if the matrix was symmetric positive definite, or a 1-based pivot index `k > 0`
    /// indicating the first non-positive leading minor.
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
            .ok_or_else(|| LibreSparseError::DeviceError("short CholeskyStatus read".to_string()))
    }

    /// Synchronize, read the device status, and map any non-zero `info` to
    /// [`LibreSparseError::NotPositiveDefinite`].
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to read the status word from the device.
    ///
    /// # Returns
    /// `Ok(())` when `info == 0`.
    ///
    /// # Errors
    /// - [`LibreSparseError::NotPositiveDefinite`] with `pivot = info as usize` (1-based) if
    ///   the matrix failed positive definiteness.
    /// - [`LibreSparseError::DeviceError`] if reading from the device fails.
    pub fn check(&self, client: &Client) -> Result<()> {
        let info = self.read_info(client)?;
        if info == 0 {
            Ok(())
        } else {
            Err(LibreSparseError::NotPositiveDefinite {
                pivot: info as usize,
            })
        }
    }
}

/// Single-CTA (`32 x 8 = 256` threads) blocked right-looking lower-triangular Cholesky
/// factorization ($A = L L^T$) for an arbitrary column-major submatrix `(a, a_off, lda)` of size
/// `n x n`.
///
/// When `use_tile64` is enabled (`<= 8.4 KB` `f32` / `<= 16.9 KB` `f64`), uses 32-row coalesced
/// TRSM strips and `64x64` (`4x4` register tile) trailing SYRK; otherwise uses 16-row TRSM and
/// `32x32` SYRK (`<= 12.7 KB` `f64`). Portable across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
pub(crate) fn potrf_cta_impl<F: Float>(
    a: &mut [F],
    info: &mut [i32],
    info_off: usize,
    a_off: usize,
    global_col_base: usize,
    n: usize,
    lda: usize,
    #[comptime] use_plane: bool,
    #[comptime] is_f32: bool,
    #[comptime] use_tile64: bool,
    #[comptime] need_storage_sync: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * POTRF_BLOCK_SIZE + lane;

    let mut s_flag = Shared::<[i32]>::new_slice(1usize);
    if tid == 0 {
        s_flag[0] = info[info_off];
    }
    sync_cube();
    if s_flag[0] != 0 {
        terminate!();
    }

    let smem_len = if comptime!(use_tile64) {
        64 * POTRF_SMEM_STRIDE // 2112 elems (reused as 32x33+32x33 TRSM & 2x16x65 SYRK64)
    } else {
        48 * POTRF_SMEM_STRIDE // 1584 elems (32x33 + 16x33)
    };
    let mut s = Shared::<[F]>::new_slice(smem_len);
    let sb_base = POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE; // 1056
    let syrk64_stride = 65usize;
    let syrk64_half = 16usize * syrk64_stride; // 1040 (2 * 1040 = 2080 <= 2112)

    let r_load = tid & 15;
    let c_load = tid >> 4; // 0..16
    let tx = tid & 15;
    let ty = tid >> 4;
    let load_r = tid & 31;
    let load_r1 = load_r + 32;
    let load_k0 = tid >> 5; // 0..8
    let load_k1 = load_k0 + 8;
    let zero = F::new(0.0_f32);

    let mut j0 = 0usize;
    while j0 < n {
        let rem_all = n - j0;
        let mut jb = rem_all;
        if jb > POTRF_BLOCK_SIZE {
            jb = POTRF_BLOCK_SIZE;
        }

        // 1. Load lower triangle of jb x jb diagonal block into s[col * 33 + row].
        if lane < jb {
            let mut c = warp;
            while c < jb {
                if lane >= c {
                    s[c * POTRF_SMEM_STRIDE + lane] = a[a_off + (j0 + lane) + (j0 + c) * lda];
                }
                c += 8;
            }
        }
        sync_cube();

        if comptime!(use_plane) {
            if comptime!(is_f32) {
                // Single-warp register-resident 32x32 Cholesky: 0 inner barriers, 0 inner SMEM traffic.
                if warp == 0 {
                    potrf_32_warp0_lower_reg(
                        &mut s,
                        0usize,
                        info,
                        info_off,
                        &mut s_flag,
                        global_col_base + j0,
                        jb,
                        is_f32,
                    );
                }
                sync_cube();
            } else {
                // 8-warp folded-triangle 32x32 Cholesky: saturates all SM FP64 schedulers with
                // zero upper-triangle waste and zero register spills.
                potrf_32_cta_folded(
                    &mut s,
                    0usize,
                    info,
                    info_off,
                    &mut s_flag,
                    global_col_base + j0,
                    jb,
                );
            }
            if s_flag[0] != 0 {
                break;
            }

            // Write factored L_11 back to global memory and place pre-computed 1/L[c,c] on diagonal.
            if lane < jb {
                let mut c = warp;
                while c < jb {
                    if lane >= c {
                        let val = s[c * POTRF_SMEM_STRIDE + lane];
                        a[a_off + (j0 + lane) + (j0 + c) * lda] = val;
                        if lane == c {
                            s[c * POTRF_SMEM_STRIDE + c] =
                                s[c * POTRF_SMEM_STRIDE + POTRF_BLOCK_SIZE];
                        }
                    }
                    c += 8;
                }
            }
            sync_cube();
        } else {
            // 8-warp 1-barrier/col shared-memory Cholesky (optimal for f64 FP64 pipe and WGSL).
            potrf_32_cta_lower_in_smem(
                &mut s,
                0usize,
                a,
                a_off + j0 + j0 * lda,
                lda,
                info,
                info_off,
                &mut s_flag,
                global_col_base + j0,
                jb,
                true,
                8usize,
                use_plane,
            );
            if s_flag[0] != 0 {
                break;
            }
        }

        let rem = n - (j0 + jb);
        if rem > 0 {
            // 2. Solve L_21 <- A_21 * L_11^{-T} while L_11 stays hot in SMEM `s[0..1056]`.
            if comptime!(use_tile64) {
                let mut r0 = j0 + jb;
                while r0 < n {
                    let rem_r = n - r0;
                    let mut nr = rem_r;
                    if nr > POTRF_BLOCK_SIZE {
                        nr = POTRF_BLOCK_SIZE;
                    }

                    if load_r < nr {
                        let g_row = r0 + load_r;
                        #[unroll]
                        for cs in 0..4usize {
                            let c = load_k0 + cs * 8;
                            if c < jb {
                                s[sb_base + load_r * POTRF_SMEM_STRIDE + c] =
                                    a[a_off + g_row + (j0 + c) * lda];
                            }
                        }
                    }
                    sync_cube();

                    if comptime!(use_plane) {
                        let rw0 = warp;
                        let rw1 = warp + 8;
                        let rw2 = warp + 16;
                        let rw3 = warp + 24;
                        let mut x0 = if rw0 < nr && lane < jb {
                            s[sb_base + rw0 * POTRF_SMEM_STRIDE + lane]
                        } else {
                            zero
                        };
                        let mut x1 = if rw1 < nr && lane < jb {
                            s[sb_base + rw1 * POTRF_SMEM_STRIDE + lane]
                        } else {
                            zero
                        };
                        let mut x2 = if rw2 < nr && lane < jb {
                            s[sb_base + rw2 * POTRF_SMEM_STRIDE + lane]
                        } else {
                            zero
                        };
                        let mut x3 = if rw3 < nr && lane < jb {
                            s[sb_base + rw3 * POTRF_SMEM_STRIDE + lane]
                        } else {
                            zero
                        };

                        let mut kk = 0usize;
                        while kk < jb {
                            if lane == kk {
                                let inv_d = s[kk * POTRF_SMEM_STRIDE + kk];
                                x0 *= inv_d;
                                x1 *= inv_d;
                                x2 *= inv_d;
                                x3 *= inv_d;
                            }
                            let k_u32 = kk as u32;
                            let xk0 = plane_shuffle(x0, k_u32);
                            let xk1 = plane_shuffle(x1, k_u32);
                            let xk2 = plane_shuffle(x2, k_u32);
                            let xk3 = plane_shuffle(x3, k_u32);
                            if lane > kk && lane < jb {
                                let l_ck = s[kk * POTRF_SMEM_STRIDE + lane];
                                x0 = fma(-l_ck, xk0, x0);
                                x1 = fma(-l_ck, xk1, x1);
                                x2 = fma(-l_ck, xk2, x2);
                                x3 = fma(-l_ck, xk3, x3);
                            }
                            kk += 1;
                        }

                        if lane < jb {
                            if rw0 < nr {
                                s[sb_base + rw0 * POTRF_SMEM_STRIDE + lane] = x0;
                            }
                            if rw1 < nr {
                                s[sb_base + rw1 * POTRF_SMEM_STRIDE + lane] = x1;
                            }
                            if rw2 < nr {
                                s[sb_base + rw2 * POTRF_SMEM_STRIDE + lane] = x2;
                            }
                            if rw3 < nr {
                                s[sb_base + rw3 * POTRF_SMEM_STRIDE + lane] = x3;
                            }
                        }
                    } else if tid < nr {
                        let row_base = sb_base + tid * POTRF_SMEM_STRIDE;
                        let mut col = 0usize;
                        while col < jb {
                            let mut sum = s[row_base + col];
                            let mut jj = 0usize;
                            while jj < col {
                                sum = fma(-s[row_base + jj], s[jj * POTRF_SMEM_STRIDE + col], sum);
                                jj += 1;
                            }
                            s[row_base + col] = sum * s[col * POTRF_SMEM_STRIDE + col];
                            col += 1;
                        }
                    }
                    sync_cube();

                    if load_r < nr {
                        let g_row = r0 + load_r;
                        #[unroll]
                        for cs in 0..4usize {
                            let c = load_k0 + cs * 8;
                            if c < jb {
                                a[a_off + g_row + (j0 + c) * lda] =
                                    s[sb_base + load_r * POTRF_SMEM_STRIDE + c];
                            }
                        }
                    }
                    sync_cube();

                    r0 += POTRF_BLOCK_SIZE;
                }
            } else {
                let mut r0 = j0 + jb;
                while r0 < n {
                    let rem_r = n - r0;
                    let mut nr = rem_r;
                    if nr > 16 {
                        nr = 16;
                    }

                    if r_load < nr {
                        let g_row = r0 + r_load;
                        if c_load < jb {
                            s[sb_base + r_load * POTRF_SMEM_STRIDE + c_load] =
                                a[a_off + g_row + (j0 + c_load) * lda];
                        }
                        if c_load + 16 < jb {
                            s[sb_base + r_load * POTRF_SMEM_STRIDE + (c_load + 16)] =
                                a[a_off + g_row + (j0 + c_load + 16) * lda];
                        }
                    }
                    sync_cube();

                    if comptime!(use_plane) {
                        let ra = warp;
                        let rb = warp + 8;
                        let mut xa = if ra < nr && lane < jb {
                            s[sb_base + ra * POTRF_SMEM_STRIDE + lane]
                        } else {
                            zero
                        };
                        let mut xb = if rb < nr && lane < jb {
                            s[sb_base + rb * POTRF_SMEM_STRIDE + lane]
                        } else {
                            zero
                        };

                        let mut kk = 0usize;
                        while kk < jb {
                            if lane == kk {
                                let inv_d = s[kk * POTRF_SMEM_STRIDE + kk];
                                xa *= inv_d;
                                xb *= inv_d;
                            }
                            let xka = plane_shuffle(xa, kk as u32);
                            let xkb = plane_shuffle(xb, kk as u32);
                            if lane > kk && lane < jb {
                                let l_ck = s[kk * POTRF_SMEM_STRIDE + lane];
                                xa = fma(-l_ck, xka, xa);
                                xb = fma(-l_ck, xkb, xb);
                            }
                            kk += 1;
                        }

                        if lane < jb {
                            if ra < nr {
                                s[sb_base + ra * POTRF_SMEM_STRIDE + lane] = xa;
                            }
                            if rb < nr {
                                s[sb_base + rb * POTRF_SMEM_STRIDE + lane] = xb;
                            }
                        }
                    } else if tid < nr {
                        let row_base = sb_base + tid * POTRF_SMEM_STRIDE;
                        let mut col = 0usize;
                        while col < jb {
                            let mut sum = s[row_base + col];
                            let mut jj = 0usize;
                            while jj < col {
                                sum = fma(-s[row_base + jj], s[jj * POTRF_SMEM_STRIDE + col], sum);
                                jj += 1;
                            }
                            s[row_base + col] = sum * s[col * POTRF_SMEM_STRIDE + col];
                            col += 1;
                        }
                    }
                    sync_cube();

                    if r_load < nr {
                        let g_row = r0 + r_load;
                        if c_load < jb {
                            a[a_off + g_row + (j0 + c_load) * lda] =
                                s[sb_base + r_load * POTRF_SMEM_STRIDE + c_load];
                        }
                        if c_load + 16 < jb {
                            a[a_off + g_row + (j0 + c_load + 16) * lda] =
                                s[sb_base + r_load * POTRF_SMEM_STRIDE + (c_load + 16)];
                        }
                    }
                    sync_cube();

                    r0 += 16;
                }
            }
            // Ensure all L_21 writes are visible in storage memory on backends where workgroup
            // barriers do not order CTA-local storage accesses (WGSL / Vulkan).
            if comptime!(need_storage_sync) {
                sync_storage();
            }

            // 3. Trailing rank-32 SYRK: A_22 <- A_22 - L_21 * L_21^T (lower triangle).
            // Note: rem > 0 implies jb == POTRF_BLOCK_SIZE == 32.
            if comptime!(use_tile64) {
                let num_tiles = rem.div_ceil(64usize);
                let mut bi = 0usize;
                while bi < num_tiles {
                    let row_base = j0 + jb + bi * 64usize;
                    let mut bj = 0usize;
                    while bj <= bi {
                        let col_base = j0 + jb + bj * 64usize;

                        let mut c00 = zero;
                        let mut c10 = zero;
                        let mut c20 = zero;
                        let mut c30 = zero;
                        let mut c01 = zero;
                        let mut c11 = zero;
                        let mut c21 = zero;
                        let mut c31 = zero;
                        let mut c02 = zero;
                        let mut c12 = zero;
                        let mut c22 = zero;
                        let mut c32 = zero;
                        let mut c03 = zero;
                        let mut c13 = zero;
                        let mut c23 = zero;
                        let mut c33 = zero;

                        let mut b_smem_off = 0usize;
                        if bi != bj {
                            b_smem_off = syrk64_half;
                        }

                        let mut kk0 = 0usize;
                        while kk0 < POTRF_BLOCK_SIZE {
                            let g_r0 = row_base + load_r;
                            let g_r1 = row_base + load_r1;
                            let g_k0 = kk0 + load_k0;
                            let g_k1 = kk0 + load_k1;
                            s[load_k0 * syrk64_stride + load_r] = if g_r0 < n {
                                a[a_off + g_r0 + (j0 + g_k0) * lda]
                            } else {
                                zero
                            };
                            s[load_k0 * syrk64_stride + load_r1] = if g_r1 < n {
                                a[a_off + g_r1 + (j0 + g_k0) * lda]
                            } else {
                                zero
                            };
                            s[load_k1 * syrk64_stride + load_r] = if g_r0 < n {
                                a[a_off + g_r0 + (j0 + g_k1) * lda]
                            } else {
                                zero
                            };
                            s[load_k1 * syrk64_stride + load_r1] = if g_r1 < n {
                                a[a_off + g_r1 + (j0 + g_k1) * lda]
                            } else {
                                zero
                            };

                            if bi != bj {
                                let g_c0 = col_base + load_r;
                                let g_c1 = col_base + load_r1;
                                s[syrk64_half + load_k0 * syrk64_stride + load_r] = if g_c0 < n {
                                    a[a_off + g_c0 + (j0 + g_k0) * lda]
                                } else {
                                    zero
                                };
                                s[syrk64_half + load_k0 * syrk64_stride + load_r1] = if g_c1 < n {
                                    a[a_off + g_c1 + (j0 + g_k0) * lda]
                                } else {
                                    zero
                                };
                                s[syrk64_half + load_k1 * syrk64_stride + load_r] = if g_c0 < n {
                                    a[a_off + g_c0 + (j0 + g_k1) * lda]
                                } else {
                                    zero
                                };
                                s[syrk64_half + load_k1 * syrk64_stride + load_r1] = if g_c1 < n {
                                    a[a_off + g_c1 + (j0 + g_k1) * lda]
                                } else {
                                    zero
                                };
                            }
                            sync_cube();

                            #[unroll]
                            for kk in 0..16usize {
                                let a_col = kk * syrk64_stride;
                                let b_col = b_smem_off + kk * syrk64_stride;
                                let a0 = s[a_col + tx];
                                let a1 = s[a_col + tx + 16];
                                let a2 = s[a_col + tx + 32];
                                let a3 = s[a_col + tx + 48];
                                let b0 = s[b_col + ty];
                                let b1 = s[b_col + ty + 16];
                                let b2 = s[b_col + ty + 32];
                                let b3 = s[b_col + ty + 48];
                                c00 = fma(a0, b0, c00);
                                c10 = fma(a1, b0, c10);
                                c20 = fma(a2, b0, c20);
                                c30 = fma(a3, b0, c30);
                                c01 = fma(a0, b1, c01);
                                c11 = fma(a1, b1, c11);
                                c21 = fma(a2, b1, c21);
                                c31 = fma(a3, b1, c31);
                                c02 = fma(a0, b2, c02);
                                c12 = fma(a1, b2, c12);
                                c22 = fma(a2, b2, c22);
                                c32 = fma(a3, b2, c32);
                                c03 = fma(a0, b3, c03);
                                c13 = fma(a1, b3, c13);
                                c23 = fma(a2, b3, c23);
                                c33 = fma(a3, b3, c33);
                            }
                            sync_cube();

                            kk0 += 16;
                        }

                        let r0 = row_base + tx;
                        let r1 = r0 + 16;
                        let r2 = r0 + 32;
                        let r3 = r0 + 48;
                        let c0 = col_base + ty;
                        let c1 = c0 + 16;
                        let c2 = c0 + 32;
                        let c3 = c0 + 48;
                        if r0 < n {
                            if c0 <= r0 {
                                a[a_off + r0 + c0 * lda] -= c00;
                            }
                            if c1 <= r0 {
                                a[a_off + r0 + c1 * lda] -= c01;
                            }
                            if c2 <= r0 {
                                a[a_off + r0 + c2 * lda] -= c02;
                            }
                            if c3 <= r0 {
                                a[a_off + r0 + c3 * lda] -= c03;
                            }
                        }
                        if r1 < n {
                            if c0 <= r1 {
                                a[a_off + r1 + c0 * lda] -= c10;
                            }
                            if c1 <= r1 {
                                a[a_off + r1 + c1 * lda] -= c11;
                            }
                            if c2 <= r1 {
                                a[a_off + r1 + c2 * lda] -= c12;
                            }
                            if c3 <= r1 {
                                a[a_off + r1 + c3 * lda] -= c13;
                            }
                        }
                        if r2 < n {
                            if c0 <= r2 {
                                a[a_off + r2 + c0 * lda] -= c20;
                            }
                            if c1 <= r2 {
                                a[a_off + r2 + c1 * lda] -= c21;
                            }
                            if c2 <= r2 {
                                a[a_off + r2 + c2 * lda] -= c22;
                            }
                            if c3 <= r2 {
                                a[a_off + r2 + c3 * lda] -= c23;
                            }
                        }
                        if r3 < n {
                            if c0 <= r3 {
                                a[a_off + r3 + c0 * lda] -= c30;
                            }
                            if c1 <= r3 {
                                a[a_off + r3 + c1 * lda] -= c31;
                            }
                            if c2 <= r3 {
                                a[a_off + r3 + c2 * lda] -= c32;
                            }
                            if c3 <= r3 {
                                a[a_off + r3 + c3 * lda] -= c33;
                            }
                        }

                        bj += 1;
                    }
                    bi += 1;
                }
            } else {
                let num_tiles = rem.div_ceil(POTRF_BLOCK_SIZE);
                let mut bi = 0usize;
                while bi < num_tiles {
                    let row_base = j0 + jb + bi * POTRF_BLOCK_SIZE;
                    let mut bj = 0usize;
                    while bj <= bi {
                        let col_base = j0 + jb + bj * POTRF_BLOCK_SIZE;

                        let mut c00 = zero;
                        let mut c10 = zero;
                        let mut c01 = zero;
                        let mut c11 = zero;

                        let mut b_smem_off = 0usize;
                        if bi != bj {
                            b_smem_off = POTRF_SYRK_HALF;
                        }

                        let mut kk0 = 0usize;
                        while kk0 < POTRF_BLOCK_SIZE {
                            let g_r = row_base + load_r;
                            let g_k0 = kk0 + load_k0;
                            s[load_k0 * POTRF_SMEM_STRIDE + load_r] = if g_r < n {
                                a[a_off + g_r + (j0 + g_k0) * lda]
                            } else {
                                zero
                            };
                            let g_k1 = kk0 + load_k1;
                            s[load_k1 * POTRF_SMEM_STRIDE + load_r] = if g_r < n {
                                a[a_off + g_r + (j0 + g_k1) * lda]
                            } else {
                                zero
                            };

                            if bi != bj {
                                let g_c = col_base + load_r;
                                s[POTRF_SYRK_HALF + load_k0 * POTRF_SMEM_STRIDE + load_r] =
                                    if g_c < n {
                                        a[a_off + g_c + (j0 + g_k0) * lda]
                                    } else {
                                        zero
                                    };
                                s[POTRF_SYRK_HALF + load_k1 * POTRF_SMEM_STRIDE + load_r] =
                                    if g_c < n {
                                        a[a_off + g_c + (j0 + g_k1) * lda]
                                    } else {
                                        zero
                                    };
                            }
                            sync_cube();

                            #[unroll]
                            for kk in 0..16usize {
                                let a_col = kk * POTRF_SMEM_STRIDE;
                                let b_col = b_smem_off + kk * POTRF_SMEM_STRIDE;
                                let a0 = s[a_col + tx];
                                let a1 = s[a_col + tx + 16];
                                let b0 = s[b_col + ty];
                                let b1 = s[b_col + ty + 16];
                                c00 = fma(a0, b0, c00);
                                c10 = fma(a1, b0, c10);
                                c01 = fma(a0, b1, c01);
                                c11 = fma(a1, b1, c11);
                            }
                            sync_cube();

                            kk0 += 16;
                        }

                        let r_a = row_base + tx;
                        let r_b = r_a + 16;
                        let c_a = col_base + ty;
                        let c_b = c_a + 16;
                        if r_a < n && c_a <= r_a {
                            a[a_off + r_a + c_a * lda] -= c00;
                        }
                        if r_b < n && c_a <= r_b {
                            a[a_off + r_b + c_a * lda] -= c10;
                        }
                        if r_a < n && c_b <= r_a {
                            a[a_off + r_a + c_b * lda] -= c01;
                        }
                        if r_b < n && c_b <= r_b {
                            a[a_off + r_b + c_b * lda] -= c11;
                        }

                        bj += 1;
                    }
                    bi += 1;
                }
            }
            // Make A_22 updates visible before the next diagonal sub-panel reads them.
            if comptime!(need_storage_sync) {
                sync_storage();
            }
            sync_cube();
        }

        j0 += jb;
    }
}

/// All-in-SMEM single-CTA (`32 x 8 = 256` threads) Cholesky factorization for `n <= 64` in `f32`.
///
/// Keeps all three `32x32` lower-triangular blocks (`L_00`, `L_10`, `L_11`) resident in
/// `3 * 32 * 33 * 4 = 12,672 B` of shared memory (`< 16 KB` WebGPU limit) with zero intermediate
/// global memory round-trips.
/// In-SMEM `32x32` lower Cholesky factorization ($A = L L^T$, 1 barrier per `k`, zero register
/// spills) supporting both 8-warp (256-thread, WGSL-portable) and 32-warp (1024-thread, zero
/// inner loop) CTAs, with coalesced writeback to global `a` and optional diagonal inversion in
/// `s_blk[base..]` for an immediate `TRSM`.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn potrf_32_cta_lower_in_smem<F: Float>(
    s_blk: &mut Shared<[F]>,
    base: usize,
    a: &mut [F],
    a_blk_off: usize,
    lda: usize,
    info: &mut [i32],
    info_off: usize,
    s_flag: &mut Shared<[i32]>,
    g_col_base: usize,
    nb: usize,
    #[comptime] store_inv_diag: bool,
    #[comptime] num_warps: usize,
    #[comptime] use_plane: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * POTRF_BLOCK_SIZE + lane;

    let mut k = 0usize;
    let mut broken = false;
    while k < nb && !broken {
        let diag = s_blk[base + k * POTRF_SMEM_STRIDE + k];
        let is_pos = diag > F::new(0.0_f32);
        if !is_pos {
            if tid == 0 {
                info[info_off] = (g_col_base + k + 1) as i32;
                s_flag[0] = 1i32;
            }
            sync_cube();
            broken = true;
        } else {
            let mut r = F::new(0.0_f32);
            let mut l_rk = F::new(0.0_f32);
            if comptime!(num_warps == 32) {
                if warp == 0 || warp > k {
                    let mut inv0 = F::new(0.0_f32);
                    if lane == 0 {
                        r = F::sqrt(diag);
                        inv0 = F::new(1.0_f32) / r;
                    }
                    let inv = plane_shuffle(inv0, 0u32);
                    if lane > k && lane < nb {
                        l_rk = s_blk[base + k * POTRF_SMEM_STRIDE + lane] * inv;
                        if warp > k && warp <= lane {
                            let l_ck = s_blk[base + k * POTRF_SMEM_STRIDE + warp] * inv;
                            s_blk[base + warp * POTRF_SMEM_STRIDE + lane] -= l_rk * l_ck;
                        }
                    }
                }
            } else {
                let inv = if comptime!(use_plane) {
                    let mut inv0 = F::new(0.0_f32);
                    if lane == 0 {
                        r = F::sqrt(diag);
                        inv0 = F::new(1.0_f32) / r;
                    }
                    plane_shuffle(inv0, 0u32)
                } else {
                    r = F::sqrt(diag);
                    F::new(1.0_f32) / r
                };
                if lane > k && lane < nb {
                    l_rk = s_blk[base + k * POTRF_SMEM_STRIDE + lane] * inv;
                    let mut c = k + 1 + warp;
                    while c <= lane {
                        let l_ck = s_blk[base + k * POTRF_SMEM_STRIDE + c] * inv;
                        let idx = base + c * POTRF_SMEM_STRIDE + lane;
                        s_blk[idx] -= l_rk * l_ck;
                        c += num_warps;
                    }
                }
            }
            sync_cube();
            if tid == 0 {
                s_blk[base + k * POTRF_SMEM_STRIDE + k] = r;
            }
            if warp == 0 && lane > k && lane < nb {
                s_blk[base + k * POTRF_SMEM_STRIDE + lane] = l_rk;
            }
            k += 1;
        }
    }
    sync_cube();

    if s_flag[0] == 0 {
        if comptime!(num_warps == 32) {
            if lane < nb && warp < nb && lane >= warp {
                let val = s_blk[base + warp * POTRF_SMEM_STRIDE + lane];
                a[a_blk_off + lane + warp * lda] = val;
                if comptime!(store_inv_diag) && lane == warp {
                    s_blk[base + warp * POTRF_SMEM_STRIDE + warp] = F::new(1.0_f32) / val;
                }
            }
        } else if lane < nb {
            let mut c = warp;
            while c < nb {
                if lane >= c {
                    let val = s_blk[base + c * POTRF_SMEM_STRIDE + lane];
                    a[a_blk_off + lane + c * lda] = val;
                    if comptime!(store_inv_diag) && lane == c {
                        s_blk[base + c * POTRF_SMEM_STRIDE + c] = F::new(1.0_f32) / val;
                    }
                }
                c += num_warps;
            }
        }
    }
    sync_cube();
}

/// Fast all-in-SMEM Cholesky panel helper for `n <= 64` (Lower triangle, `12.7 KB` in `f32`,
/// `25.3 KB` in `f64`). Shared by dense `potrf_submatrix` and `SparseCholesky` batched supernodes.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
pub(crate) fn potrf_64_smem_impl<F: Float>(
    a: &mut [F],
    info: &mut [i32],
    a_off: usize,
    g_base: usize,
    n: usize,
    lda: usize,
    #[comptime] use_plane: bool,
    #[comptime] is_f32: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * POTRF_BLOCK_SIZE + lane;

    let mut s_flag = Shared::<[i32]>::new_slice(1usize);
    if tid == 0 {
        s_flag[0] = info[0];
    }
    sync_cube();
    if s_flag[0] != 0 {
        terminate!();
    }

    let mut n0 = n;
    if n0 > POTRF_BLOCK_SIZE {
        n0 = POTRF_BLOCK_SIZE;
    }
    let n1 = n - n0;

    if comptime!(use_plane) {
        let blk_elems = comptime!(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
        let mut s = Shared::<[F]>::new_slice(3usize * blk_elems);
        let n_blks = n.div_ceil(POTRF_BLOCK_SIZE);

        if comptime!(is_f32) {
            // 1. Coalesced load of A_00, A_10, A_11 into s[0..], s[blk_elems..], s[2*blk_elems..].
            if lane < n0 {
                let mut c = warp;
                while c < n0 {
                    if lane >= c {
                        s[c * POTRF_SMEM_STRIDE + lane] = a[a_off + lane + c * lda];
                    }
                    c += 8;
                }
            }
            if n1 > 0 {
                let mut c = warp;
                while c < POTRF_BLOCK_SIZE {
                    s[blk_elems + lane * POTRF_SMEM_STRIDE + c] = if lane < n1 {
                        a[a_off + (POTRF_BLOCK_SIZE + lane) + c * lda]
                    } else {
                        F::new(0.0_f32)
                    };
                    c += 8;
                }
                if lane < n1 {
                    let mut c = warp;
                    while c < n1 {
                        if lane >= c {
                            s[2usize * blk_elems + c * POTRF_SMEM_STRIDE + lane] =
                                a[a_off + (POTRF_BLOCK_SIZE + lane) + (POTRF_BLOCK_SIZE + c) * lda];
                        }
                        c += 8;
                    }
                }
            }
            sync_cube();

            // 2. Factor 1 or 2 blocks (single inlined call to potrf_32_warp0_lower_reg).
            let mut b = 0usize;
            while b < n_blks {
                let diag_base = b * (2usize * blk_elems);
                let nb = if b == 0 { n0 } else { n1 };
                let g_col = g_base + b * POTRF_BLOCK_SIZE;
                if warp == 0 {
                    potrf_32_warp0_lower_reg(
                        &mut s,
                        diag_base,
                        info,
                        0usize,
                        &mut s_flag,
                        g_col,
                        nb,
                        is_f32,
                    );
                }
                sync_cube();
                if s_flag[0] != 0 {
                    break;
                }

                if b == 0 && n1 > 0 {
                    let inv_self = s[lane * POTRF_SMEM_STRIDE + POTRF_BLOCK_SIZE];
                    let r0 = warp;
                    let r1 = warp + 8;
                    let r2 = warp + 16;
                    let r3 = warp + 24;
                    let o0 = blk_elems + r0 * POTRF_SMEM_STRIDE + lane;
                    let o1 = blk_elems + r1 * POTRF_SMEM_STRIDE + lane;
                    let o2 = blk_elems + r2 * POTRF_SMEM_STRIDE + lane;
                    let o3 = blk_elems + r3 * POTRF_SMEM_STRIDE + lane;
                    let mut x0 = s[o0];
                    let mut x1 = s[o1];
                    let mut x2 = s[o2];
                    let mut x3 = s[o3];

                    let mut kk = 0usize;
                    while kk < POTRF_BLOCK_SIZE {
                        if lane == kk {
                            x0 *= inv_self;
                            x1 *= inv_self;
                            x2 *= inv_self;
                            x3 *= inv_self;
                        }
                        let k_u32 = kk as u32;
                        let xk0 = plane_shuffle(x0, k_u32);
                        let xk1 = plane_shuffle(x1, k_u32);
                        let xk2 = plane_shuffle(x2, k_u32);
                        let xk3 = plane_shuffle(x3, k_u32);
                        if lane > kk {
                            let l_ck = s[kk * POTRF_SMEM_STRIDE + lane];
                            x0 = fma(-l_ck, xk0, x0);
                            x1 = fma(-l_ck, xk1, x1);
                            x2 = fma(-l_ck, xk2, x2);
                            x3 = fma(-l_ck, xk3, x3);
                        }
                        kk += 1;
                    }
                    s[o0] = x0;
                    s[o1] = x1;
                    s[o2] = x2;
                    s[o3] = x3;
                    sync_cube();

                    // In-SMEM SYRK: A_11 <- A_11 - L_10 * L_10^T.
                    let tx = tid & 15;
                    let ty = tid >> 4;
                    let a_row0 = blk_elems + tx * POTRF_SMEM_STRIDE;
                    let a_row1 = a_row0 + 16 * POTRF_SMEM_STRIDE;
                    let b_row0 = blk_elems + ty * POTRF_SMEM_STRIDE;
                    let b_row1 = b_row0 + 16 * POTRF_SMEM_STRIDE;
                    let mut c00 = F::new(0.0_f32);
                    let mut c10 = F::new(0.0_f32);
                    let mut c01 = F::new(0.0_f32);
                    let mut c11 = F::new(0.0_f32);
                    let mut kk = 0usize;
                    while kk < 32usize {
                        #[unroll]
                        for u in 0..4usize {
                            let k = kk + u;
                            let a0 = s[a_row0 + k];
                            let a1 = s[a_row1 + k];
                            let b0 = s[b_row0 + k];
                            let b1 = s[b_row1 + k];
                            c00 = fma(a0, b0, c00);
                            c10 = fma(a1, b0, c10);
                            c01 = fma(a0, b1, c01);
                            c11 = fma(a1, b1, c11);
                        }
                        kk += 4;
                    }
                    let dst = 2usize * blk_elems;
                    s[dst + ty * POTRF_SMEM_STRIDE + tx] -= c00;
                    s[dst + ty * POTRF_SMEM_STRIDE + (tx + 16)] -= c10;
                    s[dst + (ty + 16) * POTRF_SMEM_STRIDE + tx] -= c01;
                    s[dst + (ty + 16) * POTRF_SMEM_STRIDE + (tx + 16)] -= c11;
                    sync_cube();
                }
                b += 1;
            }

            // 3. Coalesced store of L_00, L_10, L_11.
            if s_flag[0] == 0 {
                if lane < n0 {
                    let mut c = warp;
                    while c < n0 {
                        if lane >= c {
                            a[a_off + lane + c * lda] = s[c * POTRF_SMEM_STRIDE + lane];
                        }
                        c += 8;
                    }
                }
                if n1 > 0 && lane < n1 {
                    let mut c = warp;
                    while c < POTRF_BLOCK_SIZE {
                        a[a_off + (POTRF_BLOCK_SIZE + lane) + c * lda] =
                            s[blk_elems + lane * POTRF_SMEM_STRIDE + c];
                        c += 8;
                    }
                    let mut c2 = warp;
                    while c2 < n1 {
                        if lane >= c2 {
                            a[a_off + (POTRF_BLOCK_SIZE + lane) + (POTRF_BLOCK_SIZE + c2) * lda] =
                                s[2usize * blk_elems + c2 * POTRF_SMEM_STRIDE + lane];
                        }
                        c2 += 8;
                    }
                }
            }
        } else {
            // f64 path: 8-warp folded-triangle 32x32 potrf + 100%-active-lane right-looking TRSM
            // + folded lower-triangle SYRK (zero upper-triangle FP64 waste, zero register spills).
            let zero = F::new(0.0_f32);

            // 1. Coalesced column-major load of A_00, A_10, A_11.
            if lane < n0 {
                let mut c = warp;
                while c < n0 {
                    if lane >= c {
                        s[c * POTRF_SMEM_STRIDE + lane] = a[a_off + lane + c * lda];
                    }
                    c += 8;
                }
            }
            if n1 > 0 && lane < n1 {
                let mut c = warp;
                while c < POTRF_BLOCK_SIZE {
                    s[blk_elems + c * POTRF_SMEM_STRIDE + lane] =
                        a[a_off + (POTRF_BLOCK_SIZE + lane) + c * lda];
                    c += 8;
                }
                let mut c2 = warp;
                while c2 < n1 {
                    if lane >= c2 {
                        s[2usize * blk_elems + c2 * POTRF_SMEM_STRIDE + lane] =
                            a[a_off + (POTRF_BLOCK_SIZE + lane) + (POTRF_BLOCK_SIZE + c2) * lda];
                    }
                    c2 += 8;
                }
            }
            sync_cube();

            // 2. Factor 1 or 2 diagonal blocks with 8-warp folded-triangle potrf.
            let mut b = 0usize;
            while b < n_blks {
                let diag_base = b * (2usize * blk_elems);
                let nb = if b == 0 { n0 } else { n1 };
                let g_col = g_base + b * POTRF_BLOCK_SIZE;
                potrf_32_cta_folded(&mut s, diag_base, info, 0usize, &mut s_flag, g_col, nb);
                if s_flag[0] != 0 {
                    break;
                }

                if b == 0 && n1 > 0 {
                    // 2a. Right-looking 8-warp TRSM: L_10 <- A_10 * L_00^{-T} (100% active lanes,
                    // 1 barrier per column by fusing column `kk + 1` scaling into warp 0).
                    if warp == 0usize && lane < n1 {
                        let inv0 = s[POTRF_BLOCK_SIZE];
                        s[blk_elems + lane] *= inv0;
                    }
                    sync_cube();
                    let mut kk = 0usize;
                    while kk < POTRF_BLOCK_SIZE - 1usize {
                        if lane < n1 {
                            let l10_rk = s[blk_elems + kk * POTRF_SMEM_STRIDE + lane];
                            let mut c = kk + 1usize + warp;
                            while c < POTRF_BLOCK_SIZE {
                                let l00_ck = s[kk * POTRF_SMEM_STRIDE + c];
                                let idx = blk_elems + c * POTRF_SMEM_STRIDE + lane;
                                let val = fma(-l10_rk, l00_ck, s[idx]);
                                s[idx] = if c == kk + 1usize {
                                    val * s[(kk + 1usize) * POTRF_SMEM_STRIDE + POTRF_BLOCK_SIZE]
                                } else {
                                    val
                                };
                                c += 8usize;
                            }
                        }
                        sync_cube();
                        kk += 1usize;
                    }

                    // 2b. Folded lower-triangle 8-warp SYRK: A_11 <- A_11 - L_10 * L_10^T.
                    let m = n1;
                    let h = m | 1usize;
                    let w = (m + 1usize) >> 1usize;
                    let is_odd = (m & 1usize) != 0usize;
                    let v0 = warp;
                    let v1 = warp + 8usize;
                    if lane < h && v0 < w {
                        let mut r0 = lane;
                        let mut c0 = v0;
                        if lane == m {
                            r0 = m - 1usize - v0;
                            c0 = m - 1usize - v0;
                        } else if lane < v0 {
                            r0 = m - 1usize - lane;
                            c0 = if is_odd { m - v0 } else { m - 1usize - v0 };
                        }
                        if v1 < w {
                            let mut r1 = lane;
                            let mut c1 = v1;
                            if lane == m {
                                r1 = m - 1usize - v1;
                                c1 = m - 1usize - v1;
                            } else if lane < v1 {
                                r1 = m - 1usize - lane;
                                c1 = if is_odd { m - v1 } else { m - 1usize - v1 };
                            }
                            let mut acc0 = zero;
                            let mut acc1 = zero;
                            let mut ks = 0usize;
                            while ks < POTRF_BLOCK_SIZE {
                                #[unroll]
                                for u in 0..4usize {
                                    let k_col = blk_elems + (ks + u) * POTRF_SMEM_STRIDE;
                                    acc0 = fma(s[k_col + r0], s[k_col + c0], acc0);
                                    acc1 = fma(s[k_col + r1], s[k_col + c1], acc1);
                                }
                                ks += 4usize;
                            }
                            s[2usize * blk_elems + c0 * POTRF_SMEM_STRIDE + r0] -= acc0;
                            s[2usize * blk_elems + c1 * POTRF_SMEM_STRIDE + r1] -= acc1;
                        } else {
                            let mut acc0 = zero;
                            let mut ks = 0usize;
                            while ks < POTRF_BLOCK_SIZE {
                                #[unroll]
                                for u in 0..4usize {
                                    let k_col = blk_elems + (ks + u) * POTRF_SMEM_STRIDE;
                                    acc0 = fma(s[k_col + r0], s[k_col + c0], acc0);
                                }
                                ks += 4usize;
                            }
                            s[2usize * blk_elems + c0 * POTRF_SMEM_STRIDE + r0] -= acc0;
                        }
                    }
                    if m == POTRF_BLOCK_SIZE {
                        let d0 = 16usize + warp * 2usize;
                        let d1 = d0 + 1usize;
                        let vd0 = s[blk_elems + lane * POTRF_SMEM_STRIDE + d0];
                        let vd1 = s[blk_elems + lane * POTRF_SMEM_STRIDE + d1];
                        let sum0 = plane_sum(vd0 * vd0);
                        let sum1 = plane_sum(vd1 * vd1);
                        if lane == 0usize {
                            s[2usize * blk_elems + d0 * POTRF_SMEM_STRIDE + d0] -= sum0;
                            s[2usize * blk_elems + d1 * POTRF_SMEM_STRIDE + d1] -= sum1;
                        }
                    }
                    sync_cube();
                }
                b += 1usize;
            }

            // 3. Coalesced column-major store of L_00, L_10, L_11.
            if s_flag[0] == 0 {
                if lane < n0 {
                    let mut c = warp;
                    while c < n0 {
                        if lane >= c {
                            a[a_off + lane + c * lda] = s[c * POTRF_SMEM_STRIDE + lane];
                        }
                        c += 8;
                    }
                }
                if n1 > 0 && lane < n1 {
                    let mut c = warp;
                    while c < POTRF_BLOCK_SIZE {
                        a[a_off + (POTRF_BLOCK_SIZE + lane) + c * lda] =
                            s[blk_elems + c * POTRF_SMEM_STRIDE + lane];
                        c += 8;
                    }
                    let mut c2 = warp;
                    while c2 < n1 {
                        if lane >= c2 {
                            a[a_off + (POTRF_BLOCK_SIZE + lane) + (POTRF_BLOCK_SIZE + c2) * lda] =
                                s[2usize * blk_elems + c2 * POTRF_SMEM_STRIDE + lane];
                        }
                        c2 += 8;
                    }
                }
            }
        }
    } else {
        let mut s00 = Shared::<[F]>::new_slice(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
        let mut s10 = Shared::<[F]>::new_slice(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
        let mut s11 = Shared::<[F]>::new_slice(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);

        // 1. Load A_00, A_10, A_11 from global memory once.
        if lane < n0 {
            let mut c = warp;
            while c < n0 {
                if lane >= c {
                    s00[c * POTRF_SMEM_STRIDE + lane] = a[a_off + lane + c * lda];
                }
                c += 8;
            }
        }
        if n1 > 0 {
            let mut c = warp;
            while c < POTRF_BLOCK_SIZE {
                s10[lane * POTRF_SMEM_STRIDE + c] = if lane < n1 {
                    a[a_off + (POTRF_BLOCK_SIZE + lane) + c * lda]
                } else {
                    F::new(0.0_f32)
                };
                c += 8;
            }
            if lane < n1 {
                let mut c = warp;
                while c < n1 {
                    if lane >= c {
                        s11[c * POTRF_SMEM_STRIDE + lane] =
                            a[a_off + (POTRF_BLOCK_SIZE + lane) + (POTRF_BLOCK_SIZE + c) * lda];
                    }
                    c += 8;
                }
            }
        }
        sync_cube();

        // 2. Factor L_00 = chol(A_00), write to global, and pre-invert diagonal in SMEM.
        potrf_32_cta_lower_in_smem(
            &mut s00,
            0usize,
            a,
            a_off,
            lda,
            info,
            0usize,
            &mut s_flag,
            g_base,
            n0,
            true,
            8usize,
            use_plane,
        );

        if s_flag[0] == 0 && n1 > 0 {
            // 3. Solve L_10 <- A_10 * L_00^{-T} directly in SMEM (plane-shuffle or WGSL fallback).
            if comptime!(use_plane) {
                let inv_self = s00[lane * POTRF_SMEM_STRIDE + lane];
                let r0 = warp;
                let r1 = warp + 8;
                let r2 = warp + 16;
                let r3 = warp + 24;
                let o0 = r0 * POTRF_SMEM_STRIDE + lane;
                let o1 = r1 * POTRF_SMEM_STRIDE + lane;
                let o2 = r2 * POTRF_SMEM_STRIDE + lane;
                let o3 = r3 * POTRF_SMEM_STRIDE + lane;
                let mut x0 = s10[o0];
                let mut x1 = s10[o1];
                let mut x2 = s10[o2];
                let mut x3 = s10[o3];

                let mut kk = 0usize;
                while kk < POTRF_BLOCK_SIZE {
                    if lane == kk {
                        x0 *= inv_self;
                        x1 *= inv_self;
                        x2 *= inv_self;
                        x3 *= inv_self;
                    }
                    let k_u32 = kk as u32;
                    let xk0 = plane_shuffle(x0, k_u32);
                    let xk1 = plane_shuffle(x1, k_u32);
                    let xk2 = plane_shuffle(x2, k_u32);
                    let xk3 = plane_shuffle(x3, k_u32);
                    if lane > kk {
                        let l_ck = s00[kk * POTRF_SMEM_STRIDE + lane];
                        x0 -= l_ck * xk0;
                        x1 -= l_ck * xk1;
                        x2 -= l_ck * xk2;
                        x3 -= l_ck * xk3;
                    }
                    kk += 1;
                }
                s10[o0] = x0;
                s10[o1] = x1;
                s10[o2] = x2;
                s10[o3] = x3;
            } else if tid < n1 {
                let row_base = tid * POTRF_SMEM_STRIDE;
                let mut col = 0usize;
                while col < POTRF_BLOCK_SIZE {
                    let mut sum = s10[row_base + col];
                    let mut jj = 0usize;
                    while jj < col {
                        sum -= s10[row_base + jj] * s00[jj * POTRF_SMEM_STRIDE + col];
                        jj += 1;
                    }
                    s10[row_base + col] = sum * s00[col * POTRF_SMEM_STRIDE + col];
                    col += 1;
                }
            }
            sync_cube();

            // Write L_10 to global memory.
            if lane < n1 {
                let mut c = warp;
                while c < POTRF_BLOCK_SIZE {
                    a[a_off + (POTRF_BLOCK_SIZE + lane) + c * lda] =
                        s10[lane * POTRF_SMEM_STRIDE + c];
                    c += 8;
                }
            }

            // 4. In-SMEM SYRK: A_11 <- A_11 - L_10 * L_10^T (lower triangle).
            let tx = tid & 15;
            let ty = tid >> 4;
            let mut c00 = F::new(0.0_f32);
            let mut c10 = F::new(0.0_f32);
            let mut c01 = F::new(0.0_f32);
            let mut c11 = F::new(0.0_f32);
            #[unroll]
            for kk in 0..32usize {
                let a0 = s10[tx * POTRF_SMEM_STRIDE + kk];
                let a1 = s10[(tx + 16) * POTRF_SMEM_STRIDE + kk];
                let b0 = s10[ty * POTRF_SMEM_STRIDE + kk];
                let b1 = s10[(ty + 16) * POTRF_SMEM_STRIDE + kk];
                c00 = fma(a0, b0, c00);
                c10 = fma(a1, b0, c10);
                c01 = fma(a0, b1, c01);
                c11 = fma(a1, b1, c11);
            }
            if tx < n1 && ty <= tx {
                s11[ty * POTRF_SMEM_STRIDE + tx] -= c00;
            }
            if tx + 16 < n1 && ty <= tx + 16 {
                s11[ty * POTRF_SMEM_STRIDE + (tx + 16)] -= c10;
            }
            if tx < n1 && ty + 16 <= tx {
                s11[(ty + 16) * POTRF_SMEM_STRIDE + tx] -= c01;
            }
            if tx + 16 < n1 && ty + 16 <= tx + 16 {
                s11[(ty + 16) * POTRF_SMEM_STRIDE + (tx + 16)] -= c11;
            }
            sync_cube();

            // 5. Factor L_11 = chol(A_11) and write to global memory.
            potrf_32_cta_lower_in_smem(
                &mut s11,
                0usize,
                a,
                a_off + POTRF_BLOCK_SIZE + POTRF_BLOCK_SIZE * lda,
                lda,
                info,
                0usize,
                &mut s_flag,
                g_base + POTRF_BLOCK_SIZE,
                n1,
                false,
                8usize,
                use_plane,
            );
        }
    }
}

/// Fast all-in-SMEM Cholesky panel kernel for `n <= 64` (`12.7 KB` in `f32`, `25.3 KB` in `f64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn potrf_64_smem_kernel<F: Float>(
    a: &mut [F],
    info: &mut [i32],
    a_offset: u32,
    global_col_base: u32,
    n_u32: u32,
    lda_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] is_f32: bool,
) {
    potrf_64_smem_impl::<F>(
        a,
        info,
        a_offset as usize,
        global_col_base as usize,
        n_u32 as usize,
        lda_u32 as usize,
        use_plane,
        is_f32,
    );
}

/// Fused all-in-SMEM `64×64` lower Cholesky factorization ($A_{11} = L_{11} L_{11}^T$) plus
/// explicit in-SMEM lower-triangular inversion ($X = L_{11}^{-1}$) in `12.7 KB` shared memory
/// (`3 * 32 * 33 * 4` bytes, fitting 2+ CTAs/core on 32 KB threadgroup-memory GPUs such as Apple
/// Silicon).
///
/// Writes `L_{11}` back to `a` and writes `inv_out` as column-major `64×64` `vec4` (`ld4 = 16`)
/// with exact zeros in the strict upper triangle for immediate single-launch
/// [`trmm_right_64_vec4_kernel`].
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn potrf_64_smem_inv_kernel<F: Float + CubeElement>(
    a: &mut [F],
    info: &mut [i32],
    inv_out: &mut [Vector<F, Const<4>>],
    a_offset: u32,
    global_col_base: u32,
    lda_u32: u32,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * POTRF_BLOCK_SIZE + lane;
    let a_off = a_offset as usize;
    let g_base = global_col_base as usize;
    let lda = lda_u32 as usize;

    let mut s_flag = Shared::<[i32]>::new_slice(1usize);
    if tid == 0 {
        s_flag[0] = info[0];
    }
    sync_cube();
    if s_flag[0] != 0 {
        terminate!();
    }

    let blk_elems = comptime!(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
    let dst11 = 2usize * blk_elems;
    let mut s = Shared::<[F]>::new_slice(3usize * blk_elems);
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    // 1. Coalesced load of A_00, A_10, A_11 into s[0..], s[blk_elems..], s[dst11..].
    let mut c = warp;
    while c < POTRF_BLOCK_SIZE {
        if lane >= c {
            s[c * POTRF_SMEM_STRIDE + lane] = a[a_off + lane + c * lda];
            s[dst11 + c * POTRF_SMEM_STRIDE + lane] =
                a[a_off + (POTRF_BLOCK_SIZE + lane) + (POTRF_BLOCK_SIZE + c) * lda];
        }
        s[blk_elems + lane * POTRF_SMEM_STRIDE + c] =
            a[a_off + (POTRF_BLOCK_SIZE + lane) + c * lda];
        c += 8usize;
    }
    sync_cube();

    let tx = tid & 15usize;
    let ty = tid >> 4usize;
    let tx_row0 = tx * POTRF_SMEM_STRIDE;
    let tx_row1 = (tx + 16usize) * POTRF_SMEM_STRIDE;
    let ty_row0 = ty * POTRF_SMEM_STRIDE;
    let ty_row1 = (ty + 16usize) * POTRF_SMEM_STRIDE;
    let lane_stride = lane * POTRF_SMEM_STRIDE;

    // 2. Two-block right-looking Cholesky with single `potrf_32_warp0_lower_reg` call site.
    // During `b == 1`, warps 1..4 invert L_00 and warps 5..7 store L_00 & L_10 to global memory
    // simultaneously while warp 0 factors L_11.
    let mut b = 0usize;
    while b < 2usize {
        let diag_base = b * dst11;
        let mut x0 = zero;
        let mut x1 = zero;
        let mut x2 = zero;
        let mut x3 = zero;
        let mut x4 = zero;
        let mut x5 = zero;
        let mut x6 = zero;
        let mut x7 = zero;

        if warp == 0 {
            potrf_32_warp0_lower_reg(
                &mut s,
                diag_base,
                info,
                0usize,
                &mut s_flag,
                g_base + b * POTRF_BLOCK_SIZE,
                32usize,
                true,
            );
        } else if b == 1usize {
            if warp <= 4usize {
                // Warps 1..4: invert L_00 into private registers x0..x7 while warp 0 factors L_11.
                let w_loc = warp - 1usize;
                let inv_self = s[lane_stride + POTRF_BLOCK_SIZE];
                let r_a = w_loc * 8usize;
                let k_a = r_a + 8usize;
                x0 = select(lane == r_a, one, zero);
                x1 = select(lane == r_a + 1usize, one, zero);
                x2 = select(lane == r_a + 2usize, one, zero);
                x3 = select(lane == r_a + 3usize, one, zero);
                x4 = select(lane == r_a + 4usize, one, zero);
                x5 = select(lane == r_a + 5usize, one, zero);
                x6 = select(lane == r_a + 6usize, one, zero);
                x7 = select(lane == r_a + 7usize, one, zero);
                let mut step = 0usize;
                while step < k_a {
                    let k = k_a - 1usize - step;
                    if lane == k {
                        x0 *= inv_self;
                        x1 *= inv_self;
                        x2 *= inv_self;
                        x3 *= inv_self;
                        x4 *= inv_self;
                        x5 *= inv_self;
                        x6 *= inv_self;
                        x7 *= inv_self;
                    }
                    let k_u32 = k as u32;
                    let xk0 = plane_shuffle(x0, k_u32);
                    let xk1 = plane_shuffle(x1, k_u32);
                    let xk2 = plane_shuffle(x2, k_u32);
                    let xk3 = plane_shuffle(x3, k_u32);
                    let xk4 = plane_shuffle(x4, k_u32);
                    let xk5 = plane_shuffle(x5, k_u32);
                    let xk6 = plane_shuffle(x6, k_u32);
                    let xk7 = plane_shuffle(x7, k_u32);
                    if lane < k {
                        let l_kc = s[lane_stride + k];
                        x0 = fma(-l_kc, xk0, x0);
                        x1 = fma(-l_kc, xk1, x1);
                        x2 = fma(-l_kc, xk2, x2);
                        x3 = fma(-l_kc, xk3, x3);
                        x4 = fma(-l_kc, xk4, x4);
                        x5 = fma(-l_kc, xk5, x5);
                        x6 = fma(-l_kc, xk6, x6);
                        x7 = fma(-l_kc, xk7, x7);
                    }
                    step += 1usize;
                }
            } else {
                // Warps 5..7: coalesced global store of finalized L_00 and L_10 behind warp 0.
                let mut cw = warp - 5usize;
                while cw < POTRF_BLOCK_SIZE {
                    if lane >= cw {
                        a[a_off + lane + cw * lda] = s[cw * POTRF_SMEM_STRIDE + lane];
                    }
                    a[a_off + (POTRF_BLOCK_SIZE + lane) + cw * lda] =
                        s[blk_elems + lane * POTRF_SMEM_STRIDE + cw];
                    cw += 3usize;
                }
            }
        }
        sync_cube();
        if s_flag[0] != 0 {
            terminate!();
        }

        if b == 0usize {
            // 2b. Solve L_10 = A_10 * L_00^{-T} in-SMEM via plane shuffles.
            let inv_self0 = s[lane_stride + POTRF_BLOCK_SIZE];
            let r0 = warp;
            let r1 = warp + 8usize;
            let r2 = warp + 16usize;
            let r3 = warp + 24usize;
            let o0 = blk_elems + r0 * POTRF_SMEM_STRIDE + lane;
            let o1 = blk_elems + r1 * POTRF_SMEM_STRIDE + lane;
            let o2 = blk_elems + r2 * POTRF_SMEM_STRIDE + lane;
            let o3 = blk_elems + r3 * POTRF_SMEM_STRIDE + lane;
            let mut t0 = s[o0];
            let mut t1 = s[o1];
            let mut t2 = s[o2];
            let mut t3 = s[o3];

            let mut kk = 0usize;
            while kk < POTRF_BLOCK_SIZE {
                if lane == kk {
                    t0 *= inv_self0;
                    t1 *= inv_self0;
                    t2 *= inv_self0;
                    t3 *= inv_self0;
                }
                let k_u32 = kk as u32;
                let xk0 = plane_shuffle(t0, k_u32);
                let xk1 = plane_shuffle(t1, k_u32);
                let xk2 = plane_shuffle(t2, k_u32);
                let xk3 = plane_shuffle(t3, k_u32);
                if lane > kk {
                    let l_ck = s[kk * POTRF_SMEM_STRIDE + lane];
                    t0 = fma(-l_ck, xk0, t0);
                    t1 = fma(-l_ck, xk1, t1);
                    t2 = fma(-l_ck, xk2, t2);
                    t3 = fma(-l_ck, xk3, t3);
                }
                kk += 1usize;
            }
            s[o0] = t0;
            s[o1] = t1;
            s[o2] = t2;
            s[o3] = t3;
            sync_cube();

            // 2c. In-SMEM SYRK: A_11 <- A_11 - L_10 * L_10^T.
            let mut c00 = zero;
            let mut c10 = zero;
            let mut c01 = zero;
            let mut c11 = zero;
            kk = 0usize;
            while kk < 32usize {
                #[unroll]
                for u in 0..4usize {
                    let k = kk + u;
                    let a0 = s[blk_elems + tx_row0 + k];
                    let a1 = s[blk_elems + tx_row1 + k];
                    let b0 = s[blk_elems + ty_row0 + k];
                    let b1 = s[blk_elems + ty_row1 + k];
                    c00 = fma(a0, b0, c00);
                    c10 = fma(a1, b0, c10);
                    c01 = fma(a0, b1, c01);
                    c11 = fma(a1, b1, c11);
                }
                kk += 4usize;
            }
            s[dst11 + ty_row0 + tx] -= c00;
            s[dst11 + ty_row0 + (tx + 16usize)] -= c10;
            s[dst11 + ty_row1 + tx] -= c01;
            s[dst11 + ty_row1 + (tx + 16usize)] -= c11;
            sync_cube();
        } else {
            // Commit X_00 (warps 1..4) into s[0..] and store finalized L_11 (warps 5..7) to A.
            if warp != 0usize && warp <= 4usize {
                let r_a = (warp - 1usize) * 8usize;
                s[lane + r_a * POTRF_SMEM_STRIDE] = x0;
                s[lane + (r_a + 1usize) * POTRF_SMEM_STRIDE] = x1;
                s[lane + (r_a + 2usize) * POTRF_SMEM_STRIDE] = x2;
                s[lane + (r_a + 3usize) * POTRF_SMEM_STRIDE] = x3;
                s[lane + (r_a + 4usize) * POTRF_SMEM_STRIDE] = x4;
                s[lane + (r_a + 5usize) * POTRF_SMEM_STRIDE] = x5;
                s[lane + (r_a + 6usize) * POTRF_SMEM_STRIDE] = x6;
                s[lane + (r_a + 7usize) * POTRF_SMEM_STRIDE] = x7;
            } else if warp >= 5usize {
                let mut cw = warp - 5usize;
                while cw < POTRF_BLOCK_SIZE {
                    if lane >= cw {
                        a[a_off + (POTRF_BLOCK_SIZE + lane) + (POTRF_BLOCK_SIZE + cw) * lda] =
                            s[dst11 + cw * POTRF_SMEM_STRIDE + lane];
                    }
                    cw += 3usize;
                }
            }
            sync_cube();
        }
        b += 1usize;
    }

    // 3. Simultaneously invert L_11 (warps 0..3) and compute T_10 = L_10 * X_00 (warps 4..7).
    let mut y0 = zero;
    let mut y1 = zero;
    let mut y2 = zero;
    let mut y3 = zero;
    let mut y4 = zero;
    let mut y5 = zero;
    let mut y6 = zero;
    let mut y7 = zero;
    if warp < 4usize {
        let db_col = dst11 + lane_stride;
        let inv_self = s[db_col + POTRF_BLOCK_SIZE];
        let r_a = warp * 8usize;
        let k_a = r_a + 8usize;
        y0 = select(lane == r_a, one, zero);
        y1 = select(lane == r_a + 1usize, one, zero);
        y2 = select(lane == r_a + 2usize, one, zero);
        y3 = select(lane == r_a + 3usize, one, zero);
        y4 = select(lane == r_a + 4usize, one, zero);
        y5 = select(lane == r_a + 5usize, one, zero);
        y6 = select(lane == r_a + 6usize, one, zero);
        y7 = select(lane == r_a + 7usize, one, zero);
        let mut step = 0usize;
        while step < k_a {
            let k = k_a - 1usize - step;
            if lane == k {
                y0 *= inv_self;
                y1 *= inv_self;
                y2 *= inv_self;
                y3 *= inv_self;
                y4 *= inv_self;
                y5 *= inv_self;
                y6 *= inv_self;
                y7 *= inv_self;
            }
            let k_u32 = k as u32;
            let xk0 = plane_shuffle(y0, k_u32);
            let xk1 = plane_shuffle(y1, k_u32);
            let xk2 = plane_shuffle(y2, k_u32);
            let xk3 = plane_shuffle(y3, k_u32);
            let xk4 = plane_shuffle(y4, k_u32);
            let xk5 = plane_shuffle(y5, k_u32);
            let xk6 = plane_shuffle(y6, k_u32);
            let xk7 = plane_shuffle(y7, k_u32);
            if lane < k {
                let l_kc = s[db_col + k];
                y0 = fma(-l_kc, xk0, y0);
                y1 = fma(-l_kc, xk1, y1);
                y2 = fma(-l_kc, xk2, y2);
                y3 = fma(-l_kc, xk3, y3);
                y4 = fma(-l_kc, xk4, y4);
                y5 = fma(-l_kc, xk5, y5);
                y6 = fma(-l_kc, xk6, y6);
                y7 = fma(-l_kc, xk7, y7);
            }
            step += 1usize;
        }
    } else {
        let tid_hi = (warp - 4usize) * POTRF_BLOCK_SIZE + lane;
        let hx = tid_hi & 15usize;
        let hy = tid_hi >> 4usize;
        let hx_r0 = hx * POTRF_SMEM_STRIDE;
        let hx_r1 = (hx + 16usize) * POTRF_SMEM_STRIDE;
        let mut kk = 0usize;
        while kk < 32usize {
            #[unroll]
            for u in 0..4usize {
                let k = kk + u;
                let a0 = s[blk_elems + hx_r0 + k];
                let a1 = s[blk_elems + hx_r1 + k];
                let kb = k * POTRF_SMEM_STRIDE;
                let b0 = s[kb + hy];
                let b1 = s[kb + hy + 8usize];
                let b2 = s[kb + hy + 16usize];
                let b3 = s[kb + hy + 24usize];
                y0 = fma(a0, b0, y0);
                y1 = fma(a1, b0, y1);
                y2 = fma(a0, b1, y2);
                y3 = fma(a1, b1, y3);
                y4 = fma(a0, b2, y4);
                y5 = fma(a1, b2, y5);
                y6 = fma(a0, b3, y6);
                y7 = fma(a1, b3, y7);
            }
            kk += 4usize;
        }
    }
    sync_cube();
    if warp < 4usize {
        let r_a = warp * 8usize;
        let db_row = dst11 + lane;
        s[db_row + r_a * POTRF_SMEM_STRIDE] = y0;
        s[db_row + (r_a + 1usize) * POTRF_SMEM_STRIDE] = y1;
        s[db_row + (r_a + 2usize) * POTRF_SMEM_STRIDE] = y2;
        s[db_row + (r_a + 3usize) * POTRF_SMEM_STRIDE] = y3;
        s[db_row + (r_a + 4usize) * POTRF_SMEM_STRIDE] = y4;
        s[db_row + (r_a + 5usize) * POTRF_SMEM_STRIDE] = y5;
        s[db_row + (r_a + 6usize) * POTRF_SMEM_STRIDE] = y6;
        s[db_row + (r_a + 7usize) * POTRF_SMEM_STRIDE] = y7;
    } else {
        let tid_hi = (warp - 4usize) * POTRF_BLOCK_SIZE + lane;
        let hx = tid_hi & 15usize;
        let hy = tid_hi >> 4usize;
        let hx_r0 = blk_elems + hx * POTRF_SMEM_STRIDE;
        let hx_r1 = blk_elems + (hx + 16usize) * POTRF_SMEM_STRIDE;
        s[hx_r0 + hy] = y0;
        s[hx_r1 + hy] = y1;
        s[hx_r0 + hy + 8usize] = y2;
        s[hx_r1 + hy + 8usize] = y3;
        s[hx_r0 + hy + 16usize] = y4;
        s[hx_r1 + hy + 16usize] = y5;
        s[hx_r0 + hy + 24usize] = y6;
        s[hx_r1 + hy + 24usize] = y7;
    }
    sync_cube();

    // 4. X_10 = -X_11 * T_10 (all 8 warps, 4 outputs/thread).
    let mut c00 = zero;
    let mut c10 = zero;
    let mut c01 = zero;
    let mut c11 = zero;
    let mut kk = 0usize;
    while kk < 32usize {
        #[unroll]
        for u in 0..4usize {
            let k = kk + u;
            let a0 = s[dst11 + tx_row0 + k];
            let a1 = s[dst11 + tx_row1 + k];
            let b0 = s[blk_elems + k * POTRF_SMEM_STRIDE + ty];
            let b1 = s[blk_elems + k * POTRF_SMEM_STRIDE + (ty + 16usize)];
            c00 = fma(a0, b0, c00);
            c10 = fma(a1, b0, c10);
            c01 = fma(a0, b1, c01);
            c11 = fma(a1, b1, c11);
        }
        kk += 4usize;
    }
    sync_cube();
    s[blk_elems + tx_row0 + ty] = -c00;
    s[blk_elems + tx_row1 + ty] = -c10;
    s[blk_elems + tx_row0 + (ty + 16usize)] = -c01;
    s[blk_elems + tx_row1 + (ty + 16usize)] = -c11;
    sync_cube();

    // 5. Coalesced vec4 store of 64×64 col-major inv_out (`ld4 = 16`, exact upper zeros).
    let zero4 = Vector::<F, Const<4>>::new(zero);
    let r4 = tid & 15;
    let c_init = tid >> 4;
    let sr = r4 >> 3;
    let lr = (r4 & 7) * 4;
    let lr_s0 = lr * POTRF_SMEM_STRIDE;
    let lr_s1 = (lr + 1) * POTRF_SMEM_STRIDE;
    let lr_s2 = (lr + 2) * POTRF_SMEM_STRIDE;
    let lr_s3 = (lr + 3) * POTRF_SMEM_STRIDE;
    let mut co = c_init;
    while co < 64usize {
        let sc = co >> 5;
        let lc_out = co & 31;
        if sc <= sr {
            let base = (sr + sc) * blk_elems + lc_out;
            let mut v = Vector::<F, Const<4>>::empty();
            v.insert(0usize, s[base + lr_s0]);
            v.insert(1usize, s[base + lr_s1]);
            v.insert(2usize, s[base + lr_s2]);
            v.insert(3usize, s[base + lr_s3]);
            inv_out[co * 16 + r4] = v;
        } else {
            inv_out[co * 16 + r4] = zero4;
        }
        co += 16;
    }
}

/// In-place `vec4` right triangular panel multiply `B <- B * inv_l^T` (`B` is `m × 64`, `inv_l`
/// is `64 × 64` lower-triangular col-major with exact zeros in the strict upper triangle).
///
/// Each 128-thread CTA owns a `32 × 64` slice of `B` in `8 KB` SMEM + `4 KB` `inv_l` staging
/// (`12 KB` total -> 2 CTAs/core on 32 KB Apple Silicon), computing pure `vec4` parallel FMAs.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trmm_right_64_vec4_kernel<F: Float + CubeElement>(
    inv_l: &[Vector<F, Const<4>>],
    b: &mut [Vector<F, Const<4>>],
    b_off4_u32: u32,
    ldb4_u32: u32,
    m4_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let m4 = m4_u32 as usize;
    let b_off4 = b_off4_u32 as usize;
    let ldb4 = ldb4_u32 as usize;
    let row0_4 = (CUBE_POS_X as usize) * 8;
    if row0_4 >= m4 {
        terminate!();
    }

    let zero4 = Vector::<F, Const<4>>::new(F::new(0.0_f32));
    let mut sb = Shared::<[Vector<F, Const<4>>]>::new_slice(512usize); // 64 cols x 8 vec4 rows (8 KB)
    let mut s_inv = Shared::<[Vector<F, Const<4>>]>::new_slice(256usize); // 16 k-cols x 16 vec4 rows (4 KB)

    // Coalesced vec4 load of B[row0..row0+32, 0..64] into sb[c * 8 + r4].
    let r4 = tid & 7;
    let c_init = tid >> 3; // 0..15
    let g_r4 = row0_4 + r4;
    if g_r4 < m4 {
        let mut c = c_init;
        while c < 64usize {
            sb[c * 8 + r4] = b[b_off4 + c * ldb4 + g_r4];
            c += 16;
        }
    } else {
        let mut c = c_init;
        while c < 64usize {
            sb[c * 8 + r4] = zero4;
            c += 16;
        }
    }
    sync_cube();

    let tx = tid & 7; // 0..7 -> vec4 row (4 rows)
    let ty = tid >> 3; // 0..15 -> 4 output columns (ty*4..ty*4+3)
    let c4_ld = tid & 15;
    let kk_ld = tid >> 4; // 0..7

    let mut acc0 = zero4;
    let mut acc1 = zero4;
    let mut acc2 = zero4;
    let mut acc3 = zero4;

    let mut k0 = 0usize;
    while k0 < 64usize {
        s_inv[kk_ld * 16 + c4_ld] = inv_l[(k0 + kk_ld) * 16 + c4_ld];
        s_inv[(kk_ld + 8) * 16 + c4_ld] = inv_l[(k0 + kk_ld + 8) * 16 + c4_ld];
        sync_cube();

        if ty * 4 + 3 >= k0 {
            #[unroll]
            for kk in 0..16usize {
                let b_vec = sb[(k0 + kk) * 8 + tx];
                let iv = s_inv[kk * 16 + ty];
                acc0 = fma(b_vec, Vector::<F, Const<4>>::new(iv.extract(0usize)), acc0);
                acc1 = fma(b_vec, Vector::<F, Const<4>>::new(iv.extract(1usize)), acc1);
                acc2 = fma(b_vec, Vector::<F, Const<4>>::new(iv.extract(2usize)), acc2);
                acc3 = fma(b_vec, Vector::<F, Const<4>>::new(iv.extract(3usize)), acc3);
            }
        }
        sync_cube();
        k0 += 16;
    }

    if g_r4 < m4 {
        let c0 = ty * 4;
        b[b_off4 + c0 * ldb4 + g_r4] = acc0;
        b[b_off4 + (c0 + 1) * ldb4 + g_r4] = acc1;
        b[b_off4 + (c0 + 2) * ldb4 + g_r4] = acc2;
        b[b_off4 + (c0 + 3) * ldb4 + g_r4] = acc3;
    }
}

/// 8-warp (`32 x 8 = 256` threads) folded-triangle `<= 32 x 32` lower Cholesky factorization
/// ($A = L L^T$) in shared memory, designed for `f64` where single-warp execution leaves 3 of 4
/// SM sub-partition FP64 pipelines idle.
///
/// Must be called uniformly by all 8 warps with `s_blk[base..]` already populated and visible
/// (`sync_cube()` before entry). Phase 1 (`k < nb - 8`) distributes the `m(m+1)/2` lower-triangle
/// rank-1 updates across all 8 warps via a division-free folded-triangle bijection (100% active
/// lanes, zero upper-triangle work, zero bank conflicts, zero register spills). Phase 2 finishes
/// the final `<= 8` columns in warp 0 using `plane_shuffle` with zero inner barriers.
///
/// Writes factored $L$ into `s_blk[base..]` and reciprocal diagonals `1 / L[c, c]` into the
/// unused row-32 padding slot `s_blk[base + c * 33 + 32]`.
#[cube]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::implicit_saturating_sub
)]
fn potrf_32_cta_folded<F: Float>(
    s_blk: &mut Shared<[F]>,
    base: usize,
    info: &mut [i32],
    info_off: usize,
    s_flag: &mut Shared<[i32]>,
    g_col_base: usize,
    nb: usize,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let k_split = if nb > 8usize { nb - 8usize } else { 0usize };

    // Phase 1: 8-warp folded-triangle rank-1 updates for k = 0..k_split (1 barrier per col:
    // warp 0 updates column `k + 1` and immediately factors/scales it while warps 1..7 finish
    // their folded-triangle updates for column `k`).
    if k_split > 0usize {
        if warp == 0usize {
            let mut ok_local = 0u32;
            let mut inv_local = zero;
            if lane == 0usize {
                let diag = s_blk[base];
                if diag > zero {
                    let r = F::sqrt(diag);
                    let inv_k = one / r;
                    s_blk[base] = r;
                    s_blk[base + POTRF_BLOCK_SIZE] = inv_k;
                    inv_local = inv_k;
                    ok_local = 1u32;
                } else {
                    info[info_off] = (g_col_base + 1usize) as i32;
                    s_flag[0] = 1i32;
                }
            }
            let ok = plane_shuffle(ok_local, 0u32);
            let inv = plane_shuffle(inv_local, 0u32);
            if ok != 0u32 && lane > 0usize && lane < nb {
                s_blk[base + lane] *= inv;
            }
        }
        sync_cube();
    }

    let mut k = 0usize;
    while k < k_split {
        if s_flag[0] != 0i32 {
            break;
        }

        // Trailing submatrix size m = nb - 1 - k <= 31 fits in 1 warp (h = m | 1 <= 31).
        let m = nb - 1usize - k;
        let h = m | 1usize;
        let w = (m + 1usize) >> 1usize;
        let is_odd = (m & 1usize) != 0usize;
        let k_col = base + k * POTRF_SMEM_STRIDE;

        if warp == 0usize {
            let k1 = k + 1usize;
            let col_k1 = base + k1 * POTRF_SMEM_STRIDE;
            let mut upd = zero;
            if lane < m {
                let gr = k1 + lane;
                upd = fma(-s_blk[k_col + gr], s_blk[k_col + k1], s_blk[col_k1 + gr]);
            } else if lane == m && !is_odd {
                let last = nb - 1usize;
                let idx = base + last * POTRF_SMEM_STRIDE + last;
                let lk = s_blk[k_col + last];
                s_blk[idx] = fma(-lk, lk, s_blk[idx]);
            }
            if k1 < k_split {
                let mut ok_local = 0u32;
                let mut inv_local = zero;
                if lane == 0usize {
                    if upd > zero {
                        let r = F::sqrt(upd);
                        let inv_k = one / r;
                        s_blk[col_k1 + k1] = r;
                        s_blk[col_k1 + POTRF_BLOCK_SIZE] = inv_k;
                        inv_local = inv_k;
                        ok_local = 1u32;
                    } else {
                        info[info_off] = (g_col_base + k1 + 1usize) as i32;
                        s_flag[0] = 1i32;
                    }
                }
                let ok = plane_shuffle(ok_local, 0u32);
                let inv = plane_shuffle(inv_local, 0u32);
                if ok != 0u32 && lane > 0usize && lane < m {
                    s_blk[col_k1 + k1 + lane] = upd * inv;
                }
            } else if lane < m {
                s_blk[col_k1 + k1 + lane] = upd;
            }
            if 8usize < w && lane < h {
                let mut dr = lane;
                let mut dc = 8usize;
                if lane == m {
                    dr = m - 9usize;
                    dc = m - 9usize;
                } else if lane < 8usize {
                    dr = m - 1usize - lane;
                    dc = if is_odd { m - 8usize } else { m - 9usize };
                }
                let gr = k1 + dr;
                let gc = k1 + dc;
                let idx = base + gc * POTRF_SMEM_STRIDE + gr;
                s_blk[idx] = fma(-s_blk[k_col + gr], s_blk[k_col + gc], s_blk[idx]);
            }
        } else if lane < h {
            let mut v = warp;
            while v < w {
                let mut dr = lane;
                let mut dc = v;
                if lane == m {
                    dr = m - 1usize - v;
                    dc = m - 1usize - v;
                } else if lane < v {
                    dr = m - 1usize - lane;
                    dc = if is_odd { m - v } else { m - 1usize - v };
                }
                let gr = k + 1usize + dr;
                let gc = k + 1usize + dc;
                let idx = base + gc * POTRF_SMEM_STRIDE + gr;
                s_blk[idx] = fma(-s_blk[k_col + gr], s_blk[k_col + gc], s_blk[idx]);
                v += 8usize;
            }
        }
        sync_cube();
        k += 1usize;
    }

    // Phase 2: finish the final <= 8 columns in warp 0 with zero inner barriers.
    if s_flag[0] == 0i32 {
        if warp == 0usize {
            let mut broken = false;
            let mut k2 = k_split;
            while k2 < nb && !broken {
                let mut ok_local = 0u32;
                let mut inv_local = zero;
                if lane == k2 {
                    let diag = s_blk[base + k2 * POTRF_SMEM_STRIDE + k2];
                    if diag > zero {
                        let r = F::sqrt(diag);
                        let inv_k = one / r;
                        s_blk[base + k2 * POTRF_SMEM_STRIDE + k2] = r;
                        s_blk[base + k2 * POTRF_SMEM_STRIDE + POTRF_BLOCK_SIZE] = inv_k;
                        inv_local = inv_k;
                        ok_local = 1u32;
                    } else {
                        info[info_off] = (g_col_base + k2 + 1usize) as i32;
                        s_flag[0] = 1i32;
                    }
                }
                let k_u32 = k2 as u32;
                let ok = plane_shuffle(ok_local, k_u32);
                let inv = plane_shuffle(inv_local, k_u32);
                if ok == 0u32 {
                    broken = true;
                } else {
                    let l_rk = if lane > k2 && lane < nb {
                        let v = s_blk[base + k2 * POTRF_SMEM_STRIDE + lane] * inv;
                        s_blk[base + k2 * POTRF_SMEM_STRIDE + lane] = v;
                        v
                    } else {
                        zero
                    };
                    let mut c = k2 + 1usize;
                    while c < nb {
                        let l_ck = plane_shuffle(l_rk, c as u32);
                        if lane >= c && lane < nb {
                            let idx = base + c * POTRF_SMEM_STRIDE + lane;
                            s_blk[idx] = fma(-l_rk, l_ck, s_blk[idx]);
                        }
                        c += 1usize;
                    }
                    k2 += 1usize;
                }
            }
        }
        sync_cube();
    }
}

/// Single-warp (`32` threads) register-resident right-looking `32x32` lower Cholesky factorization
/// ($A = L L^T$) with zero `sync_cube()` barriers and zero SMEM traffic during the inner loop.
///
/// Must be called by `warp == 0` only. Reads the lower triangle of `s_blk[base..]` into 32
/// per-lane registers (`Sequence<F>`), pads trailing rows/cols `>= nb` with the identity so the
/// unrolled 32-step loop has zero dynamic indexing and zero local-memory spills, writes factored
/// $L$ back to `s_blk[base..]`, and stores reciprocal diagonals `1 / L[c, c]` in the unused
/// row-32 padding slot `s_blk[base + c * 33 + 32]` so `L[c, c]` remains intact for global store.
///
/// On non-SPD detection, records the 1-based pivot index in `info[info_off]` and sets `s_flag[0] = 1`
/// without diverging `sync_cube()` (caller checks `s_flag[0]` uniformly after `sync_cube()`).
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn potrf_32_warp0_lower_reg<F: Float>(
    s_blk: &mut Shared<[F]>,
    base: usize,
    info: &mut [i32],
    info_off: usize,
    s_flag: &mut Shared<[i32]>,
    g_col_base: usize,
    nb: usize,
    #[comptime] is_f32: bool,
) {
    let lane = UNIT_POS_X as usize;
    let mut r = Sequence::<RuntimeCell<F>>::new();
    #[unroll]
    for c in 0..32usize {
        let raw = s_blk[base + c * POTRF_SMEM_STRIDE + lane];
        let pad = select(lane == c, F::new(1.0_f32), F::new(0.0_f32));
        let v1 = select(lane >= c, raw, pad);
        let v2 = select(c < nb, v1, pad);
        let val = select(lane < nb, v2, pad);
        r.push(RuntimeCell::new(val));
    }

    let mut bad_k = 0i32;
    let mut inv_self = F::new(0.0_f32);

    #[unroll]
    for k in 0..32usize {
        let rk_val = r.index(k).read();
        let diag = plane_shuffle(rk_val, k as u32);
        let is_pos = diag > F::new(0.0_f32);
        let next_bad = select(is_pos, 0i32, (g_col_base + k + 1) as i32);
        bad_k = select(bad_k == 0i32, next_bad, bad_k);
        let diag_safe = select(is_pos, diag, F::new(1.0_f32));
        let inv = if comptime!(is_f32) {
            // Fast hardware rsqrt + 1 Newton-Raphson step (~0.5 ULP in f32).
            let y0 = F::inverse_sqrt(diag_safe);
            let h = F::new(0.5_f32) * diag_safe;
            fma(y0, fma(-h * y0, y0, F::new(0.5_f32)), y0)
        } else {
            F::new(1.0_f32) / F::sqrt(diag_safe)
        };
        inv_self = select(lane == k, inv, inv_self);
        let l_rk = select(lane > k, rk_val * inv, F::new(0.0_f32));
        r.index(k).store(select(lane == k, diag_safe * inv, l_rk));
        #[unroll]
        for c in (k + 1)..32usize {
            let l_ck = plane_shuffle(l_rk, c as u32);
            let cur = r.index(c).read();
            r.index(c).store(fma(-l_rk, l_ck, cur));
        }
    }

    if lane == 0 && bad_k != 0 {
        info[info_off] = bad_k;
        s_flag[0] = 1i32;
    }

    #[unroll]
    for c in 0..32usize {
        s_blk[base + c * POTRF_SMEM_STRIDE + lane] = r.index(c).read();
    }
    if lane < nb {
        s_blk[base + lane * POTRF_SMEM_STRIDE + POTRF_BLOCK_SIZE] = inv_self;
    }
}

/// Tail epilogue for in-SMEM 128x128 lower-triangular block inversion (`X = L^{-1}`) after
/// `X[0,0]`, `X[1,1]`, `X[2,2]`, and `X[1,0]` have already been computed in parallel with
/// warp-0 `potrf_32` during `b = 1, 2, 3`.
///
/// Completes `X[3,3]` || `T_32`, `X[3,2]`, `X_bl` (`64x64`), and writes all 16 blocks (10 lower
/// + 6 zero upper) to `vec4` column-major `inv_out` (`ld = 128`).
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trtri_128_tail_epilogue<F: Float + CubeElement>(
    s: &mut Shared<[F]>,
    inv_out: &mut [Vector<F, Const<4>>],
    #[comptime] diag_is_row_major: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let blk_elems = comptime!(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let zero4 = Vector::<F, Const<4>>::new(zero);

    // Phase A (parallel across all 8 warps):
    //   - Warps 0..3 invert L[3,3] (`s[9]`) -> X[3,3] in <=32 shuffle steps (8 rows/warp).
    //   - Warps 4..7 compute T_32 = L[3,2] * X[2,2] (`s[8] * s[5]`) in registers.
    let db9 = 9usize * blk_elems;
    let lane_stride = lane * POTRF_SMEM_STRIDE;
    let db9_col = db9 + lane_stride;
    let db9_row = db9 + lane;
    let mut x0 = zero;
    let mut x1 = zero;
    let mut x2 = zero;
    let mut x3 = zero;
    let mut x4 = zero;
    let mut x5 = zero;
    let mut x6 = zero;
    let mut x7 = zero;

    if warp < 4 {
        let inv_self = s[db9 + lane_stride + POTRF_BLOCK_SIZE];
        let r_a = warp * 8;
        let k_a = r_a + 8;
        x0 = select(lane == r_a, one, zero);
        x1 = select(lane == r_a + 1, one, zero);
        x2 = select(lane == r_a + 2, one, zero);
        x3 = select(lane == r_a + 3, one, zero);
        x4 = select(lane == r_a + 4, one, zero);
        x5 = select(lane == r_a + 5, one, zero);
        x6 = select(lane == r_a + 6, one, zero);
        x7 = select(lane == r_a + 7, one, zero);
        let mut step = 0usize;
        while step < k_a {
            let k = k_a - 1 - step;
            if lane == k {
                x0 *= inv_self;
                x1 *= inv_self;
                x2 *= inv_self;
                x3 *= inv_self;
                x4 *= inv_self;
                x5 *= inv_self;
                x6 *= inv_self;
                x7 *= inv_self;
            }
            let k_u32 = k as u32;
            let xk0 = plane_shuffle(x0, k_u32);
            let xk1 = plane_shuffle(x1, k_u32);
            let xk2 = plane_shuffle(x2, k_u32);
            let xk3 = plane_shuffle(x3, k_u32);
            let xk4 = plane_shuffle(x4, k_u32);
            let xk5 = plane_shuffle(x5, k_u32);
            let xk6 = plane_shuffle(x6, k_u32);
            let xk7 = plane_shuffle(x7, k_u32);
            if lane < k {
                let l_kc = if comptime!(diag_is_row_major) {
                    s[db9_row + k * POTRF_SMEM_STRIDE]
                } else {
                    s[db9_col + k]
                };
                x0 -= l_kc * xk0;
                x1 -= l_kc * xk1;
                x2 -= l_kc * xk2;
                x3 -= l_kc * xk3;
                x4 -= l_kc * xk4;
                x5 -= l_kc * xk5;
                x6 -= l_kc * xk6;
                x7 -= l_kc * xk7;
            }
            step += 1;
        }
    } else {
        let w4 = warp - 4;
        let r2_base = lane & 15;
        let lc4 = (w4 * 2 + (lane >> 4)) * 4;
        let r2_0 = r2_base * POTRF_SMEM_STRIDE;
        let r2_1 = (r2_base + 16) * POTRF_SMEM_STRIDE;
        let b_off = 8usize * blk_elems;
        let b_top = 5usize * blk_elems;
        let mut kk = w4 * 8;
        while kk < 32usize {
            #[unroll]
            for u in 0..2usize {
                let k = kk + u;
                let a0 = s[b_off + r2_0 + k];
                let a1 = s[b_off + r2_1 + k];
                let kb = b_top + k * POTRF_SMEM_STRIDE + lc4;
                let v0 = s[kb];
                let v1 = s[kb + 1];
                let v2 = s[kb + 2];
                let v3 = s[kb + 3];
                x0 += a0 * v0;
                x1 += a0 * v1;
                x2 += a0 * v2;
                x3 += a0 * v3;
                x4 += a1 * v0;
                x5 += a1 * v1;
                x6 += a1 * v2;
                x7 += a1 * v3;
            }
            kk += 2;
        }
    }
    sync_cube();
    if warp < 4 {
        let r_a = warp * 8;
        s[db9_row + r_a * POTRF_SMEM_STRIDE] = x0;
        s[db9_row + (r_a + 1) * POTRF_SMEM_STRIDE] = x1;
        s[db9_row + (r_a + 2) * POTRF_SMEM_STRIDE] = x2;
        s[db9_row + (r_a + 3) * POTRF_SMEM_STRIDE] = x3;
        s[db9_row + (r_a + 4) * POTRF_SMEM_STRIDE] = x4;
        s[db9_row + (r_a + 5) * POTRF_SMEM_STRIDE] = x5;
        s[db9_row + (r_a + 6) * POTRF_SMEM_STRIDE] = x6;
        s[db9_row + (r_a + 7) * POTRF_SMEM_STRIDE] = x7;
    } else {
        let w4 = warp - 4;
        let r2_base = lane & 15;
        let lc4 = (w4 * 2 + (lane >> 4)) * 4;
        let b_off = 8usize * blk_elems;
        let r2_0 = r2_base * POTRF_SMEM_STRIDE;
        let r2_1 = (r2_base + 16) * POTRF_SMEM_STRIDE;
        s[b_off + r2_0 + lc4] = x0;
        s[b_off + r2_0 + lc4 + 1] = x1;
        s[b_off + r2_0 + lc4 + 2] = x2;
        s[b_off + r2_0 + lc4 + 3] = x3;
        s[b_off + r2_1 + lc4] = x4;
        s[b_off + r2_1 + lc4 + 1] = x5;
        s[b_off + r2_1 + lc4 + 2] = x6;
        s[b_off + r2_1 + lc4 + 3] = x7;
    }
    sync_cube();

    // Phase B: X[3,2] = -X[3,3] * T_32 across all 8 warps (1x4 tile/thread, zero bank conflicts).
    let lc_b = warp * 4;
    let mut b0 = zero;
    let mut b1 = zero;
    let mut b2 = zero;
    let mut b3 = zero;
    let mut kk = 0usize;
    while kk < 32usize {
        #[unroll]
        for u in 0..2usize {
            let k = kk + u;
            let a0 = s[db9_col + k];
            let kb = 8usize * blk_elems + k * POTRF_SMEM_STRIDE + lc_b;
            b0 -= a0 * s[kb];
            b1 -= a0 * s[kb + 1];
            b2 -= a0 * s[kb + 2];
            b3 -= a0 * s[kb + 3];
        }
        kk += 2;
    }
    sync_cube();
    let dst32 = 8usize * blk_elems + lane_stride + lc_b;
    s[dst32] = b0;
    s[dst32 + 1] = b1;
    s[dst32 + 2] = b2;
    s[dst32 + 3] = b3;
    sync_cube();

    // Phase C: Invert the 64x64 bottom-left block X_bl = -X_br * L_bl * X_tl.
    //    2 warps per 32x32 block (br_sub, bc_sub are warp-uniform -> ZERO warp divergence),
    //    4x4 strided tile/thread (r0..r3 = (lane&7) + 0/8/16/24 -> ZERO inner-loop bank conflicts).
    let br_sub = warp >> 2;
    let bc_sub = (warp >> 1) & 1;
    let w2 = warp & 1;
    let rb = lane & 7;
    let lc = (w2 * 4 + (lane >> 3)) * 4;
    let r4_0 = rb * POTRF_SMEM_STRIDE;
    let r4_1 = (rb + 8) * POTRF_SMEM_STRIDE;
    let r4_2 = (rb + 16) * POTRF_SMEM_STRIDE;
    let r4_3 = (rb + 24) * POTRF_SMEM_STRIDE;

    // C1. T_64 = L_bl * X_tl
    let mut d00 = zero;
    let mut d01 = zero;
    let mut d02 = zero;
    let mut d03 = zero;
    let mut d10 = zero;
    let mut d11 = zero;
    let mut d12 = zero;
    let mut d13 = zero;
    let mut d20 = zero;
    let mut d21 = zero;
    let mut d22 = zero;
    let mut d23 = zero;
    let mut d30 = zero;
    let mut d31 = zero;
    let mut d32 = zero;
    let mut d33 = zero;

    let l_blk0 = (3usize + br_sub * 3usize) * blk_elems;
    let l_blk1 = (4usize + br_sub * 3usize) * blk_elems;
    if bc_sub == 0 {
        kk = w2 * 16;
        while kk < 32usize {
            #[unroll]
            for u in 0..2usize {
                let k = kk + u;
                let a0 = s[l_blk0 + r4_0 + k];
                let a1 = s[l_blk0 + r4_1 + k];
                let a2 = s[l_blk0 + r4_2 + k];
                let a3 = s[l_blk0 + r4_3 + k];
                let kb = k * POTRF_SMEM_STRIDE + lc;
                let v0 = s[kb];
                let v1 = s[kb + 1];
                let v2 = s[kb + 2];
                let v3 = s[kb + 3];
                d00 += a0 * v0;
                d01 += a0 * v1;
                d02 += a0 * v2;
                d03 += a0 * v3;
                d10 += a1 * v0;
                d11 += a1 * v1;
                d12 += a1 * v2;
                d13 += a1 * v3;
                d20 += a2 * v0;
                d21 += a2 * v1;
                d22 += a2 * v2;
                d23 += a2 * v3;
                d30 += a3 * v0;
                d31 += a3 * v1;
                d32 += a3 * v2;
                d33 += a3 * v3;
            }
            kk += 2;
        }
        kk = 0usize;
        while kk < 32usize {
            #[unroll]
            for u in 0..2usize {
                let k = kk + u;
                let a0 = s[l_blk1 + r4_0 + k];
                let a1 = s[l_blk1 + r4_1 + k];
                let a2 = s[l_blk1 + r4_2 + k];
                let a3 = s[l_blk1 + r4_3 + k];
                let kb = blk_elems + k * POTRF_SMEM_STRIDE + lc;
                let v0 = s[kb];
                let v1 = s[kb + 1];
                let v2 = s[kb + 2];
                let v3 = s[kb + 3];
                d00 += a0 * v0;
                d01 += a0 * v1;
                d02 += a0 * v2;
                d03 += a0 * v3;
                d10 += a1 * v0;
                d11 += a1 * v1;
                d12 += a1 * v2;
                d13 += a1 * v3;
                d20 += a2 * v0;
                d21 += a2 * v1;
                d22 += a2 * v2;
                d23 += a2 * v3;
                d30 += a3 * v0;
                d31 += a3 * v1;
                d32 += a3 * v2;
                d33 += a3 * v3;
            }
            kk += 2;
        }
    } else {
        kk = w2 * 16;
        while kk < 32usize {
            #[unroll]
            for u in 0..2usize {
                let k = kk + u;
                let a0 = s[l_blk1 + r4_0 + k];
                let a1 = s[l_blk1 + r4_1 + k];
                let a2 = s[l_blk1 + r4_2 + k];
                let a3 = s[l_blk1 + r4_3 + k];
                let kb = 2usize * blk_elems + k * POTRF_SMEM_STRIDE + lc;
                let v0 = s[kb];
                let v1 = s[kb + 1];
                let v2 = s[kb + 2];
                let v3 = s[kb + 3];
                d00 += a0 * v0;
                d01 += a0 * v1;
                d02 += a0 * v2;
                d03 += a0 * v3;
                d10 += a1 * v0;
                d11 += a1 * v1;
                d12 += a1 * v2;
                d13 += a1 * v3;
                d20 += a2 * v0;
                d21 += a2 * v1;
                d22 += a2 * v2;
                d23 += a2 * v3;
                d30 += a3 * v0;
                d31 += a3 * v1;
                d32 += a3 * v2;
                d33 += a3 * v3;
            }
            kk += 2;
        }
    }
    sync_cube();
    let dst_blk = (3usize + br_sub * 3usize + bc_sub) * blk_elems;
    s[dst_blk + r4_0 + lc] = d00;
    s[dst_blk + r4_0 + lc + 1] = d01;
    s[dst_blk + r4_0 + lc + 2] = d02;
    s[dst_blk + r4_0 + lc + 3] = d03;
    s[dst_blk + r4_1 + lc] = d10;
    s[dst_blk + r4_1 + lc + 1] = d11;
    s[dst_blk + r4_1 + lc + 2] = d12;
    s[dst_blk + r4_1 + lc + 3] = d13;
    s[dst_blk + r4_2 + lc] = d20;
    s[dst_blk + r4_2 + lc + 1] = d21;
    s[dst_blk + r4_2 + lc + 2] = d22;
    s[dst_blk + r4_2 + lc + 3] = d23;
    s[dst_blk + r4_3 + lc] = d30;
    s[dst_blk + r4_3 + lc + 1] = d31;
    s[dst_blk + r4_3 + lc + 2] = d32;
    s[dst_blk + r4_3 + lc + 3] = d33;
    sync_cube();

    // C2. X_bl = -X_br * T_64 (warp-uniform br_sub -> zero warp divergence).
    d00 = zero;
    d01 = zero;
    d02 = zero;
    d03 = zero;
    d10 = zero;
    d11 = zero;
    d12 = zero;
    d13 = zero;
    d20 = zero;
    d21 = zero;
    d22 = zero;
    d23 = zero;
    d30 = zero;
    d31 = zero;
    d32 = zero;
    d33 = zero;
    let t_blk0 = (3usize + bc_sub) * blk_elems;
    let t_blk1 = (6usize + bc_sub) * blk_elems;
    if br_sub == 0 {
        kk = 0usize;
        while kk < 32usize {
            #[unroll]
            for u in 0..2usize {
                let k = kk + u;
                let a0 = s[5usize * blk_elems + r4_0 + k];
                let a1 = s[5usize * blk_elems + r4_1 + k];
                let a2 = s[5usize * blk_elems + r4_2 + k];
                let a3 = s[5usize * blk_elems + r4_3 + k];
                let kb = t_blk0 + k * POTRF_SMEM_STRIDE + lc;
                let v0 = s[kb];
                let v1 = s[kb + 1];
                let v2 = s[kb + 2];
                let v3 = s[kb + 3];
                d00 -= a0 * v0;
                d01 -= a0 * v1;
                d02 -= a0 * v2;
                d03 -= a0 * v3;
                d10 -= a1 * v0;
                d11 -= a1 * v1;
                d12 -= a1 * v2;
                d13 -= a1 * v3;
                d20 -= a2 * v0;
                d21 -= a2 * v1;
                d22 -= a2 * v2;
                d23 -= a2 * v3;
                d30 -= a3 * v0;
                d31 -= a3 * v1;
                d32 -= a3 * v2;
                d33 -= a3 * v3;
            }
            kk += 2;
        }
    } else {
        kk = 0usize;
        while kk < 32usize {
            #[unroll]
            for u in 0..2usize {
                let k = kk + u;
                let a0 = s[8usize * blk_elems + r4_0 + k];
                let a1 = s[8usize * blk_elems + r4_1 + k];
                let a2 = s[8usize * blk_elems + r4_2 + k];
                let a3 = s[8usize * blk_elems + r4_3 + k];
                let kb = t_blk0 + k * POTRF_SMEM_STRIDE + lc;
                let v0 = s[kb];
                let v1 = s[kb + 1];
                let v2 = s[kb + 2];
                let v3 = s[kb + 3];
                d00 -= a0 * v0;
                d01 -= a0 * v1;
                d02 -= a0 * v2;
                d03 -= a0 * v3;
                d10 -= a1 * v0;
                d11 -= a1 * v1;
                d12 -= a1 * v2;
                d13 -= a1 * v3;
                d20 -= a2 * v0;
                d21 -= a2 * v1;
                d22 -= a2 * v2;
                d23 -= a2 * v3;
                d30 -= a3 * v0;
                d31 -= a3 * v1;
                d32 -= a3 * v2;
                d33 -= a3 * v3;
            }
            kk += 2;
        }
        kk = 0usize;
        while kk < 32usize {
            #[unroll]
            for u in 0..2usize {
                let k = kk + u;
                let a0 = s[9usize * blk_elems + r4_0 + k];
                let a1 = s[9usize * blk_elems + r4_1 + k];
                let a2 = s[9usize * blk_elems + r4_2 + k];
                let a3 = s[9usize * blk_elems + r4_3 + k];
                let kb = t_blk1 + k * POTRF_SMEM_STRIDE + lc;
                let v0 = s[kb];
                let v1 = s[kb + 1];
                let v2 = s[kb + 2];
                let v3 = s[kb + 3];
                d00 -= a0 * v0;
                d01 -= a0 * v1;
                d02 -= a0 * v2;
                d03 -= a0 * v3;
                d10 -= a1 * v0;
                d11 -= a1 * v1;
                d12 -= a1 * v2;
                d13 -= a1 * v3;
                d20 -= a2 * v0;
                d21 -= a2 * v1;
                d22 -= a2 * v2;
                d23 -= a2 * v3;
                d30 -= a3 * v0;
                d31 -= a3 * v1;
                d32 -= a3 * v2;
                d33 -= a3 * v3;
            }
            kk += 2;
        }
    }
    sync_cube();
    s[dst_blk + r4_0 + lc] = d00;
    s[dst_blk + r4_0 + lc + 1] = d01;
    s[dst_blk + r4_0 + lc + 2] = d02;
    s[dst_blk + r4_0 + lc + 3] = d03;
    s[dst_blk + r4_1 + lc] = d10;
    s[dst_blk + r4_1 + lc + 1] = d11;
    s[dst_blk + r4_1 + lc + 2] = d12;
    s[dst_blk + r4_1 + lc + 3] = d13;
    s[dst_blk + r4_2 + lc] = d20;
    s[dst_blk + r4_2 + lc + 1] = d21;
    s[dst_blk + r4_2 + lc + 2] = d22;
    s[dst_blk + r4_2 + lc + 3] = d23;
    s[dst_blk + r4_3 + lc] = d30;
    s[dst_blk + r4_3 + lc + 1] = d31;
    s[dst_blk + r4_3 + lc + 2] = d32;
    s[dst_blk + r4_3 + lc + 3] = d33;
    sync_cube();

    // Phase D: Single 100% coalesced vec4 store of all 16 blocks (10 lower + 6 zero upper) to inv_out.
    let sr = lane >> 3;
    let lr = (lane & 7) * 4;
    let sr_base = sr * (sr + 1) / 2;
    let lr_s0 = lr * POTRF_SMEM_STRIDE;
    let lr_s1 = (lr + 1) * POTRF_SMEM_STRIDE;
    let lr_s2 = (lr + 2) * POTRF_SMEM_STRIDE;
    let lr_s3 = (lr + 3) * POTRF_SMEM_STRIDE;
    let mut c = warp;
    while c < 128usize {
        let sc = c >> 5;
        let lc_out = c & 31;
        if sc <= sr {
            let base = (sr_base + sc) * blk_elems + lc_out;
            let mut v = Vector::<F, Const<4>>::empty();
            v.insert(0usize, s[base + lr_s0]);
            v.insert(1usize, s[base + lr_s1]);
            v.insert(2usize, s[base + lr_s2]);
            v.insert(3usize, s[base + lr_s3]);
            inv_out[c * 32 + lane] = v;
        } else {
            inv_out[c * 32 + lane] = zero4;
        }
        c += 8;
    }
}

/// In-place `vec4` right triangular panel multiply `B <- B * inv_l^T` (`B` is `m x 128`, `inv_l`
/// is `128 x 128` lower-triangular col-major with exact zeros in the strict upper triangle).
///
/// Each 256-thread CTA owns a `32 x 128` slice of `B` in `16 KB` SMEM + `8 KB` `inv_l` staging
/// (`24 KB` total -> 4 CTAs/SM), computing pure `vec4` parallel FMAs with zero serial shuffles.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trmm_right_128_vec4_kernel<F: Float + CubeElement>(
    inv_l: &[Vector<F, Const<4>>],
    b: &mut [Vector<F, Const<4>>],
    b_off4_u32: u32,
    ldb4_u32: u32,
    m4_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let m4 = m4_u32 as usize;
    let b_off4 = b_off4_u32 as usize;
    let ldb4 = ldb4_u32 as usize;
    let row0_4 = (CUBE_POS_X as usize) * 8;
    if row0_4 >= m4 {
        terminate!();
    }

    let zero4 = Vector::<F, Const<4>>::new(F::new(0.0_f32));
    let mut sb = Shared::<[Vector<F, Const<4>>]>::new_slice(1024usize); // 128 cols x 8 vec4 rows (16 KB)
    let mut s_inv = Shared::<[Vector<F, Const<4>>]>::new_slice(512usize); // 16 k-cols x 32 vec4 rows (8 KB)

    // Coalesced vec4 load of B[row0..row0+32, 0..128] into sb[c * 8 + r4].
    let r4 = tid & 7;
    let c_init = tid >> 3;
    let g_r4 = row0_4 + r4;
    if g_r4 < m4 {
        let mut c = c_init;
        while c < 128usize {
            sb[c * 8 + r4] = b[b_off4 + c * ldb4 + g_r4];
            c += 32;
        }
    } else {
        let mut c = c_init;
        while c < 128usize {
            sb[c * 8 + r4] = zero4;
            c += 32;
        }
    }
    sync_cube();

    let tx = tid & 7; // 0..7 -> vec4 row (4 rows)
    let ty = tid >> 3; // 0..31 -> 4 output columns (ty*4..ty*4+3)
    let c4_ld = tid & 31;
    let kk_ld = tid >> 5;

    let mut acc0 = zero4;
    let mut acc1 = zero4;
    let mut acc2 = zero4;
    let mut acc3 = zero4;

    let mut k0 = 0usize;
    while k0 < 128usize {
        s_inv[kk_ld * 32 + c4_ld] = inv_l[(k0 + kk_ld) * 32 + c4_ld];
        s_inv[(kk_ld + 8) * 32 + c4_ld] = inv_l[(k0 + kk_ld + 8) * 32 + c4_ld];
        sync_cube();

        if ty * 4 + 3 >= k0 {
            #[unroll]
            for kk in 0..16usize {
                let b_vec = sb[(k0 + kk) * 8 + tx];
                let iv = s_inv[kk * 32 + ty];
                acc0 = fma(b_vec, Vector::<F, Const<4>>::new(iv.extract(0usize)), acc0);
                acc1 = fma(b_vec, Vector::<F, Const<4>>::new(iv.extract(1usize)), acc1);
                acc2 = fma(b_vec, Vector::<F, Const<4>>::new(iv.extract(2usize)), acc2);
                acc3 = fma(b_vec, Vector::<F, Const<4>>::new(iv.extract(3usize)), acc3);
            }
        }
        sync_cube();
        k0 += 16;
    }

    if g_r4 < m4 {
        let c0 = ty * 4;
        b[b_off4 + c0 * ldb4 + g_r4] = acc0;
        b[b_off4 + (c0 + 1) * ldb4 + g_r4] = acc1;
        b[b_off4 + (c0 + 2) * ldb4 + g_r4] = acc2;
        b[b_off4 + (c0 + 3) * ldb4 + g_r4] = acc3;
    }
}

/// In-place `vec4` left triangular panel multiply `B <- inv_ut * B` (`B` is `128 x n`, `inv_ut`
/// is `128 x 128` lower-triangular col-major `inv(U11)^T` with exact zeros in the strict upper
/// triangle).
///
/// Each 256-thread CTA owns a `128 x 32` slice of `B` in `16 KB` SMEM + `8 KB` `inv_ut` staging
/// (`24 KB` total -> 4 CTAs/SM).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trmm_left_128_vec4_kernel<F: Float + CubeElement>(
    inv_ut: &[Vector<F, Const<4>>],
    b: &mut [Vector<F, Const<4>>],
    b_off4_u32: u32,
    ldb4_u32: u32,
    n_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let n = n_u32 as usize;
    let b_off4 = b_off4_u32 as usize;
    let ldb4 = ldb4_u32 as usize;
    let col0 = (CUBE_POS_X as usize) * 32;
    if col0 >= n {
        terminate!();
    }

    let zero4 = Vector::<F, Const<4>>::new(F::new(0.0_f32));
    let mut sb = Shared::<[Vector<F, Const<4>>]>::new_slice(1024usize); // 32 cols x 32 vec4 rows (16 KB)
    let mut s_inv = Shared::<[Vector<F, Const<4>>]>::new_slice(512usize); // 16 k-cols x 32 vec4 rows (8 KB)

    // Coalesced vec4 load of B[0..128, col0..col0+32] into sb[c * 32 + r4].
    let r4 = tid & 31;
    let c_init = tid >> 5;
    let mut c = c_init;
    while c < 32usize {
        if col0 + c < n {
            sb[c * 32 + r4] = b[b_off4 + (col0 + c) * ldb4 + r4];
        } else {
            sb[c * 32 + r4] = zero4;
        }
        c += 8;
    }
    sync_cube();

    let tx = tid & 31; // 0..31 -> vec4 output row (4 rows)
    let ty = tid >> 5; // 0..7 -> 4 output cols (ty*4..ty*4+3)
    let c0 = ty * 4;

    let mut acc0 = zero4;
    let mut acc1 = zero4;
    let mut acc2 = zero4;
    let mut acc3 = zero4;

    let mut k0 = 0usize;
    while k0 < 128usize {
        s_inv[ty * 32 + tx] = inv_ut[(k0 + ty) * 32 + tx];
        s_inv[(ty + 8) * 32 + tx] = inv_ut[(k0 + ty + 8) * 32 + tx];
        sync_cube();

        if tx * 4 + 3 >= k0 {
            #[unroll]
            for kk4 in 0..4usize {
                let k4 = (k0 >> 2) + kk4;
                let b0 = sb[c0 * 32 + k4];
                let b1 = sb[(c0 + 1) * 32 + k4];
                let b2 = sb[(c0 + 2) * 32 + k4];
                let b3 = sb[(c0 + 3) * 32 + k4];
                let a0 = s_inv[(kk4 * 4) * 32 + tx];
                let a1 = s_inv[(kk4 * 4 + 1) * 32 + tx];
                let a2 = s_inv[(kk4 * 4 + 2) * 32 + tx];
                let a3 = s_inv[(kk4 * 4 + 3) * 32 + tx];
                acc0 = fma(a0, Vector::<F, Const<4>>::new(b0.extract(0usize)), acc0);
                acc0 = fma(a1, Vector::<F, Const<4>>::new(b0.extract(1usize)), acc0);
                acc0 = fma(a2, Vector::<F, Const<4>>::new(b0.extract(2usize)), acc0);
                acc0 = fma(a3, Vector::<F, Const<4>>::new(b0.extract(3usize)), acc0);

                acc1 = fma(a0, Vector::<F, Const<4>>::new(b1.extract(0usize)), acc1);
                acc1 = fma(a1, Vector::<F, Const<4>>::new(b1.extract(1usize)), acc1);
                acc1 = fma(a2, Vector::<F, Const<4>>::new(b1.extract(2usize)), acc1);
                acc1 = fma(a3, Vector::<F, Const<4>>::new(b1.extract(3usize)), acc1);

                acc2 = fma(a0, Vector::<F, Const<4>>::new(b2.extract(0usize)), acc2);
                acc2 = fma(a1, Vector::<F, Const<4>>::new(b2.extract(1usize)), acc2);
                acc2 = fma(a2, Vector::<F, Const<4>>::new(b2.extract(2usize)), acc2);
                acc2 = fma(a3, Vector::<F, Const<4>>::new(b2.extract(3usize)), acc2);

                acc3 = fma(a0, Vector::<F, Const<4>>::new(b3.extract(0usize)), acc3);
                acc3 = fma(a1, Vector::<F, Const<4>>::new(b3.extract(1usize)), acc3);
                acc3 = fma(a2, Vector::<F, Const<4>>::new(b3.extract(2usize)), acc3);
                acc3 = fma(a3, Vector::<F, Const<4>>::new(b3.extract(3usize)), acc3);
            }
        }
        sync_cube();
        k0 += 16;
    }

    if col0 + c0 < n {
        b[b_off4 + (col0 + c0) * ldb4 + tx] = acc0;
    }
    if col0 + c0 + 1 < n {
        b[b_off4 + (col0 + c0 + 1) * ldb4 + tx] = acc1;
    }
    if col0 + c0 + 2 < n {
        b[b_off4 + (col0 + c0 + 2) * ldb4 + tx] = acc2;
    }
    if col0 + c0 + 3 < n {
        b[b_off4 + (col0 + c0 + 3) * ldb4 + tx] = acc3;
    }
}

/// Fully SMEM-resident `n <= 128` lower-triangular Cholesky kernel (`f32`, 8 warps = 256 threads).
///
/// Stores all 10 lower-triangle `32x32` blocks padded to `32x33` in `10 * 32 * 33 * 4 = 42.24 KB`
/// of shared memory (`< 48 KB` on CUDA and desktop Vulkan SPIR-V). Combines:
/// - **warp-0 register-resident `potrf_32`** (zero `sync_cube()`, zero SMEM traffic, 1-Newton `rsqrt`);
/// - **8-warp `plane_shuffle` TRSM** (4 rows/warp, reading reciprocal diagonals from row-32 padding);
/// - **8-warp `2x2` micro-tiled SYRK/GEMM** (1.0 FMA per SMEM load);
/// - **optional fused `trtri_128` epilogue** (`write_inv == true`) inverting `L11` in SMEM to feed
///   [`trmm_right_128_vec4_kernel`].
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_range_contains
)]
fn potrf_128_smem_kernel<F: Float + CubeElement>(
    a: &mut [F],
    info: &mut [i32],
    inv_out: &mut [Vector<F, Const<4>>],
    a_offset: u32,
    global_col_base: u32,
    n_u32: u32,
    lda_u32: u32,
    #[comptime] write_inv: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * POTRF_BLOCK_SIZE + lane;
    let a_off = a_offset as usize;
    let g_base = global_col_base as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;

    let mut s_flag = Shared::<[i32]>::new_slice(1usize);
    if tid == 0 {
        s_flag[0] = info[0];
    }
    sync_cube();
    if s_flag[0] != 0 {
        terminate!();
    }

    let blk_elems = comptime!(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
    let mut s = Shared::<[F]>::new_slice(10usize * blk_elems);

    let n_blks = n.div_ceil(POTRF_BLOCK_SIZE);

    // 1. Coalesced load of all lower-triangle 32x32 blocks into SMEM once.
    let mut br = 0usize;
    while br < n_blks {
        let r_start = br * POTRF_BLOCK_SIZE;
        let rem_r = n - r_start;
        let mut nr = rem_r;
        if nr > POTRF_BLOCK_SIZE {
            nr = POTRF_BLOCK_SIZE;
        }
        let mut bc = 0usize;
        while bc <= br {
            let c_start = bc * POTRF_BLOCK_SIZE;
            let rem_c = n - c_start;
            let mut nc = rem_c;
            if nc > POTRF_BLOCK_SIZE {
                nc = POTRF_BLOCK_SIZE;
            }
            let base = (br * (br + 1) / 2 + bc) * blk_elems;
            if br == bc {
                if lane < nr {
                    let mut c = warp;
                    while c < nc {
                        if lane >= c {
                            s[base + c * POTRF_SMEM_STRIDE + lane] =
                                a[a_off + (r_start + lane) + (c_start + c) * lda];
                        }
                        c += 8;
                    }
                }
            } else {
                // Off-diagonal block: bc < br guarantees nc == 32; store row-major s[base + r*33 + c].
                let mut c = warp;
                while c < POTRF_BLOCK_SIZE {
                    s[base + lane * POTRF_SMEM_STRIDE + c] = if lane < nr {
                        a[a_off + (r_start + lane) + (c_start + c) * lda]
                    } else {
                        F::new(0.0_f32)
                    };
                    c += 8;
                }
            }
            bc += 1;
        }
        br += 1;
    }
    sync_cube();

    // 2. Right-looking 4-block Cholesky entirely inside SMEM.
    let mut b = 0usize;
    while b < n_blks {
        let b_start = b * POTRF_BLOCK_SIZE;
        let rem_b = n - b_start;
        let mut nb = rem_b;
        if nb > POTRF_BLOCK_SIZE {
            nb = POTRF_BLOCK_SIZE;
        }
        let diag_base = (b * (b + 1) / 2 + b) * blk_elems;

        // 2a. Factor diagonal 32x32 block in warp-0 registers (zero sync_cube inside 32x32).
        // When `write_inv` is enabled, warps 1..7 simultaneously invert and store the finalized
        // prior blocks during `b = 1, 2, 3` (all <=32 steps, hiding behind warp-0 `potrf_32`):
        //   - Warps 1..4: 4-warp `trtri_32` on `L[prev_b, prev_b]` (<=32 shuffle steps)
        //   - Warps 5..6: 4x4 GEMM for `T_10` (`b=2`) and `X[1,0]` (`b=3`)
        //   - Warp 7:     coalesced stores of all finalized blocks from column `prev_b`
        if comptime!(write_inv) {
            if b == 0 {
                if warp == 0 {
                    potrf_32_warp0_lower_reg(
                        &mut s,
                        diag_base,
                        info,
                        0usize,
                        &mut s_flag,
                        g_base + b_start,
                        nb,
                        true,
                    );
                }
                sync_cube();
                if s_flag[0] != 0 {
                    break;
                }
            } else {
                let prev_b = b - 1;
                let prev_db = (prev_b * (prev_b + 1) / 2 + prev_b) * blk_elems;
                let pb_start = prev_b * POTRF_BLOCK_SIZE;
                let lane_stride = lane * POTRF_SMEM_STRIDE;
                let zero = F::new(0.0_f32);
                let one = F::new(1.0_f32);
                let mut x0 = zero;
                let mut x1 = zero;
                let mut x2 = zero;
                let mut x3 = zero;
                let mut x4 = zero;
                let mut x5 = zero;
                let mut x6 = zero;
                let mut x7 = zero;
                let mut y0 = zero;
                let mut y1 = zero;
                let mut y2 = zero;
                let mut y3 = zero;
                let mut y4 = zero;
                let mut y5 = zero;
                let mut y6 = zero;
                let mut y7 = zero;

                if warp == 0 {
                    potrf_32_warp0_lower_reg(
                        &mut s,
                        diag_base,
                        info,
                        0usize,
                        &mut s_flag,
                        g_base + b_start,
                        nb,
                        true,
                    );
                } else if warp < 5 {
                    let w_loc = warp - 1;
                    let db_col = prev_db + lane_stride;
                    let inv_self = s[prev_db + lane_stride + POTRF_BLOCK_SIZE];
                    let r_a = w_loc * 8;
                    let k_a = r_a + 8;
                    x0 = select(lane == r_a, one, zero);
                    x1 = select(lane == r_a + 1, one, zero);
                    x2 = select(lane == r_a + 2, one, zero);
                    x3 = select(lane == r_a + 3, one, zero);
                    x4 = select(lane == r_a + 4, one, zero);
                    x5 = select(lane == r_a + 5, one, zero);
                    x6 = select(lane == r_a + 6, one, zero);
                    x7 = select(lane == r_a + 7, one, zero);
                    let mut step = 0usize;
                    while step < k_a {
                        let k = k_a - 1 - step;
                        if lane == k {
                            x0 *= inv_self;
                            x1 *= inv_self;
                            x2 *= inv_self;
                            x3 *= inv_self;
                            x4 *= inv_self;
                            x5 *= inv_self;
                            x6 *= inv_self;
                            x7 *= inv_self;
                        }
                        let k_u32 = k as u32;
                        let xk0 = plane_shuffle(x0, k_u32);
                        let xk1 = plane_shuffle(x1, k_u32);
                        let xk2 = plane_shuffle(x2, k_u32);
                        let xk3 = plane_shuffle(x3, k_u32);
                        let xk4 = plane_shuffle(x4, k_u32);
                        let xk5 = plane_shuffle(x5, k_u32);
                        let xk6 = plane_shuffle(x6, k_u32);
                        let xk7 = plane_shuffle(x7, k_u32);
                        if lane < k {
                            let l_kc = s[db_col + k];
                            x0 -= l_kc * xk0;
                            x1 -= l_kc * xk1;
                            x2 -= l_kc * xk2;
                            x3 -= l_kc * xk3;
                            x4 -= l_kc * xk4;
                            x5 -= l_kc * xk5;
                            x6 -= l_kc * xk6;
                            x7 -= l_kc * xk7;
                        }
                        step += 1;
                    }
                } else if warp < 7 {
                    let w2 = warp - 5;
                    let rb = lane & 7;
                    let lc = (w2 * 4 + (lane >> 3)) * 4;
                    let r4_0 = rb * POTRF_SMEM_STRIDE;
                    let r4_1 = (rb + 8) * POTRF_SMEM_STRIDE;
                    let r4_2 = (rb + 16) * POTRF_SMEM_STRIDE;
                    let r4_3 = (rb + 24) * POTRF_SMEM_STRIDE;
                    if b == 2 {
                        // Compute T_10 = L[1,0] * X[0,0] (`s[1] * s[0]`).
                        let mut kk = w2 * 16;
                        while kk < 32usize {
                            #[unroll]
                            for u in 0..2usize {
                                let k = kk + u;
                                let a0 = s[blk_elems + r4_0 + k];
                                let a1 = s[blk_elems + r4_1 + k];
                                let a2 = s[blk_elems + r4_2 + k];
                                let a3 = s[blk_elems + r4_3 + k];
                                let kb = k * POTRF_SMEM_STRIDE + lc;
                                let v0 = s[kb];
                                let v1 = s[kb + 1];
                                let v2 = s[kb + 2];
                                let v3 = s[kb + 3];
                                x0 += a0 * v0;
                                x1 += a0 * v1;
                                x2 += a0 * v2;
                                x3 += a0 * v3;
                                x4 += a1 * v0;
                                x5 += a1 * v1;
                                x6 += a1 * v2;
                                x7 += a1 * v3;
                                y0 += a2 * v0;
                                y1 += a2 * v1;
                                y2 += a2 * v2;
                                y3 += a2 * v3;
                                y4 += a3 * v0;
                                y5 += a3 * v1;
                                y6 += a3 * v2;
                                y7 += a3 * v3;
                            }
                            kk += 2;
                        }
                    } else if b == 3 {
                        // Compute X[1,0] = -X[1,1] * T_10 (`-s[2] * s[1]`).
                        let mut kk = 0usize;
                        while kk < 32usize {
                            #[unroll]
                            for u in 0..2usize {
                                let k = kk + u;
                                let a0 = s[2usize * blk_elems + r4_0 + k];
                                let a1 = s[2usize * blk_elems + r4_1 + k];
                                let a2 = s[2usize * blk_elems + r4_2 + k];
                                let a3 = s[2usize * blk_elems + r4_3 + k];
                                let kb = blk_elems + k * POTRF_SMEM_STRIDE + lc;
                                let v0 = s[kb];
                                let v1 = s[kb + 1];
                                let v2 = s[kb + 2];
                                let v3 = s[kb + 3];
                                x0 -= a0 * v0;
                                x1 -= a0 * v1;
                                x2 -= a0 * v2;
                                x3 -= a0 * v3;
                                x4 -= a1 * v0;
                                x5 -= a1 * v1;
                                x6 -= a1 * v2;
                                x7 -= a1 * v3;
                                y0 -= a2 * v0;
                                y1 -= a2 * v1;
                                y2 -= a2 * v2;
                                y3 -= a2 * v3;
                                y4 -= a3 * v0;
                                y5 -= a3 * v1;
                                y6 -= a3 * v2;
                                y7 -= a3 * v3;
                            }
                            kk += 2;
                        }
                    }
                } else {
                    // Warp 7: store all finalized blocks in block-column `prev_b`.
                    let mut c = 0usize;
                    while c < POTRF_BLOCK_SIZE {
                        if lane >= c {
                            a[a_off + (pb_start + lane) + (pb_start + c) * lda] =
                                s[prev_db + c * POTRF_SMEM_STRIDE + lane];
                        }
                        if b == 1 {
                            a[a_off + (64usize + lane) + c * lda] =
                                s[3usize * blk_elems + lane_stride + c];
                            a[a_off + (96usize + lane) + c * lda] =
                                s[6usize * blk_elems + lane_stride + c];
                        } else if b == 2 {
                            a[a_off + (32usize + lane) + c * lda] = s[blk_elems + lane_stride + c];
                            a[a_off + (64usize + lane) + (32usize + c) * lda] =
                                s[4usize * blk_elems + lane_stride + c];
                            a[a_off + (96usize + lane) + (32usize + c) * lda] =
                                s[7usize * blk_elems + lane_stride + c];
                        } else {
                            a[a_off + (96usize + lane) + (64usize + c) * lda] =
                                s[8usize * blk_elems + lane_stride + c];
                        }
                        c += 1;
                    }
                }
                sync_cube();
                if s_flag[0] != 0 {
                    break;
                }
                // Commit overlapped inverse blocks into SMEM (not touched by current step 2b/2c).
                if warp >= 1 && warp < 5 {
                    let w_loc = warp - 1;
                    let db_row = prev_db + lane;
                    let r_a = w_loc * 8;
                    s[db_row + r_a * POTRF_SMEM_STRIDE] = x0;
                    s[db_row + (r_a + 1) * POTRF_SMEM_STRIDE] = x1;
                    s[db_row + (r_a + 2) * POTRF_SMEM_STRIDE] = x2;
                    s[db_row + (r_a + 3) * POTRF_SMEM_STRIDE] = x3;
                    s[db_row + (r_a + 4) * POTRF_SMEM_STRIDE] = x4;
                    s[db_row + (r_a + 5) * POTRF_SMEM_STRIDE] = x5;
                    s[db_row + (r_a + 6) * POTRF_SMEM_STRIDE] = x6;
                    s[db_row + (r_a + 7) * POTRF_SMEM_STRIDE] = x7;
                } else if warp >= 5 && warp < 7 && b >= 2 {
                    let w2 = warp - 5;
                    let rb = lane & 7;
                    let lc = (w2 * 4 + (lane >> 3)) * 4;
                    let r4_0 = rb * POTRF_SMEM_STRIDE;
                    let r4_1 = (rb + 8) * POTRF_SMEM_STRIDE;
                    let r4_2 = (rb + 16) * POTRF_SMEM_STRIDE;
                    let r4_3 = (rb + 24) * POTRF_SMEM_STRIDE;
                    s[blk_elems + r4_0 + lc] = x0;
                    s[blk_elems + r4_0 + lc + 1] = x1;
                    s[blk_elems + r4_0 + lc + 2] = x2;
                    s[blk_elems + r4_0 + lc + 3] = x3;
                    s[blk_elems + r4_1 + lc] = x4;
                    s[blk_elems + r4_1 + lc + 1] = x5;
                    s[blk_elems + r4_1 + lc + 2] = x6;
                    s[blk_elems + r4_1 + lc + 3] = x7;
                    s[blk_elems + r4_2 + lc] = y0;
                    s[blk_elems + r4_2 + lc + 1] = y1;
                    s[blk_elems + r4_2 + lc + 2] = y2;
                    s[blk_elems + r4_2 + lc + 3] = y3;
                    s[blk_elems + r4_3 + lc] = y4;
                    s[blk_elems + r4_3 + lc + 1] = y5;
                    s[blk_elems + r4_3 + lc + 2] = y6;
                    s[blk_elems + r4_3 + lc + 3] = y7;
                }
            }
        } else {
            if warp == 0 {
                potrf_32_warp0_lower_reg(
                    &mut s,
                    diag_base,
                    info,
                    0usize,
                    &mut s_flag,
                    g_base + b_start,
                    nb,
                    true,
                );
            }
            sync_cube();
            if s_flag[0] != 0 {
                break;
            }
        }

        if b + 1 < n_blks {
            potrf_128_smem_trsm_syrk_step(&mut s, b, n_blks, diag_base, lane, warp, tid);
        }

        b += 1;
    }

    // 3. Coalesced 8-warp store of factored lower-triangle blocks (diagonal + off-diagonal).
    if s_flag[0] == 0 {
        if comptime!(write_inv) {
            // Blocks 0..8 were already stored by Warp 7 during b = 1..3; store only (3,3)=s[9].
            let mut c = warp;
            while c < POTRF_BLOCK_SIZE {
                if lane >= c {
                    a[a_off + (96usize + lane) + (96usize + c) * lda] =
                        s[9usize * blk_elems + c * POTRF_SMEM_STRIDE + lane];
                }
                c += 8;
            }
            // Make X[2,2] (s[5]) and X[1,0] (s[1]) written at b = 3 visible to all warps.
            sync_cube();
            trtri_128_tail_epilogue(&mut s, inv_out, false);
        } else {
            let mut sr = 0usize;
            while sr < n_blks {
                let r_start = sr * POTRF_BLOCK_SIZE;
                let rem_r = n - r_start;
                let mut nr = rem_r;
                if nr > POTRF_BLOCK_SIZE {
                    nr = POTRF_BLOCK_SIZE;
                }
                if lane < nr {
                    let mut sc = 0usize;
                    while sc <= sr {
                        let c_start = sc * POTRF_BLOCK_SIZE;
                        let base = (sr * (sr + 1) / 2 + sc) * blk_elems;
                        if sr == sc {
                            let mut c = warp;
                            while c < nr {
                                if lane >= c {
                                    a[a_off + (r_start + lane) + (c_start + c) * lda] =
                                        s[base + c * POTRF_SMEM_STRIDE + lane];
                                }
                                c += 8;
                            }
                        } else {
                            let mut c = warp;
                            while c < POTRF_BLOCK_SIZE {
                                a[a_off + (r_start + lane) + (c_start + c) * lda] =
                                    s[base + lane * POTRF_SMEM_STRIDE + c];
                                c += 8;
                            }
                        }
                        sc += 1;
                    }
                }
                sr += 1;
            }
        }
    }
}

/// Shared steps 2b (plane-shuffle TRSM) and 2c (fused 2x2 micro-tiled SYRK/GEMM) for SMEM-resident
/// `n <= 128` Cholesky (`potrf_128_smem_kernel` and `potrf_128_smem_noinv_impl`).
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn potrf_128_smem_trsm_syrk_step<F: Float>(
    s: &mut Shared<[F]>,
    b: usize,
    n_blks: usize,
    diag_base: usize,
    lane: usize,
    warp: usize,
    tid: usize,
) {
    let blk_elems = comptime!(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
    let tx = tid & 15;
    let ty = tid >> 4;
    let r0 = warp;
    let r1 = warp + 8;
    let r2 = warp + 16;
    let r3 = warp + 24;

    // 2b. Solve L[br, b] <- A[br, b] * L[b, b]^{-T} for all br > b in a single 32-step
    // pass across all 8 warps (cutting serial shuffle steps from 192 to 96 for n=128).
    let inv_self = s[diag_base + lane * POTRF_SMEM_STRIDE + POTRF_BLOCK_SIZE];
    let rem_blks = n_blks - (b + 1);
    if rem_blks == 3 {
        let blk1 = blk_elems;
        let blk2 = 3usize * blk_elems;
        let blk3 = 6usize * blk_elems;
        let o0 = r0 * POTRF_SMEM_STRIDE + lane;
        let o1 = r1 * POTRF_SMEM_STRIDE + lane;
        let o2 = r2 * POTRF_SMEM_STRIDE + lane;
        let o3 = r3 * POTRF_SMEM_STRIDE + lane;

        let mut x0 = s[blk1 + o0];
        let mut x1 = s[blk1 + o1];
        let mut x2 = s[blk1 + o2];
        let mut x3 = s[blk1 + o3];
        let mut y0 = s[blk2 + o0];
        let mut y1 = s[blk2 + o1];
        let mut y2 = s[blk2 + o2];
        let mut y3 = s[blk2 + o3];
        let mut z0 = s[blk3 + o0];
        let mut z1 = s[blk3 + o1];
        let mut z2 = s[blk3 + o2];
        let mut z3 = s[blk3 + o3];

        let mut kk = 0usize;
        while kk < POTRF_BLOCK_SIZE {
            if lane == kk {
                x0 *= inv_self;
                x1 *= inv_self;
                x2 *= inv_self;
                x3 *= inv_self;
                y0 *= inv_self;
                y1 *= inv_self;
                y2 *= inv_self;
                y3 *= inv_self;
                z0 *= inv_self;
                z1 *= inv_self;
                z2 *= inv_self;
                z3 *= inv_self;
            }
            let k_u32 = kk as u32;
            let xk0 = plane_shuffle(x0, k_u32);
            let xk1 = plane_shuffle(x1, k_u32);
            let xk2 = plane_shuffle(x2, k_u32);
            let xk3 = plane_shuffle(x3, k_u32);
            let yk0 = plane_shuffle(y0, k_u32);
            let yk1 = plane_shuffle(y1, k_u32);
            let yk2 = plane_shuffle(y2, k_u32);
            let yk3 = plane_shuffle(y3, k_u32);
            let zk0 = plane_shuffle(z0, k_u32);
            let zk1 = plane_shuffle(z1, k_u32);
            let zk2 = plane_shuffle(z2, k_u32);
            let zk3 = plane_shuffle(z3, k_u32);
            if lane > kk {
                let l_ck = s[diag_base + kk * POTRF_SMEM_STRIDE + lane];
                x0 -= l_ck * xk0;
                x1 -= l_ck * xk1;
                x2 -= l_ck * xk2;
                x3 -= l_ck * xk3;
                y0 -= l_ck * yk0;
                y1 -= l_ck * yk1;
                y2 -= l_ck * yk2;
                y3 -= l_ck * yk3;
                z0 -= l_ck * zk0;
                z1 -= l_ck * zk1;
                z2 -= l_ck * zk2;
                z3 -= l_ck * zk3;
            }
            kk += 1;
        }

        s[blk1 + o0] = x0;
        s[blk1 + o1] = x1;
        s[blk1 + o2] = x2;
        s[blk1 + o3] = x3;
        s[blk2 + o0] = y0;
        s[blk2 + o1] = y1;
        s[blk2 + o2] = y2;
        s[blk2 + o3] = y3;
        s[blk3 + o0] = z0;
        s[blk3 + o1] = z1;
        s[blk3 + o2] = z2;
        s[blk3 + o3] = z3;
    } else if rem_blks == 2 {
        let r_a = b + 1;
        let r_b = b + 2;
        let blk1 = (r_a * (r_a + 1) / 2 + b) * blk_elems;
        let blk2 = (r_b * (r_b + 1) / 2 + b) * blk_elems;
        let o0 = r0 * POTRF_SMEM_STRIDE + lane;
        let o1 = r1 * POTRF_SMEM_STRIDE + lane;
        let o2 = r2 * POTRF_SMEM_STRIDE + lane;
        let o3 = r3 * POTRF_SMEM_STRIDE + lane;

        let mut x0 = s[blk1 + o0];
        let mut x1 = s[blk1 + o1];
        let mut x2 = s[blk1 + o2];
        let mut x3 = s[blk1 + o3];
        let mut y0 = s[blk2 + o0];
        let mut y1 = s[blk2 + o1];
        let mut y2 = s[blk2 + o2];
        let mut y3 = s[blk2 + o3];

        let mut kk = 0usize;
        while kk < POTRF_BLOCK_SIZE {
            if lane == kk {
                x0 *= inv_self;
                x1 *= inv_self;
                x2 *= inv_self;
                x3 *= inv_self;
                y0 *= inv_self;
                y1 *= inv_self;
                y2 *= inv_self;
                y3 *= inv_self;
            }
            let k_u32 = kk as u32;
            let xk0 = plane_shuffle(x0, k_u32);
            let xk1 = plane_shuffle(x1, k_u32);
            let xk2 = plane_shuffle(x2, k_u32);
            let xk3 = plane_shuffle(x3, k_u32);
            let yk0 = plane_shuffle(y0, k_u32);
            let yk1 = plane_shuffle(y1, k_u32);
            let yk2 = plane_shuffle(y2, k_u32);
            let yk3 = plane_shuffle(y3, k_u32);
            if lane > kk {
                let l_ck = s[diag_base + kk * POTRF_SMEM_STRIDE + lane];
                x0 -= l_ck * xk0;
                x1 -= l_ck * xk1;
                x2 -= l_ck * xk2;
                x3 -= l_ck * xk3;
                y0 -= l_ck * yk0;
                y1 -= l_ck * yk1;
                y2 -= l_ck * yk2;
                y3 -= l_ck * yk3;
            }
            kk += 1;
        }

        s[blk1 + o0] = x0;
        s[blk1 + o1] = x1;
        s[blk1 + o2] = x2;
        s[blk1 + o3] = x3;
        s[blk2 + o0] = y0;
        s[blk2 + o1] = y1;
        s[blk2 + o2] = y2;
        s[blk2 + o3] = y3;
    } else {
        let r_a = b + 1;
        let blk1 = (r_a * (r_a + 1) / 2 + b) * blk_elems;
        let o0 = r0 * POTRF_SMEM_STRIDE + lane;
        let o1 = r1 * POTRF_SMEM_STRIDE + lane;
        let o2 = r2 * POTRF_SMEM_STRIDE + lane;
        let o3 = r3 * POTRF_SMEM_STRIDE + lane;

        let mut x0 = s[blk1 + o0];
        let mut x1 = s[blk1 + o1];
        let mut x2 = s[blk1 + o2];
        let mut x3 = s[blk1 + o3];

        let mut kk = 0usize;
        while kk < POTRF_BLOCK_SIZE {
            if lane == kk {
                x0 *= inv_self;
                x1 *= inv_self;
                x2 *= inv_self;
                x3 *= inv_self;
            }
            let k_u32 = kk as u32;
            let xk0 = plane_shuffle(x0, k_u32);
            let xk1 = plane_shuffle(x1, k_u32);
            let xk2 = plane_shuffle(x2, k_u32);
            let xk3 = plane_shuffle(x3, k_u32);
            if lane > kk {
                let l_ck = s[diag_base + kk * POTRF_SMEM_STRIDE + lane];
                x0 -= l_ck * xk0;
                x1 -= l_ck * xk1;
                x2 -= l_ck * xk2;
                x3 -= l_ck * xk3;
            }
            kk += 1;
        }

        s[blk1 + o0] = x0;
        s[blk1 + o1] = x1;
        s[blk1 + o2] = x2;
        s[blk1 + o3] = x3;
    }
    sync_cube();

    // 2c. Trailing in-SMEM SYRK/GEMM: A[ur, uc] -= L[ur, b] * L[uc, b]^T for b < uc <= ur.
    let tx_row0 = tx * POTRF_SMEM_STRIDE;
    let tx_row1 = (tx + 16) * POTRF_SMEM_STRIDE;
    let ty_row0 = ty * POTRF_SMEM_STRIDE;
    let ty_row1 = (ty + 16) * POTRF_SMEM_STRIDE;
    if rem_blks == 3 {
        let blk1 = blk_elems;
        let blk2 = 3usize * blk_elems;
        let blk3 = 6usize * blk_elems;
        // Pass 1: uc = 1, ur = 1, 2, 3 (shares B = blk1).
        let mut d00 = F::new(0.0_f32);
        let mut d10 = F::new(0.0_f32);
        let mut d01 = F::new(0.0_f32);
        let mut d11 = F::new(0.0_f32);
        let mut e00 = F::new(0.0_f32);
        let mut e10 = F::new(0.0_f32);
        let mut e01 = F::new(0.0_f32);
        let mut e11 = F::new(0.0_f32);
        let mut f00 = F::new(0.0_f32);
        let mut f10 = F::new(0.0_f32);
        let mut f01 = F::new(0.0_f32);
        let mut f11 = F::new(0.0_f32);
        let mut kk = 0usize;
        while kk < 32usize {
            #[unroll]
            for u in 0..4usize {
                let k = kk + u;
                let b0 = s[blk1 + ty_row0 + k];
                let b1 = s[blk1 + ty_row1 + k];
                let a10 = s[blk1 + tx_row0 + k];
                let a11 = s[blk1 + tx_row1 + k];
                d00 += a10 * b0;
                d10 += a11 * b0;
                d01 += a10 * b1;
                d11 += a11 * b1;
                let a20 = s[blk2 + tx_row0 + k];
                let a21 = s[blk2 + tx_row1 + k];
                e00 += a20 * b0;
                e10 += a21 * b0;
                e01 += a20 * b1;
                e11 += a21 * b1;
                let a30 = s[blk3 + tx_row0 + k];
                let a31 = s[blk3 + tx_row1 + k];
                f00 += a30 * b0;
                f10 += a31 * b0;
                f01 += a30 * b1;
                f11 += a31 * b1;
            }
            kk += 4;
        }
        let dst11 = 2usize * blk_elems;
        s[dst11 + ty_row0 + tx] -= d00;
        s[dst11 + ty_row0 + (tx + 16)] -= d10;
        s[dst11 + ty_row1 + tx] -= d01;
        s[dst11 + ty_row1 + (tx + 16)] -= d11;
        let dst21 = 4usize * blk_elems;
        s[dst21 + tx_row0 + ty] -= e00;
        s[dst21 + tx_row0 + (ty + 16)] -= e01;
        s[dst21 + tx_row1 + ty] -= e10;
        s[dst21 + tx_row1 + (ty + 16)] -= e11;
        let dst31 = 7usize * blk_elems;
        s[dst31 + tx_row0 + ty] -= f00;
        s[dst31 + tx_row0 + (ty + 16)] -= f01;
        s[dst31 + tx_row1 + ty] -= f10;
        s[dst31 + tx_row1 + (ty + 16)] -= f11;

        // Pass 2: uc = 2, ur = 2, 3 (shares B = blk2).
        d00 = F::new(0.0_f32);
        d10 = F::new(0.0_f32);
        d01 = F::new(0.0_f32);
        d11 = F::new(0.0_f32);
        e00 = F::new(0.0_f32);
        e10 = F::new(0.0_f32);
        e01 = F::new(0.0_f32);
        e11 = F::new(0.0_f32);
        kk = 0usize;
        while kk < 32usize {
            #[unroll]
            for u in 0..4usize {
                let k = kk + u;
                let b0 = s[blk2 + ty_row0 + k];
                let b1 = s[blk2 + ty_row1 + k];
                let a20 = s[blk2 + tx_row0 + k];
                let a21 = s[blk2 + tx_row1 + k];
                d00 += a20 * b0;
                d10 += a21 * b0;
                d01 += a20 * b1;
                d11 += a21 * b1;
                let a30 = s[blk3 + tx_row0 + k];
                let a31 = s[blk3 + tx_row1 + k];
                e00 += a30 * b0;
                e10 += a31 * b0;
                e01 += a30 * b1;
                e11 += a31 * b1;
            }
            kk += 4;
        }
        let dst22 = 5usize * blk_elems;
        s[dst22 + ty_row0 + tx] -= d00;
        s[dst22 + ty_row0 + (tx + 16)] -= d10;
        s[dst22 + ty_row1 + tx] -= d01;
        s[dst22 + ty_row1 + (tx + 16)] -= d11;
        let dst32 = 8usize * blk_elems;
        s[dst32 + tx_row0 + ty] -= e00;
        s[dst32 + tx_row0 + (ty + 16)] -= e01;
        s[dst32 + tx_row1 + ty] -= e10;
        s[dst32 + tx_row1 + (ty + 16)] -= e11;

        // Pass 3: uc = 3, ur = 3.
        d00 = F::new(0.0_f32);
        d10 = F::new(0.0_f32);
        d01 = F::new(0.0_f32);
        d11 = F::new(0.0_f32);
        kk = 0usize;
        while kk < 32usize {
            #[unroll]
            for u in 0..4usize {
                let k = kk + u;
                let b0 = s[blk3 + ty_row0 + k];
                let b1 = s[blk3 + ty_row1 + k];
                let a30 = s[blk3 + tx_row0 + k];
                let a31 = s[blk3 + tx_row1 + k];
                d00 += a30 * b0;
                d10 += a31 * b0;
                d01 += a30 * b1;
                d11 += a31 * b1;
            }
            kk += 4;
        }
        let dst33 = 9usize * blk_elems;
        s[dst33 + ty_row0 + tx] -= d00;
        s[dst33 + ty_row0 + (tx + 16)] -= d10;
        s[dst33 + ty_row1 + tx] -= d01;
        s[dst33 + ty_row1 + (tx + 16)] -= d11;
    } else if rem_blks == 2 {
        let r_a = b + 1;
        let r_b = b + 2;
        let blk1 = (r_a * (r_a + 1) / 2 + b) * blk_elems;
        let blk2 = (r_b * (r_b + 1) / 2 + b) * blk_elems;
        let dst11 = (r_a * (r_a + 1) / 2 + r_a) * blk_elems;
        let dst21 = (r_b * (r_b + 1) / 2 + r_a) * blk_elems;
        let dst22 = (r_b * (r_b + 1) / 2 + r_b) * blk_elems;

        let mut d00 = F::new(0.0_f32);
        let mut d10 = F::new(0.0_f32);
        let mut d01 = F::new(0.0_f32);
        let mut d11 = F::new(0.0_f32);
        let mut e00 = F::new(0.0_f32);
        let mut e10 = F::new(0.0_f32);
        let mut e01 = F::new(0.0_f32);
        let mut e11 = F::new(0.0_f32);
        let mut kk = 0usize;
        while kk < 32usize {
            #[unroll]
            for u in 0..4usize {
                let k = kk + u;
                let b0 = s[blk1 + ty_row0 + k];
                let b1 = s[blk1 + ty_row1 + k];
                let a10 = s[blk1 + tx_row0 + k];
                let a11 = s[blk1 + tx_row1 + k];
                d00 += a10 * b0;
                d10 += a11 * b0;
                d01 += a10 * b1;
                d11 += a11 * b1;
                let a20 = s[blk2 + tx_row0 + k];
                let a21 = s[blk2 + tx_row1 + k];
                e00 += a20 * b0;
                e10 += a21 * b0;
                e01 += a20 * b1;
                e11 += a21 * b1;
            }
            kk += 4;
        }
        s[dst11 + ty_row0 + tx] -= d00;
        s[dst11 + ty_row0 + (tx + 16)] -= d10;
        s[dst11 + ty_row1 + tx] -= d01;
        s[dst11 + ty_row1 + (tx + 16)] -= d11;
        s[dst21 + tx_row0 + ty] -= e00;
        s[dst21 + tx_row0 + (ty + 16)] -= e01;
        s[dst21 + tx_row1 + ty] -= e10;
        s[dst21 + tx_row1 + (ty + 16)] -= e11;

        d00 = F::new(0.0_f32);
        d10 = F::new(0.0_f32);
        d01 = F::new(0.0_f32);
        d11 = F::new(0.0_f32);
        kk = 0usize;
        while kk < 32usize {
            #[unroll]
            for u in 0..4usize {
                let k = kk + u;
                let b0 = s[blk2 + ty_row0 + k];
                let b1 = s[blk2 + ty_row1 + k];
                let a20 = s[blk2 + tx_row0 + k];
                let a21 = s[blk2 + tx_row1 + k];
                d00 += a20 * b0;
                d10 += a21 * b0;
                d01 += a20 * b1;
                d11 += a21 * b1;
            }
            kk += 4;
        }
        s[dst22 + ty_row0 + tx] -= d00;
        s[dst22 + ty_row0 + (tx + 16)] -= d10;
        s[dst22 + ty_row1 + tx] -= d01;
        s[dst22 + ty_row1 + (tx + 16)] -= d11;
    } else {
        let r_a = b + 1;
        let blk1 = (r_a * (r_a + 1) / 2 + b) * blk_elems;
        let dst11 = (r_a * (r_a + 1) / 2 + r_a) * blk_elems;
        let mut d00 = F::new(0.0_f32);
        let mut d10 = F::new(0.0_f32);
        let mut d01 = F::new(0.0_f32);
        let mut d11 = F::new(0.0_f32);
        let mut kk = 0usize;
        while kk < 32usize {
            #[unroll]
            for u in 0..4usize {
                let k = kk + u;
                let b0 = s[blk1 + ty_row0 + k];
                let b1 = s[blk1 + ty_row1 + k];
                let a10 = s[blk1 + tx_row0 + k];
                let a11 = s[blk1 + tx_row1 + k];
                d00 += a10 * b0;
                d10 += a11 * b0;
                d01 += a10 * b1;
                d11 += a11 * b1;
            }
            kk += 4;
        }
        s[dst11 + ty_row0 + tx] -= d00;
        s[dst11 + ty_row0 + (tx + 16)] -= d10;
        s[dst11 + ty_row1 + tx] -= d01;
        s[dst11 + ty_row1 + (tx + 16)] -= d11;
    }
    sync_cube();
}

/// Fully SMEM-resident `n <= 128` lower-triangular `f32` Cholesky helper without `inv_out` buffer
/// (`42.24 KB` SMEM). Shared by standalone `n <= 128` `potrf_submatrix` and `SparseCholesky`.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
pub(crate) fn potrf_128_smem_noinv_impl<F: Float>(
    a: &mut [F],
    info: &mut [i32],
    a_off: usize,
    g_base: usize,
    n: usize,
    lda: usize,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * POTRF_BLOCK_SIZE + lane;

    let mut s_flag = Shared::<[i32]>::new_slice(1usize);
    if tid == 0 {
        s_flag[0] = info[0];
    }
    sync_cube();
    if s_flag[0] != 0 {
        terminate!();
    }

    let blk_elems = comptime!(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
    let mut s = Shared::<[F]>::new_slice(10usize * blk_elems);
    let n_blks = n.div_ceil(POTRF_BLOCK_SIZE);

    let mut br = 0usize;
    while br < n_blks {
        let r_start = br * POTRF_BLOCK_SIZE;
        let rem_r = n - r_start;
        let mut nr = rem_r;
        if nr > POTRF_BLOCK_SIZE {
            nr = POTRF_BLOCK_SIZE;
        }
        let mut bc = 0usize;
        while bc <= br {
            let c_start = bc * POTRF_BLOCK_SIZE;
            let rem_c = n - c_start;
            let mut nc = rem_c;
            if nc > POTRF_BLOCK_SIZE {
                nc = POTRF_BLOCK_SIZE;
            }
            let base = (br * (br + 1) / 2 + bc) * blk_elems;
            if br == bc {
                if lane < nr {
                    let mut c = warp;
                    while c < nc {
                        if lane >= c {
                            s[base + c * POTRF_SMEM_STRIDE + lane] =
                                a[a_off + (r_start + lane) + (c_start + c) * lda];
                        }
                        c += 8;
                    }
                }
            } else {
                let mut c = warp;
                while c < POTRF_BLOCK_SIZE {
                    s[base + lane * POTRF_SMEM_STRIDE + c] = if lane < nr {
                        a[a_off + (r_start + lane) + (c_start + c) * lda]
                    } else {
                        F::new(0.0_f32)
                    };
                    c += 8;
                }
            }
            bc += 1;
        }
        br += 1;
    }
    sync_cube();

    let mut b = 0usize;
    while b < n_blks {
        let b_start = b * POTRF_BLOCK_SIZE;
        let rem_b = n - b_start;
        let mut nb = rem_b;
        if nb > POTRF_BLOCK_SIZE {
            nb = POTRF_BLOCK_SIZE;
        }
        let diag_base = (b * (b + 1) / 2 + b) * blk_elems;

        if warp == 0 {
            potrf_32_warp0_lower_reg(
                &mut s,
                diag_base,
                info,
                0usize,
                &mut s_flag,
                g_base + b_start,
                nb,
                true,
            );
        }
        sync_cube();
        if s_flag[0] != 0 {
            break;
        }

        if b + 1 < n_blks {
            potrf_128_smem_trsm_syrk_step(&mut s, b, n_blks, diag_base, lane, warp, tid);
        }
        b += 1;
    }

    if s_flag[0] == 0 {
        let mut sr = 0usize;
        while sr < n_blks {
            let r_start = sr * POTRF_BLOCK_SIZE;
            let rem_r = n - r_start;
            let mut nr = rem_r;
            if nr > POTRF_BLOCK_SIZE {
                nr = POTRF_BLOCK_SIZE;
            }
            if lane < nr {
                let mut sc = 0usize;
                while sc <= sr {
                    let c_start = sc * POTRF_BLOCK_SIZE;
                    let base = (sr * (sr + 1) / 2 + sc) * blk_elems;
                    if sr == sc {
                        let mut c = warp;
                        while c < nr {
                            if lane >= c {
                                a[a_off + (r_start + lane) + (c_start + c) * lda] =
                                    s[base + c * POTRF_SMEM_STRIDE + lane];
                            }
                            c += 8;
                        }
                    } else {
                        let mut c = warp;
                        while c < POTRF_BLOCK_SIZE {
                            a[a_off + (r_start + lane) + (c_start + c) * lda] =
                                s[base + lane * POTRF_SMEM_STRIDE + c];
                            c += 8;
                        }
                    }
                    sc += 1;
                }
            }
            sr += 1;
        }
    }
}

#[cube(launch_unchecked)]
fn potrf_128_smem_noinv_kernel<F: Float>(
    a: &mut [F],
    info: &mut [i32],
    a_offset: u32,
    global_col_base: u32,
    n_u32: u32,
    lda_u32: u32,
) {
    potrf_128_smem_noinv_impl::<F>(
        a,
        info,
        a_offset as usize,
        global_col_base as usize,
        n_u32 as usize,
        lda_u32 as usize,
    );
}

#[cube(launch_unchecked)]
fn potrf_single_cta_kernel<F: Float>(
    a: &mut [F],
    info: &mut [i32],
    a_offset: u32,
    global_col_base: u32,
    n_u32: u32,
    lda_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] is_f32: bool,
    #[comptime] use_tile64: bool,
    #[comptime] need_storage_sync: bool,
) {
    potrf_cta_impl(
        a,
        info,
        0usize,
        a_offset as usize,
        global_col_base as usize,
        n_u32 as usize,
        lda_u32 as usize,
        use_plane,
        is_f32,
        use_tile64,
        need_storage_sync,
    );
}

#[inline]
fn choose_potrf_jb(
    rem_all: usize,
    single_cta_max: usize,
    use_smem128: bool,
    use_smem64_fast128: bool,
    base_macro_blk: usize,
) -> usize {
    if rem_all <= single_cta_max {
        rem_all
    } else if use_smem128 {
        if rem_all >= 4608 {
            // Once the trailing triangle exceeds L2 (n > 4096), 2-stage jb=256 (2x potrf_128+trtri
            // + 2x vec4 TRMM + 1x k=256 SYRK) halves DRAM traffic and lifts SYRK to ~25.8 TF/s.
            256
        } else {
            // All-in-SMEM potrf_128 + fused inv(L11) + 1-launch vec4 TRMM + k=128 SYRK minimizes
            // launches and critical-path latency for both medium dense matrices and BA/PDE fronts.
            128
        }
    } else if use_smem64_fast128 && rem_all >= 4096 {
        // Once the trailing triangle exceeds L2 on 32 KB threadgroup-memory GPUs (e.g. Apple
        // Silicon), 2-stage jb=128 (2x potrf_64+inv + 2x vec4 TRMM + 1x k=128 SYRK) halves DRAM
        // sweeps; below 4096, single-stage jb=64 avoids extra 1-CTA 64x64 SYRK/GEMM launches.
        128
    } else {
        base_macro_blk
    }
}

/// Blocked lower-triangular Cholesky factorization ($A = L L^T$) on an arbitrary column-major
/// submatrix `(a_buf, a_offset, lda)` with global pivot base `global_col_base` and device status
/// buffer `info_buf` (`1 x i32`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn potrf_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    n: usize,
    a_buf: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    global_col_base: usize,
    info_buf: RawBuf<'_>,
) {
    potrf_submatrix_with_lowp::<F>(
        client,
        n,
        a_buf,
        a_offset,
        lda,
        global_col_base,
        info_buf,
        None,
    );
}

/// Same as [`potrf_submatrix`], optionally accelerating `f32` trailing SYRK / GEMM Schur updates
/// via low-precision Tensor Cores (`f16` / `bf16` / `tf32` inputs, `f32` accumulation).
#[allow(clippy::too_many_arguments)]
pub(crate) fn potrf_submatrix_with_lowp<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    n: usize,
    a_buf: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    global_col_base: usize,
    info_buf: RawBuf<'_>,
    lowp: Option<LowPrecision>,
) {
    let (use_plane_raw, num_warps) = plane_reduce_params(client);
    let use_plane = use_plane_raw && num_warps == 8;
    let is_f32 = core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>();
    let active_lowp = if is_f32 { lowp } else { None };
    let hw = &client.properties().hardware;
    let use_smem64 = is_f32 || hw.max_shared_memory_size >= 28 * 1024;
    let use_smem128 = is_f32 && use_plane && hw.max_shared_memory_size >= 44 * 1024;
    let use_smem64_inv =
        !use_smem128 && is_f32 && use_plane && hw.max_shared_memory_size >= 16 * 1024;
    let use_smem64_fast128 =
        use_smem64_inv && (a_offset & 3) == 0 && (lda & 3) == 0 && (n & 3) == 0;
    let single_cta_max = if use_smem128 {
        128
    } else if is_f32 {
        POTRF_SINGLE_CTA_MAX_F32
    } else {
        POTRF_SINGLE_CTA_MAX_F64
    };
    let base_macro_blk = if use_smem128 {
        128
    } else if is_f32 {
        POTRF_MACRO_F32
    } else {
        POTRF_MACRO_F64
    };

    let inv_len = if use_smem128 { 128 * 128 } else { 64 * 64 };
    let inv_buf = if (use_smem128 && n > 128) || (use_smem64_inv && n > 64) {
        Some(client.empty(inv_len * 4))
    } else {
        None
    };

    let mut j0 = 0usize;
    while j0 < n {
        let rem_all = n - j0;
        let jb = choose_potrf_jb(
            rem_all,
            single_cta_max,
            use_smem128,
            use_smem64_fast128,
            base_macro_blk,
        );
        let panel_off = a_offset + j0 + j0 * lda;
        let j1 = j0 + jb;
        let rem = n - j1;
        let sub_panel_off = a_offset + j1 + j0 * lda;

        // Fast 2-stage jb=256 macro-panel: factor & invert two 128x128 diagonal blocks, apply
        // two coalesced vec4 TRMM panels, and issue ONE monolithic k=256 SYRK on the trailing triangle.
        let use_fast_256 = use_smem128
            && jb == 256
            && (sub_panel_off & 3) == 0
            && (lda & 3) == 0
            && (rem & 3) == 0;
        if use_fast_256 {
            let j_mid = j0 + 128;
            let rem1 = rem + 128;
            let a10_full_off = a_offset + j_mid + j0 * lda;
            let a11_off = a_offset + j_mid + j_mid * lda;
            let a21_off = a_offset + j1 + j_mid * lda;
            let a22_off = a_offset + j1 + j1 * lda;
            let inv_raw = RawBuf::new(inv_buf.as_ref().unwrap(), inv_len);

            // Stage 1: L00 = chol(A00) + inv(L00), then [L10; L20] = [A10; A20] * inv(L00)^T.
            unsafe {
                potrf_128_smem_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                    a_buf.as_arg(),
                    info_buf.as_arg(),
                    inv_raw.as_vec4_arg(),
                    panel_off as u32,
                    (global_col_base + j0) as u32,
                    128u32,
                    lda as u32,
                    true,
                );
                trmm_right_128_vec4_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(rem1.div_ceil(32) as u32, 1, 1),
                    CubeDim::new_1d(256),
                    inv_raw.as_vec4_arg(),
                    a_buf.as_vec4_arg(),
                    (a10_full_off / 4) as u32,
                    (lda / 4) as u32,
                    (rem1 / 4) as u32,
                );
            }

            // Stage 2: A11 -= L10 * L10^T (lower only), A21 -= L20 * L10^T.
            if let Some(prec) = active_lowp {
                syrk_submatrix_lowp(
                    client,
                    prec,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    128,
                    128,
                    -1.0f32,
                    a_buf,
                    a10_full_off,
                    lda,
                    1.0f32,
                    a_buf,
                    a11_off,
                    lda,
                );
            } else {
                syrk_submatrix(
                    client,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    128,
                    128,
                    F::new(-1.0),
                    a_buf,
                    a10_full_off,
                    lda,
                    F::new(1.0),
                    a_buf,
                    a11_off,
                    lda,
                );
            }
            if rem > 0 {
                if let Some(prec) = active_lowp {
                    gemm_submatrix_lowp(
                        client,
                        prec,
                        Transpose::NoTrans,
                        Transpose::Trans,
                        rem,
                        128,
                        128,
                        -1.0f32,
                        a_buf,
                        sub_panel_off,
                        lda,
                        a_buf,
                        a10_full_off,
                        lda,
                        1.0f32,
                        a_buf,
                        a21_off,
                        lda,
                    );
                } else {
                    gemm_submatrix(
                        client,
                        Transpose::NoTrans,
                        Transpose::Trans,
                        rem,
                        128,
                        128,
                        F::new(-1.0),
                        a_buf,
                        sub_panel_off,
                        lda,
                        a_buf,
                        a10_full_off,
                        lda,
                        F::new(1.0),
                        a_buf,
                        a21_off,
                        lda,
                    );
                }
            }

            // Stage 3: L11 = chol(A11) + inv(L11), then L21 = A21 * inv(L11)^T.
            unsafe {
                potrf_128_smem_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                    a_buf.as_arg(),
                    info_buf.as_arg(),
                    inv_raw.as_vec4_arg(),
                    a11_off as u32,
                    (global_col_base + j_mid) as u32,
                    128u32,
                    lda as u32,
                    rem > 0,
                );
            }
            if rem > 0 {
                unsafe {
                    trmm_right_128_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(rem.div_ceil(32) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        inv_raw.as_vec4_arg(),
                        a_buf.as_vec4_arg(),
                        (a21_off / 4) as u32,
                        (lda / 4) as u32,
                        (rem / 4) as u32,
                    );
                }

                // Stage 4: Monolithic k=256 trailing Schur complement: A22 -= [L20 L21] * [L20 L21]^T.
                if let Some(prec) = active_lowp {
                    syrk_submatrix_lowp(
                        client,
                        prec,
                        Uplo::Lower,
                        Transpose::NoTrans,
                        rem,
                        256,
                        -1.0f32,
                        a_buf,
                        sub_panel_off,
                        lda,
                        1.0f32,
                        a_buf,
                        a22_off,
                        lda,
                    );
                } else {
                    syrk_submatrix(
                        client,
                        Uplo::Lower,
                        Transpose::NoTrans,
                        rem,
                        256,
                        F::new(-1.0),
                        a_buf,
                        sub_panel_off,
                        lda,
                        F::new(1.0),
                        a_buf,
                        a22_off,
                        lda,
                    );
                }
            }

            j0 = j1;
            continue;
        }

        // Fast 2-stage jb=128 macro-panel for 32 KB threadgroup-memory GPUs (e.g. Apple Silicon):
        // factor & invert two 64×64 diagonal blocks (12.7 KB SMEM each), apply two coalesced
        // vec4 TRMM panels (12 KB SMEM each), and issue ONE monolithic k=128 SYRK on the trailing
        // triangle.
        let use_fast_128 = use_smem64_fast128
            && jb == 128
            && (sub_panel_off & 3) == 0
            && (lda & 3) == 0
            && (rem & 3) == 0;
        if use_fast_128 {
            let j_mid = j0 + 64;
            let rem1 = rem + 64;
            let a10_full_off = a_offset + j_mid + j0 * lda;
            let a11_off = a_offset + j_mid + j_mid * lda;
            let a21_off = a_offset + j1 + j_mid * lda;
            let a22_off = a_offset + j1 + j1 * lda;
            let inv_raw = RawBuf::new(inv_buf.as_ref().unwrap(), inv_len);

            // Stage 1: L00 = chol(A00) + inv(L00), then [L10; L20] = [A10; A20] * inv(L00)^T.
            unsafe {
                potrf_64_smem_inv_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                    a_buf.as_arg(),
                    info_buf.as_arg(),
                    inv_raw.as_vec4_arg(),
                    panel_off as u32,
                    (global_col_base + j0) as u32,
                    lda as u32,
                );
                trmm_right_64_vec4_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(rem1.div_ceil(32) as u32, 1, 1),
                    CubeDim::new_1d(128),
                    inv_raw.as_vec4_arg(),
                    a_buf.as_vec4_arg(),
                    (a10_full_off / 4) as u32,
                    (lda / 4) as u32,
                    (rem1 / 4) as u32,
                );
            }

            // Stage 2: A11 -= L10 * L10^T (lower only), A21 -= L20 * L10^T.
            if let Some(prec) = active_lowp {
                syrk_submatrix_lowp(
                    client,
                    prec,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    64,
                    64,
                    -1.0f32,
                    a_buf,
                    a10_full_off,
                    lda,
                    1.0f32,
                    a_buf,
                    a11_off,
                    lda,
                );
            } else {
                syrk_submatrix(
                    client,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    64,
                    64,
                    F::new(-1.0),
                    a_buf,
                    a10_full_off,
                    lda,
                    F::new(1.0),
                    a_buf,
                    a11_off,
                    lda,
                );
            }
            if rem > 0 {
                if let Some(prec) = active_lowp {
                    gemm_submatrix_lowp(
                        client,
                        prec,
                        Transpose::NoTrans,
                        Transpose::Trans,
                        rem,
                        64,
                        64,
                        -1.0f32,
                        a_buf,
                        sub_panel_off,
                        lda,
                        a_buf,
                        a10_full_off,
                        lda,
                        1.0f32,
                        a_buf,
                        a21_off,
                        lda,
                    );
                } else {
                    gemm_submatrix(
                        client,
                        Transpose::NoTrans,
                        Transpose::Trans,
                        rem,
                        64,
                        64,
                        F::new(-1.0),
                        a_buf,
                        sub_panel_off,
                        lda,
                        a_buf,
                        a10_full_off,
                        lda,
                        F::new(1.0),
                        a_buf,
                        a21_off,
                        lda,
                    );
                }
            }

            // Stage 3: L11 = chol(A11) + inv(L11), then L21 = A21 * inv(L11)^T.
            if rem > 0 {
                unsafe {
                    potrf_64_smem_inv_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                        a_buf.as_arg(),
                        info_buf.as_arg(),
                        inv_raw.as_vec4_arg(),
                        a11_off as u32,
                        (global_col_base + j_mid) as u32,
                        lda as u32,
                    );
                    trmm_right_64_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(rem.div_ceil(32) as u32, 1, 1),
                        CubeDim::new_1d(128),
                        inv_raw.as_vec4_arg(),
                        a_buf.as_vec4_arg(),
                        (a21_off / 4) as u32,
                        (lda / 4) as u32,
                        (rem / 4) as u32,
                    );
                }

                // Stage 4: Monolithic k=128 trailing Schur complement: A22 -= [L20 L21] * [L20 L21]^T.
                if let Some(prec) = active_lowp {
                    syrk_submatrix_lowp(
                        client,
                        prec,
                        Uplo::Lower,
                        Transpose::NoTrans,
                        rem,
                        128,
                        -1.0f32,
                        a_buf,
                        sub_panel_off,
                        lda,
                        1.0f32,
                        a_buf,
                        a22_off,
                        lda,
                    );
                } else {
                    syrk_submatrix(
                        client,
                        Uplo::Lower,
                        Transpose::NoTrans,
                        rem,
                        128,
                        F::new(-1.0),
                        a_buf,
                        sub_panel_off,
                        lda,
                        F::new(1.0),
                        a_buf,
                        a22_off,
                        lda,
                    );
                }
            } else {
                unsafe {
                    potrf_64_smem_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                        a_buf.as_arg(),
                        info_buf.as_arg(),
                        a11_off as u32,
                        (global_col_base + j_mid) as u32,
                        64u32,
                        lda as u32,
                        use_plane,
                        is_f32,
                    );
                }
            }

            j0 = j1;
            continue;
        }

        let use_trmm128 = use_smem128
            && jb == 128
            && rem > 0
            && (rem & 3) == 0
            && (sub_panel_off & 3) == 0
            && (lda & 3) == 0;
        let use_trmm64 = use_smem64_inv
            && jb == 64
            && rem > 0
            && (rem & 3) == 0
            && (sub_panel_off & 3) == 0
            && (lda & 3) == 0;

        // 1. Factor diagonal block L11 = chol(A11), optionally fusing `inv(L11)` in SMEM.
        if jb > single_cta_max {
            potrf_submatrix_with_lowp::<F>(
                client,
                jb,
                a_buf,
                panel_off,
                lda,
                global_col_base + j0,
                info_buf,
                active_lowp,
            );
        } else if use_trmm64 {
            let inv_raw = RawBuf::new(inv_buf.as_ref().unwrap(), inv_len);
            unsafe {
                potrf_64_smem_inv_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                    a_buf.as_arg(),
                    info_buf.as_arg(),
                    inv_raw.as_vec4_arg(),
                    panel_off as u32,
                    (global_col_base + j0) as u32,
                    lda as u32,
                );
            }
        } else if use_smem64 && jb <= 64 {
            unsafe {
                potrf_64_smem_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                    a_buf.as_arg(),
                    info_buf.as_arg(),
                    panel_off as u32,
                    (global_col_base + j0) as u32,
                    jb as u32,
                    lda as u32,
                    use_plane,
                    is_f32,
                );
            }
        } else if use_smem128 && jb <= 128 && use_trmm128 {
            let inv_raw = RawBuf::new(inv_buf.as_ref().unwrap(), inv_len);
            unsafe {
                potrf_128_smem_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                    a_buf.as_arg(),
                    info_buf.as_arg(),
                    inv_raw.as_vec4_arg(),
                    panel_off as u32,
                    (global_col_base + j0) as u32,
                    jb as u32,
                    lda as u32,
                    true,
                );
            }
        } else if use_smem128 && jb <= 128 {
            unsafe {
                potrf_128_smem_noinv_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                    a_buf.as_arg(),
                    info_buf.as_arg(),
                    panel_off as u32,
                    (global_col_base + j0) as u32,
                    jb as u32,
                    lda as u32,
                );
            }
        } else {
            let use_tile64 = is_f32;
            let need_storage_sync = !crate::context::is_cuda_or_hip(client);
            unsafe {
                potrf_single_cta_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                    a_buf.as_arg(),
                    info_buf.as_arg(),
                    panel_off as u32,
                    (global_col_base + j0) as u32,
                    jb as u32,
                    lda as u32,
                    use_plane,
                    is_f32,
                    use_tile64,
                    need_storage_sync,
                );
            }
        }

        if rem > 0 {
            let trailing_off = a_offset + j1 + j1 * lda;

            // 2. Compute L21 = A21 * L11^{-T} via vec4 TRMM (when fused `inv(L11)` is available)
            //    or fused panel TRSM.
            if use_trmm128 {
                let inv_raw = RawBuf::new(inv_buf.as_ref().unwrap(), inv_len);
                unsafe {
                    trmm_right_128_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(rem.div_ceil(32) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        inv_raw.as_vec4_arg(),
                        a_buf.as_vec4_arg(),
                        (sub_panel_off / 4) as u32,
                        (lda / 4) as u32,
                        (rem / 4) as u32,
                    );
                }
            } else if use_trmm64 {
                let inv_raw = RawBuf::new(inv_buf.as_ref().unwrap(), inv_len);
                unsafe {
                    trmm_right_64_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(rem.div_ceil(32) as u32, 1, 1),
                        CubeDim::new_1d(128),
                        inv_raw.as_vec4_arg(),
                        a_buf.as_vec4_arg(),
                        (sub_panel_off / 4) as u32,
                        (lda / 4) as u32,
                        (rem / 4) as u32,
                    );
                }
            } else {
                trsm_submatrix(
                    client,
                    Side::Right,
                    Uplo::Lower,
                    Transpose::Trans,
                    Diag::NonUnit,
                    rem,
                    jb,
                    F::new(1.0),
                    a_buf,
                    panel_off,
                    lda,
                    a_buf,
                    sub_panel_off,
                    lda,
                );
            }

            // 3. Trailing Schur complement update: A22 <- A22 - L21 * L21^T (lower triangle only).
            if let Some(prec) = active_lowp {
                syrk_submatrix_lowp(
                    client,
                    prec,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    rem,
                    jb,
                    -1.0f32,
                    a_buf,
                    sub_panel_off,
                    lda,
                    1.0f32,
                    a_buf,
                    trailing_off,
                    lda,
                );
            } else {
                syrk_submatrix(
                    client,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    rem,
                    jb,
                    F::new(-1.0),
                    a_buf,
                    sub_panel_off,
                    lda,
                    F::new(1.0),
                    a_buf,
                    trailing_off,
                    lda,
                );
            }
        }

        j0 = j1;
    }
}

/// Blocked lower-triangular dense Cholesky factorization (`A = L Lᵀ`, LAPACK `POTRF`) with
/// **zero host synchronization**.
///
/// Overwrites the lower triangle of the column-major `n × n` matrix `a` with the lower
/// triangular factor `L` (leaving the strictly upper triangle untouched) and returns a
/// device-resident [`CholeskyStatus`] handle. Call [`CholeskyStatus::check`] (or use [`potrf`])
/// when you want to synchronize and validate positive definiteness on the host.
///
/// # Algorithm
/// Uses a blocked right-looking Cholesky decomposition: small matrices (`n ≤ 64`) factor
/// entirely inside shared memory in a single CTA; larger matrices sweep macro-panels of width
/// 64 via single-CTA diagonal factorization, blocked `TRSM` (`L₂₁ ← A₂₁ L₁₁⁻ᵀ`), and compact
/// triangular `SYRK` (`A₂₂ ← A₂₂ - L₂₁ L₂₁ᵀ`).
///
/// # Parameters
/// - `client`: CubeCL compute client on which the factorization kernels are enqueued.
/// - `a`: Square `n × n` column-major [`DenseMatrix`] whose lower triangle stores the symmetric
///   input matrix `A` on entry and is overwritten in place with `L` on exit.
///
/// # Returns
/// A GPU-resident [`CholeskyStatus`] handle (`0` if SPD, or 1-based failing pivot index `k`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §4.2. Johns
///   Hopkins University Press.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `xPOTRF`. SIAM.
pub fn potrf_device_status<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &mut DenseMatrix<F>,
) -> Result<CholeskyStatus> {
    crate::context::require_float_support::<F>(client, "potrf_device_status")?;
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "potrf (matrix A must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }

    let status = CholeskyStatus::zero(client);
    let n = a.nrows();
    if n == 0 {
        return Ok(status);
    }

    potrf_submatrix::<F>(
        client,
        n,
        a.raw_buf(),
        0,
        a.ld(),
        0,
        RawBuf::new(status.handle(), 1),
    );

    Ok(status)
}

/// Internal `f32` Cholesky factorization with optional low-precision Tensor Core Schur updates.
pub(crate) fn potrf_f32_with_lowp(
    client: &Client,
    a: &mut DenseMatrix<f32>,
    lowp: Option<LowPrecision>,
) -> Result<CholeskyStatus> {
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "potrf (matrix A must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }

    let status = CholeskyStatus::zero(client);
    let n = a.nrows();
    if n == 0 {
        return Ok(status);
    }

    potrf_submatrix_with_lowp::<f32>(
        client,
        n,
        a.raw_buf(),
        0,
        a.ld(),
        0,
        RawBuf::new(status.handle(), 1),
        lowp,
    );

    Ok(status)
}

/// Blocked lower-triangular dense Cholesky factorization (`A = L Lᵀ`, LAPACK `POTRF`).
///
/// Overwrites the lower triangle of the column-major `n × n` matrix `a` with `L` (leaving the
/// strictly upper triangle untouched) and synchronizes to verify positive definiteness.
/// For asynchronous pipelines that defer status checks, use [`potrf_device_status`]; for upper
/// triangular storage (`A = Uᵀ U`), use [`potrf_uplo`].
///
/// # Parameters
/// - `client`: CubeCL compute client used to run the factorization and read back the status.
/// - `a`: Square `n × n` column-major [`DenseMatrix`] whose lower triangle stores `A` on entry
///   and is overwritten in place with `L` on exit.
///
/// # Returns
/// `Ok(())` when `A` is symmetric positive definite and `L` has been computed.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
/// - [`LibreSparseError::NotPositiveDefinite`] with the 1-based failing pivot index if `A` is
///   not symmetric positive definite.
/// - [`LibreSparseError::DeviceError`] if reading the device status fails.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §4.2. Johns
///   Hopkins University Press.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `xPOTRF`. SIAM.
pub fn potrf<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &mut DenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "potrf")?;
    let status = potrf_device_status(client, a)?;
    status.check(client)
}

/// Single-CTA (`32 x 8 = 256` threads) blocked right-looking upper-triangular Cholesky
/// factorization ($A = U^T U$) for an arbitrary column-major submatrix `(a, a_off, lda)` of size
/// `n x n` (reads/writes strictly the upper triangle `row <= col`).
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
pub(crate) fn potrf_upper_cta_impl<F: Float>(
    a: &mut [F],
    info: &mut [i32],
    info_off: usize,
    a_off: usize,
    global_col_base: usize,
    n: usize,
    lda: usize,
    #[comptime] use_plane: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * POTRF_BLOCK_SIZE + lane;

    let mut s_flag = Shared::<[i32]>::new_slice(1usize);
    if tid == 0 {
        s_flag[0] = info[info_off];
    }
    sync_cube();
    if s_flag[0] != 0 {
        terminate!();
    }

    let mut s = Shared::<[F]>::new_slice(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
    let mut sb = Shared::<[F]>::new_slice(16 * POTRF_SMEM_STRIDE);
    let mut s_inv = Shared::<[F]>::new_slice(1usize);

    let tx = tid & 15;
    let ty = tid >> 4; // 0..16

    let mut j0 = 0usize;
    while j0 < n {
        let rem_all = n - j0;
        let mut jb = rem_all;
        if jb > POTRF_BLOCK_SIZE {
            jb = POTRF_BLOCK_SIZE;
        }

        // 1. Load upper triangle of jb x jb diagonal block into s[col * 33 + row] (row <= col).
        if lane < jb {
            let mut c = warp;
            while c < jb {
                if lane <= c {
                    s[c * POTRF_SMEM_STRIDE + lane] = a[a_off + (j0 + lane) + (j0 + c) * lda];
                }
                c += 8;
            }
        }
        sync_cube();

        // Factor U11: A11 = U11^T * U11.
        let mut k = 0usize;
        while k < jb {
            if tid == 0 {
                let diag = s[k * POTRF_SMEM_STRIDE + k];
                if diag > F::new(0.0_f32) {
                    let r = F::sqrt(diag);
                    s[k * POTRF_SMEM_STRIDE + k] = r;
                    s_inv[0] = F::new(1.0_f32) / r;
                } else {
                    info[info_off] = (global_col_base + j0 + k + 1) as i32;
                    s_flag[0] = 1;
                }
            }
            sync_cube();

            if s_flag[0] != 0 {
                break;
            }

            let inv = s_inv[0];
            if warp == 0 && lane > k && lane < jb {
                s[lane * POTRF_SMEM_STRIDE + k] *= inv;
            }
            sync_cube();

            // Rank-1 update for k < r <= c < jb: A[r, c] -= U[k, r] * U[k, c].
            if lane > k && lane < jb {
                let u_kc = s[lane * POTRF_SMEM_STRIDE + k];
                let mut r = k + 1 + warp;
                while r <= lane {
                    let u_kr = s[r * POTRF_SMEM_STRIDE + k];
                    let idx = lane * POTRF_SMEM_STRIDE + r;
                    let cur = s[idx];
                    s[idx] = cur - u_kr * u_kc;
                    r += 8;
                }
            }
            sync_cube();

            k += 1;
        }

        if s_flag[0] != 0 {
            break;
        }

        // Write factored U11 back to global memory and store reciprocal diagonals in SMEM.
        if lane < jb {
            let mut c = warp;
            while c < jb {
                if lane <= c {
                    let val = s[c * POTRF_SMEM_STRIDE + lane];
                    a[a_off + (j0 + lane) + (j0 + c) * lda] = val;
                    if lane == c {
                        s[c * POTRF_SMEM_STRIDE + c] = F::new(1.0_f32) / val;
                    }
                }
                c += 8;
            }
        }
        sync_cube();

        let rem = n - (j0 + jb);
        if rem > 0 {
            // 2. Solve U11^T * U12 = A12 in 16-column strips while U11 stays hot in SMEM `s`.
            let mut c0 = j0 + jb;
            while c0 < n {
                let rem_c = n - c0;
                let mut nc = rem_c;
                if nc > 16 {
                    nc = 16;
                }

                // Load jb x nc strip of A12 into sb[col_local * 33 + row].
                if lane < jb {
                    let mut cl = warp;
                    while cl < nc {
                        sb[cl * POTRF_SMEM_STRIDE + lane] =
                            a[a_off + (j0 + lane) + (c0 + cl) * lda];
                        cl += 8;
                    }
                }
                sync_cube();

                if comptime!(use_plane) {
                    let ca = warp;
                    let cb = warp + 8;
                    let mut xa = if ca < nc && lane < jb {
                        sb[ca * POTRF_SMEM_STRIDE + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let mut xb = if cb < nc && lane < jb {
                        sb[cb * POTRF_SMEM_STRIDE + lane]
                    } else {
                        F::new(0.0_f32)
                    };

                    let mut kk = 0usize;
                    while kk < jb {
                        if lane == kk {
                            let inv_d = s[kk * POTRF_SMEM_STRIDE + kk];
                            xa *= inv_d;
                            xb *= inv_d;
                        }
                        let pa = plane_shuffle(xa, kk as u32);
                        let pb = plane_shuffle(xb, kk as u32);
                        if lane > kk && lane < jb {
                            // U11^T[lane, kk] = U11[kk, lane] = s[lane * 33 + kk].
                            let u_kl = s[lane * POTRF_SMEM_STRIDE + kk];
                            xa -= u_kl * pa;
                            xb -= u_kl * pb;
                        }
                        kk += 1;
                    }

                    if ca < nc && lane < jb {
                        a[a_off + (j0 + lane) + (c0 + ca) * lda] = xa;
                    }
                    if cb < nc && lane < jb {
                        a[a_off + (j0 + lane) + (c0 + cb) * lda] = xb;
                    }
                } else {
                    let mut kk = 0usize;
                    while kk < jb {
                        let inv_d = s[kk * POTRF_SMEM_STRIDE + kk];
                        if warp == 0 && lane < nc {
                            sb[lane * POTRF_SMEM_STRIDE + kk] *= inv_d;
                        }
                        sync_cube();

                        if lane > kk && lane < jb {
                            let u_kl = s[lane * POTRF_SMEM_STRIDE + kk];
                            let mut cl = warp;
                            while cl < nc {
                                let pk = sb[cl * POTRF_SMEM_STRIDE + kk];
                                let idx = cl * POTRF_SMEM_STRIDE + lane;
                                let cur = sb[idx];
                                sb[idx] = cur - u_kl * pk;
                                cl += 8;
                            }
                        }
                        sync_cube();
                        kk += 1;
                    }

                    if lane < jb {
                        let mut cl = warp;
                        while cl < nc {
                            a[a_off + (j0 + lane) + (c0 + cl) * lda] =
                                sb[cl * POTRF_SMEM_STRIDE + lane];
                            cl += 8;
                        }
                    }
                }
                sync_cube();
                c0 += 16;
            }

            sync_storage();

            // 3. Trailing upper-triangle SYRK: A22 <- A22 - U12^T * U12 (16x16 tiles, r_tile <= c_tile).
            //    Use s[0..16*33] for U12[:, r_tile] and sb[0..16*33] for U12[:, c_tile].
            let mut r_tile = j0 + jb;
            while r_tile < n {
                let mut nr = n - r_tile;
                if nr > 16 {
                    nr = 16;
                }
                // Load U12[:, r_tile..r_tile+nr] into s[rl * 33 + k].
                if lane < jb {
                    let mut rl = warp;
                    while rl < nr {
                        s[rl * POTRF_SMEM_STRIDE + lane] =
                            a[a_off + (j0 + lane) + (r_tile + rl) * lda];
                        rl += 8;
                    }
                }
                sync_cube();

                let mut c_tile = r_tile;
                while c_tile < n {
                    let mut nc = n - c_tile;
                    if nc > 16 {
                        nc = 16;
                    }

                    if c_tile == r_tile {
                        if tx < nr && ty < nc && tx <= ty {
                            let mut acc = F::new(0.0_f32);
                            let mut kk = 0usize;
                            while kk < jb {
                                acc +=
                                    s[tx * POTRF_SMEM_STRIDE + kk] * s[ty * POTRF_SMEM_STRIDE + kk];
                                kk += 1;
                            }
                            let idx = a_off + (r_tile + tx) + (c_tile + ty) * lda;
                            a[idx] -= acc;
                        }
                    } else {
                        if lane < jb {
                            let mut cl = warp;
                            while cl < nc {
                                sb[cl * POTRF_SMEM_STRIDE + lane] =
                                    a[a_off + (j0 + lane) + (c_tile + cl) * lda];
                                cl += 8;
                            }
                        }
                        sync_cube();

                        if tx < nr && ty < nc {
                            let mut acc = F::new(0.0_f32);
                            let mut kk = 0usize;
                            while kk < jb {
                                acc += s[tx * POTRF_SMEM_STRIDE + kk]
                                    * sb[ty * POTRF_SMEM_STRIDE + kk];
                                kk += 1;
                            }
                            let idx = a_off + (r_tile + tx) + (c_tile + ty) * lda;
                            a[idx] -= acc;
                        }
                    }
                    sync_cube();
                    c_tile += 16;
                }
                r_tile += 16;
            }
            sync_storage();
        }

        j0 += jb;
    }
}

#[cube(launch_unchecked)]
fn potrf_upper_single_cta_kernel<F: Float>(
    a: &mut [F],
    info: &mut [i32],
    a_offset: u32,
    global_col_base: u32,
    n_u32: u32,
    lda_u32: u32,
    #[comptime] use_plane: bool,
) {
    potrf_upper_cta_impl(
        a,
        info,
        0usize,
        a_offset as usize,
        global_col_base as usize,
        n_u32 as usize,
        lda_u32 as usize,
        use_plane,
    );
}

/// In-SMEM `32x32` upper Cholesky factorization ($A = U^T U$, 1 barrier per `k`, zero register
/// spills) supporting both 8-warp (256-thread, WGSL-portable) and 32-warp (1024-thread, zero
/// inner loop) CTAs, with coalesced writeback to global `a` and optional diagonal inversion in
/// `s_blk[base..]` for an immediate `TRSM`.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn potrf_32_cta_upper_in_smem<F: Float>(
    s_blk: &mut Shared<[F]>,
    base: usize,
    a: &mut [F],
    a_blk_off: usize,
    lda: usize,
    info: &mut [i32],
    s_flag: &mut Shared<[i32]>,
    g_col_base: usize,
    nb: usize,
    #[comptime] store_inv_diag: bool,
    #[comptime] num_warps: usize,
    #[comptime] use_plane: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * POTRF_BLOCK_SIZE + lane;

    let mut k = 0usize;
    let mut broken = false;
    while k < nb && !broken {
        let diag = s_blk[base + k * POTRF_SMEM_STRIDE + k];
        let is_pos = diag > F::new(0.0_f32);
        if !is_pos {
            if tid == 0 {
                info[0] = (g_col_base + k + 1) as i32;
                s_flag[0] = 1i32;
            }
            sync_cube();
            broken = true;
        } else {
            let mut r = F::new(0.0_f32);
            let mut u_kl = F::new(0.0_f32);
            if comptime!(num_warps == 32) {
                if warp == 0 || warp > k {
                    let mut inv0 = F::new(0.0_f32);
                    if lane == 0 {
                        r = F::sqrt(diag);
                        inv0 = F::new(1.0_f32) / r;
                    }
                    let inv = plane_shuffle(inv0, 0u32);
                    if lane > k && lane < nb {
                        u_kl = s_blk[base + lane * POTRF_SMEM_STRIDE + k] * inv;
                        if warp > k && warp <= lane {
                            let u_kr = s_blk[base + warp * POTRF_SMEM_STRIDE + k] * inv;
                            s_blk[base + lane * POTRF_SMEM_STRIDE + warp] -= u_kr * u_kl;
                        }
                    }
                }
            } else {
                let inv = if comptime!(use_plane) {
                    let mut inv0 = F::new(0.0_f32);
                    if lane == 0 {
                        r = F::sqrt(diag);
                        inv0 = F::new(1.0_f32) / r;
                    }
                    plane_shuffle(inv0, 0u32)
                } else {
                    r = F::sqrt(diag);
                    F::new(1.0_f32) / r
                };
                if lane > k && lane < nb {
                    u_kl = s_blk[base + lane * POTRF_SMEM_STRIDE + k] * inv;
                    let mut row = k + 1 + warp;
                    while row <= lane {
                        let u_kr = s_blk[base + row * POTRF_SMEM_STRIDE + k] * inv;
                        let idx = base + lane * POTRF_SMEM_STRIDE + row;
                        s_blk[idx] -= u_kr * u_kl;
                        row += num_warps;
                    }
                }
            }
            sync_cube();
            if tid == 0 {
                s_blk[base + k * POTRF_SMEM_STRIDE + k] = r;
            }
            if warp == 0 && lane > k && lane < nb {
                s_blk[base + lane * POTRF_SMEM_STRIDE + k] = u_kl;
            }
            k += 1;
        }
    }
    sync_cube();

    if s_flag[0] == 0 {
        if comptime!(num_warps == 32) {
            if lane < nb && warp < nb && lane <= warp {
                let val = s_blk[base + warp * POTRF_SMEM_STRIDE + lane];
                a[a_blk_off + lane + warp * lda] = val;
                if comptime!(store_inv_diag) && lane == warp {
                    s_blk[base + warp * POTRF_SMEM_STRIDE + warp] = F::new(1.0_f32) / val;
                }
            }
        } else if lane < nb {
            let mut c = warp;
            while c < nb {
                if lane <= c {
                    let val = s_blk[base + c * POTRF_SMEM_STRIDE + lane];
                    a[a_blk_off + lane + c * lda] = val;
                    if comptime!(store_inv_diag) && lane == c {
                        s_blk[base + c * POTRF_SMEM_STRIDE + c] = F::new(1.0_f32) / val;
                    }
                }
                c += num_warps;
            }
        }
    }
    sync_cube();
}

/// All-in-SMEM single-CTA (`32 x 8 = 256` threads) upper-triangular Cholesky factorization
/// ($A = U^T U$) for `n <= 64` in `f32`.
///
/// Keeps all three `32x32` upper-triangular blocks (`U_00`, `U_01`, `U_11`) resident in
/// `3 * 32 * 33 * 4 = 12,672 B` of shared memory (`< 16 KB` WebGPU limit) with zero intermediate
/// global memory round-trips.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn potrf_64_upper_smem_kernel<F: Float>(
    a: &mut [F],
    info: &mut [i32],
    a_offset: u32,
    global_col_base: u32,
    n_u32: u32,
    lda_u32: u32,
    #[comptime] use_plane: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * POTRF_BLOCK_SIZE + lane;
    let a_off = a_offset as usize;
    let g_base = global_col_base as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;

    let mut s_flag = Shared::<[i32]>::new_slice(1usize);
    if tid == 0 {
        s_flag[0] = info[0];
    }
    sync_cube();
    if s_flag[0] != 0 {
        terminate!();
    }

    let mut n0 = n;
    if n0 > POTRF_BLOCK_SIZE {
        n0 = POTRF_BLOCK_SIZE;
    }
    let n1 = n - n0;

    if comptime!(use_plane) {
        let blk_elems = comptime!(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
        let mut s = Shared::<[F]>::new_slice(3usize * blk_elems);
        let n_blks = n.div_ceil(POTRF_BLOCK_SIZE);

        // 1. Coalesced load of A_00, A_01, A_11 into s[0..], s[blk_elems..], s[2*blk_elems..].
        if lane < n0 {
            let mut c = warp;
            while c < n0 {
                if lane <= c {
                    s[c * POTRF_SMEM_STRIDE + lane] = a[a_off + lane + c * lda];
                }
                c += 8;
            }
        }
        if n1 > 0 {
            let mut c = warp;
            while c < POTRF_BLOCK_SIZE {
                s[blk_elems + c * POTRF_SMEM_STRIDE + lane] = if c < n1 {
                    a[a_off + lane + (POTRF_BLOCK_SIZE + c) * lda]
                } else {
                    F::new(0.0_f32)
                };
                c += 8;
            }
            if lane < n1 {
                let mut c = warp;
                while c < n1 {
                    if lane <= c {
                        s[2usize * blk_elems + c * POTRF_SMEM_STRIDE + lane] =
                            a[a_off + (POTRF_BLOCK_SIZE + lane) + (POTRF_BLOCK_SIZE + c) * lda];
                    }
                    c += 8;
                }
            }
        }
        sync_cube();

        // 2. Factor 1 or 2 blocks (single inlined call to potrf_32_warp0_upper_reg).
        let mut b = 0usize;
        while b < n_blks {
            let diag_base = b * (2usize * blk_elems);
            let nb = if b == 0 { n0 } else { n1 };
            let g_col = g_base + b * POTRF_BLOCK_SIZE;
            if warp == 0 {
                potrf_32_warp0_upper_reg(&mut s, diag_base, info, &mut s_flag, g_col, nb);
            }
            sync_cube();
            if s_flag[0] != 0 {
                break;
            }

            if b == 0 && n1 > 0 {
                let inv_self = s[lane * POTRF_SMEM_STRIDE + POTRF_BLOCK_SIZE];
                let c0 = warp;
                let c1 = warp + 8;
                let c2 = warp + 16;
                let c3 = warp + 24;
                let o0 = blk_elems + c0 * POTRF_SMEM_STRIDE + lane;
                let o1 = blk_elems + c1 * POTRF_SMEM_STRIDE + lane;
                let o2 = blk_elems + c2 * POTRF_SMEM_STRIDE + lane;
                let o3 = blk_elems + c3 * POTRF_SMEM_STRIDE + lane;
                let mut x0 = s[o0];
                let mut x1 = s[o1];
                let mut x2 = s[o2];
                let mut x3 = s[o3];

                let mut kk = 0usize;
                while kk < POTRF_BLOCK_SIZE {
                    if lane == kk {
                        x0 *= inv_self;
                        x1 *= inv_self;
                        x2 *= inv_self;
                        x3 *= inv_self;
                    }
                    let k_u32 = kk as u32;
                    let xk0 = plane_shuffle(x0, k_u32);
                    let xk1 = plane_shuffle(x1, k_u32);
                    let xk2 = plane_shuffle(x2, k_u32);
                    let xk3 = plane_shuffle(x3, k_u32);
                    if lane > kk {
                        let u_kl = s[lane * POTRF_SMEM_STRIDE + kk];
                        x0 -= u_kl * xk0;
                        x1 -= u_kl * xk1;
                        x2 -= u_kl * xk2;
                        x3 -= u_kl * xk3;
                    }
                    kk += 1;
                }
                s[o0] = x0;
                s[o1] = x1;
                s[o2] = x2;
                s[o3] = x3;
                sync_cube();

                // In-SMEM upper SYRK: A_11 <- A_11 - U_01^T * U_01.
                let tx = tid & 15;
                let ty = tid >> 4;
                let a_row0 = blk_elems + tx * POTRF_SMEM_STRIDE;
                let a_row1 = a_row0 + 16 * POTRF_SMEM_STRIDE;
                let b_row0 = blk_elems + ty * POTRF_SMEM_STRIDE;
                let b_row1 = b_row0 + 16 * POTRF_SMEM_STRIDE;
                let mut d00 = F::new(0.0_f32);
                let mut d10 = F::new(0.0_f32);
                let mut d01 = F::new(0.0_f32);
                let mut d11 = F::new(0.0_f32);
                let mut kk = 0usize;
                while kk < 32usize {
                    #[unroll]
                    for u in 0..4usize {
                        let k = kk + u;
                        let a0 = s[a_row0 + k];
                        let a1 = s[a_row1 + k];
                        let b0 = s[b_row0 + k];
                        let b1 = s[b_row1 + k];
                        d00 += a0 * b0;
                        d10 += a1 * b0;
                        d01 += a0 * b1;
                        d11 += a1 * b1;
                    }
                    kk += 4;
                }
                let dst = 2usize * blk_elems;
                s[dst + ty * POTRF_SMEM_STRIDE + tx] -= d00;
                s[dst + ty * POTRF_SMEM_STRIDE + (tx + 16)] -= d10;
                s[dst + (ty + 16) * POTRF_SMEM_STRIDE + tx] -= d01;
                s[dst + (ty + 16) * POTRF_SMEM_STRIDE + (tx + 16)] -= d11;
                sync_cube();
            }
            b += 1;
        }

        // 3. Coalesced store of U_00, U_01, U_11.
        if s_flag[0] == 0 {
            if lane < n0 {
                let mut c = warp;
                while c < n0 {
                    if lane <= c {
                        a[a_off + lane + c * lda] = s[c * POTRF_SMEM_STRIDE + lane];
                    }
                    c += 8;
                }
            }
            if n1 > 0 {
                let mut c = warp;
                while c < n1 {
                    a[a_off + lane + (POTRF_BLOCK_SIZE + c) * lda] =
                        s[blk_elems + c * POTRF_SMEM_STRIDE + lane];
                    c += 8;
                }
                if lane < n1 {
                    let mut c2 = warp;
                    while c2 < n1 {
                        if lane <= c2 {
                            a[a_off + (POTRF_BLOCK_SIZE + lane) + (POTRF_BLOCK_SIZE + c2) * lda] =
                                s[2usize * blk_elems + c2 * POTRF_SMEM_STRIDE + lane];
                        }
                        c2 += 8;
                    }
                }
            }
        }
    } else {
        let mut s00 = Shared::<[F]>::new_slice(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
        let mut s01 = Shared::<[F]>::new_slice(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
        let mut s11 = Shared::<[F]>::new_slice(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);

        // 1. Load A_00, A_01, A_11 from global memory once (coalesced along lane = row).
        if lane < n0 {
            let mut c = warp;
            while c < n0 {
                if lane <= c {
                    s00[c * POTRF_SMEM_STRIDE + lane] = a[a_off + lane + c * lda];
                }
                c += 8;
            }
        }
        if n1 > 0 {
            let mut c = warp;
            while c < POTRF_BLOCK_SIZE {
                s01[c * POTRF_SMEM_STRIDE + lane] = if c < n1 {
                    a[a_off + lane + (POTRF_BLOCK_SIZE + c) * lda]
                } else {
                    F::new(0.0_f32)
                };
                c += 8;
            }
            if lane < n1 {
                let mut c = warp;
                while c < n1 {
                    if lane <= c {
                        s11[c * POTRF_SMEM_STRIDE + lane] =
                            a[a_off + (POTRF_BLOCK_SIZE + lane) + (POTRF_BLOCK_SIZE + c) * lda];
                    }
                    c += 8;
                }
            }
        }
        sync_cube();

        // 2. Factor U_00 = chol_upper(A_00), write to global, and pre-invert diagonal in SMEM.
        potrf_32_cta_upper_in_smem(
            &mut s00,
            0usize,
            a,
            a_off,
            lda,
            info,
            &mut s_flag,
            g_base,
            n0,
            true,
            8usize,
            use_plane,
        );

        if s_flag[0] == 0 && n1 > 0 {
            // 3. Solve U_00^T * U_01 = A_01 directly in SMEM (non-plane WGSL fallback).
            if tid < n1 {
                let col_base = tid * POTRF_SMEM_STRIDE;
                let mut row = 0usize;
                while row < POTRF_BLOCK_SIZE {
                    let mut sum = s01[col_base + row];
                    let mut jj = 0usize;
                    while jj < row {
                        sum -= s00[row * POTRF_SMEM_STRIDE + jj] * s01[col_base + jj];
                        jj += 1;
                    }
                    s01[col_base + row] = sum * s00[row * POTRF_SMEM_STRIDE + row];
                    row += 1;
                }
            }
            sync_cube();

            // Write U_01 to global memory.
            let mut c = warp;
            while c < n1 {
                a[a_off + lane + (POTRF_BLOCK_SIZE + c) * lda] = s01[c * POTRF_SMEM_STRIDE + lane];
                c += 8;
            }

            // 4. In-SMEM upper SYRK: A_11 <- A_11 - U_01^T * U_01 (upper triangle).
            let tx = tid & 15;
            let ty = tid >> 4;
            let mut c00 = F::new(0.0_f32);
            let mut c10 = F::new(0.0_f32);
            let mut c01 = F::new(0.0_f32);
            let mut c11 = F::new(0.0_f32);
            #[unroll]
            for kk in 0..32usize {
                let a0 = s01[tx * POTRF_SMEM_STRIDE + kk];
                let a1 = s01[(tx + 16) * POTRF_SMEM_STRIDE + kk];
                let b0 = s01[ty * POTRF_SMEM_STRIDE + kk];
                let b1 = s01[(ty + 16) * POTRF_SMEM_STRIDE + kk];
                c00 = fma(a0, b0, c00);
                c10 = fma(a1, b0, c10);
                c01 = fma(a0, b1, c01);
                c11 = fma(a1, b1, c11);
            }
            if ty < n1 && tx <= ty {
                s11[ty * POTRF_SMEM_STRIDE + tx] -= c00;
            }
            if ty < n1 && tx + 16 <= ty {
                s11[ty * POTRF_SMEM_STRIDE + (tx + 16)] -= c10;
            }
            if ty + 16 < n1 && tx <= ty + 16 {
                s11[(ty + 16) * POTRF_SMEM_STRIDE + tx] -= c01;
            }
            if ty + 16 < n1 && tx + 16 <= ty + 16 {
                s11[(ty + 16) * POTRF_SMEM_STRIDE + (tx + 16)] -= c11;
            }
            sync_cube();

            // 5. Factor U_11 = chol_upper(A_11) and write to global memory.
            potrf_32_cta_upper_in_smem(
                &mut s11,
                0usize,
                a,
                a_off + POTRF_BLOCK_SIZE + POTRF_BLOCK_SIZE * lda,
                lda,
                info,
                &mut s_flag,
                g_base + POTRF_BLOCK_SIZE,
                n1,
                false,
                8usize,
                use_plane,
            );
        }
    }
}

/// Single-warp (`32` threads) register-resident right-looking `32x32` upper Cholesky factorization
/// ($A = U^T U$) with zero `sync_cube()` barriers and zero SMEM traffic during the inner loop.
///
/// Must be called by `warp == 0` only. Lane `lane` holds column `lane` (`r[row] = A[row, lane]`,
/// `row <= lane`) in 32 registers (`Sequence<F>`), writes factored $U$ back to `s_blk[base..]`,
/// and stores reciprocal diagonals `1 / U[c, c]` in the unused row-32 padding slot
/// `s_blk[base + c * 33 + 32]`.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn potrf_32_warp0_upper_reg<F: Float>(
    s_blk: &mut Shared<[F]>,
    base: usize,
    info: &mut [i32],
    s_flag: &mut Shared<[i32]>,
    g_col_base: usize,
    nb: usize,
) {
    let lane = UNIT_POS_X as usize;
    let mut r = Sequence::<RuntimeCell<F>>::new();
    #[unroll]
    for row in 0..32usize {
        let raw = s_blk[base + lane * POTRF_SMEM_STRIDE + row];
        let pad = select(lane == row, F::new(1.0_f32), F::new(0.0_f32));
        let v1 = select(row <= lane, raw, pad);
        let v2 = select(row < nb, v1, pad);
        let val = select(lane < nb, v2, pad);
        r.push(RuntimeCell::new(val));
    }

    let mut bad_k = 0i32;
    let mut inv_self = F::new(0.0_f32);

    #[unroll]
    for k in 0..32usize {
        let rk_val = r.index(k).read();
        let diag = plane_shuffle(rk_val, k as u32);
        let is_pos = diag > F::new(0.0_f32);
        let next_bad = select(is_pos, 0i32, (g_col_base + k + 1) as i32);
        bad_k = select(bad_k == 0i32, next_bad, bad_k);
        let diag_safe = select(is_pos, diag, F::new(1.0_f32));
        let y0 = F::inverse_sqrt(diag_safe);
        let inv = y0 * (F::new(1.5_f32) - F::new(0.5_f32) * diag_safe * y0 * y0);
        inv_self = select(lane == k, inv, inv_self);
        let u_kc = select(lane > k, rk_val * inv, F::new(0.0_f32));
        r.index(k).store(select(lane == k, diag_safe * inv, u_kc));
        #[unroll]
        for row in (k + 1)..32usize {
            let u_kr = plane_shuffle(u_kc, row as u32);
            let cur = r.index(row).read();
            r.index(row).store(cur - u_kr * u_kc);
        }
    }

    if lane == 0 && bad_k != 0 {
        info[0] = bad_k;
        s_flag[0] = 1i32;
    }

    #[unroll]
    for row in 0..32usize {
        s_blk[base + lane * POTRF_SMEM_STRIDE + row] = r.index(row).read();
    }
    if lane < nb {
        s_blk[base + lane * POTRF_SMEM_STRIDE + POTRF_BLOCK_SIZE] = inv_self;
    }
}

/// All-in-SMEM single-CTA (`32 x 8 = 256` threads) hybrid `f32` Cholesky panel kernel for
/// `n <= 128` (Upper triangle).
///
/// Stores all 10 upper-triangular `32x32` blocks column-major in `42,240 B` (`41.25 KB`) of
/// shared memory (`< 48 KB` on CUDA and desktop Vulkan SPIR-V). Optionally fuses in-SMEM
/// `inv(U11)^T` inversion (`write_inv == true`) to feed [`trmm_left_128_vec4_kernel`].
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_range_contains
)]
fn potrf_128_upper_smem_kernel<F: Float + CubeElement>(
    a: &mut [F],
    info: &mut [i32],
    inv_out: &mut [Vector<F, Const<4>>],
    a_offset: u32,
    global_col_base: u32,
    n_u32: u32,
    lda_u32: u32,
    #[comptime] write_inv: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * POTRF_BLOCK_SIZE + lane;
    let a_off = a_offset as usize;
    let g_base = global_col_base as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;

    let mut s_flag = Shared::<[i32]>::new_slice(1usize);
    if tid == 0 {
        s_flag[0] = info[0];
    }
    sync_cube();
    if s_flag[0] != 0 {
        terminate!();
    }

    let blk_elems = comptime!(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
    let mut s = Shared::<[F]>::new_slice(10usize * blk_elems);
    let n_blks = n.div_ceil(POTRF_BLOCK_SIZE);

    // 1. Coalesced load of all upper-triangle 32x32 blocks column-major: s[base + c*33 + r].
    let mut bc = 0usize;
    while bc < n_blks {
        let c_start = bc * POTRF_BLOCK_SIZE;
        let rem_c = n - c_start;
        let mut nc = rem_c;
        if nc > POTRF_BLOCK_SIZE {
            nc = POTRF_BLOCK_SIZE;
        }
        let mut br = 0usize;
        while br <= bc {
            let r_start = br * POTRF_BLOCK_SIZE;
            let base = (bc * (bc + 1) / 2 + br) * blk_elems;
            if br == bc {
                if lane < nc {
                    let mut c = warp;
                    while c < nc {
                        if lane <= c {
                            s[base + c * POTRF_SMEM_STRIDE + lane] =
                                a[a_off + (r_start + lane) + (c_start + c) * lda];
                        }
                        c += 8;
                    }
                }
            } else {
                let mut c = warp;
                while c < POTRF_BLOCK_SIZE {
                    s[base + c * POTRF_SMEM_STRIDE + lane] = if c < nc {
                        a[a_off + (r_start + lane) + (c_start + c) * lda]
                    } else {
                        F::new(0.0_f32)
                    };
                    c += 8;
                }
            }
            br += 1;
        }
        bc += 1;
    }
    sync_cube();

    let tx = tid & 15;
    let ty = tid >> 4;

    let c0 = warp;
    let c1 = warp + 8;
    let c2 = warp + 16;
    let c3 = warp + 24;

    // 2. Right-looking 4-block upper Cholesky inside SMEM.
    let mut b = 0usize;
    while b < n_blks {
        let b_start = b * POTRF_BLOCK_SIZE;
        let rem_b = n - b_start;
        let mut nb = rem_b;
        if nb > POTRF_BLOCK_SIZE {
            nb = POTRF_BLOCK_SIZE;
        }
        let diag_base = (b * (b + 1) / 2 + b) * blk_elems;

        // 2a. Factor diagonal 32x32 block in warp-0 registers (zero sync_cube inside 32x32).
        // When `write_inv` is enabled, warps 1..7 simultaneously invert and store the finalized
        // prior blocks during `b = 1, 2, 3` (all <=32 steps, hiding behind warp-0 `potrf_32`):
        //   - Warps 1..4: 4-warp `trtri_32` on `L[prev_b, prev_b] = U[prev_b, prev_b]^T` (<=32 steps)
        //   - Warps 5..6: 4x4 GEMM for `T_10` (`b=2`) and `X[1,0]` (`b=3`)
        //   - Warp 7:     coalesced stores of all finalized blocks in block-row `prev_b`
        if comptime!(write_inv) {
            if b == 0 {
                if warp == 0 {
                    potrf_32_warp0_upper_reg(
                        &mut s,
                        diag_base,
                        info,
                        &mut s_flag,
                        g_base + b_start,
                        nb,
                    );
                }
                sync_cube();
                if s_flag[0] != 0 {
                    break;
                }
            } else {
                let prev_b = b - 1;
                let prev_db = (prev_b * (prev_b + 1) / 2 + prev_b) * blk_elems;
                let pb_start = prev_b * POTRF_BLOCK_SIZE;
                let lane_stride = lane * POTRF_SMEM_STRIDE;
                let zero = F::new(0.0_f32);
                let one = F::new(1.0_f32);
                let mut x0 = zero;
                let mut x1 = zero;
                let mut x2 = zero;
                let mut x3 = zero;
                let mut x4 = zero;
                let mut x5 = zero;
                let mut x6 = zero;
                let mut x7 = zero;
                let mut y0 = zero;
                let mut y1 = zero;
                let mut y2 = zero;
                let mut y3 = zero;
                let mut y4 = zero;
                let mut y5 = zero;
                let mut y6 = zero;
                let mut y7 = zero;

                if warp == 0 {
                    potrf_32_warp0_upper_reg(
                        &mut s,
                        diag_base,
                        info,
                        &mut s_flag,
                        g_base + b_start,
                        nb,
                    );
                } else if warp < 5 {
                    let w_loc = warp - 1;
                    let db_row = prev_db + lane;
                    let inv_self = s[prev_db + lane_stride + POTRF_BLOCK_SIZE];
                    let r_a = w_loc * 8;
                    let k_a = r_a + 8;
                    x0 = select(lane == r_a, one, zero);
                    x1 = select(lane == r_a + 1, one, zero);
                    x2 = select(lane == r_a + 2, one, zero);
                    x3 = select(lane == r_a + 3, one, zero);
                    x4 = select(lane == r_a + 4, one, zero);
                    x5 = select(lane == r_a + 5, one, zero);
                    x6 = select(lane == r_a + 6, one, zero);
                    x7 = select(lane == r_a + 7, one, zero);
                    let mut step = 0usize;
                    while step < k_a {
                        let k = k_a - 1 - step;
                        if lane == k {
                            x0 *= inv_self;
                            x1 *= inv_self;
                            x2 *= inv_self;
                            x3 *= inv_self;
                            x4 *= inv_self;
                            x5 *= inv_self;
                            x6 *= inv_self;
                            x7 *= inv_self;
                        }
                        let k_u32 = k as u32;
                        let xk0 = plane_shuffle(x0, k_u32);
                        let xk1 = plane_shuffle(x1, k_u32);
                        let xk2 = plane_shuffle(x2, k_u32);
                        let xk3 = plane_shuffle(x3, k_u32);
                        let xk4 = plane_shuffle(x4, k_u32);
                        let xk5 = plane_shuffle(x5, k_u32);
                        let xk6 = plane_shuffle(x6, k_u32);
                        let xk7 = plane_shuffle(x7, k_u32);
                        if lane < k {
                            let l_kc = s[db_row + k * POTRF_SMEM_STRIDE];
                            x0 -= l_kc * xk0;
                            x1 -= l_kc * xk1;
                            x2 -= l_kc * xk2;
                            x3 -= l_kc * xk3;
                            x4 -= l_kc * xk4;
                            x5 -= l_kc * xk5;
                            x6 -= l_kc * xk6;
                            x7 -= l_kc * xk7;
                        }
                        step += 1;
                    }
                } else if warp < 7 {
                    let w2 = warp - 5;
                    let rb = lane & 7;
                    let lc = (w2 * 4 + (lane >> 3)) * 4;
                    let r4_0 = rb * POTRF_SMEM_STRIDE;
                    let r4_1 = (rb + 8) * POTRF_SMEM_STRIDE;
                    let r4_2 = (rb + 16) * POTRF_SMEM_STRIDE;
                    let r4_3 = (rb + 24) * POTRF_SMEM_STRIDE;
                    if b == 2 {
                        // Compute T_10 = L[1,0] * X[0,0] (`s[1] * s[0]`, where L[1,0] = U[0,1]^T).
                        let mut kk = w2 * 16;
                        while kk < 32usize {
                            #[unroll]
                            for u in 0..2usize {
                                let k = kk + u;
                                let a0 = s[blk_elems + r4_0 + k];
                                let a1 = s[blk_elems + r4_1 + k];
                                let a2 = s[blk_elems + r4_2 + k];
                                let a3 = s[blk_elems + r4_3 + k];
                                let kb = k * POTRF_SMEM_STRIDE + lc;
                                let v0 = s[kb];
                                let v1 = s[kb + 1];
                                let v2 = s[kb + 2];
                                let v3 = s[kb + 3];
                                x0 += a0 * v0;
                                x1 += a0 * v1;
                                x2 += a0 * v2;
                                x3 += a0 * v3;
                                x4 += a1 * v0;
                                x5 += a1 * v1;
                                x6 += a1 * v2;
                                x7 += a1 * v3;
                                y0 += a2 * v0;
                                y1 += a2 * v1;
                                y2 += a2 * v2;
                                y3 += a2 * v3;
                                y4 += a3 * v0;
                                y5 += a3 * v1;
                                y6 += a3 * v2;
                                y7 += a3 * v3;
                            }
                            kk += 2;
                        }
                    } else if b == 3 {
                        // Compute X[1,0] = -X[1,1] * T_10 (`-s[2] * s[1]`).
                        let mut kk = 0usize;
                        while kk < 32usize {
                            #[unroll]
                            for u in 0..2usize {
                                let k = kk + u;
                                let a0 = s[2usize * blk_elems + r4_0 + k];
                                let a1 = s[2usize * blk_elems + r4_1 + k];
                                let a2 = s[2usize * blk_elems + r4_2 + k];
                                let a3 = s[2usize * blk_elems + r4_3 + k];
                                let kb = blk_elems + k * POTRF_SMEM_STRIDE + lc;
                                let v0 = s[kb];
                                let v1 = s[kb + 1];
                                let v2 = s[kb + 2];
                                let v3 = s[kb + 3];
                                x0 -= a0 * v0;
                                x1 -= a0 * v1;
                                x2 -= a0 * v2;
                                x3 -= a0 * v3;
                                x4 -= a1 * v0;
                                x5 -= a1 * v1;
                                x6 -= a1 * v2;
                                x7 -= a1 * v3;
                                y0 -= a2 * v0;
                                y1 -= a2 * v1;
                                y2 -= a2 * v2;
                                y3 -= a2 * v3;
                                y4 -= a3 * v0;
                                y5 -= a3 * v1;
                                y6 -= a3 * v2;
                                y7 -= a3 * v3;
                            }
                            kk += 2;
                        }
                    }
                } else {
                    // Warp 7: store all finalized blocks in block-row `prev_b`.
                    let mut c = 0usize;
                    while c < POTRF_BLOCK_SIZE {
                        let col_off = c * POTRF_SMEM_STRIDE + lane;
                        if lane <= c {
                            a[a_off + (pb_start + lane) + (pb_start + c) * lda] =
                                s[prev_db + col_off];
                        }
                        if b == 1 {
                            a[a_off + lane + (64usize + c) * lda] = s[3usize * blk_elems + col_off];
                            a[a_off + lane + (96usize + c) * lda] = s[6usize * blk_elems + col_off];
                        } else if b == 2 {
                            a[a_off + lane + (32usize + c) * lda] = s[blk_elems + col_off];
                            a[a_off + (32usize + lane) + (64usize + c) * lda] =
                                s[4usize * blk_elems + col_off];
                            a[a_off + (32usize + lane) + (96usize + c) * lda] =
                                s[7usize * blk_elems + col_off];
                        } else {
                            a[a_off + (64usize + lane) + (96usize + c) * lda] =
                                s[8usize * blk_elems + col_off];
                        }
                        c += 1;
                    }
                }
                sync_cube();
                if s_flag[0] != 0 {
                    break;
                }
                // Commit overlapped inverse blocks into SMEM (not touched by current step 2b/2c).
                if warp >= 1 && warp < 5 {
                    let w_loc = warp - 1;
                    let db_row = prev_db + lane;
                    let r_a = w_loc * 8;
                    s[db_row + r_a * POTRF_SMEM_STRIDE] = x0;
                    s[db_row + (r_a + 1) * POTRF_SMEM_STRIDE] = x1;
                    s[db_row + (r_a + 2) * POTRF_SMEM_STRIDE] = x2;
                    s[db_row + (r_a + 3) * POTRF_SMEM_STRIDE] = x3;
                    s[db_row + (r_a + 4) * POTRF_SMEM_STRIDE] = x4;
                    s[db_row + (r_a + 5) * POTRF_SMEM_STRIDE] = x5;
                    s[db_row + (r_a + 6) * POTRF_SMEM_STRIDE] = x6;
                    s[db_row + (r_a + 7) * POTRF_SMEM_STRIDE] = x7;
                } else if warp >= 5 && warp < 7 && b >= 2 {
                    let w2 = warp - 5;
                    let rb = lane & 7;
                    let lc = (w2 * 4 + (lane >> 3)) * 4;
                    let r4_0 = rb * POTRF_SMEM_STRIDE;
                    let r4_1 = (rb + 8) * POTRF_SMEM_STRIDE;
                    let r4_2 = (rb + 16) * POTRF_SMEM_STRIDE;
                    let r4_3 = (rb + 24) * POTRF_SMEM_STRIDE;
                    s[blk_elems + r4_0 + lc] = x0;
                    s[blk_elems + r4_0 + lc + 1] = x1;
                    s[blk_elems + r4_0 + lc + 2] = x2;
                    s[blk_elems + r4_0 + lc + 3] = x3;
                    s[blk_elems + r4_1 + lc] = x4;
                    s[blk_elems + r4_1 + lc + 1] = x5;
                    s[blk_elems + r4_1 + lc + 2] = x6;
                    s[blk_elems + r4_1 + lc + 3] = x7;
                    s[blk_elems + r4_2 + lc] = y0;
                    s[blk_elems + r4_2 + lc + 1] = y1;
                    s[blk_elems + r4_2 + lc + 2] = y2;
                    s[blk_elems + r4_2 + lc + 3] = y3;
                    s[blk_elems + r4_3 + lc] = y4;
                    s[blk_elems + r4_3 + lc + 1] = y5;
                    s[blk_elems + r4_3 + lc + 2] = y6;
                    s[blk_elems + r4_3 + lc + 3] = y7;
                }
            }
        } else {
            if warp == 0 {
                potrf_32_warp0_upper_reg(
                    &mut s,
                    diag_base,
                    info,
                    &mut s_flag,
                    g_base + b_start,
                    nb,
                );
            }
            sync_cube();
            if s_flag[0] != 0 {
                break;
            }
        }

        if b + 1 < n_blks {
            let inv_self = s[diag_base + lane * POTRF_SMEM_STRIDE + POTRF_BLOCK_SIZE];
            let rem_blks = n_blks - (b + 1);
            if rem_blks == 3 {
                // b == 0, n_blks == 4: upper blocks (0,1)=1, (0,2)=3, (0,3)=6.
                let blk1 = blk_elems;
                let blk2 = 3usize * blk_elems;
                let blk3 = 6usize * blk_elems;
                let o0 = c0 * POTRF_SMEM_STRIDE + lane;
                let o1 = c1 * POTRF_SMEM_STRIDE + lane;
                let o2 = c2 * POTRF_SMEM_STRIDE + lane;
                let o3 = c3 * POTRF_SMEM_STRIDE + lane;

                let mut x0 = s[blk1 + o0];
                let mut x1 = s[blk1 + o1];
                let mut x2 = s[blk1 + o2];
                let mut x3 = s[blk1 + o3];
                let mut y0 = s[blk2 + o0];
                let mut y1 = s[blk2 + o1];
                let mut y2 = s[blk2 + o2];
                let mut y3 = s[blk2 + o3];
                let mut z0 = s[blk3 + o0];
                let mut z1 = s[blk3 + o1];
                let mut z2 = s[blk3 + o2];
                let mut z3 = s[blk3 + o3];

                let mut kk = 0usize;
                while kk < POTRF_BLOCK_SIZE {
                    if lane == kk {
                        x0 *= inv_self;
                        x1 *= inv_self;
                        x2 *= inv_self;
                        x3 *= inv_self;
                        y0 *= inv_self;
                        y1 *= inv_self;
                        y2 *= inv_self;
                        y3 *= inv_self;
                        z0 *= inv_self;
                        z1 *= inv_self;
                        z2 *= inv_self;
                        z3 *= inv_self;
                    }
                    let k_u32 = kk as u32;
                    let xk0 = plane_shuffle(x0, k_u32);
                    let xk1 = plane_shuffle(x1, k_u32);
                    let xk2 = plane_shuffle(x2, k_u32);
                    let xk3 = plane_shuffle(x3, k_u32);
                    let yk0 = plane_shuffle(y0, k_u32);
                    let yk1 = plane_shuffle(y1, k_u32);
                    let yk2 = plane_shuffle(y2, k_u32);
                    let yk3 = plane_shuffle(y3, k_u32);
                    let zk0 = plane_shuffle(z0, k_u32);
                    let zk1 = plane_shuffle(z1, k_u32);
                    let zk2 = plane_shuffle(z2, k_u32);
                    let zk3 = plane_shuffle(z3, k_u32);
                    if lane > kk {
                        let u_kl = s[diag_base + lane * POTRF_SMEM_STRIDE + kk];
                        x0 -= u_kl * xk0;
                        x1 -= u_kl * xk1;
                        x2 -= u_kl * xk2;
                        x3 -= u_kl * xk3;
                        y0 -= u_kl * yk0;
                        y1 -= u_kl * yk1;
                        y2 -= u_kl * yk2;
                        y3 -= u_kl * yk3;
                        z0 -= u_kl * zk0;
                        z1 -= u_kl * zk1;
                        z2 -= u_kl * zk2;
                        z3 -= u_kl * zk3;
                    }
                    kk += 1;
                }

                s[blk1 + o0] = x0;
                s[blk1 + o1] = x1;
                s[blk1 + o2] = x2;
                s[blk1 + o3] = x3;
                s[blk2 + o0] = y0;
                s[blk2 + o1] = y1;
                s[blk2 + o2] = y2;
                s[blk2 + o3] = y3;
                s[blk3 + o0] = z0;
                s[blk3 + o1] = z1;
                s[blk3 + o2] = z2;
                s[blk3 + o3] = z3;
            } else if rem_blks == 2 {
                let c_a = b + 1;
                let c_b = b + 2;
                let blk1 = (c_a * (c_a + 1) / 2 + b) * blk_elems;
                let blk2 = (c_b * (c_b + 1) / 2 + b) * blk_elems;
                let o0 = c0 * POTRF_SMEM_STRIDE + lane;
                let o1 = c1 * POTRF_SMEM_STRIDE + lane;
                let o2 = c2 * POTRF_SMEM_STRIDE + lane;
                let o3 = c3 * POTRF_SMEM_STRIDE + lane;

                let mut x0 = s[blk1 + o0];
                let mut x1 = s[blk1 + o1];
                let mut x2 = s[blk1 + o2];
                let mut x3 = s[blk1 + o3];
                let mut y0 = s[blk2 + o0];
                let mut y1 = s[blk2 + o1];
                let mut y2 = s[blk2 + o2];
                let mut y3 = s[blk2 + o3];

                let mut kk = 0usize;
                while kk < POTRF_BLOCK_SIZE {
                    if lane == kk {
                        x0 *= inv_self;
                        x1 *= inv_self;
                        x2 *= inv_self;
                        x3 *= inv_self;
                        y0 *= inv_self;
                        y1 *= inv_self;
                        y2 *= inv_self;
                        y3 *= inv_self;
                    }
                    let k_u32 = kk as u32;
                    let xk0 = plane_shuffle(x0, k_u32);
                    let xk1 = plane_shuffle(x1, k_u32);
                    let xk2 = plane_shuffle(x2, k_u32);
                    let xk3 = plane_shuffle(x3, k_u32);
                    let yk0 = plane_shuffle(y0, k_u32);
                    let yk1 = plane_shuffle(y1, k_u32);
                    let yk2 = plane_shuffle(y2, k_u32);
                    let yk3 = plane_shuffle(y3, k_u32);
                    if lane > kk {
                        let u_kl = s[diag_base + lane * POTRF_SMEM_STRIDE + kk];
                        x0 -= u_kl * xk0;
                        x1 -= u_kl * xk1;
                        x2 -= u_kl * xk2;
                        x3 -= u_kl * xk3;
                        y0 -= u_kl * yk0;
                        y1 -= u_kl * yk1;
                        y2 -= u_kl * yk2;
                        y3 -= u_kl * yk3;
                    }
                    kk += 1;
                }

                s[blk1 + o0] = x0;
                s[blk1 + o1] = x1;
                s[blk1 + o2] = x2;
                s[blk1 + o3] = x3;
                s[blk2 + o0] = y0;
                s[blk2 + o1] = y1;
                s[blk2 + o2] = y2;
                s[blk2 + o3] = y3;
            } else {
                let c_a = b + 1;
                let blk1 = (c_a * (c_a + 1) / 2 + b) * blk_elems;
                let o0 = c0 * POTRF_SMEM_STRIDE + lane;
                let o1 = c1 * POTRF_SMEM_STRIDE + lane;
                let o2 = c2 * POTRF_SMEM_STRIDE + lane;
                let o3 = c3 * POTRF_SMEM_STRIDE + lane;

                let mut x0 = s[blk1 + o0];
                let mut x1 = s[blk1 + o1];
                let mut x2 = s[blk1 + o2];
                let mut x3 = s[blk1 + o3];

                let mut kk = 0usize;
                while kk < POTRF_BLOCK_SIZE {
                    if lane == kk {
                        x0 *= inv_self;
                        x1 *= inv_self;
                        x2 *= inv_self;
                        x3 *= inv_self;
                    }
                    let k_u32 = kk as u32;
                    let xk0 = plane_shuffle(x0, k_u32);
                    let xk1 = plane_shuffle(x1, k_u32);
                    let xk2 = plane_shuffle(x2, k_u32);
                    let xk3 = plane_shuffle(x3, k_u32);
                    if lane > kk {
                        let u_kl = s[diag_base + lane * POTRF_SMEM_STRIDE + kk];
                        x0 -= u_kl * xk0;
                        x1 -= u_kl * xk1;
                        x2 -= u_kl * xk2;
                        x3 -= u_kl * xk3;
                    }
                    kk += 1;
                }

                s[blk1 + o0] = x0;
                s[blk1 + o1] = x1;
                s[blk1 + o2] = x2;
                s[blk1 + o3] = x3;
            }
            sync_cube();

            // 2c. Trailing in-SMEM upper SYRK/GEMM: A[ur, uc] -= U[b, ur]^T * U[b, uc] for b < ur <= uc.
            let tx_row0 = tx * POTRF_SMEM_STRIDE;
            let tx_row1 = (tx + 16) * POTRF_SMEM_STRIDE;
            let ty_row0 = ty * POTRF_SMEM_STRIDE;
            let ty_row1 = (ty + 16) * POTRF_SMEM_STRIDE;
            if rem_blks == 3 {
                let blk1 = blk_elems;
                let blk2 = 3usize * blk_elems;
                let blk3 = 6usize * blk_elems;
                // Pass 1: ur = 1, uc = 1, 2, 3 (shares A = blk1).
                let mut d00 = F::new(0.0_f32);
                let mut d10 = F::new(0.0_f32);
                let mut d01 = F::new(0.0_f32);
                let mut d11 = F::new(0.0_f32);
                let mut e00 = F::new(0.0_f32);
                let mut e10 = F::new(0.0_f32);
                let mut e01 = F::new(0.0_f32);
                let mut e11 = F::new(0.0_f32);
                let mut f00 = F::new(0.0_f32);
                let mut f10 = F::new(0.0_f32);
                let mut f01 = F::new(0.0_f32);
                let mut f11 = F::new(0.0_f32);
                let mut kk = 0usize;
                while kk < 32usize {
                    #[unroll]
                    for u in 0..4usize {
                        let k = kk + u;
                        let a0 = s[blk1 + tx_row0 + k];
                        let a1 = s[blk1 + tx_row1 + k];
                        let b10 = s[blk1 + ty_row0 + k];
                        let b11 = s[blk1 + ty_row1 + k];
                        d00 += a0 * b10;
                        d10 += a1 * b10;
                        d01 += a0 * b11;
                        d11 += a1 * b11;
                        let b20 = s[blk2 + ty_row0 + k];
                        let b21 = s[blk2 + ty_row1 + k];
                        e00 += a0 * b20;
                        e10 += a1 * b20;
                        e01 += a0 * b21;
                        e11 += a1 * b21;
                        let b30 = s[blk3 + ty_row0 + k];
                        let b31 = s[blk3 + ty_row1 + k];
                        f00 += a0 * b30;
                        f10 += a1 * b30;
                        f01 += a0 * b31;
                        f11 += a1 * b31;
                    }
                    kk += 4;
                }
                let dst11 = 2usize * blk_elems;
                s[dst11 + ty_row0 + tx] -= d00;
                s[dst11 + ty_row0 + (tx + 16)] -= d10;
                s[dst11 + ty_row1 + tx] -= d01;
                s[dst11 + ty_row1 + (tx + 16)] -= d11;
                let dst12 = 4usize * blk_elems;
                s[dst12 + ty_row0 + tx] -= e00;
                s[dst12 + ty_row0 + (tx + 16)] -= e10;
                s[dst12 + ty_row1 + tx] -= e01;
                s[dst12 + ty_row1 + (tx + 16)] -= e11;
                let dst13 = 7usize * blk_elems;
                s[dst13 + ty_row0 + tx] -= f00;
                s[dst13 + ty_row0 + (tx + 16)] -= f10;
                s[dst13 + ty_row1 + tx] -= f01;
                s[dst13 + ty_row1 + (tx + 16)] -= f11;

                // Pass 2: ur = 2, uc = 2, 3 (shares A = blk2).
                d00 = F::new(0.0_f32);
                d10 = F::new(0.0_f32);
                d01 = F::new(0.0_f32);
                d11 = F::new(0.0_f32);
                e00 = F::new(0.0_f32);
                e10 = F::new(0.0_f32);
                e01 = F::new(0.0_f32);
                e11 = F::new(0.0_f32);
                kk = 0usize;
                while kk < 32usize {
                    #[unroll]
                    for u in 0..4usize {
                        let k = kk + u;
                        let a0 = s[blk2 + tx_row0 + k];
                        let a1 = s[blk2 + tx_row1 + k];
                        let b20 = s[blk2 + ty_row0 + k];
                        let b21 = s[blk2 + ty_row1 + k];
                        d00 += a0 * b20;
                        d10 += a1 * b20;
                        d01 += a0 * b21;
                        d11 += a1 * b21;
                        let b30 = s[blk3 + ty_row0 + k];
                        let b31 = s[blk3 + ty_row1 + k];
                        e00 += a0 * b30;
                        e10 += a1 * b30;
                        e01 += a0 * b31;
                        e11 += a1 * b31;
                    }
                    kk += 4;
                }
                let dst22 = 5usize * blk_elems;
                s[dst22 + ty_row0 + tx] -= d00;
                s[dst22 + ty_row0 + (tx + 16)] -= d10;
                s[dst22 + ty_row1 + tx] -= d01;
                s[dst22 + ty_row1 + (tx + 16)] -= d11;
                let dst23 = 8usize * blk_elems;
                s[dst23 + ty_row0 + tx] -= e00;
                s[dst23 + ty_row0 + (tx + 16)] -= e10;
                s[dst23 + ty_row1 + tx] -= e01;
                s[dst23 + ty_row1 + (tx + 16)] -= e11;

                // Pass 3: ur = 3, uc = 3.
                d00 = F::new(0.0_f32);
                d10 = F::new(0.0_f32);
                d01 = F::new(0.0_f32);
                d11 = F::new(0.0_f32);
                kk = 0usize;
                while kk < 32usize {
                    #[unroll]
                    for u in 0..4usize {
                        let k = kk + u;
                        let a0 = s[blk3 + tx_row0 + k];
                        let a1 = s[blk3 + tx_row1 + k];
                        let b30 = s[blk3 + ty_row0 + k];
                        let b31 = s[blk3 + ty_row1 + k];
                        d00 += a0 * b30;
                        d10 += a1 * b30;
                        d01 += a0 * b31;
                        d11 += a1 * b31;
                    }
                    kk += 4;
                }
                let dst33 = 9usize * blk_elems;
                s[dst33 + ty_row0 + tx] -= d00;
                s[dst33 + ty_row0 + (tx + 16)] -= d10;
                s[dst33 + ty_row1 + tx] -= d01;
                s[dst33 + ty_row1 + (tx + 16)] -= d11;
            } else if rem_blks == 2 {
                let c_a = b + 1;
                let c_b = b + 2;
                let blk1 = (c_a * (c_a + 1) / 2 + b) * blk_elems;
                let blk2 = (c_b * (c_b + 1) / 2 + b) * blk_elems;
                let dst11 = (c_a * (c_a + 1) / 2 + c_a) * blk_elems;
                let dst12 = (c_b * (c_b + 1) / 2 + c_a) * blk_elems;
                let dst22 = (c_b * (c_b + 1) / 2 + c_b) * blk_elems;

                let mut d00 = F::new(0.0_f32);
                let mut d10 = F::new(0.0_f32);
                let mut d01 = F::new(0.0_f32);
                let mut d11 = F::new(0.0_f32);
                let mut e00 = F::new(0.0_f32);
                let mut e10 = F::new(0.0_f32);
                let mut e01 = F::new(0.0_f32);
                let mut e11 = F::new(0.0_f32);
                let mut kk = 0usize;
                while kk < 32usize {
                    #[unroll]
                    for u in 0..4usize {
                        let k = kk + u;
                        let a0 = s[blk1 + tx_row0 + k];
                        let a1 = s[blk1 + tx_row1 + k];
                        let b10 = s[blk1 + ty_row0 + k];
                        let b11 = s[blk1 + ty_row1 + k];
                        d00 += a0 * b10;
                        d10 += a1 * b10;
                        d01 += a0 * b11;
                        d11 += a1 * b11;
                        let b20 = s[blk2 + ty_row0 + k];
                        let b21 = s[blk2 + ty_row1 + k];
                        e00 += a0 * b20;
                        e10 += a1 * b20;
                        e01 += a0 * b21;
                        e11 += a1 * b21;
                    }
                    kk += 4;
                }
                s[dst11 + ty_row0 + tx] -= d00;
                s[dst11 + ty_row0 + (tx + 16)] -= d10;
                s[dst11 + ty_row1 + tx] -= d01;
                s[dst11 + ty_row1 + (tx + 16)] -= d11;
                s[dst12 + ty_row0 + tx] -= e00;
                s[dst12 + ty_row0 + (tx + 16)] -= e10;
                s[dst12 + ty_row1 + tx] -= e01;
                s[dst12 + ty_row1 + (tx + 16)] -= e11;

                d00 = F::new(0.0_f32);
                d10 = F::new(0.0_f32);
                d01 = F::new(0.0_f32);
                d11 = F::new(0.0_f32);
                kk = 0usize;
                while kk < 32usize {
                    #[unroll]
                    for u in 0..4usize {
                        let k = kk + u;
                        let a0 = s[blk2 + tx_row0 + k];
                        let a1 = s[blk2 + tx_row1 + k];
                        let b20 = s[blk2 + ty_row0 + k];
                        let b21 = s[blk2 + ty_row1 + k];
                        d00 += a0 * b20;
                        d10 += a1 * b20;
                        d01 += a0 * b21;
                        d11 += a1 * b21;
                    }
                    kk += 4;
                }
                s[dst22 + ty_row0 + tx] -= d00;
                s[dst22 + ty_row0 + (tx + 16)] -= d10;
                s[dst22 + ty_row1 + tx] -= d01;
                s[dst22 + ty_row1 + (tx + 16)] -= d11;
            } else {
                let c_a = b + 1;
                let blk1 = (c_a * (c_a + 1) / 2 + b) * blk_elems;
                let dst11 = (c_a * (c_a + 1) / 2 + c_a) * blk_elems;
                let mut d00 = F::new(0.0_f32);
                let mut d10 = F::new(0.0_f32);
                let mut d01 = F::new(0.0_f32);
                let mut d11 = F::new(0.0_f32);
                let mut kk = 0usize;
                while kk < 32usize {
                    #[unroll]
                    for u in 0..4usize {
                        let k = kk + u;
                        let a0 = s[blk1 + tx_row0 + k];
                        let a1 = s[blk1 + tx_row1 + k];
                        let b10 = s[blk1 + ty_row0 + k];
                        let b11 = s[blk1 + ty_row1 + k];
                        d00 += a0 * b10;
                        d10 += a1 * b10;
                        d01 += a0 * b11;
                        d11 += a1 * b11;
                    }
                    kk += 4;
                }
                s[dst11 + ty_row0 + tx] -= d00;
                s[dst11 + ty_row0 + (tx + 16)] -= d10;
                s[dst11 + ty_row1 + tx] -= d01;
                s[dst11 + ty_row1 + (tx + 16)] -= d11;
            }
            sync_cube();
        }

        b += 1;
    }

    // 3. Coalesced 8-warp store of factored upper-triangle blocks (diagonal + off-diagonal).
    if s_flag[0] == 0 {
        if comptime!(write_inv) {
            // Blocks 0..8 were already stored by Warp 7 during b = 1..3; store only (3,3)=s[9].
            let mut c = warp;
            while c < POTRF_BLOCK_SIZE {
                if lane <= c {
                    a[a_off + (96usize + lane) + (96usize + c) * lda] =
                        s[9usize * blk_elems + c * POTRF_SMEM_STRIDE + lane];
                }
                c += 8;
            }
            // Make X[2,2] (s[5]) and X[1,0] (s[1]) written at b = 3 visible to all warps.
            sync_cube();
            trtri_128_tail_epilogue(&mut s, inv_out, true);
        } else {
            let mut sc = 0usize;
            while sc < n_blks {
                let c_start = sc * POTRF_BLOCK_SIZE;
                let rem_c = n - c_start;
                let mut nc = rem_c;
                if nc > POTRF_BLOCK_SIZE {
                    nc = POTRF_BLOCK_SIZE;
                }
                let mut sr = 0usize;
                while sr <= sc {
                    let r_start = sr * POTRF_BLOCK_SIZE;
                    let base = (sc * (sc + 1) / 2 + sr) * blk_elems;
                    if sr == sc {
                        if lane < nc {
                            let mut c = warp;
                            while c < nc {
                                if lane <= c {
                                    a[a_off + (r_start + lane) + (c_start + c) * lda] =
                                        s[base + c * POTRF_SMEM_STRIDE + lane];
                                }
                                c += 8;
                            }
                        }
                    } else {
                        let mut c = warp;
                        while c < nc {
                            a[a_off + (r_start + lane) + (c_start + c) * lda] =
                                s[base + c * POTRF_SMEM_STRIDE + lane];
                            c += 8;
                        }
                    }
                    sr += 1;
                }
                sc += 1;
            }
        }
    }
}

/// Blocked upper-triangular Cholesky factorization ($A = U^T U$) on an arbitrary column-major
/// submatrix `(a_buf, a_offset, lda)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn potrf_upper_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    n: usize,
    a_buf: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    global_col_base: usize,
    info_buf: RawBuf<'_>,
) {
    let (use_plane_raw, num_warps) = plane_reduce_params(client);
    let use_plane = use_plane_raw && num_warps == 8;
    let is_f32 = core::mem::size_of::<F>() == 4;
    let hw = &client.properties().hardware;
    let use_smem128 = is_f32 && use_plane && hw.max_shared_memory_size >= 44 * 1024;
    let single_cta_max = if use_smem128 {
        128
    } else if is_f32 {
        POTRF_SINGLE_CTA_MAX_F32
    } else {
        POTRF_SINGLE_CTA_MAX_F64
    };
    let base_macro_blk = if use_smem128 {
        128
    } else if is_f32 {
        POTRF_MACRO_F32
    } else {
        POTRF_MACRO_F64
    };

    let inv_len = if n > 128 { 128 * 128 } else { 4 };
    let inv_buf = if use_smem128 {
        Some(client.empty(inv_len * 4))
    } else {
        None
    };

    let mut j0 = 0usize;
    while j0 < n {
        let rem_all = n - j0;
        let jb = choose_potrf_jb(rem_all, single_cta_max, use_smem128, false, base_macro_blk);
        let panel_off = a_offset + j0 + j0 * lda;
        let j1 = j0 + jb;
        let rem = n - j1;
        let right_panel_off = a_offset + j0 + j1 * lda;

        // Fast 2-stage jb=256 macro-panel: factor & invert two 128x128 diagonal blocks, apply
        // two coalesced vec4 TRMM panels, and issue ONE monolithic k=256 SYRK on the trailing triangle.
        let use_fast_256 = use_smem128 && jb == 256 && (right_panel_off & 3) == 0 && (lda & 3) == 0;
        if use_fast_256 {
            let j_mid = j0 + 128;
            let rem1 = rem + 128;
            let a01_full_off = a_offset + j0 + j_mid * lda;
            let a11_off = a_offset + j_mid + j_mid * lda;
            let a12_off = a_offset + j_mid + j1 * lda;
            let a22_off = a_offset + j1 + j1 * lda;
            let inv_raw = RawBuf::new(inv_buf.as_ref().unwrap(), inv_len);

            // Stage 1: U00 = chol_upper(A00) + inv(U00)^T, then [U01 U02] = inv(U00)^T * [A01 A02].
            unsafe {
                potrf_128_upper_smem_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                    a_buf.as_arg(),
                    info_buf.as_arg(),
                    inv_raw.as_vec4_arg(),
                    panel_off as u32,
                    (global_col_base + j0) as u32,
                    128u32,
                    lda as u32,
                    true,
                );
                trmm_left_128_vec4_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(rem1.div_ceil(32) as u32, 1, 1),
                    CubeDim::new_1d(256),
                    inv_raw.as_vec4_arg(),
                    a_buf.as_vec4_arg(),
                    (a01_full_off / 4) as u32,
                    (lda / 4) as u32,
                    rem1 as u32,
                );
            }

            // Stage 2: A11 -= U01^T * U01 (upper only), A12 -= U01^T * U02.
            syrk_submatrix(
                client,
                Uplo::Upper,
                Transpose::Trans,
                128,
                128,
                F::new(-1.0),
                a_buf,
                a01_full_off,
                lda,
                F::new(1.0),
                a_buf,
                a11_off,
                lda,
            );
            if rem > 0 {
                gemm_submatrix(
                    client,
                    Transpose::Trans,
                    Transpose::NoTrans,
                    128,
                    rem,
                    128,
                    F::new(-1.0),
                    a_buf,
                    a01_full_off,
                    lda,
                    a_buf,
                    right_panel_off,
                    lda,
                    F::new(1.0),
                    a_buf,
                    a12_off,
                    lda,
                );
            }

            // Stage 3: U11 = chol_upper(A11) + inv(U11)^T, then U12 = inv(U11)^T * A12.
            unsafe {
                potrf_128_upper_smem_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                    a_buf.as_arg(),
                    info_buf.as_arg(),
                    inv_raw.as_vec4_arg(),
                    a11_off as u32,
                    (global_col_base + j_mid) as u32,
                    128u32,
                    lda as u32,
                    rem > 0,
                );
            }
            if rem > 0 {
                unsafe {
                    trmm_left_128_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(rem.div_ceil(32) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        inv_raw.as_vec4_arg(),
                        a_buf.as_vec4_arg(),
                        (a12_off / 4) as u32,
                        (lda / 4) as u32,
                        rem as u32,
                    );
                }

                // Stage 4: Monolithic k=256 trailing Schur complement: A22 -= [U02; U12]^T * [U02; U12].
                syrk_submatrix(
                    client,
                    Uplo::Upper,
                    Transpose::Trans,
                    rem,
                    256,
                    F::new(-1.0),
                    a_buf,
                    right_panel_off,
                    lda,
                    F::new(1.0),
                    a_buf,
                    a22_off,
                    lda,
                );
            }

            j0 = j1;
            continue;
        }

        let use_trmm128 =
            use_smem128 && jb == 128 && rem > 0 && (right_panel_off & 3) == 0 && (lda & 3) == 0;

        // 1. Factor diagonal block U11 = chol_upper(A11), optionally fusing `inv(U11)^T` in SMEM.
        if jb > single_cta_max {
            potrf_upper_submatrix::<F>(
                client,
                jb,
                a_buf,
                panel_off,
                lda,
                global_col_base + j0,
                info_buf,
            );
        } else if is_f32 && jb <= 64 {
            unsafe {
                potrf_64_upper_smem_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                    a_buf.as_arg(),
                    info_buf.as_arg(),
                    panel_off as u32,
                    (global_col_base + j0) as u32,
                    jb as u32,
                    lda as u32,
                    use_plane,
                );
            }
        } else if use_smem128 && jb <= 128 {
            let inv_raw = RawBuf::new(inv_buf.as_ref().unwrap(), inv_len);
            unsafe {
                potrf_128_upper_smem_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                    a_buf.as_arg(),
                    info_buf.as_arg(),
                    inv_raw.as_vec4_arg(),
                    panel_off as u32,
                    (global_col_base + j0) as u32,
                    jb as u32,
                    lda as u32,
                    use_trmm128,
                );
            }
        } else {
            unsafe {
                potrf_upper_single_cta_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
                    a_buf.as_arg(),
                    info_buf.as_arg(),
                    panel_off as u32,
                    (global_col_base + j0) as u32,
                    jb as u32,
                    lda as u32,
                    use_plane,
                );
            }
        }

        if rem > 0 {
            let trailing_off = a_offset + j1 + j1 * lda;

            // 2. Compute U12 = U11^{-T} * A12 via vec4 TRMM (when fused `inv(U11)^T` is available)
            //    or fused panel TRSM.
            if use_trmm128 {
                let inv_raw = RawBuf::new(inv_buf.as_ref().unwrap(), inv_len);
                unsafe {
                    trmm_left_128_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(rem.div_ceil(32) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        inv_raw.as_vec4_arg(),
                        a_buf.as_vec4_arg(),
                        (right_panel_off / 4) as u32,
                        (lda / 4) as u32,
                        rem as u32,
                    );
                }
            } else {
                trsm_submatrix(
                    client,
                    Side::Left,
                    Uplo::Upper,
                    Transpose::Trans,
                    Diag::NonUnit,
                    jb,
                    rem,
                    F::new(1.0),
                    a_buf,
                    panel_off,
                    lda,
                    a_buf,
                    right_panel_off,
                    lda,
                );
            }

            // 3. Trailing upper-triangle Schur complement: A22 <- A22 - U12^T * U12.
            syrk_submatrix(
                client,
                Uplo::Upper,
                Transpose::Trans,
                rem,
                jb,
                F::new(-1.0),
                a_buf,
                right_panel_off,
                lda,
                F::new(1.0),
                a_buf,
                trailing_off,
                lda,
            );
        }

        j0 = j1;
    }
}

/// Blocked dense Cholesky factorization supporting both [`Uplo::Lower`] (`A = L Lᵀ`) and
/// [`Uplo::Upper`] (`A = Uᵀ U`) with **zero host synchronization** (LAPACK `POTRF`).
///
/// Overwrites the triangle of `a` selected by `uplo` with the Cholesky factor (leaving the
/// opposite strict triangle untouched) and returns a device-resident [`CholeskyStatus`] handle.
///
/// # Algorithm
/// Dispatches to blocked right-looking lower (`L Lᵀ`) or upper (`Uᵀ U`) Cholesky kernels:
/// single-CTA in-SMEM kernels for small blocks (`n ≤ 64`), and macro-panel diagonal
/// factorization + `TRSM` + compact triangular `SYRK` for larger matrices.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the factorization kernels are enqueued.
/// - `uplo`: Which triangle of `a` stores the input matrix and receives the factor
///   ([`Uplo::Lower`] for `A = L Lᵀ`, [`Uplo::Upper`] for `A = Uᵀ U`).
/// - `a`: Square `n × n` column-major [`DenseMatrix`] overwritten in place on the `uplo`
///   triangle.
///
/// # Returns
/// A GPU-resident [`CholeskyStatus`] handle (`0` if SPD, or 1-based failing pivot index `k`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §4.2. Johns
///   Hopkins University Press.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `xPOTRF`. SIAM.
pub fn potrf_uplo_device_status<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    a: &mut DenseMatrix<F>,
) -> Result<CholeskyStatus> {
    crate::context::require_float_support::<F>(client, "potrf_uplo_device_status")?;
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "potrf_uplo (matrix A must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }

    let status = CholeskyStatus::zero(client);
    let n = a.nrows();
    if n == 0 {
        return Ok(status);
    }

    match uplo {
        Uplo::Lower => potrf_submatrix::<F>(
            client,
            n,
            a.raw_buf(),
            0,
            a.ld(),
            0,
            RawBuf::new(status.handle(), 1),
        ),
        Uplo::Upper => potrf_upper_submatrix::<F>(
            client,
            n,
            a.raw_buf(),
            0,
            a.ld(),
            0,
            RawBuf::new(status.handle(), 1),
        ),
    }

    Ok(status)
}

/// Blocked dense Cholesky factorization supporting both [`Uplo::Lower`] (`A = L Lᵀ`) and
/// [`Uplo::Upper`] (`A = Uᵀ U`), synchronizing to verify positive definiteness (LAPACK `POTRF`).
///
/// Overwrites the `uplo` triangle of `a` with the triangular factor and checks the resulting
/// [`CholeskyStatus`] on the host.
///
/// # Parameters
/// - `client`: CubeCL compute client used to run the factorization and read back status.
/// - `uplo`: Which triangle of `a` to factorize ([`Uplo::Lower`] or [`Uplo::Upper`]).
/// - `a`: Square `n × n` column-major [`DenseMatrix`] overwritten in place on the `uplo`
///   triangle.
///
/// # Returns
/// `Ok(())` when `A` is symmetric positive definite.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
/// - [`LibreSparseError::NotPositiveDefinite`] with the 1-based failing pivot index if `A` is
///   not SPD.
/// - [`LibreSparseError::DeviceError`] if reading the device status fails.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §4.2. Johns
///   Hopkins University Press.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `xPOTRF`. SIAM.
pub fn potrf_uplo<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    a: &mut DenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "potrf_uplo")?;
    let status = potrf_uplo_device_status(client, uplo, a)?;
    status.check(client)
}

/// Parallel batched `64x64` triangular diagonal-block inversion (`trtri`) for [`potrs_uplo`].
///
/// Each CTA (`CubeCount::Static(num_blocks_64, 1, 1)`, `CubeDim::new_2d(32, 8)`) inverts one
/// `64x64` diagonal block of `a` (padding past `m` with the identity matrix) in `3 * 32 * 33`
/// shared memory (`12.7 KB` in `f32`, `25.3 KB` in `f64`) and writes the full `64x64` slot
/// (active triangle = inverse, strict opposite triangle = `0`) into `inv_out`.
/// For `is_lower == false` (`Uplo::Upper`), `U` is transposed on load and store so the exact
/// same lower-triangular inversion path handles both triangles.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trtri_64_batched_kernel<F: Float>(
    a: &[F],
    inv_out: &mut [F],
    a_offset_u32: u32,
    m_u32: u32,
    lda_u32: u32,
    macro_blk_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
    #[comptime] use_plane: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * POTRF_BLOCK_SIZE + lane;
    let bid = CUBE_POS_X as usize;
    let a_off = a_offset_u32 as usize;
    let m = m_u32 as usize;
    let lda = lda_u32 as usize;
    let macro_blk = macro_blk_u32 as usize;
    let blocks_per_macro = macro_blk >> 6usize;
    let mb = bid / blocks_per_macro;
    let sub = bid - mb * blocks_per_macro;
    let j0 = mb * macro_blk + sub * 64usize;
    let inv_base = mb * macro_blk * macro_blk + sub * 64usize + sub * 64usize * macro_blk;

    let blk_elems = comptime!(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
    let dst11 = 2usize * blk_elems;
    let mut s = Shared::<[F]>::new_slice(3usize * blk_elems);
    let bcast_len = comptime!(if use_plane { 1usize } else { 64usize });
    let mut bcast = Shared::<[F]>::new_slice(bcast_len);
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    // 1. Coalesced load of L_00, L_10, L_11 (or U_00^T, U_01^T, U_11^T) with identity tail padding.
    let mut c = warp;
    while c < POTRF_BLOCK_SIZE {
        let r0 = j0 + lane;
        let c0 = j0 + c;
        let r1 = r0 + POTRF_BLOCK_SIZE;
        let c1 = c0 + POTRF_BLOCK_SIZE;
        if lane >= c {
            s[c * POTRF_SMEM_STRIDE + lane] = if comptime!(is_unit) && lane == c {
                one
            } else if r0 < m && c0 < m {
                if comptime!(is_lower) {
                    a[a_off + r0 + c0 * lda]
                } else {
                    a[a_off + c0 + r0 * lda]
                }
            } else if lane == c {
                one
            } else {
                zero
            };
            s[dst11 + c * POTRF_SMEM_STRIDE + lane] = if comptime!(is_unit) && lane == c {
                one
            } else if r1 < m && c1 < m {
                if comptime!(is_lower) {
                    a[a_off + r1 + c1 * lda]
                } else {
                    a[a_off + c1 + r1 * lda]
                }
            } else if lane == c {
                one
            } else {
                zero
            };
        }
        s[blk_elems + lane * POTRF_SMEM_STRIDE + c] = if r1 < m && c0 < m {
            if comptime!(is_lower) {
                a[a_off + r1 + c0 * lda]
            } else {
                a[a_off + c0 + r1 * lda]
            }
        } else {
            zero
        };
        c += 8usize;
    }
    sync_cube();

    // 2. Invert L_00 (warps 0..3) and L_11 (warps 4..7) simultaneously into row-major X_00, X_11.
    let blk_idx = warp >> 2usize;
    let db = blk_idx * dst11;
    let w_loc = warp & 3usize;
    let lane_stride = lane * POTRF_SMEM_STRIDE;
    let db_col = db + lane_stride;
    let d_self = s[db_col + lane];
    let inv_self = if d_self != zero { one / d_self } else { zero };
    let r_a = w_loc * 8usize;
    let k_a = r_a + 8usize;
    let mut x0 = select(lane == r_a, one, zero);
    let mut x1 = select(lane == r_a + 1usize, one, zero);
    let mut x2 = select(lane == r_a + 2usize, one, zero);
    let mut x3 = select(lane == r_a + 3usize, one, zero);
    let mut x4 = select(lane == r_a + 4usize, one, zero);
    let mut x5 = select(lane == r_a + 5usize, one, zero);
    let mut x6 = select(lane == r_a + 6usize, one, zero);
    let mut x7 = select(lane == r_a + 7usize, one, zero);

    if comptime!(use_plane) {
        let mut step = 0usize;
        while step < k_a {
            let k = k_a - 1usize - step;
            if lane == k {
                x0 *= inv_self;
                x1 *= inv_self;
                x2 *= inv_self;
                x3 *= inv_self;
                x4 *= inv_self;
                x5 *= inv_self;
                x6 *= inv_self;
                x7 *= inv_self;
            }
            let k_u32 = k as u32;
            let xk0 = plane_shuffle(x0, k_u32);
            let xk1 = plane_shuffle(x1, k_u32);
            let xk2 = plane_shuffle(x2, k_u32);
            let xk3 = plane_shuffle(x3, k_u32);
            let xk4 = plane_shuffle(x4, k_u32);
            let xk5 = plane_shuffle(x5, k_u32);
            let xk6 = plane_shuffle(x6, k_u32);
            let xk7 = plane_shuffle(x7, k_u32);
            if lane < k {
                let l_kc = s[db_col + k];
                x0 = fma(-l_kc, xk0, x0);
                x1 = fma(-l_kc, xk1, x1);
                x2 = fma(-l_kc, xk2, x2);
                x3 = fma(-l_kc, xk3, x3);
                x4 = fma(-l_kc, xk4, x4);
                x5 = fma(-l_kc, xk5, x5);
                x6 = fma(-l_kc, xk6, x6);
                x7 = fma(-l_kc, xk7, x7);
            }
            step += 1usize;
        }
    } else {
        let bcast_base = warp * 8usize;
        let mut step = 0usize;
        while step < 32usize {
            if step < k_a {
                let k = k_a - 1usize - step;
                if lane == k {
                    x0 *= inv_self;
                    x1 *= inv_self;
                    x2 *= inv_self;
                    x3 *= inv_self;
                    x4 *= inv_self;
                    x5 *= inv_self;
                    x6 *= inv_self;
                    x7 *= inv_self;
                    bcast[bcast_base] = x0;
                    bcast[bcast_base + 1usize] = x1;
                    bcast[bcast_base + 2usize] = x2;
                    bcast[bcast_base + 3usize] = x3;
                    bcast[bcast_base + 4usize] = x4;
                    bcast[bcast_base + 5usize] = x5;
                    bcast[bcast_base + 6usize] = x6;
                    bcast[bcast_base + 7usize] = x7;
                }
            }
            sync_cube();
            if step < k_a {
                let k = k_a - 1usize - step;
                if lane < k {
                    let xk0 = bcast[bcast_base];
                    let xk1 = bcast[bcast_base + 1usize];
                    let xk2 = bcast[bcast_base + 2usize];
                    let xk3 = bcast[bcast_base + 3usize];
                    let xk4 = bcast[bcast_base + 4usize];
                    let xk5 = bcast[bcast_base + 5usize];
                    let xk6 = bcast[bcast_base + 6usize];
                    let xk7 = bcast[bcast_base + 7usize];
                    let l_kc = s[db_col + k];
                    x0 = fma(-l_kc, xk0, x0);
                    x1 = fma(-l_kc, xk1, x1);
                    x2 = fma(-l_kc, xk2, x2);
                    x3 = fma(-l_kc, xk3, x3);
                    x4 = fma(-l_kc, xk4, x4);
                    x5 = fma(-l_kc, xk5, x5);
                    x6 = fma(-l_kc, xk6, x6);
                    x7 = fma(-l_kc, xk7, x7);
                }
            }
            sync_cube();
            step += 1usize;
        }
    }
    sync_cube();
    let db_row = db + lane;
    s[db_row + r_a * POTRF_SMEM_STRIDE] = x0;
    s[db_row + (r_a + 1usize) * POTRF_SMEM_STRIDE] = x1;
    s[db_row + (r_a + 2usize) * POTRF_SMEM_STRIDE] = x2;
    s[db_row + (r_a + 3usize) * POTRF_SMEM_STRIDE] = x3;
    s[db_row + (r_a + 4usize) * POTRF_SMEM_STRIDE] = x4;
    s[db_row + (r_a + 5usize) * POTRF_SMEM_STRIDE] = x5;
    s[db_row + (r_a + 6usize) * POTRF_SMEM_STRIDE] = x6;
    s[db_row + (r_a + 7usize) * POTRF_SMEM_STRIDE] = x7;
    sync_cube();

    // 3. T_10 = L_10 * X_00 (all 8 warps, 4 outputs/thread).
    let tx = tid & 15usize;
    let ty = tid >> 4usize;
    let tx_row0 = tx * POTRF_SMEM_STRIDE;
    let tx_row1 = (tx + 16usize) * POTRF_SMEM_STRIDE;
    let mut c00 = zero;
    let mut c10 = zero;
    let mut c01 = zero;
    let mut c11 = zero;
    let mut kk = 0usize;
    while kk < 32usize {
        #[unroll]
        for u in 0..4usize {
            let k = kk + u;
            let a0 = s[blk_elems + tx_row0 + k];
            let a1 = s[blk_elems + tx_row1 + k];
            let b0 = s[k * POTRF_SMEM_STRIDE + ty];
            let b1 = s[k * POTRF_SMEM_STRIDE + (ty + 16usize)];
            c00 = fma(a0, b0, c00);
            c10 = fma(a1, b0, c10);
            c01 = fma(a0, b1, c01);
            c11 = fma(a1, b1, c11);
        }
        kk += 4usize;
    }
    sync_cube();
    s[blk_elems + tx_row0 + ty] = c00;
    s[blk_elems + tx_row1 + ty] = c10;
    s[blk_elems + tx_row0 + (ty + 16usize)] = c01;
    s[blk_elems + tx_row1 + (ty + 16usize)] = c11;
    sync_cube();

    // 4. X_10 = -X_11 * T_10 (all 8 warps, 4 outputs/thread).
    c00 = zero;
    c10 = zero;
    c01 = zero;
    c11 = zero;
    kk = 0usize;
    while kk < 32usize {
        #[unroll]
        for u in 0..4usize {
            let k = kk + u;
            let a0 = s[dst11 + tx_row0 + k];
            let a1 = s[dst11 + tx_row1 + k];
            let b0 = s[blk_elems + k * POTRF_SMEM_STRIDE + ty];
            let b1 = s[blk_elems + k * POTRF_SMEM_STRIDE + (ty + 16usize)];
            c00 = fma(a0, b0, c00);
            c10 = fma(a1, b0, c10);
            c01 = fma(a0, b1, c01);
            c11 = fma(a1, b1, c11);
        }
        kk += 4usize;
    }
    sync_cube();
    s[blk_elems + tx_row0 + ty] = -c00;
    s[blk_elems + tx_row1 + ty] = -c10;
    s[blk_elems + tx_row0 + (ty + 16usize)] = -c01;
    s[blk_elems + tx_row1 + (ty + 16usize)] = -c11;
    sync_cube();

    // 5. Coalesced store of full 64x64 slot (exact inverse + zero opposite triangle) to inv_out.
    let mut cw = warp;
    while cw < POTRF_BLOCK_SIZE {
        if comptime!(is_lower) {
            inv_out[inv_base + lane + cw * macro_blk] = if lane >= cw {
                s[lane * POTRF_SMEM_STRIDE + cw]
            } else {
                zero
            };
            inv_out[inv_base + (POTRF_BLOCK_SIZE + lane) + cw * macro_blk] =
                s[blk_elems + lane * POTRF_SMEM_STRIDE + cw];
            inv_out[inv_base + lane + (POTRF_BLOCK_SIZE + cw) * macro_blk] = zero;
            inv_out[inv_base + (POTRF_BLOCK_SIZE + lane) + (POTRF_BLOCK_SIZE + cw) * macro_blk] =
                if lane >= cw {
                    s[dst11 + lane * POTRF_SMEM_STRIDE + cw]
                } else {
                    zero
                };
        } else {
            inv_out[inv_base + lane + cw * macro_blk] = if lane <= cw {
                s[cw * POTRF_SMEM_STRIDE + lane]
            } else {
                zero
            };
            inv_out[inv_base + (POTRF_BLOCK_SIZE + lane) + cw * macro_blk] = zero;
            inv_out[inv_base + lane + (POTRF_BLOCK_SIZE + cw) * macro_blk] =
                s[blk_elems + cw * POTRF_SMEM_STRIDE + lane];
            inv_out[inv_base + (POTRF_BLOCK_SIZE + lane) + (POTRF_BLOCK_SIZE + cw) * macro_blk] =
                if lane <= cw {
                    s[dst11 + cw * POTRF_SMEM_STRIDE + lane]
                } else {
                    zero
                };
        }
        cw += 8usize;
    }
}

/// Recursive-doubling `trtri` combine step 1: `T_b = A_offdiag_b * D_first_b` (`cur x cur x cur`)
/// across all diagonal pairs in parallel using a `32x32` register-tiled (`2x2`/thread) SMEM GEMM.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn trtri_combine_step1_kernel<F: Float>(
    a: &[F],
    inv: &[F],
    tmp: &mut [F],
    a_offset_u32: u32,
    m_u32: u32,
    lda_u32: u32,
    cur_u32: u32,
    macro_blk_u32: u32,
    #[comptime] is_lower: bool,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let row0 = (CUBE_POS_X as usize) * 32usize;
    let col0 = (CUBE_POS_Y as usize) * 32usize;
    let pair = CUBE_POS_Z as usize;

    let a_off = a_offset_u32 as usize;
    let m = m_u32 as usize;
    let lda = lda_u32 as usize;
    let cur = cur_u32 as usize;
    let macro_blk = macro_blk_u32 as usize;
    let pairs_per_macro = macro_blk / (2usize * cur);
    let mb = pair / pairs_per_macro;
    let sub_pair = pair - mb * pairs_per_macro;
    let sub0 = sub_pair * (2usize * cur);
    let mb_g = mb * macro_blk;
    let mb_inv = mb * macro_blk * macro_blk;

    let a_r_base = if comptime!(is_lower) {
        mb_g + sub0 + cur
    } else {
        mb_g + sub0
    };
    let a_c_base = if comptime!(is_lower) {
        mb_g + sub0
    } else {
        mb_g + sub0 + cur
    };
    let d_base = if comptime!(is_lower) {
        mb_inv + sub0 + sub0 * macro_blk
    } else {
        mb_inv + (sub0 + cur) + (sub0 + cur) * macro_blk
    };

    let mut sa = Shared::<[F]>::new_slice(16usize * 33usize);
    let mut sb = Shared::<[F]>::new_slice(32usize * 17usize);
    let zero = F::new(0.0_f32);

    let mut c00 = zero;
    let mut c10 = zero;
    let mut c01 = zero;
    let mut c11 = zero;

    let mut k0 = 0usize;
    if comptime!(is_lower) {
        k0 = col0;
    }
    let k_end = if comptime!(is_lower) {
        cur
    } else {
        col0 + 32usize
    };
    while k0 < k_end {
        let ar0 = a_r_base + row0 + tx;
        let ar1 = ar0 + 16usize;
        let ac = a_c_base + k0 + ty;
        sa[ty * 33usize + tx] = if ar0 < m && ac < m {
            a[a_off + ar0 + ac * lda]
        } else {
            zero
        };
        sa[ty * 33usize + tx + 16usize] = if ar1 < m && ac < m {
            a[a_off + ar1 + ac * lda]
        } else {
            zero
        };

        let br = k0 + tx;
        let bc0 = col0 + ty;
        let bc1 = bc0 + 16usize;
        sb[ty * 17usize + tx] = inv[d_base + br + bc0 * macro_blk];
        sb[(ty + 16usize) * 17usize + tx] = inv[d_base + br + bc1 * macro_blk];

        sync_cube();
        #[unroll]
        for p in 0..16usize {
            let a0 = sa[p * 33usize + tx];
            let a1 = sa[p * 33usize + tx + 16usize];
            let b0 = sb[ty * 17usize + p];
            let b1 = sb[(ty + 16usize) * 17usize + p];
            c00 = fma(a0, b0, c00);
            c10 = fma(a1, b0, c10);
            c01 = fma(a0, b1, c01);
            c11 = fma(a1, b1, c11);
        }
        sync_cube();
        k0 += 16usize;
    }

    let t_base = pair * cur * cur;
    let r0 = row0 + tx;
    let r1 = r0 + 16usize;
    let c0 = col0 + ty;
    let c1 = c0 + 16usize;
    tmp[t_base + r0 + c0 * cur] = c00;
    tmp[t_base + r1 + c0 * cur] = c10;
    tmp[t_base + r0 + c1 * cur] = c01;
    tmp[t_base + r1 + c1 * cur] = c11;
}

/// Recursive-doubling `trtri` combine step 2: `D_offdiag_b = -D_second_b * T_b` (`cur x cur x cur`)
/// and zeroes the symmetric opposite off-diagonal block of `inv` in the same launch.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn trtri_combine_step2_kernel<F: Float>(
    inv: &mut [F],
    tmp: &[F],
    cur_u32: u32,
    macro_blk_u32: u32,
    #[comptime] is_lower: bool,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let row0 = (CUBE_POS_X as usize) * 32usize;
    let col0 = (CUBE_POS_Y as usize) * 32usize;
    let pair = CUBE_POS_Z as usize;

    let cur = cur_u32 as usize;
    let macro_blk = macro_blk_u32 as usize;
    let pairs_per_macro = macro_blk / (2usize * cur);
    let mb = pair / pairs_per_macro;
    let sub_pair = pair - mb * pairs_per_macro;
    let sub0 = sub_pair * (2usize * cur);
    let mb_inv = mb * macro_blk * macro_blk;

    let d_base = if comptime!(is_lower) {
        mb_inv + (sub0 + cur) + (sub0 + cur) * macro_blk
    } else {
        mb_inv + sub0 + sub0 * macro_blk
    };
    let out_base = if comptime!(is_lower) {
        mb_inv + (sub0 + cur) + sub0 * macro_blk
    } else {
        mb_inv + sub0 + (sub0 + cur) * macro_blk
    };
    let zero_base = if comptime!(is_lower) {
        mb_inv + sub0 + (sub0 + cur) * macro_blk
    } else {
        mb_inv + (sub0 + cur) + sub0 * macro_blk
    };
    let t_base = pair * cur * cur;

    let mut sa = Shared::<[F]>::new_slice(16usize * 33usize);
    let mut sb = Shared::<[F]>::new_slice(32usize * 17usize);
    let zero = F::new(0.0_f32);

    let mut c00 = zero;
    let mut c10 = zero;
    let mut c01 = zero;
    let mut c11 = zero;

    let mut k0 = 0usize;
    if comptime!(!is_lower) {
        k0 = row0;
    }
    let k_end = if comptime!(is_lower) {
        row0 + 32usize
    } else {
        cur
    };
    while k0 < k_end {
        let ar0 = row0 + tx;
        let ar1 = ar0 + 16usize;
        let ac = k0 + ty;
        sa[ty * 33usize + tx] = inv[d_base + ar0 + ac * macro_blk];
        sa[ty * 33usize + tx + 16usize] = inv[d_base + ar1 + ac * macro_blk];

        let br = k0 + tx;
        let bc0 = col0 + ty;
        let bc1 = bc0 + 16usize;
        sb[ty * 17usize + tx] = tmp[t_base + br + bc0 * cur];
        sb[(ty + 16usize) * 17usize + tx] = tmp[t_base + br + bc1 * cur];

        sync_cube();
        #[unroll]
        for p in 0..16usize {
            let a0 = sa[p * 33usize + tx];
            let a1 = sa[p * 33usize + tx + 16usize];
            let b0 = sb[ty * 17usize + p];
            let b1 = sb[(ty + 16usize) * 17usize + p];
            c00 = fma(a0, b0, c00);
            c10 = fma(a1, b0, c10);
            c01 = fma(a0, b1, c01);
            c11 = fma(a1, b1, c11);
        }
        sync_cube();
        k0 += 16usize;
    }

    let r0 = row0 + tx;
    let r1 = r0 + 16usize;
    let c0 = col0 + ty;
    let c1 = c0 + 16usize;
    inv[out_base + r0 + c0 * macro_blk] = -c00;
    inv[out_base + r1 + c0 * macro_blk] = -c10;
    inv[out_base + r0 + c1 * macro_blk] = -c01;
    inv[out_base + r1 + c1 * macro_blk] = -c11;
    inv[zero_base + r0 + c0 * macro_blk] = zero;
    inv[zero_base + r1 + c0 * macro_blk] = zero;
    inv[zero_base + r0 + c1 * macro_blk] = zero;
    inv[zero_base + r1 + c1 * macro_blk] = zero;
}

/// Pre-inverted `macro_blk x macro_blk` diagonal blocks of a triangular factor (`L` or `U`)
/// built in parallel on GPU via batched `64x64` `trtri` + recursive doubling, reusable across
/// multiple left/right triangular solves (`potrs_uplo`, `sygvd`).
pub(crate) struct TriDiagInverses {
    inv_handle: Handle,
    inv_elems: usize,
    macro_blk: usize,
    num_macro: usize,
}

/// Invert all `macro_blk x macro_blk` diagonal blocks of a square `m x m` triangular factor on
/// GPU in parallel (works on all backends: CUDA, ROCm, Metal, WGPU SPIR-V, and WGPU WGSL).
pub(crate) fn build_tri_diag_inverses<F: Float + CubeElement>(
    client: &Client,
    uplo: Uplo,
    factor: &DenseMatrix<F>,
) -> Option<TriDiagInverses> {
    let m = factor.nrows();
    if factor.ncols() != m {
        return None;
    }
    build_tri_diag_inverses_raw::<F>(
        client,
        uplo,
        Diag::NonUnit,
        m,
        factor.raw_buf(),
        0,
        factor.ld(),
        None,
    )
}

/// Invert all `macro_blk x macro_blk` diagonal blocks of a square `m x m` triangular submatrix
/// `a[a_offset..]` (`lda`) on GPU in parallel, supporting [`Diag::Unit`] and an optional
/// `max_macro_blk` cap (e.g., `Some(256)` for single-solve `trsm` to minimize extra diagonal
/// GEMM FLOPs and combine overhead).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_tri_diag_inverses_raw<F: Float + CubeElement>(
    client: &Client,
    uplo: Uplo,
    diag: Diag,
    m: usize,
    a_raw: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    max_macro_blk: Option<usize>,
) -> Option<TriDiagInverses> {
    if m < 128 {
        return None;
    }
    let (use_plane_raw, num_warps) = plane_reduce_params(client);
    let use_plane = use_plane_raw && num_warps == 8;
    let elem_bytes = core::mem::size_of::<F>();
    let trtri_smem =
        (3 * POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE + if use_plane { 1 } else { 64 }) * elem_bytes;
    let max_smem = client.properties().hardware.max_shared_memory_size;
    if max_smem < trtri_smem {
        return None;
    }

    let is_lower = uplo == Uplo::Lower;
    let is_unit = diag == Diag::Unit;
    let default_macro = if elem_bytes == 4 && m >= 1024 {
        512usize
    } else if m >= 256 {
        256usize
    } else {
        128usize
    };
    let macro_blk = match max_macro_blk {
        Some(cap) => default_macro.min(cap).max(128),
        None => default_macro,
    };
    let num_macro = m.div_ceil(macro_blk);
    let blocks_per_macro = macro_blk / 64;
    let num_blocks_64 = num_macro * blocks_per_macro;

    let inv_elems = num_macro * macro_blk * macro_blk;
    let inv_handle = client.empty(inv_elems * elem_bytes);
    let inv_raw = RawBuf::new(&inv_handle, inv_elems);

    let max_cur = macro_blk / 2;
    let tmp_elems = num_macro * max_cur * max_cur;
    let tmp_handle = client.empty(tmp_elems * elem_bytes);
    let tmp_raw = RawBuf::new(&tmp_handle, tmp_elems);

    unsafe {
        trtri_64_batched_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(num_blocks_64 as u32, 1, 1),
            CubeDim::new_2d(POTRF_BLOCK_SIZE as u32, 8),
            a_raw.as_arg(),
            inv_raw.as_arg(),
            a_offset as u32,
            m as u32,
            lda as u32,
            macro_blk as u32,
            is_lower,
            is_unit,
            use_plane,
        );
    }
    let mut cur = 64usize;
    while cur < macro_blk {
        let num_pairs = num_macro * (macro_blk / (2 * cur));
        let tiles = (cur / 32) as u32;
        unsafe {
            trtri_combine_step1_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(tiles, tiles, num_pairs as u32),
                CubeDim::new_2d(16, 16),
                a_raw.as_arg(),
                inv_raw.as_arg(),
                tmp_raw.as_arg(),
                a_offset as u32,
                m as u32,
                lda as u32,
                cur as u32,
                macro_blk as u32,
                is_lower,
            );
            trtri_combine_step2_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(tiles, tiles, num_pairs as u32),
                CubeDim::new_2d(16, 16),
                inv_raw.as_arg(),
                tmp_raw.as_arg(),
                cur as u32,
                macro_blk as u32,
                is_lower,
            );
        }
        cur *= 2;
    }

    Some(TriDiagInverses {
        inv_handle,
        inv_elems,
        macro_blk,
        num_macro,
    })
}

/// Solve `op(factor) * X = B` using pre-inverted diagonal blocks (`inv`) and pure BLAS-3 GEMMs.
///
/// Writes the solution `X` (`m x n`) into `b_out` (`ldb_out`). Updates remaining blocks of `b_in`
/// in place as scratch (`b_in` and `b_out` must not alias).
#[allow(clippy::too_many_arguments)]
pub(crate) fn trsm_left_with_inverses<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    trans: Transpose,
    factor: &DenseMatrix<F>,
    inv: &TriDiagInverses,
    b_in: RawBuf<'_>,
    ldb_in: usize,
    b_out: RawBuf<'_>,
    ldb_out: usize,
    n: usize,
) {
    let m = factor.nrows();
    let a_raw = factor.raw_buf();
    let lda = factor.ld();
    let inv_raw = RawBuf::new(&inv.inv_handle, inv.inv_elems);
    let macro_blk = inv.macro_blk;
    let num_macro = inv.num_macro;

    let one = F::new(1.0);
    let zero = F::new(0.0);
    let neg_one = F::new(-1.0);

    let is_lower_op = (uplo == Uplo::Lower && trans == Transpose::NoTrans)
        || (uplo == Uplo::Upper && trans == Transpose::Trans);

    if is_lower_op {
        for b_idx in 0..num_macro {
            let k = b_idx * macro_blk;
            let jb = macro_blk.min(m - k);
            let inv_off = b_idx * macro_blk * macro_blk;
            gemm_submatrix(
                client,
                trans,
                Transpose::NoTrans,
                jb,
                n,
                jb,
                one,
                inv_raw,
                inv_off,
                macro_blk,
                b_in,
                k,
                ldb_in,
                zero,
                b_out,
                k,
                ldb_out,
            );
            let rem = m - (k + jb);
            if rem > 0 {
                let a_sub_off = match trans {
                    Transpose::NoTrans => (k + jb) + k * lda,
                    Transpose::Trans => k + (k + jb) * lda,
                };
                gemm_submatrix(
                    client,
                    trans,
                    Transpose::NoTrans,
                    rem,
                    n,
                    jb,
                    neg_one,
                    a_raw,
                    a_sub_off,
                    lda,
                    b_out,
                    k,
                    ldb_out,
                    one,
                    b_in,
                    k + jb,
                    ldb_in,
                );
            }
        }
    } else {
        for b_idx in (0..num_macro).rev() {
            let k = b_idx * macro_blk;
            let jb = macro_blk.min(m - k);
            let inv_off = b_idx * macro_blk * macro_blk;
            gemm_submatrix(
                client,
                trans,
                Transpose::NoTrans,
                jb,
                n,
                jb,
                one,
                inv_raw,
                inv_off,
                macro_blk,
                b_in,
                k,
                ldb_in,
                zero,
                b_out,
                k,
                ldb_out,
            );
            if k > 0 {
                let a_sub_off = match trans {
                    Transpose::NoTrans => k * lda,
                    Transpose::Trans => k,
                };
                gemm_submatrix(
                    client,
                    trans,
                    Transpose::NoTrans,
                    k,
                    n,
                    jb,
                    neg_one,
                    a_raw,
                    a_sub_off,
                    lda,
                    b_out,
                    k,
                    ldb_out,
                    one,
                    b_in,
                    0,
                    ldb_in,
                );
            }
        }
    }
}

/// Solve `X * op(factor) = B` using pre-inverted diagonal blocks (`inv`) and pure BLAS-3 GEMMs.
///
/// Writes the solution `X` (`m_rows x n`) into `b_out` (`ldb_out`). Updates remaining column blocks
/// of `b_in` in place as scratch (`b_in` and `b_out` must not alias).
#[allow(clippy::too_many_arguments)]
pub(crate) fn trsm_right_with_inverses<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    trans: Transpose,
    factor: &DenseMatrix<F>,
    inv: &TriDiagInverses,
    b_in: RawBuf<'_>,
    ldb_in: usize,
    b_out: RawBuf<'_>,
    ldb_out: usize,
    m_rows: usize,
) {
    let n = factor.nrows();
    let a_raw = factor.raw_buf();
    let lda = factor.ld();
    let inv_raw = RawBuf::new(&inv.inv_handle, inv.inv_elems);
    let macro_blk = inv.macro_blk;
    let num_macro = inv.num_macro;

    let one = F::new(1.0);
    let zero = F::new(0.0);
    let neg_one = F::new(-1.0);

    let is_upper_op = (uplo == Uplo::Lower && trans == Transpose::Trans)
        || (uplo == Uplo::Upper && trans == Transpose::NoTrans);

    if is_upper_op {
        for b_idx in 0..num_macro {
            let k = b_idx * macro_blk;
            let jb = macro_blk.min(n - k);
            let inv_off = b_idx * macro_blk * macro_blk;
            gemm_submatrix(
                client,
                Transpose::NoTrans,
                trans,
                m_rows,
                jb,
                jb,
                one,
                b_in,
                k * ldb_in,
                ldb_in,
                inv_raw,
                inv_off,
                macro_blk,
                zero,
                b_out,
                k * ldb_out,
                ldb_out,
            );
            let rem = n - (k + jb);
            if rem > 0 {
                let a_sub_off = match trans {
                    Transpose::Trans => (k + jb) + k * lda,
                    Transpose::NoTrans => k + (k + jb) * lda,
                };
                gemm_submatrix(
                    client,
                    Transpose::NoTrans,
                    trans,
                    m_rows,
                    rem,
                    jb,
                    neg_one,
                    b_out,
                    k * ldb_out,
                    ldb_out,
                    a_raw,
                    a_sub_off,
                    lda,
                    one,
                    b_in,
                    (k + jb) * ldb_in,
                    ldb_in,
                );
            }
        }
    } else {
        for b_idx in (0..num_macro).rev() {
            let k = b_idx * macro_blk;
            let jb = macro_blk.min(n - k);
            let inv_off = b_idx * macro_blk * macro_blk;
            gemm_submatrix(
                client,
                Transpose::NoTrans,
                trans,
                m_rows,
                jb,
                jb,
                one,
                b_in,
                k * ldb_in,
                ldb_in,
                inv_raw,
                inv_off,
                macro_blk,
                zero,
                b_out,
                k * ldb_out,
                ldb_out,
            );
            if k > 0 {
                let a_sub_off = match trans {
                    Transpose::NoTrans => k,
                    Transpose::Trans => k * lda,
                };
                gemm_submatrix(
                    client,
                    Transpose::NoTrans,
                    trans,
                    m_rows,
                    k,
                    jb,
                    neg_one,
                    b_out,
                    k * ldb_out,
                    ldb_out,
                    a_raw,
                    a_sub_off,
                    lda,
                    one,
                    b_in,
                    0,
                    ldb_in,
                );
            }
        }
    }
}

/// Solve `op(A) * X = B` in place (`B` overwritten with `X`) using pre-inverted diagonal blocks
/// (`inv`) and recursive binary-split BLAS-3 GEMMs.
///
/// Compared to iterative right-looking panel updates, recursive binary splitting executes the
/// exact same FLOP count and leaf diagonal solves while shrinking trailing `beta = 1` `C`
/// read+write DRAM traffic from `O((m / macro_blk)^2)` to `O(log2(m / macro_blk))` (3.75× less
/// memory traffic at `m = 2048, macro_blk = 128`) and concentrating 50% of all FLOPs into a
/// single `m/2 × n × m/2` peak-throughput GEMM.
#[allow(clippy::too_many_arguments)]
pub(crate) fn trsm_left_inplace_with_inverses<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    trans: Transpose,
    m: usize,
    n: usize,
    a_raw: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    inv: &TriDiagInverses,
    b_raw: RawBuf<'_>,
    b_offset: usize,
    ldb: usize,
) {
    let inv_raw = RawBuf::new(&inv.inv_handle, inv.inv_elems);
    let macro_blk = inv.macro_blk;
    let num_macro = inv.num_macro;

    let tmp_ld = macro_blk;
    let tmp_elems = tmp_ld * n;
    let tmp_handle = client.empty(tmp_elems * core::mem::size_of::<F>());
    let tmp_raw = RawBuf::new(&tmp_handle, tmp_elems);

    let is_lower_op = (uplo == Uplo::Lower && trans == Transpose::NoTrans)
        || (uplo == Uplo::Upper && trans == Transpose::Trans);

    #[allow(clippy::too_many_arguments)]
    fn solve_rec<F: Float + CubeElement + num_traits::Float>(
        client: &Client,
        trans: Transpose,
        is_lower_op: bool,
        m: usize,
        n: usize,
        macro_blk: usize,
        a_raw: RawBuf<'_>,
        a_offset: usize,
        lda: usize,
        inv_raw: RawBuf<'_>,
        b_raw: RawBuf<'_>,
        b_offset: usize,
        ldb: usize,
        tmp_raw: RawBuf<'_>,
        tmp_ld: usize,
        start_blk: usize,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        let k = start_blk * macro_blk;
        let len = (count * macro_blk).min(m - k);
        if count == 1 {
            let jb = len;
            let inv_off = start_blk * macro_blk * macro_blk;
            let tri_a_mode = if is_lower_op { 1u32 } else { 2u32 };
            gemm_submatrix_tri_a(
                client,
                trans,
                Transpose::NoTrans,
                jb,
                n,
                jb,
                F::new(1.0),
                inv_raw,
                inv_off,
                macro_blk,
                b_raw,
                b_offset + k,
                ldb,
                F::new(0.0),
                tmp_raw,
                0,
                tmp_ld,
                tri_a_mode,
            );
            copy_submatrix_2d::<F>(client, tmp_raw, 0, tmp_ld, b_raw, b_offset + k, ldb, jb, n);
            return;
        }

        let mid = count / 2;
        let split = mid * macro_blk;
        let rem = len - split;
        if is_lower_op {
            solve_rec::<F>(
                client,
                trans,
                is_lower_op,
                m,
                n,
                macro_blk,
                a_raw,
                a_offset,
                lda,
                inv_raw,
                b_raw,
                b_offset,
                ldb,
                tmp_raw,
                tmp_ld,
                start_blk,
                mid,
            );
            let a_sub_off = match trans {
                Transpose::NoTrans => a_offset + (k + split) + k * lda,
                Transpose::Trans => a_offset + k + (k + split) * lda,
            };
            gemm_submatrix(
                client,
                trans,
                Transpose::NoTrans,
                rem,
                n,
                split,
                F::new(-1.0),
                a_raw,
                a_sub_off,
                lda,
                b_raw,
                b_offset + k,
                ldb,
                F::new(1.0),
                b_raw,
                b_offset + k + split,
                ldb,
            );
            solve_rec::<F>(
                client,
                trans,
                is_lower_op,
                m,
                n,
                macro_blk,
                a_raw,
                a_offset,
                lda,
                inv_raw,
                b_raw,
                b_offset,
                ldb,
                tmp_raw,
                tmp_ld,
                start_blk + mid,
                count - mid,
            );
        } else {
            solve_rec::<F>(
                client,
                trans,
                is_lower_op,
                m,
                n,
                macro_blk,
                a_raw,
                a_offset,
                lda,
                inv_raw,
                b_raw,
                b_offset,
                ldb,
                tmp_raw,
                tmp_ld,
                start_blk + mid,
                count - mid,
            );
            let a_sub_off = match trans {
                Transpose::NoTrans => a_offset + k + (k + split) * lda,
                Transpose::Trans => a_offset + (k + split) + k * lda,
            };
            gemm_submatrix(
                client,
                trans,
                Transpose::NoTrans,
                split,
                n,
                rem,
                F::new(-1.0),
                a_raw,
                a_sub_off,
                lda,
                b_raw,
                b_offset + k + split,
                ldb,
                F::new(1.0),
                b_raw,
                b_offset + k,
                ldb,
            );
            solve_rec::<F>(
                client,
                trans,
                is_lower_op,
                m,
                n,
                macro_blk,
                a_raw,
                a_offset,
                lda,
                inv_raw,
                b_raw,
                b_offset,
                ldb,
                tmp_raw,
                tmp_ld,
                start_blk,
                mid,
            );
        }
    }

    solve_rec::<F>(
        client,
        trans,
        is_lower_op,
        m,
        n,
        macro_blk,
        a_raw,
        a_offset,
        lda,
        inv_raw,
        b_raw,
        b_offset,
        ldb,
        tmp_raw,
        tmp_ld,
        0,
        num_macro,
    );
}

/// Solve `X * op(A) = B` in place (`B` overwritten with `X`) using pre-inverted diagonal blocks
/// (`inv`) and recursive binary-split BLAS-3 GEMMs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn trsm_right_inplace_with_inverses<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    trans: Transpose,
    m: usize,
    n: usize,
    a_raw: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    inv: &TriDiagInverses,
    b_raw: RawBuf<'_>,
    b_offset: usize,
    ldb: usize,
) {
    let inv_raw = RawBuf::new(&inv.inv_handle, inv.inv_elems);
    let macro_blk = inv.macro_blk;
    let num_macro = inv.num_macro;

    let tmp_ld = m.div_ceil(4) * 4;
    let tmp_elems = tmp_ld * macro_blk;
    let tmp_handle = client.empty(tmp_elems * core::mem::size_of::<F>());
    let tmp_raw = RawBuf::new(&tmp_handle, tmp_elems);

    let is_upper_op = (uplo == Uplo::Lower && trans == Transpose::Trans)
        || (uplo == Uplo::Upper && trans == Transpose::NoTrans);

    #[allow(clippy::too_many_arguments)]
    fn solve_rec<F: Float + CubeElement + num_traits::Float>(
        client: &Client,
        trans: Transpose,
        is_upper_op: bool,
        m: usize,
        n: usize,
        macro_blk: usize,
        a_raw: RawBuf<'_>,
        a_offset: usize,
        lda: usize,
        inv_raw: RawBuf<'_>,
        b_raw: RawBuf<'_>,
        b_offset: usize,
        ldb: usize,
        tmp_raw: RawBuf<'_>,
        tmp_ld: usize,
        start_blk: usize,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        let k = start_blk * macro_blk;
        let len = (count * macro_blk).min(n - k);
        if count == 1 {
            let jb = len;
            let inv_off = start_blk * macro_blk * macro_blk;
            gemm_submatrix(
                client,
                Transpose::NoTrans,
                trans,
                m,
                jb,
                jb,
                F::new(1.0),
                b_raw,
                b_offset + k * ldb,
                ldb,
                inv_raw,
                inv_off,
                macro_blk,
                F::new(0.0),
                tmp_raw,
                0,
                tmp_ld,
            );
            copy_submatrix_2d::<F>(
                client,
                tmp_raw,
                0,
                tmp_ld,
                b_raw,
                b_offset + k * ldb,
                ldb,
                m,
                jb,
            );
            return;
        }

        let mid = count / 2;
        let split = mid * macro_blk;
        let rem = len - split;
        if is_upper_op {
            solve_rec::<F>(
                client,
                trans,
                is_upper_op,
                m,
                n,
                macro_blk,
                a_raw,
                a_offset,
                lda,
                inv_raw,
                b_raw,
                b_offset,
                ldb,
                tmp_raw,
                tmp_ld,
                start_blk,
                mid,
            );
            let a_sub_off = match trans {
                Transpose::Trans => a_offset + (k + split) + k * lda,
                Transpose::NoTrans => a_offset + k + (k + split) * lda,
            };
            gemm_submatrix(
                client,
                Transpose::NoTrans,
                trans,
                m,
                rem,
                split,
                F::new(-1.0),
                b_raw,
                b_offset + k * ldb,
                ldb,
                a_raw,
                a_sub_off,
                lda,
                F::new(1.0),
                b_raw,
                b_offset + (k + split) * ldb,
                ldb,
            );
            solve_rec::<F>(
                client,
                trans,
                is_upper_op,
                m,
                n,
                macro_blk,
                a_raw,
                a_offset,
                lda,
                inv_raw,
                b_raw,
                b_offset,
                ldb,
                tmp_raw,
                tmp_ld,
                start_blk + mid,
                count - mid,
            );
        } else {
            solve_rec::<F>(
                client,
                trans,
                is_upper_op,
                m,
                n,
                macro_blk,
                a_raw,
                a_offset,
                lda,
                inv_raw,
                b_raw,
                b_offset,
                ldb,
                tmp_raw,
                tmp_ld,
                start_blk + mid,
                count - mid,
            );
            let a_sub_off = match trans {
                Transpose::NoTrans => a_offset + (k + split) + k * lda,
                Transpose::Trans => a_offset + k + (k + split) * lda,
            };
            gemm_submatrix(
                client,
                Transpose::NoTrans,
                trans,
                m,
                split,
                rem,
                F::new(-1.0),
                b_raw,
                b_offset + (k + split) * ldb,
                ldb,
                a_raw,
                a_sub_off,
                lda,
                F::new(1.0),
                b_raw,
                b_offset + k * ldb,
                ldb,
            );
            solve_rec::<F>(
                client,
                trans,
                is_upper_op,
                m,
                n,
                macro_blk,
                a_raw,
                a_offset,
                lda,
                inv_raw,
                b_raw,
                b_offset,
                ldb,
                tmp_raw,
                tmp_ld,
                start_blk,
                mid,
            );
        }
    }

    solve_rec::<F>(
        client,
        trans,
        is_upper_op,
        m,
        n,
        macro_blk,
        a_raw,
        a_offset,
        lda,
        inv_raw,
        b_raw,
        b_offset,
        ldb,
        tmp_raw,
        tmp_ld,
        0,
        num_macro,
    );
}

/// Solve `A X = B` in place for multiple column-major right-hand sides `b` given a Cholesky
/// factor produced by [`potrf_uplo`] (LAPACK `POTRS`).
///
/// Executes two blocked BLAS-3 triangular solves (`TRSM`) on the GPU:
/// - For [`Uplo::Lower`] (`A = L Lᵀ`): solves `L Y = B` followed by `Lᵀ X = Y`.
/// - For [`Uplo::Upper`] (`A = Uᵀ U`): solves `Uᵀ Y = B` followed by `U X = Y`.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the triangular solve kernels are enqueued.
/// - `uplo`: Triangle of `factor` storing the Cholesky factor ([`Uplo::Lower`] or
///   [`Uplo::Upper`]).
/// - `factor`: Square `n × n` column-major [`DenseMatrix`] holding `L` or `U` from
///   [`potrf_uplo`].
/// - `b`: Column-major `n × nrhs` [`DenseMatrix`] holding `B` on entry and overwritten in
///   place with the solution `X` on exit.
///
/// # Returns
/// `Ok(())` once both triangular solve phases are enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `factor` is not square or
///   `b.nrows() != factor.nrows()`.
///
/// # References
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `xPOTRS`. SIAM.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §4.2.
pub fn potrs_uplo<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    factor: &DenseMatrix<F>,
    b: &mut DenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "potrs_uplo")?;
    if factor.nrows() != factor.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "potrs_uplo (factor must be square)",
            expected: factor.nrows(),
            actual: factor.ncols(),
        });
    }
    if b.nrows() != factor.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "potrs_uplo (B nrows)",
            expected: factor.nrows(),
            actual: b.nrows(),
        });
    }

    let m = b.nrows();
    let n = b.ncols();
    if m == 0 || n == 0 {
        return Ok(());
    }

    let one = F::new(1.0);
    let (t1, t2) = match uplo {
        Uplo::Lower => (Transpose::NoTrans, Transpose::Trans),
        Uplo::Upper => (Transpose::Trans, Transpose::NoTrans),
    };

    // Fast parallel batched diagonal-block inversion + ping-pong GEMM solve (MAGMA/cuSOLVER
    // `potrs` strategy): invert all `macro_blk x macro_blk` diagonal blocks of `factor` once in
    // parallel, then reuse those inverses across both the forward (`L`/`U^T`) and backward
    // (`L^T`/`U`) solves using pure GEMM dispatches with zero serial TRSM panel barriers.
    if m >= 256
        && n >= 8
        && let Some(inv) = build_tri_diag_inverses(client, uplo, factor)
    {
        let elem_bytes = core::mem::size_of::<F>();
        let ldy = (m + 3) & !3;
        let y_elems = ldy * n;
        let y_handle = client.empty(y_elems * elem_bytes);
        let y_raw = RawBuf::new(&y_handle, y_elems);
        let b_raw = b.raw_buf();
        let ldb = b.ld();

        trsm_left_with_inverses(client, uplo, t1, factor, &inv, b_raw, ldb, y_raw, ldy, n);
        trsm_left_with_inverses(client, uplo, t2, factor, &inv, y_raw, ldy, b_raw, ldb, n);
        return Ok(());
    }

    trsm_submatrix(
        client,
        Side::Left,
        uplo,
        t1,
        Diag::NonUnit,
        m,
        n,
        one,
        factor.raw_buf(),
        0,
        factor.ld(),
        b.raw_buf(),
        0,
        b.ld(),
    );
    trsm_submatrix(
        client,
        Side::Left,
        uplo,
        t2,
        Diag::NonUnit,
        m,
        n,
        one,
        factor.raw_buf(),
        0,
        factor.ld(),
        b.raw_buf(),
        0,
        b.ld(),
    );
    Ok(())
}

/// Solve `A x = b` in place for a single right-hand side vector `x` given a Cholesky factor
/// produced by [`potrf_uplo`].
///
/// Executes two blocked BLAS-2 triangular solves ([`trsv`]):
/// - For [`Uplo::Lower`] (`A = L Lᵀ`): solves `L y = b` followed by `Lᵀ x = y`.
/// - For [`Uplo::Upper`] (`A = Uᵀ U`): solves `Uᵀ y = b` followed by `U x = y`.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the triangular solve kernels are enqueued.
/// - `uplo`: Triangle of `factor` holding `L` ([`Uplo::Lower`]) or `U` ([`Uplo::Upper`]).
/// - `factor`: Square `n × n` column-major [`DenseMatrix`] containing the Cholesky factor.
/// - `x`: Length-`n` [`DeviceVec`] containing `b` on entry and overwritten in place with `x`.
///
/// # Returns
/// `Ok(())` once both triangular solves are enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `factor` is not square or
///   `x.len() != factor.nrows()`.
///
/// # References
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `xPOTRS`. SIAM.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §4.2.
pub fn potrs_vec_uplo<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    factor: &DenseMatrix<F>,
    x: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "potrs_vec_uplo")?;
    if factor.nrows() != factor.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "potrs_vec_uplo (factor must be square)",
            expected: factor.nrows(),
            actual: factor.ncols(),
        });
    }
    if x.len() != factor.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "potrs_vec_uplo (x length)",
            expected: factor.nrows(),
            actual: x.len(),
        });
    }

    let (t1, t2) = match uplo {
        Uplo::Lower => (Transpose::NoTrans, Transpose::Trans),
        Uplo::Upper => (Transpose::Trans, Transpose::NoTrans),
    };
    trsv(client, uplo, t1, Diag::NonUnit, factor, x)?;
    trsv(client, uplo, t2, Diag::NonUnit, factor, x)?;
    Ok(())
}

/// Solve `A X = B` in place for multiple column-major right-hand sides `b` given the lower
/// Cholesky factor `l` produced by [`potrf`] (`A = L Lᵀ`, LAPACK `POTRS`).
///
/// Shorthand for `potrs_uplo(client, Uplo::Lower, l, b)`.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the triangular solve kernels are enqueued.
/// - `l`: Square `n × n` column-major [`DenseMatrix`] whose lower triangle stores `L`.
/// - `b`: Column-major `n × nrhs` [`DenseMatrix`] storing `B` on entry and overwritten in
///   place with `X` on exit.
///
/// # Returns
/// `Ok(())` once the forward and backward triangular solves are enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `l` is not square or `b.nrows() != l.nrows()`.
///
/// # References
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `xPOTRS`. SIAM.
pub fn potrs<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    l: &DenseMatrix<F>,
    b: &mut DenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "potrs")?;
    potrs_uplo(client, Uplo::Lower, l, b)
}

/// Solve `A x = b` in place for a single right-hand side vector `x` given the lower Cholesky
/// factor `l` produced by [`potrf`] (`A = L Lᵀ`).
///
/// Shorthand for `potrs_vec_uplo(client, Uplo::Lower, l, x)`.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the triangular solve kernels are enqueued.
/// - `l`: Square `n × n` column-major [`DenseMatrix`] whose lower triangle stores `L`.
/// - `x`: Length-`n` [`DeviceVec`] storing `b` on entry and overwritten in place with `x`.
///
/// # Returns
/// `Ok(())` once the forward and backward triangular solves are enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `l` is not square or `x.len() != l.nrows()`.
///
/// # References
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `xPOTRS`. SIAM.
pub fn potrs_vec<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    l: &DenseMatrix<F>,
    x: &mut DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "potrs_vec")?;
    potrs_vec_uplo(client, Uplo::Lower, l, x)
}

/// Reusable stateful dense Cholesky direct solver (`A = L Lᵀ` or `A = Uᵀ U`) implementing
/// [`DirectSolver`](crate::DirectSolver).
///
/// Designed for repeated solves against a factorized SPD matrix and repeated refactorizations
/// of same-sized SPD systems (e.g., Newton/interior-point steps, Gaussian process inference,
/// and Kalman filter updates). Unlike the low-level in-place [`potrf`]/[`potrs`] routines,
/// `DenseCholesky` manages an owned device factor buffer (reusing its GPU allocation across
/// same-dimension [`factorize`](DenseCholesky::factorize) calls), provides out-of-place
/// [`solve`](DenseCholesky::solve) / [`solve_mat`](DenseCholesky::solve_mat), and guards
/// against uninitialized or failed factorizations via [`LibreSparseError::NotFactorized`].
pub struct DenseCholesky<F: Float> {
    uplo: Uplo,
    dim: usize,
    factor: Option<DenseMatrix<F>>,
    factorized: bool,
}

impl<F: Float> DenseCholesky<F> {
    /// Create an empty, unfactorized dense Cholesky solver targeting triangle `uplo`.
    ///
    /// # Parameters
    /// - `uplo`: Whether to factorize the lower triangle (`A = L Lᵀ`, [`Uplo::Lower`]) or
    ///   upper triangle (`A = Uᵀ U`, [`Uplo::Upper`]).
    ///
    /// # Returns
    /// An unfactorized [`DenseCholesky`] handle with `dim() == 0`.
    pub fn new(uplo: Uplo) -> Self {
        Self {
            uplo,
            dim: 0,
            factor: None,
            factorized: false,
        }
    }

    /// Return which triangle ([`Uplo::Lower`] or [`Uplo::Upper`]) this solver factorizes.
    ///
    /// # Returns
    /// The configured [`Uplo`] triangle selector.
    #[inline]
    pub fn uplo(&self) -> Uplo {
        self.uplo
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

    /// Return `true` if a valid Cholesky factor is currently stored and ready for solves.
    ///
    /// # Returns
    /// `true` after a successful factorization, `false` initially or after a failed
    /// factorization.
    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.factorized
    }

    /// Borrow the underlying column-major Cholesky factor matrix (`L` or `U`) if a valid
    /// factorization is currently stored.
    ///
    /// # Returns
    /// `Some(&DenseMatrix)` when [`is_factorized`](DenseCholesky::is_factorized) is `true`,
    /// or `None` otherwise.
    #[inline]
    pub fn factor(&self) -> Option<&DenseMatrix<F>> {
        if self.factorized {
            self.factor.as_ref()
        } else {
            None
        }
    }
}

impl<F: Float + CubeElement + num_traits::Float> DenseCholesky<F> {
    /// Convenience constructor that clones `a` on the device and immediately computes its
    /// Cholesky factorization (`A = L Lᵀ` or `A = Uᵀ U`).
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used for cloning and factorization.
    /// - `uplo`: Which triangle of `a` to factorize ([`Uplo::Lower`] or [`Uplo::Upper`]).
    /// - `a`: Square `n × n` column-major SPD [`DenseMatrix`] (left unmodified).
    ///
    /// # Returns
    /// A factorized [`DenseCholesky`] ready for [`solve`](DenseCholesky::solve) and
    /// [`solve_mat`](DenseCholesky::solve_mat).
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::NotPositiveDefinite`] if `a` is not symmetric positive definite.
    /// - [`LibreSparseError::DeviceError`] if reading the device status fails.
    ///
    /// # References
    /// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §4.2.
    pub fn factorize_new(client: &Client, uplo: Uplo, a: &DenseMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "factorize_new")?;
        let mut solver = Self::new(uplo);
        solver.factorize(client, a)?;
        Ok(solver)
    }

    /// Copy `a` into internal device storage (reusing the existing GPU allocation when the
    /// dimension matches) and compute its Cholesky factorization via [`potrf_uplo`].
    ///
    /// If `a` is not symmetric positive definite, `self.is_factorized()` is reset to `false`
    /// and [`LibreSparseError::NotPositiveDefinite`] is returned.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used for device copies and factorization.
    /// - `a`: Square `n × n` column-major SPD [`DenseMatrix`] (left unmodified).
    ///
    /// # Returns
    /// `Ok(())` once the factor is computed and verified SPD.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::NotPositiveDefinite`] if `a` is not SPD.
    /// - [`LibreSparseError::DeviceError`] if reading the device status fails.
    ///
    /// # References
    /// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §4.2.
    pub fn factorize(&mut self, client: &Client, a: &DenseMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseCholesky::factorize (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let n = a.nrows();
        self.factorized = false;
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
        potrf_uplo(client, self.uplo, f)?;
        self.factorized = true;
        Ok(())
    }

    /// Factorize `a` in place without an extra device copy, taking ownership of its GPU buffer.
    ///
    /// Overwrites the `self.uplo()` triangle of `a` via [`potrf_uplo`] and stores it as the
    /// solver's internal factor buffer.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used for factorization.
    /// - `a`: Owned square `n × n` column-major SPD [`DenseMatrix`] consumed and factored in
    ///   place.
    ///
    /// # Returns
    /// `Ok(())` once the factorization succeeds.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::NotPositiveDefinite`] if `a` is not SPD.
    /// - [`LibreSparseError::DeviceError`] if reading the device status fails.
    ///
    /// # References
    /// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §4.2.
    pub fn factorize_in_place(&mut self, client: &Client, mut a: DenseMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "factorize_in_place")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseCholesky::factorize_in_place (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        self.factorized = false;
        self.dim = a.nrows();
        potrf_uplo(client, self.uplo, &mut a)?;
        self.factor = Some(a);
        self.factorized = true;
        Ok(())
    }

    /// Solve `A x = b` out of place for a single right-hand side vector, writing the solution
    /// into `x` (leaving `b` unmodified).
    ///
    /// Copies `b` to `x` on the device and delegates to [`potrs_vec_uplo`].
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client on which the copy and triangular solves are enqueued.
    /// - `b`: Right-hand side [`DeviceVec`] of length `self.dim()`.
    /// - `x`: Output [`DeviceVec`] of length `self.dim()`, overwritten with `A⁻¹ b`.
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
    ///   `xPOTRS`. SIAM.
    pub fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("DenseCholesky"));
        }
        let factor = self
            .factor
            .as_ref()
            .ok_or(LibreSparseError::NotFactorized("DenseCholesky"))?;
        let n = self.dim;
        if b.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseCholesky::solve (vector b)",
                expected: n,
                actual: b.len(),
            });
        }
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseCholesky::solve (vector x)",
                expected: n,
                actual: x.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        x.copy_from(client, b)?;
        potrs_vec_uplo(client, self.uplo, factor, x)
    }

    /// Solve `A X = B` out of place for multiple column-major right-hand sides `b`, writing `X`
    /// into `x` (leaving `b` unmodified).
    ///
    /// Copies `b` to `x` on the device and delegates to [`potrs_uplo`].
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client on which the copy and triangular solves are enqueued.
    /// - `b`: Column-major `n × nrhs` right-hand side [`DenseMatrix`].
    /// - `x`: Column-major `n × nrhs` output [`DenseMatrix`], overwritten with `A⁻¹ B`.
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
    ///   `xPOTRS`. SIAM.
    pub fn solve_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        if !self.factorized {
            return Err(LibreSparseError::NotFactorized("DenseCholesky"));
        }
        let factor = self
            .factor
            .as_ref()
            .ok_or(LibreSparseError::NotFactorized("DenseCholesky"))?;
        let n = self.dim;
        if b.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseCholesky::solve_mat (B rows)",
                expected: n,
                actual: b.nrows(),
            });
        }
        if x.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseCholesky::solve_mat (X rows)",
                expected: n,
                actual: x.nrows(),
            });
        }
        if b.ncols() != x.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseCholesky::solve_mat (RHS count)",
                expected: b.ncols(),
                actual: x.ncols(),
            });
        }
        if n == 0 || b.ncols() == 0 {
            return Ok(());
        }
        x.as_view_mut().copy_from(client, b.as_view())?;
        potrs_uplo(client, self.uplo, factor, x)
    }
}

impl<F: Float + CubeElement + num_traits::Float> crate::traits::DirectSolver<F>
    for DenseCholesky<F>
{
    #[inline]
    fn dim(&self) -> usize {
        self.dim()
    }

    #[inline]
    fn is_factorized(&self) -> bool {
        self.is_factorized()
    }

    fn solve(&mut self, client: &Client, b: &DeviceVec<F>, x: &mut DeviceVec<F>) -> Result<()> {
        DenseCholesky::solve(self, client, b, x)
    }

    fn solve_mat(
        &mut self,
        client: &Client,
        b: &DenseMatrix<F>,
        x: &mut DenseMatrix<F>,
    ) -> Result<()> {
        DenseCholesky::solve_mat(self, client, b, x)
    }
}
