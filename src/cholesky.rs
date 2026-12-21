//! Blocked lower-triangular dense Cholesky factorization (`potrf`) and solve (`potrs`, `potrs_vec`).
//!
//! Computes $A = L L^T$ in-place on the lower triangle of a column-major symmetric positive
//! definite (SPD) matrix $A$ (leaving the strictly upper triangle untouched), with device-resident
//! non-SPD status reporting matching LAPACK / cuSOLVER `info` semantics.

use core::marker::PhantomData;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::plane_reduce_params;
use crate::blas2::trsv;
use crate::blas3::{syrk_submatrix, trsm_submatrix};
use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::{Diag, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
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

/// Device-resident LAPACK/cuSOLVER-style status buffer returned by [`potrf_device_status`].
///
/// Contains a single `i32`:
/// - `0`: factorization succeeded ($A$ is symmetric positive definite).
/// - `k > 0`: the leading minor of order `k` (1-based) is not positive definite.
pub struct CholeskyStatus<R: Runtime> {
    handle: Handle,
    _marker: PhantomData<R>,
}

impl<R: Runtime> CholeskyStatus<R> {
    /// Allocate a zero-initialized status buffer on device.
    pub fn zero(client: &ComputeClient<R>) -> Self {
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

    /// Read the raw `i32` status value back to the host.
    pub fn read_info(&self, client: &ComputeClient<R>) -> Result<i32> {
        let bytes = client
            .read_one(self.handle.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let slice = i32::from_bytes(&bytes);
        slice
            .first()
            .copied()
            .ok_or_else(|| LibreSparseError::DeviceError("short CholeskyStatus read".to_string()))
    }

    /// Read the status from device and map any non-zero `info` to
    /// [`LibreSparseError::NotPositiveDefinite`].
    pub fn check(&self, client: &ComputeClient<R>) -> Result<()> {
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
/// Uses `<= 12.6 KB` of shared memory (`f64`) / `<= 6.3 KB` (`f32`) and `sync_storage()` between
/// 32-column sub-panels — portable across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
pub(crate) fn potrf_cta_impl<F: Float>(
    a: &mut Array<F>,
    info: &mut Array<i32>,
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

    let mut s_flag = SharedMemory::<i32>::new(1usize);
    if tid == 0 {
        s_flag[0] = info[info_off];
    }
    sync_cube();
    if s_flag[0] != 0 {
        terminate!();
    }

    let mut s = SharedMemory::<F>::new(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
    let mut sb = SharedMemory::<F>::new(16 * POTRF_SMEM_STRIDE);
    let mut s_inv = SharedMemory::<F>::new(1usize);

    let r_load = tid & 15;
    let c_load = tid >> 4; // 0..16
    let tx = tid & 15;
    let ty = tid >> 4;
    let load_r = tid & 31;
    let load_k0 = tid >> 5; // 0..8
    let load_k1 = load_k0 + 8;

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

        // Unblocked 8-warp shared-memory Cholesky of jb x jb diagonal block.
        // Only tid == 0 executes sqrt/div (critical on SM 8.9 where FP64 pipes are scarce).
        let mut k = 0usize;
        while k < jb {
            if tid == 0 {
                let diag = s[k * POTRF_SMEM_STRIDE + k];
                if diag > F::new(0.0) {
                    let r = F::sqrt(diag);
                    s[k * POTRF_SMEM_STRIDE + k] = r;
                    s_inv[0] = F::new(1.0) / r;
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
                s[k * POTRF_SMEM_STRIDE + lane] *= inv;
            }
            sync_cube();

            if lane > k && lane < jb {
                let l_rk = s[k * POTRF_SMEM_STRIDE + lane];
                let mut c = k + 1 + warp;
                while c <= lane {
                    let l_ck = s[k * POTRF_SMEM_STRIDE + c];
                    let idx = c * POTRF_SMEM_STRIDE + lane;
                    let cur = s[idx];
                    s[idx] = cur - l_rk * l_ck;
                    c += 8;
                }
            }
            sync_cube();

            k += 1;
        }

        if s_flag[0] != 0 {
            terminate!();
        }

        // Write factored L_11 back to global memory and pre-invert diagonal in SMEM for TRSM.
        if lane < jb {
            let mut c = warp;
            while c < jb {
                if lane >= c {
                    let val = s[c * POTRF_SMEM_STRIDE + lane];
                    a[a_off + (j0 + lane) + (j0 + c) * lda] = val;
                    if lane == c {
                        s[c * POTRF_SMEM_STRIDE + c] = F::new(1.0) / val;
                    }
                }
                c += 8;
            }
        }
        sync_cube();

        let rem = n - (j0 + jb);
        if rem > 0 {
            // 2. Solve L_21 <- A_21 * L_11^{-T} in 16-row strips while L_11 stays hot in SMEM `s`.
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
                        sb[r_load * POTRF_SMEM_STRIDE + c_load] =
                            a[a_off + g_row + (j0 + c_load) * lda];
                    }
                    if c_load + 16 < jb {
                        sb[r_load * POTRF_SMEM_STRIDE + (c_load + 16)] =
                            a[a_off + g_row + (j0 + c_load + 16) * lda];
                    }
                }
                sync_cube();

                if comptime!(use_plane) {
                    let ra = warp;
                    let rb = warp + 8;
                    let mut xa = if ra < nr && lane < jb {
                        sb[ra * POTRF_SMEM_STRIDE + lane]
                    } else {
                        F::new(0.0)
                    };
                    let mut xb = if rb < nr && lane < jb {
                        sb[rb * POTRF_SMEM_STRIDE + lane]
                    } else {
                        F::new(0.0)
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
                            xa -= l_ck * xka;
                            xb -= l_ck * xkb;
                        }
                        kk += 1;
                    }

                    if lane < jb {
                        if ra < nr {
                            sb[ra * POTRF_SMEM_STRIDE + lane] = xa;
                        }
                        if rb < nr {
                            sb[rb * POTRF_SMEM_STRIDE + lane] = xb;
                        }
                    }
                } else if tid < nr {
                    let row_base = tid * POTRF_SMEM_STRIDE;
                    let mut col = 0usize;
                    while col < jb {
                        let mut sum = sb[row_base + col];
                        let mut jj = 0usize;
                        while jj < col {
                            sum -= sb[row_base + jj] * s[jj * POTRF_SMEM_STRIDE + col];
                            jj += 1;
                        }
                        sb[row_base + col] = sum * s[col * POTRF_SMEM_STRIDE + col];
                        col += 1;
                    }
                }
                sync_cube();

                if r_load < nr {
                    let g_row = r0 + r_load;
                    if c_load < jb {
                        a[a_off + g_row + (j0 + c_load) * lda] =
                            sb[r_load * POTRF_SMEM_STRIDE + c_load];
                    }
                    if c_load + 16 < jb {
                        a[a_off + g_row + (j0 + c_load + 16) * lda] =
                            sb[r_load * POTRF_SMEM_STRIDE + (c_load + 16)];
                    }
                }
                sync_cube();

                r0 += 16;
            }
            // Ensure all L_21 writes are visible in storage memory before trailing SYRK reads them.
            sync_storage();

            // 3. Trailing rank-32 SYRK: A_22 <- A_22 - L_21 * L_21^T (lower triangle, 32x32 tiles).
            // Note: rem > 0 implies jb == POTRF_BLOCK_SIZE == 32, so k_len is always 16.
            let num_tiles = rem.div_ceil(POTRF_BLOCK_SIZE);
            let mut bi = 0usize;
            while bi < num_tiles {
                let row_base = j0 + jb + bi * POTRF_BLOCK_SIZE;
                let mut bj = 0usize;
                while bj <= bi {
                    let col_base = j0 + jb + bj * POTRF_BLOCK_SIZE;

                    let mut c00 = F::new(0.0);
                    let mut c10 = F::new(0.0);
                    let mut c01 = F::new(0.0);
                    let mut c11 = F::new(0.0);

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
                            F::new(0.0)
                        };
                        let g_k1 = kk0 + load_k1;
                        s[load_k1 * POTRF_SMEM_STRIDE + load_r] = if g_r < n {
                            a[a_off + g_r + (j0 + g_k1) * lda]
                        } else {
                            F::new(0.0)
                        };

                        if bi != bj {
                            let g_c = col_base + load_r;
                            s[POTRF_SYRK_HALF + load_k0 * POTRF_SMEM_STRIDE + load_r] = if g_c < n
                            {
                                a[a_off + g_c + (j0 + g_k0) * lda]
                            } else {
                                F::new(0.0)
                            };
                            s[POTRF_SYRK_HALF + load_k1 * POTRF_SMEM_STRIDE + load_r] = if g_c < n
                            {
                                a[a_off + g_c + (j0 + g_k1) * lda]
                            } else {
                                F::new(0.0)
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
                            c00 += a0 * b0;
                            c10 += a1 * b0;
                            c01 += a0 * b1;
                            c11 += a1 * b1;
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
            // Make A_22 updates visible before the next diagonal sub-panel reads them.
            sync_storage();
        }

        j0 += jb;
    }
}

/// All-in-SMEM single-CTA (`32 x 8 = 256` threads) Cholesky factorization for `n <= 64` in `f32`.
///
/// Keeps all three `32x32` lower-triangular blocks (`L_00`, `L_10`, `L_11`) resident in
/// `3 * 32 * 33 * 4 = 12,672 B` of shared memory (`< 16 KB` WebGPU limit) with zero intermediate
/// global memory round-trips.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn potrf_64_smem_kernel<F: Float>(
    a: &mut Array<F>,
    info: &mut Array<i32>,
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

    let mut s_flag = SharedMemory::<i32>::new(1usize);
    if tid == 0 {
        s_flag[0] = info[0];
    }
    sync_cube();
    if s_flag[0] != 0 {
        terminate!();
    }

    let mut s00 = SharedMemory::<F>::new(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
    let mut s10 = SharedMemory::<F>::new(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
    let mut s11 = SharedMemory::<F>::new(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);

    let mut n0 = n;
    if n0 > POTRF_BLOCK_SIZE {
        n0 = POTRF_BLOCK_SIZE;
    }
    let n1 = n - n0;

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
                F::new(0.0)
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

    // 2. Factor L_00 = chol(A_00) in SMEM (1 barrier per k; f32 has 128 FP32 units/SM).
    let mut k = 0usize;
    while k < n0 {
        let diag = s00[k * POTRF_SMEM_STRIDE + k];
        let is_pos = diag > F::new(0.0);
        if !is_pos {
            if tid == 0 {
                info[0] = (g_base + k + 1) as i32;
            }
            terminate!();
        }
        let r = F::sqrt(diag);
        let inv = F::new(1.0) / r;
        let mut l_rk = F::new(0.0);
        if lane > k && lane < n0 {
            l_rk = s00[k * POTRF_SMEM_STRIDE + lane] * inv;
            let mut c = k + 1 + warp;
            while c <= lane {
                let l_ck = s00[k * POTRF_SMEM_STRIDE + c] * inv;
                let idx = c * POTRF_SMEM_STRIDE + lane;
                let cur = s00[idx];
                s00[idx] = cur - l_rk * l_ck;
                c += 8;
            }
        }
        sync_cube();
        if tid == 0 {
            s00[k * POTRF_SMEM_STRIDE + k] = r;
        }
        if warp == 0 && lane > k && lane < n0 {
            s00[k * POTRF_SMEM_STRIDE + lane] = l_rk;
        }
        k += 1;
    }
    sync_cube();

    // Write L_00 to global memory and pre-invert its diagonal in SMEM.
    if lane < n0 {
        let mut c = warp;
        while c < n0 {
            if lane >= c {
                let val = s00[c * POTRF_SMEM_STRIDE + lane];
                a[a_off + lane + c * lda] = val;
                if lane == c {
                    s00[c * POTRF_SMEM_STRIDE + c] = F::new(1.0) / val;
                }
            }
            c += 8;
        }
    }
    sync_cube();

    if n1 > 0 {
        // 3. Solve L_10 <- A_10 * L_00^{-T} directly in SMEM.
        if comptime!(use_plane) {
            let r0 = warp;
            let r1 = warp + 8;
            let r2 = warp + 16;
            let r3 = warp + 24;
            let mut x0 = if r0 < n1 {
                s10[r0 * POTRF_SMEM_STRIDE + lane]
            } else {
                F::new(0.0)
            };
            let mut x1 = if r1 < n1 {
                s10[r1 * POTRF_SMEM_STRIDE + lane]
            } else {
                F::new(0.0)
            };
            let mut x2 = if r2 < n1 {
                s10[r2 * POTRF_SMEM_STRIDE + lane]
            } else {
                F::new(0.0)
            };
            let mut x3 = if r3 < n1 {
                s10[r3 * POTRF_SMEM_STRIDE + lane]
            } else {
                F::new(0.0)
            };

            let mut kk = 0usize;
            while kk < POTRF_BLOCK_SIZE {
                if lane == kk {
                    let inv_d = s00[kk * POTRF_SMEM_STRIDE + kk];
                    x0 *= inv_d;
                    x1 *= inv_d;
                    x2 *= inv_d;
                    x3 *= inv_d;
                }
                let xk0 = plane_shuffle(x0, kk as u32);
                let xk1 = plane_shuffle(x1, kk as u32);
                let xk2 = plane_shuffle(x2, kk as u32);
                let xk3 = plane_shuffle(x3, kk as u32);
                if lane > kk {
                    let l_ck = s00[kk * POTRF_SMEM_STRIDE + lane];
                    x0 -= l_ck * xk0;
                    x1 -= l_ck * xk1;
                    x2 -= l_ck * xk2;
                    x3 -= l_ck * xk3;
                }
                kk += 1;
            }

            if r0 < n1 {
                s10[r0 * POTRF_SMEM_STRIDE + lane] = x0;
            }
            if r1 < n1 {
                s10[r1 * POTRF_SMEM_STRIDE + lane] = x1;
            }
            if r2 < n1 {
                s10[r2 * POTRF_SMEM_STRIDE + lane] = x2;
            }
            if r3 < n1 {
                s10[r3 * POTRF_SMEM_STRIDE + lane] = x3;
            }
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
        let mut c00 = F::new(0.0);
        let mut c10 = F::new(0.0);
        let mut c01 = F::new(0.0);
        let mut c11 = F::new(0.0);
        #[unroll]
        for kk in 0..32usize {
            let a0 = s10[tx * POTRF_SMEM_STRIDE + kk];
            let a1 = s10[(tx + 16) * POTRF_SMEM_STRIDE + kk];
            let b0 = s10[ty * POTRF_SMEM_STRIDE + kk];
            let b1 = s10[(ty + 16) * POTRF_SMEM_STRIDE + kk];
            c00 += a0 * b0;
            c10 += a1 * b0;
            c01 += a0 * b1;
            c11 += a1 * b1;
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

        // 5. Factor L_11 = chol(A_11) in SMEM (1 barrier per k).
        let mut k2 = 0usize;
        while k2 < n1 {
            let diag = s11[k2 * POTRF_SMEM_STRIDE + k2];
            let is_pos = diag > F::new(0.0);
            if !is_pos {
                if tid == 0 {
                    info[0] = (g_base + POTRF_BLOCK_SIZE + k2 + 1) as i32;
                }
                terminate!();
            }
            let r = F::sqrt(diag);
            let inv = F::new(1.0) / r;
            let mut l_rk = F::new(0.0);
            if lane > k2 && lane < n1 {
                l_rk = s11[k2 * POTRF_SMEM_STRIDE + lane] * inv;
                let mut c = k2 + 1 + warp;
                while c <= lane {
                    let l_ck = s11[k2 * POTRF_SMEM_STRIDE + c] * inv;
                    let idx = c * POTRF_SMEM_STRIDE + lane;
                    let cur = s11[idx];
                    s11[idx] = cur - l_rk * l_ck;
                    c += 8;
                }
            }
            sync_cube();
            if tid == 0 {
                s11[k2 * POTRF_SMEM_STRIDE + k2] = r;
            }
            if warp == 0 && lane > k2 && lane < n1 {
                s11[k2 * POTRF_SMEM_STRIDE + lane] = l_rk;
            }
            k2 += 1;
        }
        sync_cube();

        // Write L_11 to global memory.
        if lane < n1 {
            let mut c = warp;
            while c < n1 {
                if lane >= c {
                    a[a_off + (POTRF_BLOCK_SIZE + lane) + (POTRF_BLOCK_SIZE + c) * lda] =
                        s11[c * POTRF_SMEM_STRIDE + lane];
                }
                c += 8;
            }
        }
    }
}

#[cube(launch_unchecked)]
fn potrf_single_cta_kernel<F: Float>(
    a: &mut Array<F>,
    info: &mut Array<i32>,
    a_offset: u32,
    global_col_base: u32,
    n_u32: u32,
    lda_u32: u32,
    #[comptime] use_plane: bool,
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
    );
}

/// Blocked lower-triangular Cholesky factorization ($A = L L^T$) on an arbitrary column-major
/// submatrix `(a_buf, a_offset, lda)` with global pivot base `global_col_base` and device status
/// buffer `info_buf` (`1 x i32`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn potrf_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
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
    let single_cta_max = if is_f32 {
        POTRF_SINGLE_CTA_MAX_F32
    } else {
        POTRF_SINGLE_CTA_MAX_F64
    };
    let macro_blk = if is_f32 {
        POTRF_MACRO_F32
    } else {
        POTRF_MACRO_F64
    };

    let mut j0 = 0usize;
    while j0 < n {
        let rem_all = n - j0;
        let jb = if rem_all <= single_cta_max {
            rem_all
        } else {
            macro_blk
        };
        let panel_off = a_offset + j0 + j0 * lda;

        // 1. Factor diagonal block L11 = chol(A11) in one 256-thread CTA launch.
        if is_f32 && jb <= 64 {
            unsafe {
                potrf_64_smem_kernel::launch_unchecked::<F, R>(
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
        } else {
            unsafe {
                potrf_single_cta_kernel::launch_unchecked::<F, R>(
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

        let rem = n - (j0 + jb);
        if rem > 0 {
            let sub_panel_off = a_offset + (j0 + jb) + j0 * lda;
            let trailing_off = a_offset + (j0 + jb) + (j0 + jb) * lda;

            // 2. Solve L21 * L11^T = A21 (dispatches fused right-panel TRSM for jb = 64/128).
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

            // 3. Trailing Schur complement update: A22 <- A22 - L21 * L21^T (lower triangle only).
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

        j0 += jb;
    }
}

/// Blocked lower-triangular Cholesky factorization ($A = L L^T$) with **zero host synchronization**.
///
/// Overwrites the lower triangle of `a` with $L$ (leaving the strictly upper triangle untouched)
/// and returns a device-resident [`CholeskyStatus`] handle. Call [`CholeskyStatus::check`] (or
/// [`potrf`]) when you want to read the status back to the host.
pub fn potrf_device_status<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut DenseMatrix<R, F>,
) -> Result<CholeskyStatus<R>> {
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

    potrf_submatrix::<R, F>(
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

/// Blocked lower-triangular dense Cholesky factorization ($A = L L^T$).
///
/// Overwrites the lower triangle of `a` with $L$ (leaving the strictly upper triangle untouched)
/// and verifies positive definiteness, returning [`LibreSparseError::NotPositiveDefinite`] with
/// the 1-based pivot index if $A$ is not SPD.
pub fn potrf<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut DenseMatrix<R, F>,
) -> Result<()> {
    let status = potrf_device_status(client, a)?;
    status.check(client)
}

/// Single-CTA (`32 x 8 = 256` threads) blocked right-looking upper-triangular Cholesky
/// factorization ($A = U^T U$) for an arbitrary column-major submatrix `(a, a_off, lda)` of size
/// `n x n` (reads/writes strictly the upper triangle `row <= col`).
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
pub(crate) fn potrf_upper_cta_impl<F: Float>(
    a: &mut Array<F>,
    info: &mut Array<i32>,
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

    let mut s_flag = SharedMemory::<i32>::new(1usize);
    if tid == 0 {
        s_flag[0] = info[info_off];
    }
    sync_cube();
    if s_flag[0] != 0 {
        terminate!();
    }

    let mut s = SharedMemory::<F>::new(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
    let mut sb = SharedMemory::<F>::new(16 * POTRF_SMEM_STRIDE);
    let mut s_inv = SharedMemory::<F>::new(1usize);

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
                if diag > F::new(0.0) {
                    let r = F::sqrt(diag);
                    s[k * POTRF_SMEM_STRIDE + k] = r;
                    s_inv[0] = F::new(1.0) / r;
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
            terminate!();
        }

        // Write factored U11 back to global memory and store reciprocal diagonals in SMEM.
        if lane < jb {
            let mut c = warp;
            while c < jb {
                if lane <= c {
                    let val = s[c * POTRF_SMEM_STRIDE + lane];
                    a[a_off + (j0 + lane) + (j0 + c) * lda] = val;
                    if lane == c {
                        s[c * POTRF_SMEM_STRIDE + c] = F::new(1.0) / val;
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
                        F::new(0.0)
                    };
                    let mut xb = if cb < nc && lane < jb {
                        sb[cb * POTRF_SMEM_STRIDE + lane]
                    } else {
                        F::new(0.0)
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
                            let mut acc = F::new(0.0);
                            let mut kk = 0usize;
                            while kk < jb {
                                acc += s[tx * POTRF_SMEM_STRIDE + kk]
                                    * s[ty * POTRF_SMEM_STRIDE + kk];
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
                            let mut acc = F::new(0.0);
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
    a: &mut Array<F>,
    info: &mut Array<i32>,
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

/// All-in-SMEM single-CTA (`32 x 8 = 256` threads) upper-triangular Cholesky factorization
/// ($A = U^T U$) for `n <= 64` in `f32`.
///
/// Keeps all three `32x32` upper-triangular blocks (`U_00`, `U_01`, `U_11`) resident in
/// `3 * 32 * 33 * 4 = 12,672 B` of shared memory (`< 16 KB` WebGPU limit) with zero intermediate
/// global memory round-trips.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn potrf_64_upper_smem_kernel<F: Float>(
    a: &mut Array<F>,
    info: &mut Array<i32>,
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

    let mut s_flag = SharedMemory::<i32>::new(1usize);
    if tid == 0 {
        s_flag[0] = info[0];
    }
    sync_cube();
    if s_flag[0] != 0 {
        terminate!();
    }

    let mut s00 = SharedMemory::<F>::new(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
    let mut s01 = SharedMemory::<F>::new(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
    let mut s11 = SharedMemory::<F>::new(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);

    let mut n0 = n;
    if n0 > POTRF_BLOCK_SIZE {
        n0 = POTRF_BLOCK_SIZE;
    }
    let n1 = n - n0;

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
                F::new(0.0)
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

    // 2. Factor U_00 = chol_upper(A_00) in SMEM (1 barrier per k).
    let mut k = 0usize;
    while k < n0 {
        let diag = s00[k * POTRF_SMEM_STRIDE + k];
        let is_pos = diag > F::new(0.0);
        if !is_pos {
            if tid == 0 {
                info[0] = (g_base + k + 1) as i32;
            }
            terminate!();
        }
        let r = F::sqrt(diag);
        let inv = F::new(1.0) / r;
        let mut u_kl = F::new(0.0);
        if lane > k && lane < n0 {
            u_kl = s00[lane * POTRF_SMEM_STRIDE + k] * inv;
            let mut row = k + 1 + warp;
            while row <= lane {
                let u_kr = s00[row * POTRF_SMEM_STRIDE + k] * inv;
                let idx = lane * POTRF_SMEM_STRIDE + row;
                let cur = s00[idx];
                s00[idx] = cur - u_kr * u_kl;
                row += 8;
            }
        }
        sync_cube();
        if tid == 0 {
            s00[k * POTRF_SMEM_STRIDE + k] = r;
        }
        if warp == 0 && lane > k && lane < n0 {
            s00[lane * POTRF_SMEM_STRIDE + k] = u_kl;
        }
        k += 1;
    }
    sync_cube();

    // Write U_00 to global memory and pre-invert its diagonal in SMEM.
    if lane < n0 {
        let mut c = warp;
        while c < n0 {
            if lane <= c {
                let val = s00[c * POTRF_SMEM_STRIDE + lane];
                a[a_off + lane + c * lda] = val;
                if lane == c {
                    s00[c * POTRF_SMEM_STRIDE + c] = F::new(1.0) / val;
                }
            }
            c += 8;
        }
    }
    sync_cube();

    if n1 > 0 {
        // 3. Solve U_00^T * U_01 = A_01 directly in SMEM.
        if comptime!(use_plane) {
            let c0 = warp;
            let c1 = warp + 8;
            let c2 = warp + 16;
            let c3 = warp + 24;
            let mut x0 = if c0 < n1 {
                s01[c0 * POTRF_SMEM_STRIDE + lane]
            } else {
                F::new(0.0)
            };
            let mut x1 = if c1 < n1 {
                s01[c1 * POTRF_SMEM_STRIDE + lane]
            } else {
                F::new(0.0)
            };
            let mut x2 = if c2 < n1 {
                s01[c2 * POTRF_SMEM_STRIDE + lane]
            } else {
                F::new(0.0)
            };
            let mut x3 = if c3 < n1 {
                s01[c3 * POTRF_SMEM_STRIDE + lane]
            } else {
                F::new(0.0)
            };

            let mut kk = 0usize;
            while kk < POTRF_BLOCK_SIZE {
                if lane == kk {
                    let inv_d = s00[kk * POTRF_SMEM_STRIDE + kk];
                    x0 *= inv_d;
                    x1 *= inv_d;
                    x2 *= inv_d;
                    x3 *= inv_d;
                }
                let xk0 = plane_shuffle(x0, kk as u32);
                let xk1 = plane_shuffle(x1, kk as u32);
                let xk2 = plane_shuffle(x2, kk as u32);
                let xk3 = plane_shuffle(x3, kk as u32);
                if lane > kk {
                    // U_00^T[lane, kk] = U_00[kk, lane] = s00[lane * 33 + kk].
                    let u_kl = s00[lane * POTRF_SMEM_STRIDE + kk];
                    x0 -= u_kl * xk0;
                    x1 -= u_kl * xk1;
                    x2 -= u_kl * xk2;
                    x3 -= u_kl * xk3;
                }
                kk += 1;
            }

            if c0 < n1 {
                s01[c0 * POTRF_SMEM_STRIDE + lane] = x0;
            }
            if c1 < n1 {
                s01[c1 * POTRF_SMEM_STRIDE + lane] = x1;
            }
            if c2 < n1 {
                s01[c2 * POTRF_SMEM_STRIDE + lane] = x2;
            }
            if c3 < n1 {
                s01[c3 * POTRF_SMEM_STRIDE + lane] = x3;
            }
        } else if tid < n1 {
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
        let mut c00 = F::new(0.0);
        let mut c10 = F::new(0.0);
        let mut c01 = F::new(0.0);
        let mut c11 = F::new(0.0);
        #[unroll]
        for kk in 0..32usize {
            let a0 = s01[tx * POTRF_SMEM_STRIDE + kk];
            let a1 = s01[(tx + 16) * POTRF_SMEM_STRIDE + kk];
            let b0 = s01[ty * POTRF_SMEM_STRIDE + kk];
            let b1 = s01[(ty + 16) * POTRF_SMEM_STRIDE + kk];
            c00 += a0 * b0;
            c10 += a1 * b0;
            c01 += a0 * b1;
            c11 += a1 * b1;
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

        // 5. Factor U_11 = chol_upper(A_11) in SMEM (1 barrier per k).
        let mut k2 = 0usize;
        while k2 < n1 {
            let diag = s11[k2 * POTRF_SMEM_STRIDE + k2];
            let is_pos = diag > F::new(0.0);
            if !is_pos {
                if tid == 0 {
                    info[0] = (g_base + POTRF_BLOCK_SIZE + k2 + 1) as i32;
                }
                terminate!();
            }
            let r = F::sqrt(diag);
            let inv = F::new(1.0) / r;
            let mut u_kl = F::new(0.0);
            if lane > k2 && lane < n1 {
                u_kl = s11[lane * POTRF_SMEM_STRIDE + k2] * inv;
                let mut row = k2 + 1 + warp;
                while row <= lane {
                    let u_kr = s11[row * POTRF_SMEM_STRIDE + k2] * inv;
                    let idx = lane * POTRF_SMEM_STRIDE + row;
                    let cur = s11[idx];
                    s11[idx] = cur - u_kr * u_kl;
                    row += 8;
                }
            }
            sync_cube();
            if tid == 0 {
                s11[k2 * POTRF_SMEM_STRIDE + k2] = r;
            }
            if warp == 0 && lane > k2 && lane < n1 {
                s11[lane * POTRF_SMEM_STRIDE + k2] = u_kl;
            }
            k2 += 1;
        }
        sync_cube();

        // Write U_11 to global memory.
        if lane < n1 {
            let mut c = warp;
            while c < n1 {
                if lane <= c {
                    a[a_off + (POTRF_BLOCK_SIZE + lane) + (POTRF_BLOCK_SIZE + c) * lda] =
                        s11[c * POTRF_SMEM_STRIDE + lane];
                }
                c += 8;
            }
        }
    }
}

/// Blocked upper-triangular Cholesky factorization ($A = U^T U$) on an arbitrary column-major
/// submatrix `(a_buf, a_offset, lda)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn potrf_upper_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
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
    let single_cta_max = if is_f32 {
        POTRF_SINGLE_CTA_MAX_F32
    } else {
        POTRF_SINGLE_CTA_MAX_F64
    };
    let macro_blk = if is_f32 {
        POTRF_MACRO_F32
    } else {
        POTRF_MACRO_F64
    };

    let mut j0 = 0usize;
    while j0 < n {
        let rem_all = n - j0;
        let jb = if rem_all <= single_cta_max {
            rem_all
        } else {
            macro_blk
        };
        let panel_off = a_offset + j0 + j0 * lda;

        if is_f32 && jb <= 64 {
            unsafe {
                potrf_64_upper_smem_kernel::launch_unchecked::<F, R>(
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
        } else {
            unsafe {
                potrf_upper_single_cta_kernel::launch_unchecked::<F, R>(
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

        let rem = n - (j0 + jb);
        if rem > 0 {
            let right_panel_off = a_offset + j0 + (j0 + jb) * lda;
            let trailing_off = a_offset + (j0 + jb) + (j0 + jb) * lda;

            // Solve U11^T * U12 = A12.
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

            // Trailing upper-triangle Schur complement: A22 <- A22 - U12^T * U12.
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

        j0 += jb;
    }
}

/// Blocked dense Cholesky factorization supporting both [`Uplo::Lower`] ($A = L L^T$) and
/// [`Uplo::Upper`] ($A = U^T U$) with **zero host synchronization**.
///
/// Overwrites the selected triangle of `a` with the Cholesky factor (leaving the opposite strict
/// triangle untouched) and returns a device-resident [`CholeskyStatus`] handle.
pub fn potrf_uplo_device_status<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    a: &mut DenseMatrix<R, F>,
) -> Result<CholeskyStatus<R>> {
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
        Uplo::Lower => potrf_submatrix::<R, F>(
            client,
            n,
            a.raw_buf(),
            0,
            a.ld(),
            0,
            RawBuf::new(status.handle(), 1),
        ),
        Uplo::Upper => potrf_upper_submatrix::<R, F>(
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

/// Blocked dense Cholesky factorization supporting both [`Uplo::Lower`] ($A = L L^T$) and
/// [`Uplo::Upper`] ($A = U^T U$), checking positive definiteness on the host.
pub fn potrf_uplo<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    a: &mut DenseMatrix<R, F>,
) -> Result<()> {
    let status = potrf_uplo_device_status(client, uplo, a)?;
    status.check(client)
}

/// Solve $A X = B$ for a matrix of right-hand sides `b` given the Cholesky factor `factor`
/// produced by [`potrf_uplo`] for either [`Uplo::Lower`] ($L L^T$) or [`Uplo::Upper`] ($U^T U$).
pub fn potrs_uplo<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    factor: &DenseMatrix<R, F>,
    b: &mut DenseMatrix<R, F>,
) -> Result<()> {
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

    let one = F::new(1.0);
    let (t1, t2) = match uplo {
        Uplo::Lower => (Transpose::NoTrans, Transpose::Trans),
        Uplo::Upper => (Transpose::Trans, Transpose::NoTrans),
    };

    trsm_submatrix(
        client,
        Side::Left,
        uplo,
        t1,
        Diag::NonUnit,
        b.nrows(),
        b.ncols(),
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
        b.nrows(),
        b.ncols(),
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

/// Solve $A x = b$ for a single vector right-hand side `x` given the Cholesky factor `factor`
/// produced by [`potrf_uplo`] for either [`Uplo::Lower`] ($L L^T$) or [`Uplo::Upper`] ($U^T U$).
pub fn potrs_vec_uplo<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    factor: &DenseMatrix<R, F>,
    x: &mut DeviceVec<R, F>,
) -> Result<()> {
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

/// Solve $A X = B$ for a matrix of right-hand sides `b` given the lower Cholesky factor `l`
/// produced by [`potrf`] ($A = L L^T$), overwriting `b` with $X$.
pub fn potrs<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    l: &DenseMatrix<R, F>,
    b: &mut DenseMatrix<R, F>,
) -> Result<()> {
    potrs_uplo(client, Uplo::Lower, l, b)
}

/// Solve $A x = b$ for a single vector right-hand side `x` given the lower Cholesky factor `l`
/// produced by [`potrf`] ($A = L L^T$), overwriting `x` with the solution.
pub fn potrs_vec<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    l: &DenseMatrix<R, F>,
    x: &mut DeviceVec<R, F>,
) -> Result<()> {
    potrs_vec_uplo(client, Uplo::Lower, l, x)
}

/// Stateful dense Cholesky direct solver ($A = L L^T$ or $A = U^T U$) implementing
/// [`DirectSolver`](crate::DirectSolver).
///
/// Wraps [`potrf_uplo`], [`potrs_uplo`], and [`potrs_vec_uplo`] with out-of-place solve semantics,
/// buffer reuse across repeated `factorize` calls of the same dimension, and
/// [`NotFactorized`](LibreSparseError::NotFactorized) protection before or after a failed
/// factorization.
pub struct DenseCholesky<R: Runtime, F: Float> {
    uplo: Uplo,
    dim: usize,
    factor: Option<DenseMatrix<R, F>>,
    factorized: bool,
}

impl<R: Runtime, F: Float> DenseCholesky<R, F> {
    /// Create an empty, unfactorized dense Cholesky solver for triangle `uplo`.
    pub fn new(uplo: Uplo) -> Self {
        Self {
            uplo,
            dim: 0,
            factor: None,
            factorized: false,
        }
    }

    /// Which triangle (`Uplo::Lower` or `Uplo::Upper`) is factorized.
    #[inline]
    pub fn uplo(&self) -> Uplo {
        self.uplo
    }

    /// Dimension `n` of the most recently factorized `n x n` matrix (`0` if never factorized).
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Returns `true` if a valid Cholesky factor is currently stored.
    #[inline]
    pub fn is_factorized(&self) -> bool {
        self.factorized
    }

    /// Borrow the underlying Cholesky factor matrix if a valid factorization is stored.
    #[inline]
    pub fn factor(&self) -> Option<&DenseMatrix<R, F>> {
        if self.factorized {
            self.factor.as_ref()
        } else {
            None
        }
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DenseCholesky<R, F> {
    /// Convenience constructor that clones `a` on device and immediately factorizes it.
    pub fn factorize_new(
        client: &ComputeClient<R>,
        uplo: Uplo,
        a: &DenseMatrix<R, F>,
    ) -> Result<Self> {
        let mut solver = Self::new(uplo);
        solver.factorize(client, a)?;
        Ok(solver)
    }

    /// Copy `a` into internal device storage (reusing existing GPU allocation when the dimension
    /// matches) and compute its Cholesky factorization.
    ///
    /// If `a` is not symmetric positive definite, `self.is_factorized()` becomes `false` and
    /// [`LibreSparseError::NotPositiveDefinite`] is returned.
    pub fn factorize(&mut self, client: &ComputeClient<R>, a: &DenseMatrix<R, F>) -> Result<()> {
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

    /// Factorize `a` in-place without an extra device copy, taking ownership of its buffer.
    pub fn factorize_in_place(
        &mut self,
        client: &ComputeClient<R>,
        mut a: DenseMatrix<R, F>,
    ) -> Result<()> {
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

    /// Solve $A x = b$ out-of-place, writing the solution into `x`.
    pub fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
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

    /// Solve $A X = B$ out-of-place for multiple column-major right-hand sides `b`, writing $X$
    /// into `x`.
    pub fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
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

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> crate::traits::DirectSolver<R, F>
    for DenseCholesky<R, F>
{
    #[inline]
    fn dim(&self) -> usize {
        self.dim()
    }

    #[inline]
    fn is_factorized(&self) -> bool {
        self.is_factorized()
    }

    fn solve(
        &mut self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        DenseCholesky::solve(self, client, b, x)
    }

    fn solve_mat(
        &mut self,
        client: &ComputeClient<R>,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        DenseCholesky::solve_mat(self, client, b, x)
    }
}

