//! Blocked Householder QR factorization (`geqrf`), orthogonal application (`ormqr`, `ormqr_vec`),
//! and least-squares direct solvers (`qr_solve`, `qr_solve_mat`) using the compact WY block
//! representation ($Q_{\text{panel}} = I - Y T Y^T$).
//!
//! Conventions match LAPACK (`dgeqrf`/`dormqr`) and cuSOLVER (`cusolverDn*geqrf`/`ormqr`):
//! - Upper triangle (`row <= col`) of the factored matrix holds $R$.
//! - Strictly lower triangle (`row > col`, `col < min(m, n)`) holds the essential Householder
//!   reflector vectors $v_j$ (with implicit unit diagonal $v_j[j] = 1$).
//! - `tau` (length $k = \min(m, n)$) holds the Householder scalars $\tau_j$ such that
//!   $H_j = I - \tau_j v_j v_j^T$ and $Q = H_0 H_1 \cdots H_{k-1}$.

use cubecl::prelude::*;

use crate::blas1::{REDUCE_BLOCK_SIZE, block_reduce_max, block_reduce_sum, plane_reduce_params};
use crate::blas2::{gemv_submatrix, trsv_submatrix};
use crate::blas3::{gemm_submatrix, trsm_submatrix};
use crate::dense::{DenseMatrix, Diag, RawBuf, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::types::{DeviceVec, launch_config_1d};

/// Panel width for blocked Householder QR and compact WY updates.
const QR_BLOCK_SIZE: usize = 32;
const QR_SMEM_STRIDE: usize = QR_BLOCK_SIZE + 1;

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, unused_assignments)]
fn geqrf_panel_kernel<F: Float>(
    a: &mut Array<F>,
    tau: &mut Array<F>,
    m_u32: u32,
    lda_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] single_pass: bool,
) {
    let tid = UNIT_POS_X as usize;
    let m = m_u32 as usize;
    let lda = lda_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;

    // s_scalar[0] = scale, s_scalar[1] = tau_c, s_scalar[2] = v_scale, s_scalar[3] = scratch/flag.
    let mut s_scalar = SharedMemory::<F>::new(4usize);
    let mut s_wmax = SharedMemory::<F>::new(num_warps);
    let mut s_wsum = SharedMemory::<F>::new(num_warps);

    let mut c = 0usize;
    while c < jb {
        let col = j0 + c;
        let r0 = j0 + c;
        let col_base = col * lda;

        if r0 + 1 >= m {
            if tid == 0 {
                tau[col] = F::new(0.0);
            }
            sync_cube();
        } else {
            if comptime!(single_pass) {
                // Single pass over A[r0..m, col] computing both max_abs and unscaled sub-diagonal
                // sum of squares. Falls back to scaled 2nd pass only for extreme magnitudes.
                let mut max_v = F::new(0.0);
                let mut raw_sq = F::new(0.0);
                let mut r = r0 + tid;
                while r < m {
                    let val = a[col_base + r];
                    let av = F::abs(val);
                    max_v = F::max(max_v, av);
                    if r > r0 {
                        raw_sq += val * val;
                    }
                    r += block_size;
                }

                let mut blk_max = F::new(0.0);
                let mut blk_raw_sq = F::new(0.0);
                if comptime!(use_plane) {
                    let lane = UNIT_POS_PLANE as usize;
                    let warp_id = (UNIT_POS_X / PLANE_DIM) as usize;
                    let wmax = plane_max(max_v);
                    let wsum = plane_sum(raw_sq);
                    if lane == 0 {
                        s_wmax[warp_id] = wmax;
                        s_wsum[warp_id] = wsum;
                    }
                    sync_cube();
                    let mut rmax = F::new(0.0);
                    let mut rsum = F::new(0.0);
                    if warp_id == 0 {
                        let vm = if lane < num_warps {
                            s_wmax[lane]
                        } else {
                            F::new(0.0)
                        };
                        let vs = if lane < num_warps {
                            s_wsum[lane]
                        } else {
                            F::new(0.0)
                        };
                        rmax = plane_max(vm);
                        rsum = plane_sum(vs);
                    }
                    blk_max = rmax;
                    blk_raw_sq = rsum;
                } else {
                    blk_max = block_reduce_max::<F>(max_v, block_size, use_plane, num_warps);
                    blk_raw_sq = block_reduce_sum::<F>(raw_sq, block_size, use_plane, num_warps);
                }

                if tid == 0 {
                    s_scalar[0] = blk_max;
                    if blk_max == F::new(0.0) {
                        tau[col] = F::new(0.0);
                        s_scalar[1] = F::new(0.0);
                        s_scalar[2] = F::new(0.0);
                        s_scalar[3] = F::new(0.0);
                    } else if blk_max >= F::new(1e-12) && blk_max <= F::new(1e12) {
                        s_scalar[3] = F::new(0.0);
                        let alpha = a[col_base + r0];
                        if blk_raw_sq == F::new(0.0) {
                            tau[col] = F::new(0.0);
                            s_scalar[1] = F::new(0.0);
                            s_scalar[2] = F::new(0.0);
                        } else {
                            let norm = F::sqrt(alpha * alpha + blk_raw_sq);
                            let beta = if alpha >= F::new(0.0) {
                                F::new(0.0) - norm
                            } else {
                                norm
                            };
                            let tau_c = (beta - alpha) / beta;
                            let v_scale = F::new(1.0) / (alpha - beta);
                            a[col_base + r0] = beta;
                            tau[col] = tau_c;
                            s_scalar[1] = tau_c;
                            s_scalar[2] = v_scale;
                        }
                    } else {
                        s_scalar[3] = F::new(1.0);
                    }
                }
                sync_cube();
            } else {
                // Classic 2-pass overflow-safe norm (leaner for f64 where FP64 pipes are scarce).
                let mut max_v = F::new(0.0);
                let mut r = r0 + tid;
                while r < m {
                    let v = F::abs(a[col_base + r]);
                    max_v = F::max(max_v, v);
                    r += block_size;
                }
                let blk_max = block_reduce_max::<F>(max_v, block_size, use_plane, num_warps);
                if tid == 0 {
                    s_scalar[0] = blk_max;
                    if blk_max == F::new(0.0) {
                        tau[col] = F::new(0.0);
                        s_scalar[1] = F::new(0.0);
                        s_scalar[2] = F::new(0.0);
                        s_scalar[3] = F::new(0.0);
                    } else {
                        s_scalar[3] = F::new(1.0);
                    }
                }
                sync_cube();
            }

            let need_scaled = s_scalar[3] != F::new(0.0);
            if need_scaled {
                let scale = s_scalar[0];
                let inv_scale = F::new(1.0) / scale;
                let mut sum_sq = F::new(0.0);
                let mut r2 = r0 + 1 + tid;
                while r2 < m {
                    let v = a[col_base + r2] * inv_scale;
                    sum_sq += v * v;
                    r2 += block_size;
                }
                let blk_sq = block_reduce_sum::<F>(sum_sq, block_size, use_plane, num_warps);
                if tid == 0 {
                    let alpha = a[col_base + r0];
                    if blk_sq == F::new(0.0) {
                        tau[col] = F::new(0.0);
                        s_scalar[1] = F::new(0.0);
                        s_scalar[2] = F::new(0.0);
                    } else {
                        let alpha_s = alpha * inv_scale;
                        let norm = scale * F::sqrt(alpha_s * alpha_s + blk_sq);
                        let beta = if alpha >= F::new(0.0) {
                            F::new(0.0) - norm
                        } else {
                            norm
                        };
                        let tau_c = (beta - alpha) / beta;
                        let v_scale = F::new(1.0) / (alpha - beta);
                        a[col_base + r0] = beta;
                        tau[col] = tau_c;
                        s_scalar[1] = tau_c;
                        s_scalar[2] = v_scale;
                    }
                }
                sync_cube();
            }

            let tau_c = s_scalar[1];
            let v_scale = s_scalar[2];

            if tau_c != F::new(0.0) {
                // 3. Scale essential reflector v[r0+1..m].
                let mut r3 = r0 + 1 + tid;
                while r3 < m {
                    a[col_base + r3] *= v_scale;
                    r3 += block_size;
                }
                sync_cube();

                // 4. Apply H_c to remaining panel columns c2 = c+1 .. jb.
                if comptime!(use_plane) {
                    // Warp-parallel path: each warp updates its own column c2 with zero
                    // inter-warp barriers inside the column loop.
                    let plane_dim = PLANE_DIM as usize;
                    let lane = UNIT_POS_PLANE as usize;
                    let warp_id = (UNIT_POS_X / PLANE_DIM) as usize;

                    let mut c2 = c + 1 + warp_id;
                    while c2 < jb {
                        let col2_base = (j0 + c2) * lda;
                        let top = a[col2_base + r0];
                        let mut acc = F::new(0.0);
                        let mut r4 = r0 + 1 + lane;
                        while r4 < m {
                            acc += a[col_base + r4] * a[col2_base + r4];
                            r4 += plane_dim;
                        }
                        let sub_dot = plane_sum(acc);
                        let factor = tau_c * (top + sub_dot);
                        if lane == 0 {
                            a[col2_base + r0] = top - factor;
                        }
                        let mut r5 = r0 + 1 + lane;
                        while r5 < m {
                            let vr = a[col_base + r5];
                            let dst_idx = col2_base + r5;
                            let cur = a[dst_idx];
                            a[dst_idx] = cur - factor * vr;
                            r5 += plane_dim;
                        }
                        c2 += num_warps;
                    }
                    sync_cube();
                } else {
                    let mut c2 = c + 1;
                    while c2 < jb {
                        let col2_base = (j0 + c2) * lda;
                        let mut acc = F::new(0.0);
                        let mut r4 = r0 + 1 + tid;
                        while r4 < m {
                            acc += a[col_base + r4] * a[col2_base + r4];
                            r4 += block_size;
                        }
                        let sub_dot =
                            block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
                        if tid == 0 {
                            let dot = a[col2_base + r0] + sub_dot;
                            let factor = tau_c * dot;
                            s_scalar[3] = factor;
                            a[col2_base + r0] -= factor;
                        }
                        sync_cube();

                        let factor = s_scalar[3];
                        let mut r5 = r0 + 1 + tid;
                        while r5 < m {
                            let vr = a[col_base + r5];
                            let dst_idx = col2_base + r5;
                            let cur = a[dst_idx];
                            a[dst_idx] = cur - factor * vr;
                            r5 += block_size;
                        }
                        sync_cube();

                        c2 += 1;
                    }
                }
            }
        }

        c += 1;
    }
}

/// Build the `jb x jb` upper-triangular compact WY matrix `T` from the precomputed Gram matrix
/// `G = Y^T * Y` (`jb x jb`, column-major `ld = jb`) and `tau[j0..j0+jb]` in a single 32-thread
/// workgroup.
#[cube(launch_unchecked)]
fn larft_from_gram_kernel<F: Float>(
    gram: &Array<F>,
    tau: &Array<F>,
    t_out: &mut Array<F>,
    j0_u32: u32,
    jb_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;

    let mut st = SharedMemory::<F>::new(QR_BLOCK_SIZE * QR_SMEM_STRIDE);
    let mut sg = SharedMemory::<F>::new(QR_BLOCK_SIZE * QR_SMEM_STRIDE);

    // Load upper triangle of G and zero st.
    if tid < jb {
        let mut col = 0usize;
        while col < jb {
            st[col * QR_SMEM_STRIDE + tid] = F::new(0.0);
            sg[col * QR_SMEM_STRIDE + tid] = gram[tid + col * jb];
            col += 1;
        }
    }
    sync_cube();

    let mut c = 0usize;
    while c < jb {
        let tc = tau[j0 + c];
        if tc != F::new(0.0) {
            if tid < c {
                let mut acc = F::new(0.0);
                let mut q = tid;
                while q < c {
                    acc += st[q * QR_SMEM_STRIDE + tid] * sg[c * QR_SMEM_STRIDE + q];
                    q += 1;
                }
                st[c * QR_SMEM_STRIDE + tid] = (F::new(0.0) - tc) * acc;
            } else if tid == c {
                st[c * QR_SMEM_STRIDE + c] = tc;
            }
        }
        sync_cube();
        c += 1;
    }

    if tid < jb {
        let mut col = 0usize;
        while col < jb {
            t_out[tid + col * jb] = st[col * QR_SMEM_STRIDE + tid];
            col += 1;
        }
    }
}

#[cube(launch_unchecked)]
fn extract_y_kernel<F: Float>(
    a: &Array<F>,
    y_out: &mut Array<F>,
    pm_u32: u32,
    jb_u32: u32,
    j0_u32: u32,
    lda_u32: u32,
) {
    let pm = pm_u32 as usize;
    let jb = jb_u32 as usize;
    let j0 = j0_u32 as usize;
    let lda = lda_u32 as usize;
    let total = pm * jb;

    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let row = idx % pm;
        let col = idx / pm;
        let val = if row < col {
            F::new(0.0)
        } else if row == col {
            F::new(1.0)
        } else {
            a[(j0 + row) + (j0 + col) * lda]
        };
        y_out[row + col * pm] = val;
        idx += stride;
    }
}

#[cube(launch_unchecked)]
fn copy_prefix_vec_kernel<F: Float>(src: &Array<F>, dst: &mut Array<F>, n: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    while i < limit {
        dst[i] = src[i];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn copy_top_rows_mat_kernel<F: Float>(
    src: &Array<F>,
    dst: &mut Array<F>,
    nrows: u32,
    ncols: u32,
    src_ld: u32,
    dst_ld: u32,
) {
    let m = nrows as usize;
    let total = m * (ncols as usize);
    let sld = src_ld as usize;
    let dld = dst_ld as usize;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let row = idx % m;
        let col = idx / m;
        dst[row + col * dld] = src[row + col * sld];
        idx += stride;
    }
}

/// Apply compact WY block reflector $I - Y \operatorname{op}(T) Y^T$ from the left to a
/// `pm x cn` submatrix `C` starting at `(c_off, ldc)`.
#[allow(clippy::too_many_arguments)]
fn apply_larfb<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    t_trans: Transpose,
    m: usize,
    lda: usize,
    j0: usize,
    jb: usize,
    cn: usize,
    qr_buf: RawBuf<'_>,
    tau_buf: RawBuf<'_>,
    c_buf: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
    t_scratch: RawBuf<'_>,
    g_scratch: RawBuf<'_>,
    y_scratch: RawBuf<'_>,
    w_scratch: RawBuf<'_>,
    z_scratch: RawBuf<'_>,
) {
    let pm = m - j0;
    if pm == 0 || jb == 0 || cn == 0 {
        return;
    }

    let one = F::new(1.0);
    let zero = F::new(0.0);
    let neg_one = F::new(-1.0);

    // 1. Materialize unit-lower-trapezoidal Y (pm x jb, ld = pm).
    let (y_grid, y_dim) = launch_config_1d(pm * jb);
    unsafe {
        extract_y_kernel::launch_unchecked::<F, R>(
            client,
            y_grid,
            y_dim,
            qr_buf.as_arg(),
            y_scratch.as_arg(),
            pm as u32,
            jb as u32,
            j0 as u32,
            lda as u32,
        );
    }

    // 2. Compute Gram matrix G = Y^T * Y (jb x jb, ld = jb) via multi-SM gemm_submatrix.
    gemm_submatrix(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        jb,
        jb,
        pm,
        one,
        y_scratch,
        0,
        pm,
        y_scratch,
        0,
        pm,
        zero,
        g_scratch,
        0,
        jb,
    );

    // 3. Build jb x jb compact WY upper-triangular matrix T from G and tau.
    unsafe {
        larft_from_gram_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(QR_BLOCK_SIZE as u32),
            g_scratch.as_arg(),
            tau_buf.as_arg(),
            t_scratch.as_arg(),
            j0 as u32,
            jb as u32,
        );
    }

    // 4. Apply C <- C - Y * op(T) * (Y^T * C).
    if cn == 1 {
        // Vector fast path via BLAS-2 gemv.
        gemv_submatrix(
            client,
            Transpose::Trans,
            pm,
            jb,
            one,
            y_scratch,
            0,
            pm,
            c_buf,
            c_offset,
            zero,
            w_scratch,
            0,
        );
        gemv_submatrix(
            client,
            t_trans,
            jb,
            jb,
            one,
            t_scratch,
            0,
            jb,
            w_scratch,
            0,
            zero,
            z_scratch,
            0,
        );
        gemv_submatrix(
            client,
            Transpose::NoTrans,
            pm,
            jb,
            neg_one,
            y_scratch,
            0,
            pm,
            z_scratch,
            0,
            one,
            c_buf,
            c_offset,
        );
    } else {
        // Matrix path via BLAS-3 gemm.
        gemm_submatrix(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            jb,
            cn,
            pm,
            one,
            y_scratch,
            0,
            pm,
            c_buf,
            c_offset,
            ldc,
            zero,
            w_scratch,
            0,
            jb,
        );
        gemm_submatrix(
            client,
            t_trans,
            Transpose::NoTrans,
            jb,
            cn,
            jb,
            one,
            t_scratch,
            0,
            jb,
            w_scratch,
            0,
            jb,
            zero,
            z_scratch,
            0,
            jb,
        );
        gemm_submatrix(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            pm,
            cn,
            jb,
            neg_one,
            y_scratch,
            0,
            pm,
            z_scratch,
            0,
            jb,
            one,
            c_buf,
            c_offset,
            ldc,
        );
    }
}

/// Blocked in-place Householder QR factorization ($A = Q R$) with zero host synchronization.
///
/// Overwrites `a` (`m x n`) with $R$ in the upper triangle and the essential Householder vectors
/// in the strictly lower triangle, and returns the device vector `tau` of length $\min(m, n)$.
pub fn geqrf<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut DenseMatrix<R, F>,
) -> Result<DeviceVec<R, F>> {
    let m = a.nrows();
    let n = a.ncols();
    let k = m.min(n);
    let tau = DeviceVec::zeros(client, k);
    if k == 0 {
        return Ok(tau);
    }

    let lda = a.ld();
    let a_buf = a.raw_buf();
    let tau_buf = RawBuf::new(tau.handle(), tau.len());
    let (use_plane, num_warps) = plane_reduce_params(client);
    let (panel_threads, panel_warps) =
        if core::mem::size_of::<F>() == 4 && use_plane && num_warps == 8 && m >= 512 {
            (512u32, 16usize)
        } else {
            (REDUCE_BLOCK_SIZE, num_warps)
        };

    // Pre-allocate reusable compact WY scratch buffers.
    let trailing_max = n.saturating_sub(QR_BLOCK_SIZE);
    let t_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let g_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let y_scratch = DeviceVec::<R, F>::uninit(client, m * QR_BLOCK_SIZE);
    let w_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * trailing_max.max(1));
    let z_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * trailing_max.max(1));

    let t_buf = RawBuf::new(t_scratch.handle(), t_scratch.len());
    let g_buf = RawBuf::new(g_scratch.handle(), g_scratch.len());
    let y_buf = RawBuf::new(y_scratch.handle(), y_scratch.len());
    let w_buf = RawBuf::new(w_scratch.handle(), w_scratch.len());
    let z_buf = RawBuf::new(z_scratch.handle(), z_scratch.len());

    let mut j0 = 0usize;
    while j0 < k {
        let jb = QR_BLOCK_SIZE.min(k - j0);

        // 1. Panel QR factorization of A[j0..m, j0..j0+jb].
        unsafe {
            geqrf_panel_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(panel_threads),
                a_buf.as_arg(),
                tau_buf.as_arg(),
                m as u32,
                lda as u32,
                j0 as u32,
                jb as u32,
                panel_threads as usize,
                use_plane,
                panel_warps,
                core::mem::size_of::<F>() == 4,
            );
        }

        // 2. Trailing update A[j0..m, j0+jb..n] <- Q_panel^T * A[j0..m, j0+jb..n].
        let trailing_cols = n - (j0 + jb);
        if trailing_cols > 0 {
            apply_larfb::<R, F>(
                client,
                Transpose::Trans,
                m,
                lda,
                j0,
                jb,
                trailing_cols,
                a_buf,
                tau_buf,
                a_buf,
                j0 + (j0 + jb) * lda,
                lda,
                t_buf,
                g_buf,
                y_buf,
                w_buf,
                z_buf,
            );
        }

        j0 += jb;
    }

    Ok(tau)
}

/// Apply the orthogonal matrix $Q$ (`Transpose::NoTrans`) or $Q^T$ (`Transpose::Trans`) from the
/// left to a matrix `c` ($C \leftarrow \operatorname{op}(Q)\, C$), where `qr` (`m x n`) and `tau`
/// (length $\min(m, n)$) were produced by [`geqrf`].
pub fn ormqr<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans: Transpose,
    qr: &DenseMatrix<R, F>,
    tau: &DeviceVec<R, F>,
    c: &mut DenseMatrix<R, F>,
) -> Result<()> {
    let m = qr.nrows();
    let k = m.min(qr.ncols());
    if tau.len() != k {
        return Err(LibreSparseError::DimensionMismatch {
            context: "ormqr (tau length)",
            expected: k,
            actual: tau.len(),
        });
    }
    if c.nrows() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "ormqr (C nrows)",
            expected: m,
            actual: c.nrows(),
        });
    }
    let cn = c.ncols();
    if k == 0 || cn == 0 {
        return Ok(());
    }

    let lda = qr.ld();
    let ldc = c.ld();
    let qr_buf = qr.raw_buf();
    let tau_buf = RawBuf::new(tau.handle(), tau.len());
    let c_buf = c.raw_buf();

    let t_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let g_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let y_scratch = DeviceVec::<R, F>::uninit(client, m * QR_BLOCK_SIZE);
    let w_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * cn);
    let z_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * cn);

    let t_buf = RawBuf::new(t_scratch.handle(), t_scratch.len());
    let g_buf = RawBuf::new(g_scratch.handle(), g_scratch.len());
    let y_buf = RawBuf::new(y_scratch.handle(), y_scratch.len());
    let w_buf = RawBuf::new(w_scratch.handle(), w_scratch.len());
    let z_buf = RawBuf::new(z_scratch.handle(), z_scratch.len());

    let num_panels = k.div_ceil(QR_BLOCK_SIZE);
    match trans {
        Transpose::Trans => {
            // Q^T = Q_{p-1}^T ... Q_0^T -> apply Q_0^T, Q_1^T, ..., Q_{p-1}^T (forward).
            for p in 0..num_panels {
                let j0 = p * QR_BLOCK_SIZE;
                let jb = QR_BLOCK_SIZE.min(k - j0);
                apply_larfb::<R, F>(
                    client,
                    Transpose::Trans,
                    m,
                    lda,
                    j0,
                    jb,
                    cn,
                    qr_buf,
                    tau_buf,
                    c_buf,
                    j0,
                    ldc,
                    t_buf,
                    g_buf,
                    y_buf,
                    w_buf,
                    z_buf,
                );
            }
        }
        Transpose::NoTrans => {
            // Q = Q_0 Q_1 ... Q_{p-1} -> apply Q_{p-1}, ..., Q_1, Q_0 (backward).
            for p in (0..num_panels).rev() {
                let j0 = p * QR_BLOCK_SIZE;
                let jb = QR_BLOCK_SIZE.min(k - j0);
                apply_larfb::<R, F>(
                    client,
                    Transpose::NoTrans,
                    m,
                    lda,
                    j0,
                    jb,
                    cn,
                    qr_buf,
                    tau_buf,
                    c_buf,
                    j0,
                    ldc,
                    t_buf,
                    g_buf,
                    y_buf,
                    w_buf,
                    z_buf,
                );
            }
        }
    }

    Ok(())
}

/// Apply $Q$ (`Transpose::NoTrans`) or $Q^T$ (`Transpose::Trans`) to a single device vector `x`
/// of length `m` ($x \leftarrow \operatorname{op}(Q)\, x$), where `qr` and `tau` were produced by
/// [`geqrf`].
pub fn ormqr_vec<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans: Transpose,
    qr: &DenseMatrix<R, F>,
    tau: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
) -> Result<()> {
    let m = qr.nrows();
    let k = m.min(qr.ncols());
    if tau.len() != k {
        return Err(LibreSparseError::DimensionMismatch {
            context: "ormqr_vec (tau length)",
            expected: k,
            actual: tau.len(),
        });
    }
    if x.len() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "ormqr_vec (x length)",
            expected: m,
            actual: x.len(),
        });
    }
    if k == 0 {
        return Ok(());
    }

    let lda = qr.ld();
    let qr_buf = qr.raw_buf();
    let tau_buf = RawBuf::new(tau.handle(), tau.len());
    let x_buf = RawBuf::new(x.handle(), x.len());

    let t_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let g_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE * QR_BLOCK_SIZE);
    let y_scratch = DeviceVec::<R, F>::uninit(client, m * QR_BLOCK_SIZE);
    let w_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE);
    let z_scratch = DeviceVec::<R, F>::uninit(client, QR_BLOCK_SIZE);

    let t_buf = RawBuf::new(t_scratch.handle(), t_scratch.len());
    let g_buf = RawBuf::new(g_scratch.handle(), g_scratch.len());
    let y_buf = RawBuf::new(y_scratch.handle(), y_scratch.len());
    let w_buf = RawBuf::new(w_scratch.handle(), w_scratch.len());
    let z_buf = RawBuf::new(z_scratch.handle(), z_scratch.len());

    let num_panels = k.div_ceil(QR_BLOCK_SIZE);
    match trans {
        Transpose::Trans => {
            for p in 0..num_panels {
                let j0 = p * QR_BLOCK_SIZE;
                let jb = QR_BLOCK_SIZE.min(k - j0);
                apply_larfb::<R, F>(
                    client,
                    Transpose::Trans,
                    m,
                    lda,
                    j0,
                    jb,
                    1,
                    qr_buf,
                    tau_buf,
                    x_buf,
                    j0,
                    m,
                    t_buf,
                    g_buf,
                    y_buf,
                    w_buf,
                    z_buf,
                );
            }
        }
        Transpose::NoTrans => {
            for p in (0..num_panels).rev() {
                let j0 = p * QR_BLOCK_SIZE;
                let jb = QR_BLOCK_SIZE.min(k - j0);
                apply_larfb::<R, F>(
                    client,
                    Transpose::NoTrans,
                    m,
                    lda,
                    j0,
                    jb,
                    1,
                    qr_buf,
                    tau_buf,
                    x_buf,
                    j0,
                    m,
                    t_buf,
                    g_buf,
                    y_buf,
                    w_buf,
                    z_buf,
                );
            }
        }
    }

    Ok(())
}

/// Solve the full-column-rank linear / least-squares problem $\min_x \|A x - b\|_2$ via Householder
/// QR factorization ($m \ge n$), without mutating `a` or `b`.
///
/// Returns the length-$n$ solution vector on device.
pub fn qr_solve<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    b: &DeviceVec<R, F>,
) -> Result<DeviceVec<R, F>> {
    let m = a.nrows();
    let n = a.ncols();
    if m < n {
        return Err(LibreSparseError::InvalidConfig(format!(
            "qr_solve requires nrows ({m}) >= ncols ({n})"
        )));
    }
    if b.len() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "qr_solve (b length)",
            expected: m,
            actual: b.len(),
        });
    }
    if n == 0 {
        return Ok(DeviceVec::zeros(client, 0));
    }

    let mut qr = a.clone_device(client);
    let tau = geqrf(client, &mut qr)?;

    let mut rhs = b.clone_device(client);
    ormqr_vec(client, Transpose::Trans, &qr, &tau, &mut rhs)?;

    // Solve R[0..n, 0..n] * x = rhs[0..n].
    trsv_submatrix::<R, F>(
        client,
        Uplo::Upper,
        Transpose::NoTrans,
        Diag::NonUnit,
        n,
        qr.raw_buf(),
        0,
        qr.ld(),
        RawBuf::new(rhs.handle(), rhs.len()),
        0,
    );

    if m == n {
        Ok(rhs)
    } else {
        let out = DeviceVec::uninit(client, n);
        let (grid, dim) = launch_config_1d(n);
        unsafe {
            copy_prefix_vec_kernel::launch_unchecked::<F, R>(
                client,
                grid,
                dim,
                rhs.as_array_arg(),
                out.as_array_arg(),
                n as u32,
            );
        }
        Ok(out)
    }
}

/// Solve the multi-RHS full-column-rank least-squares problem $\min_X \|A X - B\|_F$ via
/// Householder QR factorization ($m \ge n$), without mutating `a` or `b`.
///
/// Returns the $n \times p$ solution matrix on device.
pub fn qr_solve_mat<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    b: &DenseMatrix<R, F>,
) -> Result<DenseMatrix<R, F>> {
    let m = a.nrows();
    let n = a.ncols();
    let nrhs = b.ncols();
    if m < n {
        return Err(LibreSparseError::InvalidConfig(format!(
            "qr_solve_mat requires nrows ({m}) >= ncols ({n})"
        )));
    }
    if b.nrows() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "qr_solve_mat (B nrows)",
            expected: m,
            actual: b.nrows(),
        });
    }
    if n == 0 || nrhs == 0 {
        return Ok(DenseMatrix::zeros(client, n, nrhs));
    }

    let mut qr = a.clone_device(client);
    let tau = geqrf(client, &mut qr)?;

    let mut rhs = b.clone_device(client);
    ormqr(client, Transpose::Trans, &qr, &tau, &mut rhs)?;

    // Solve R[0..n, 0..n] * X = rhs[0..n, 0..nrhs].
    trsm_submatrix(
        client,
        Side::Left,
        Uplo::Upper,
        Transpose::NoTrans,
        Diag::NonUnit,
        n,
        nrhs,
        F::new(1.0),
        qr.raw_buf(),
        0,
        qr.ld(),
        rhs.raw_buf(),
        0,
        rhs.ld(),
    );

    if m == n {
        Ok(rhs)
    } else {
        let out = DenseMatrix::uninit(client, n, nrhs);
        let (grid, dim) = launch_config_1d(n * nrhs);
        unsafe {
            copy_top_rows_mat_kernel::launch_unchecked::<F, R>(
                client,
                grid,
                dim,
                rhs.as_array_arg(),
                out.as_array_arg(),
                n as u32,
                nrhs as u32,
                rhs.ld() as u32,
                out.ld() as u32,
            );
        }
        Ok(out)
    }
}
