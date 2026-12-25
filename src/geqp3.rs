//! Blocked BLAS-3 column-pivoted Householder QR factorization ([`geqp3`]) and
//! rank-revealing QR least-squares solvers ([`qr_pivoted_solve`], [`qr_pivoted_solve_mat`]).
//!
//! # Mathematical Formulation & Storage Conventions
//!
//! Computes the column-pivoted QR factorization `A P = Q R` in place on a column-major
//! `m × n` [`DenseMatrix`], matching LAPACK `xGEQP3` (Quintana-Ortí, Sun & Bischof, 1998):
//! - The upper triangle (`row <= col`) holds `R` with monotonically non-increasing diagonal
//!   magnitudes `|R[0, 0]| >= |R[1, 1]| >= ⋯ >= |R[k-1, k-1]|`, where `k = min(m, n)`.
//! - The strictly lower triangle (`row > col`, `col < k`) holds the essential Householder
//!   reflector vectors (with implicit unit diagonal), fully compatible with [`ormqr`] and
//!   [`ormqr_vec`].
//! - `jpvt` (`Vec<usize>`, length `n`) stores the 0-based column permutation satisfying
//!   `(A P)[:, j] = A[:, jpvt[j]]`.
//!
//! # References
//!
//! - Quintana-Ortí, G., Sun, X., & Bischof, C. H. (1998). A BLAS-3 version of the QR
//!   factorization with column pivoting. *SIAM J. Sci. Comput.*, 19(5), 1486–1494.
//! - Drmač, Z., & Bujanović, Z. (2008). On the failure of rank-revealing QR factorization
//!   software — a case study. *ACM Trans. Math. Softw.*, 35(2), Article 12.
//! - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), Section 5.4.2.
//!   Johns Hopkins University Press.
//! - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), routine `xGEQP3`. SIAM.

use core::mem::size_of;

use cubecl::prelude::*;

use crate::blas1::{REDUCE_BLOCK_SIZE, block_reduce_sum, plane_reduce_params};
use crate::blas2::{gemv_submatrix, trsv_submatrix};
use crate::blas3::{gemm_submatrix, trsm_submatrix};
use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::{Diag, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::qr::{ormqr, ormqr_vec};
use crate::types::{DeviceVec, launch_config_1d};

/// Outer panel width for blocked BLAS-3 `geqp3` (`dlaqps` + `gemm_submatrix`).
const GEQP3_NB: usize = 64;

/// Output of [`geqp3`]: Householder scalars and column permutation for `A P = Q R`.
///
/// Returned alongside the in-place factored matrix `A` (which holds `R` in its upper
/// triangle and the essential Householder reflectors in its strictly lower triangle).
/// Commonly passed to [`ormqr`] or [`ormqr_vec`] to apply `Q` or `Qᵀ`, and used to
/// permute/unpermute columns or diagnose numerical rank from the diagonal of `R`.
pub struct Geqp3Result<F: Float> {
    /// Device vector of Householder scalar factors `τ_0, …, τ_{k-1}` where `k = min(m, n)`,
    /// matching LAPACK `xGEQP3` / [`crate::geqrf`] conventions (`H_j = I - τ_j v_j v_jᵀ`).
    pub tau: DeviceVec<F>,
    /// Host-side 0-based column permutation of length `n` defining the permutation matrix `P`
    /// such that `(A P)[:, j] = A[:, jpvt[j]] = (Q R)[:, j]`.
    pub jpvt: Vec<usize>,
}

/// Result of a single-right-hand-side rank-revealing pivoted QR least-squares solve
/// ([`qr_pivoted_solve`]).
///
/// Bundles the basic least-squares solution vector `x`, the detected effective numerical
/// rank `r`, and the column permutation `jpvt` used to separate the `r` independent pivot
/// columns from the `n - r` free variables.
pub struct QrPivotedSolveResult<F: Float> {
    /// Device vector of length `n` containing the basic least-squares solution `x = P y`,
    /// with the `n - rank` free variables in the permuted coordinates set to zero.
    pub x: DeviceVec<F>,
    /// Effective numerical rank `r <= min(m, n)` determined by the threshold
    /// `|R[i, i]| > rcond * |R[0, 0]|`.
    pub rank: usize,
    /// Host-side 0-based column permutation of length `n` produced by [`geqp3`], where the
    /// first `rank` entries identify the selected linearly independent columns of `A`.
    pub jpvt: Vec<usize>,
}

/// Result of a multi-right-hand-side rank-revealing pivoted QR least-squares solve
/// ([`qr_pivoted_solve_mat`]).
///
/// Bundles the basic least-squares solution matrix `X`, the detected effective numerical
/// rank `r`, and the column permutation `jpvt` produced by [`geqp3`].
pub struct QrPivotedSolveMatResult<F: Float> {
    /// Device matrix of shape `n × nrhs` containing the basic least-squares solution
    /// `X = P Y`, with the `n - rank` free rows in the permuted coordinates set to zero.
    pub x: DenseMatrix<F>,
    /// Effective numerical rank `r <= min(m, n)` determined by the threshold
    /// `|R[i, i]| > rcond * |R[0, 0]|`.
    pub rank: usize,
    /// Host-side 0-based column permutation of length `n` produced by [`geqp3`], where the
    /// first `rank` entries identify the selected linearly independent columns of `A`.
    pub jpvt: Vec<usize>,
}

// ============================================================================
// GPU Kernels for Blocked Column-Pivoted QR
// ============================================================================

/// Compute initial exact column 2-norms `vn1[j] = vn2[j] = ||A[0..m, j]||_2` for all `j in 0..n`.
/// Uses 3 storage buffers (`a`, `vn1`, `vn2`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn col_norms_init_kernel<F: Float + CubeElement>(
    a: &[F],
    vn1: &mut [F],
    vn2: &mut [F],
    m_u32: u32,
    n_u32: u32,
    ld_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;
    let grid_stride = CUBE_COUNT_X as usize;

    let mut s_buf = Shared::<[F]>::new_slice(block_size);

    let mut col = CUBE_POS_X as usize;
    while col < n {
        let col_base = col * ld;
        let mut max_v = F::new(0.0_f32);
        let mut r = tid;
        while r < m {
            max_v = F::max(max_v, F::abs(a[col_base + r]));
            r += block_size;
        }
        let scale = if comptime!(use_plane && num_warps == 8) {
            let wmax = plane_max(max_v);
            let lane = tid & 31usize;
            let warp = tid >> 5usize;
            if lane == 0usize {
                s_buf[warp] = wmax;
            }
            sync_cube();
            if warp == 0usize {
                let v = if lane < 8usize {
                    s_buf[lane]
                } else {
                    F::new(0.0_f32)
                };
                let bmax = plane_max(v);
                if lane == 0usize {
                    s_buf[0usize] = bmax;
                }
            }
            sync_cube();
            s_buf[0usize]
        } else {
            s_buf[tid] = max_v;
            sync_cube();
            #[unroll]
            for step in 0..8usize {
                let s = block_size >> (step + 1);
                if comptime!(s > 0) {
                    if tid < s {
                        let lhs = s_buf[tid];
                        let rhs = s_buf[tid + s];
                        s_buf[tid] = F::max(lhs, rhs);
                    }
                    sync_cube();
                }
            }
            s_buf[0usize]
        };

        if scale == F::new(0.0_f32) {
            if tid == 0usize {
                vn1[col] = F::new(0.0_f32);
                vn2[col] = F::new(0.0_f32);
            }
        } else {
            let inv_scale = F::new(1.0_f32) / scale;
            let mut sum_sq = F::new(0.0_f32);
            let mut r2 = tid;
            while r2 < m {
                let v = a[col_base + r2] * inv_scale;
                sum_sq += v * v;
                r2 += block_size;
            }
            let total_sq = block_reduce_sum::<F>(sum_sq, block_size, use_plane, num_warps);
            if tid == 0usize {
                let nrm = scale * F::sqrt(total_sq);
                vn1[col] = nrm;
                vn2[col] = nrm;
            }
        }
        sync_cube();
        col += grid_stride;
    }
}

/// Kernel 1 of 3 per column: single-CTA fused `argmax` + column swap + `F`-row swap + delayed
/// panel column update + Householder reflector (row-indexed `aux_v[col..m]`, zero-padded at
/// `aligned_start..col` so Kernel 2 `gemv_submatrix` executes 128-bit vectorized loads on 100% of
/// columns).
///
/// Uses 7 storage buffers (`a`, `f_mat`, `tau`, `aux_v`, `vn1`, `vn2`, `jpvt_u32`) and < 4 KB SMEM.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn pivot_swap_update_householder_kernel<F: Float + CubeElement>(
    a: &mut [F],
    f_mat: &mut [F],
    tau: &mut [F],
    aux_v: &mut [F],
    vn1: &mut [F],
    vn2: &mut [F],
    jpvt_u32: &mut [u32],
    m_u32: u32,
    n_u32: u32,
    lda_u32: u32,
    ldf_u32: u32,
    j0_u32: u32,
    c_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let ldf = ldf_u32 as usize;
    let j0 = j0_u32 as usize;
    let c = c_u32 as usize;
    let col = j0 + c;

    let mut s_buf = Shared::<[F]>::new_slice(block_size);
    let mut s_idx = Shared::<[u32]>::new_slice(block_size);
    let mut s_f = Shared::<[F]>::new_slice(GEQP3_NB);
    let mut s_sc = Shared::<[F]>::new_slice(4usize);

    // 1. Argmax_{j in col..n} vn1[j] (tie-break: smallest index j).
    let mut best_v = F::new(-1.0_f32);
    let mut best_i = col as u32;
    let mut j = col + tid;
    while j < n {
        let v = vn1[j];
        if v > best_v || (v == best_v && (j as u32) < best_i) {
            best_v = v;
            best_i = j as u32;
        }
        j += block_size;
    }

    let pvt = if comptime!(use_plane && num_warps == 8) {
        let lane = tid & 31usize;
        let warp = tid >> 5usize;
        #[unroll]
        for shift in 0..5u32 {
            let mask = 16u32 >> shift;
            let ov = plane_shuffle_xor(best_v, mask);
            let oi = plane_shuffle_xor(best_i, mask);
            if ov > best_v || (ov == best_v && oi < best_i) {
                best_v = ov;
                best_i = oi;
            }
        }
        if lane == 0usize {
            s_buf[warp] = best_v;
            s_idx[warp] = best_i;
        }
        sync_cube();
        if warp == 0usize {
            let mut wv = if lane < 8usize {
                s_buf[lane]
            } else {
                F::new(-1.0_f32)
            };
            let mut wi = if lane < 8usize {
                s_idx[lane]
            } else {
                s_idx[0usize]
            };
            #[unroll]
            for shift in 0..3u32 {
                let mask = 4u32 >> shift;
                let ov = plane_shuffle_xor(wv, mask);
                let oi = plane_shuffle_xor(wi, mask);
                if ov > wv || (ov == wv && oi < wi) {
                    wv = ov;
                    wi = oi;
                }
            }
            if lane == 0usize {
                s_idx[0usize] = wi;
            }
        }
        sync_cube();
        s_idx[0usize] as usize
    } else {
        s_buf[tid] = best_v;
        s_idx[tid] = best_i;
        sync_cube();

        #[unroll]
        for step in 0..8usize {
            let s = block_size >> (step + 1);
            if comptime!(s > 0) {
                if tid < s {
                    let v1 = s_buf[tid];
                    let i1 = s_idx[tid];
                    let v2 = s_buf[tid + s];
                    let i2 = s_idx[tid + s];
                    if v2 > v1 || (v2 == v1 && i2 < i1) {
                        s_buf[tid] = v2;
                        s_idx[tid] = i2;
                    }
                }
                sync_cube();
            }
        }
        s_idx[0usize] as usize
    };

    // 2. Column swap (A, F[:, 0..c], vn1, vn2, jpvt) if pvt != col.
    let col_base = col * lda;
    if pvt != col {
        let pvt_base = pvt * lda;
        let mut r = tid;
        while r < m {
            let tmp = a[col_base + r];
            a[col_base + r] = a[pvt_base + r];
            a[pvt_base + r] = tmp;
            r += block_size;
        }
        if c > 0usize {
            let r2 = pvt - j0;
            let mut p = tid;
            while p < c {
                let i1 = c + p * ldf;
                let i2 = r2 + p * ldf;
                let tmp = f_mat[i1];
                f_mat[i1] = f_mat[i2];
                f_mat[i2] = tmp;
                p += block_size;
            }
        }
        if tid == 0usize {
            let t1 = vn1[col];
            vn1[col] = vn1[pvt];
            vn1[pvt] = t1;
            let t2 = vn2[col];
            vn2[col] = vn2[pvt];
            vn2[pvt] = t2;
            let tj = jpvt_u32[col];
            jpvt_u32[col] = jpvt_u32[pvt];
            jpvt_u32[pvt] = tj;
        }
        sync_cube();
    }

    // 3. Apply delayed panel updates to pivot column A[col..m, col] (4x unrolled).
    let len = m - col;
    if c > 0usize {
        if tid < c {
            s_f[tid] = f_mat[c + tid * ldf];
        }
        sync_cube();
        let mut idx_u = tid;
        while idx_u < len {
            let r = col + idx_u;
            let mut acc = F::new(0.0_f32);
            let mut p = 0usize;
            let mut a_off = r + j0 * lda;
            while p + 4usize <= c {
                acc += a[a_off] * s_f[p]
                    + a[a_off + lda] * s_f[p + 1usize]
                    + a[a_off + 2usize * lda] * s_f[p + 2usize]
                    + a[a_off + 3usize * lda] * s_f[p + 3usize];
                a_off += 4usize * lda;
                p += 4usize;
            }
            while p < c {
                acc += a[a_off] * s_f[p];
                a_off += lda;
                p += 1usize;
            }
            a[col_base + r] -= acc;
            idx_u += block_size;
        }
        sync_cube();
    }

    // Zero-pad aux_v[aligned_start..col] so downstream 128-bit vectorized gemv_submatrix starts
    // at a 16-byte aligned row offset on 100% of columns.
    let aligned_start = col - (col & 3usize);
    let pad = col - aligned_start;
    if tid < pad {
        aux_v[aligned_start + tid] = F::new(0.0_f32);
    }

    // 4. Householder reflector for A[col..m, col], stored at row-indexed aux_v[col..m].
    if len <= 1usize {
        if tid == 0usize {
            tau[col] = F::new(0.0_f32);
            if len == 1usize {
                aux_v[col] = F::new(1.0_f32);
            }
        }
        terminate!();
    }

    let mut max_v = F::new(0.0_f32);
    let mut idx = tid;
    while idx < len {
        max_v = F::max(max_v, F::abs(a[col_base + col + idx]));
        idx += block_size;
    }
    let scale = if comptime!(use_plane && num_warps == 8) {
        let wmax = plane_max(max_v);
        let lane = tid & 31usize;
        let warp = tid >> 5usize;
        if lane == 0usize {
            s_buf[warp] = wmax;
        }
        sync_cube();
        if warp == 0usize {
            let v = if lane < 8usize {
                s_buf[lane]
            } else {
                F::new(0.0_f32)
            };
            let bmax = plane_max(v);
            if lane == 0usize {
                s_buf[0usize] = bmax;
            }
        }
        sync_cube();
        s_buf[0usize]
    } else {
        s_buf[tid] = max_v;
        sync_cube();
        #[unroll]
        for step in 0..8usize {
            let s = block_size >> (step + 1);
            if comptime!(s > 0) {
                if tid < s {
                    let lhs = s_buf[tid];
                    let rhs = s_buf[tid + s];
                    s_buf[tid] = F::max(lhs, rhs);
                }
                sync_cube();
            }
        }
        s_buf[0usize]
    };

    if scale == F::new(0.0_f32) {
        if tid == 0usize {
            tau[col] = F::new(0.0_f32);
            aux_v[col] = F::new(1.0_f32);
        }
        let mut i2 = tid + 1usize;
        while i2 < len {
            aux_v[col + i2] = F::new(0.0_f32);
            i2 += block_size;
        }
        terminate!();
    }

    let inv_scale = F::new(1.0_f32) / scale;
    let mut sub_sq = F::new(0.0_f32);
    let mut idx2 = tid + 1usize;
    while idx2 < len {
        let v = a[col_base + col + idx2] * inv_scale;
        sub_sq += v * v;
        idx2 += block_size;
    }
    let total_sub_sq = block_reduce_sum::<F>(sub_sq, block_size, use_plane, num_warps);

    if tid == 0usize {
        let alpha = a[col_base + col];
        if total_sub_sq == F::new(0.0_f32) {
            tau[col] = F::new(0.0_f32);
            s_sc[0usize] = F::new(0.0_f32);
        } else {
            let alpha_s = alpha * inv_scale;
            let norm_s = F::sqrt(alpha_s * alpha_s + total_sub_sq);
            let beta = if alpha >= F::new(0.0_f32) {
                -(scale * norm_s)
            } else {
                scale * norm_s
            };
            let tau_val = (beta - alpha) / beta;
            let v_scale = F::new(1.0_f32) / (alpha - beta);
            a[col_base + col] = beta;
            tau[col] = tau_val;
            s_sc[0usize] = v_scale;
        }
        aux_v[col] = F::new(1.0_f32);
    }
    sync_cube();

    let v_scale = s_sc[0usize];
    let mut idx3 = tid + 1usize;
    while idx3 < len {
        let v_i = if v_scale == F::new(0.0_f32) {
            F::new(0.0_f32)
        } else {
            a[col_base + col + idx3] * v_scale
        };
        a[col_base + col + idx3] = v_i;
        aux_v[col + idx3] = v_i;
        idx3 += block_size;
    }
}

/// Kernel 3 of 3 per column: single-pass fused trailing update after `gemv_submatrix`:
/// - Reads `panel_y_dot[0..c]` from `F[0..c, c]` and `A[col, j0..col]` into SMEM once per CTA.
/// - Subtracts `F[f_row, 0..c] * panel_y_dot[0..c]` from `F[f_row, c]` and scales by `tau[col]`.
/// - Updates pivot row `A[col, j] -= F[f_row, c] + sum_{p=0}^{c-1} A[col, j0+p] * F[f_row, p]`
///   in the **same** read of `F[f_row, 0..c]`.
/// - Performs Drmac–Bujanovic safe norm downdate on `vn1[j]`, with rare exact norm recomputation
///   handled inline (eliminating Kernel 4 and all flag buffers).
///
/// Uses 5 storage buffers (`a`, `f_mat`, `tau`, `vn1`, `vn2`) and 1 KB SMEM.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn fused_f_row_norm_update_kernel<F: Float + CubeElement>(
    a: &mut [F],
    f_mat: &mut [F],
    tau: &[F],
    vn1: &mut [F],
    vn2: &mut [F],
    m_u32: u32,
    n_u32: u32,
    lda_u32: u32,
    ldf_u32: u32,
    j0_u32: u32,
    c_u32: u32,
    tol3z: InputScalar,
) {
    let tol3z = tol3z.get::<F>();
    let tid = UNIT_POS_X as usize;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let ldf = ldf_u32 as usize;
    let j0 = j0_u32 as usize;
    let c = c_u32 as usize;
    let col = j0 + c;
    let n_trail = n - (col + 1usize);
    let tau_c = tau[col];

    let mut s_ydot = Shared::<[F]>::new_slice(GEQP3_NB);
    let mut s_arow = Shared::<[F]>::new_slice(GEQP3_NB);

    if tid < c {
        s_ydot[tid] = f_mat[tid + c * ldf];
        s_arow[tid] = a[col + (j0 + tid) * lda];
    }
    sync_cube();

    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < n_trail {
        let j = col + 1usize + idx;
        let f_row = j - j0;

        let mut f_sub = F::new(0.0_f32);
        let mut a_sub = F::new(0.0_f32);
        let mut p = 0usize;
        let mut f_off = f_row;
        while p + 4usize <= c {
            let f0 = f_mat[f_off];
            let f1 = f_mat[f_off + ldf];
            let f2 = f_mat[f_off + 2usize * ldf];
            let f3 = f_mat[f_off + 3usize * ldf];
            f_sub += f0 * s_ydot[p]
                + f1 * s_ydot[p + 1usize]
                + f2 * s_ydot[p + 2usize]
                + f3 * s_ydot[p + 3usize];
            a_sub += f0 * s_arow[p]
                + f1 * s_arow[p + 1usize]
                + f2 * s_arow[p + 2usize]
                + f3 * s_arow[p + 3usize];
            f_off += 4usize * ldf;
            p += 4usize;
        }
        while p < c {
            let fp = f_mat[f_off];
            f_sub += fp * s_ydot[p];
            a_sub += fp * s_arow[p];
            f_off += ldf;
            p += 1usize;
        }
        let f_c = tau_c * (f_mat[f_row + c * ldf] - f_sub);
        f_mat[f_row + c * ldf] = f_c;

        let col_base = j * lda;
        let r_val = a[col_base + col] - (a_sub + f_c);
        a[col_base + col] = r_val;

        // Drmac–Bujanovic safe norm downdate (exact LAPACK dlaqps formula).
        let old_vn1 = vn1[j];
        if old_vn1 != F::new(0.0_f32) {
            let ratio = F::abs(r_val) / old_vn1;
            let mut temp = F::new(1.0_f32) - ratio * ratio;
            if temp < F::new(0.0_f32) {
                temp = F::new(0.0_f32);
            }
            let ratio2 = old_vn1 / vn2[j];
            let temp2 = temp * (ratio2 * ratio2);
            if temp2 <= tol3z {
                // Rare norm cancellation: recompute exact 2-norm of updated A[col+1..m, j] inline.
                let r_start = col + 1usize;
                if r_start >= m {
                    vn1[j] = F::new(0.0_f32);
                    vn2[j] = F::new(0.0_f32);
                } else {
                    let num_p = c + 1usize;
                    let mut scale = F::new(0.0_f32);
                    let mut r = r_start;
                    while r < m {
                        let mut val = a[col_base + r];
                        let mut q = 0usize;
                        while q < num_p {
                            val -= a[r + (j0 + q) * lda] * f_mat[f_row + q * ldf];
                            q += 1usize;
                        }
                        scale = F::max(scale, F::abs(val));
                        r += 1usize;
                    }
                    if scale == F::new(0.0_f32) {
                        vn1[j] = F::new(0.0_f32);
                        vn2[j] = F::new(0.0_f32);
                    } else {
                        let inv_scale = F::new(1.0_f32) / scale;
                        let mut sum_sq = F::new(0.0_f32);
                        let mut r2 = r_start;
                        while r2 < m {
                            let mut val = a[col_base + r2];
                            let mut q = 0usize;
                            while q < num_p {
                                val -= a[r2 + (j0 + q) * lda] * f_mat[f_row + q * ldf];
                                q += 1usize;
                            }
                            let vs = val * inv_scale;
                            sum_sq += vs * vs;
                            r2 += 1usize;
                        }
                        let nrm = scale * F::sqrt(sum_sq);
                        vn1[j] = nrm;
                        vn2[j] = nrm;
                    }
                }
            } else {
                vn1[j] = old_vn1 * F::sqrt(temp);
            }
        }
        idx += stride;
    }
}

/// Extract the diagonal entries `R[i, i]` (`0 <= i < k`) from a dense matrix.
#[cube(launch_unchecked)]
fn extract_diag_kernel<F: Float + CubeElement>(a: &[F], diag: &mut [F], ld_u32: u32, k_u32: u32) {
    let ld = ld_u32 as usize;
    let k = k_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < k {
        diag[i] = a[i + i * ld];
        i += stride;
    }
}

/// Scatter `x[jpvt[j]] = y[j]` for `j < rank`, `0.0` for `j >= rank`.
#[cube(launch_unchecked)]
fn unpermute_vec_kernel<F: Float + CubeElement>(
    y: &[F],
    jpvt: &[u32],
    x: &mut [F],
    n_u32: u32,
    rank_u32: u32,
) {
    let n = n_u32 as usize;
    let rank = rank_u32 as usize;
    let mut j = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while j < n {
        let dst = jpvt[j] as usize;
        x[dst] = if j < rank { y[j] } else { F::new(0.0_f32) };
        j += stride;
    }
}

/// Scatter rows of column-major `Y` (`m x nrhs`, `ld_y`) into `X` (`n x nrhs`, `ld_x`):
/// `X[jpvt[j], c] = (j < rank) ? Y[j, c] : 0`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn unpermute_mat_rows_kernel<F: Float + CubeElement>(
    y: &[F],
    jpvt: &[u32],
    x: &mut [F],
    n_u32: u32,
    nrhs_u32: u32,
    rank_u32: u32,
    ld_y_u32: u32,
    ld_x_u32: u32,
) {
    let n = n_u32 as usize;
    let nrhs = nrhs_u32 as usize;
    let rank = rank_u32 as usize;
    let ld_y = ld_y_u32 as usize;
    let ld_x = ld_x_u32 as usize;
    let total = n * nrhs;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let j = idx % n;
        let c = idx / n;
        let dst = jpvt[j] as usize;
        x[dst + c * ld_x] = if j < rank {
            y[j + c * ld_y]
        } else {
            F::new(0.0_f32)
        };
        idx += stride;
    }
}

#[inline]
fn f_from_f64<F: Float>(v: f64) -> F {
    F::new(v as f32) + F::new((v - (v as f32) as f64) as f32)
}

// ============================================================================
// Blocked BLAS-3 Column-Pivoted QR (`geqp3`)
// ============================================================================

/// Computes an in-place blocked BLAS-3 column-pivoted Householder QR factorization
/// `A P = Q R` matching LAPACK `xGEQP3`.
///
/// Implements the Quintana-Ortí, Sun & Bischof (1998) delayed-update algorithm (`xLAQPS`
/// panel steps paired with BLAS-3 trailing `GEMM` updates) with Drmač–Bujanović (2008)
/// column-norm downdating and automatic exact norm recomputation on cancellation. At each
/// step, the remaining column with maximum Euclidean norm is pivoted to the active position,
/// yielding an upper-trapezoidal factor `R` with non-increasing diagonal magnitudes
/// `|R[0, 0]| >= |R[1, 1]| >= ⋯ >= |R[k-1, k-1]|` (`k = min(m, n)`).
///
/// On return, `a` (`m × n`) is overwritten in place with `R` in the upper triangle
/// (`row <= col`) and the essential Householder reflector vectors in the strictly lower
/// triangle (`row > col`, `col < k`), compatible with [`ormqr`] and [`ormqr_vec`].
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to allocate workspace and launch kernels.
/// - `a`: Dense `m × n` column-major matrix on device; overwritten in place with `R` and the
///   essential Householder reflectors of `Q`.
///
/// # Returns
///
/// A [`Geqp3Result`] containing the device vector `tau` (length `min(m, n)`) of Householder
/// scalars and the host-side 0-based column permutation `jpvt` (length `n`) such that
/// `(A P)[:, j] = A[:, jpvt[j]] = (Q R)[:, j]`.
///
/// # Errors
///
/// - [`LibreSparseError::DeviceError`] if reading the final column permutation `jpvt` back
///   from device memory fails.
///
/// # References
///
/// - Quintana-Ortí, G., Sun, X., & Bischof, C. H. (1998). A BLAS-3 version of the QR
///   factorization with column pivoting. *SIAM J. Sci. Comput.*, 19(5), 1486–1494.
/// - Drmač, Z., & Bujanović, Z. (2008). On the failure of rank-revealing QR factorization
///   software — a case study. *ACM Trans. Math. Softw.*, 35(2), Article 12.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), Section 5.4.2.
///   Johns Hopkins University Press.
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), routine `xGEQP3`. SIAM.
pub fn geqp3<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &mut DenseMatrix<F>,
) -> Result<Geqp3Result<F>> {
    crate::context::require_float_support::<F>(client, "geqp3")?;
    geqp3_partial(client, a, usize::MAX)
}

/// Partial blocked BLAS-3 Column-Pivoted Householder QR stopping after `max_steps` pivots
/// (`k = min(m, n, max_steps)`). Produces exact `R[0..k, 0..n]` and `jpvt[0..n]` matching full
/// [`geqp3`] on the leading `k` rows and pivots without factoring the remaining trailing columns.
pub(crate) fn geqp3_partial<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &mut DenseMatrix<F>,
    max_steps: usize,
) -> Result<Geqp3Result<F>> {
    let m = a.nrows();
    let n = a.ncols();
    let k = m.min(n).min(max_steps);
    if k == 0 {
        return Ok(Geqp3Result {
            tau: DeviceVec::zeros(client, 0),
            jpvt: (0..n).collect(),
        });
    }

    let lda = a.ld();
    let tau = DeviceVec::<F>::zeros(client, k);
    let vn1 = DeviceVec::<F>::zeros(client, n);
    let vn2 = DeviceVec::<F>::zeros(client, n);
    let jpvt_init: Vec<u32> = (0..n as u32).collect();
    let jpvt_u32 = client.create_from_slice(u32::as_bytes(&jpvt_init));
    let aux_v = DeviceVec::<F>::zeros(client, m);
    let f_mat = DenseMatrix::<F>::zeros(client, n, GEQP3_NB);

    let (use_plane, num_warps) = plane_reduce_params(client);
    let eps = if size_of::<F>() == 4 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    };
    // LAPACK `tol3z = sqrt(eps)` for Drmac–Bujanovic norm-cancellation detection.
    let tol3z = f_from_f64::<F>(eps.sqrt());
    let reduce_bs = REDUCE_BLOCK_SIZE as usize;

    // Initial exact column 2-norms for all n columns.
    unsafe {
        col_norms_init_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static((n as u32).min(65_535), 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            a.as_array_arg(),
            vn1.as_array_arg(),
            vn2.as_array_arg(),
            m as u32,
            n as u32,
            lda as u32,
            reduce_bs,
            use_plane,
            num_warps,
        );
    }

    let vec_size = if size_of::<F>() == 4 { 4usize } else { 2usize };
    let can_align = m.is_multiple_of(vec_size)
        && lda.is_multiple_of(vec_size)
        && a.raw_buf().len.is_multiple_of(vec_size);
    let panel_nb = if size_of::<F>() == 8 { 32 } else { GEQP3_NB };
    let ldf = f_mat.ld();
    let mut j0 = 0usize;
    while j0 < k {
        let jb = (k - j0).min(panel_nb);
        let n_rem = n - j0;

        for c in 0..jb {
            let col = j0 + c;

            // 1. Single-CTA fused argmax + column/F swap + delayed column update + Householder.
            unsafe {
                pivot_swap_update_householder_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    a.as_array_arg(),
                    f_mat.as_array_arg(),
                    tau.as_array_arg(),
                    aux_v.as_array_arg(),
                    vn1.as_array_arg(),
                    vn2.as_array_arg(),
                    BufferArg::from_raw_parts(jpvt_u32.clone(), n),
                    m as u32,
                    n as u32,
                    lda as u32,
                    ldf as u32,
                    j0 as u32,
                    c as u32,
                    reduce_bs,
                    use_plane,
                    num_warps,
                );
            }

            let n_trail = n - (col + 1);
            if n_trail > 0 {
                // 2. Single 16-byte-aligned combined GEMV (100% 128-bit vectorized on aligned m/lda):
                //    F[0..n_rem, c] = A[aligned_start..m, j0..n]^T * aux_v[aligned_start..m].
                //    Rows 0..c hold panel_y_dot[0..c]; rows c+1..n_rem hold unscaled A_trail^T v.
                let aligned_start = if can_align {
                    col & !(vec_size - 1)
                } else {
                    col
                };
                gemv_submatrix(
                    client,
                    Transpose::Trans,
                    m - aligned_start,
                    n_rem,
                    F::new(1.0),
                    a.raw_buf(),
                    aligned_start + j0 * lda,
                    lda,
                    RawBuf::new(aux_v.handle(), aux_v.len()),
                    aligned_start,
                    F::new(0.0),
                    f_mat.raw_buf(),
                    c * ldf,
                );

                // 3. Fused F panel subtraction + tau scaling + pivot row update + Drmac–Bujanovic
                //    norm downdate (with rare exact norm recomputation handled inline).
                let (cc_t, cd_t) = launch_config_1d(n_trail);
                unsafe {
                    fused_f_row_norm_update_kernel::launch_unchecked::<F>(
                        client,
                        cc_t,
                        cd_t,
                        a.as_array_arg(),
                        f_mat.as_array_arg(),
                        tau.as_array_arg(),
                        vn1.as_array_arg(),
                        vn2.as_array_arg(),
                        m as u32,
                        n as u32,
                        lda as u32,
                        ldf as u32,
                        j0 as u32,
                        c as u32,
                        InputScalar::new(tol3z, F::elem_type_native()),
                    );
                }
            }
        }

        // 4. BLAS-3 trailing update (only needed if further panels remain):
        //    A[j0+jb..m, j0+jb..n] -= A[j0+jb..m, j0..j0+jb] * F[jb..n_rem, 0..jb]^T
        let m_bot = m.saturating_sub(j0 + jb);
        let n_right = n.saturating_sub(j0 + jb);
        if j0 + jb < k && m_bot > 0 && n_right > 0 {
            gemm_submatrix(
                client,
                Transpose::NoTrans,
                Transpose::Trans,
                m_bot,
                n_right,
                jb,
                F::new(-1.0),
                a.raw_buf(),
                (j0 + jb) + j0 * lda,
                lda,
                f_mat.raw_buf(),
                jb,
                ldf,
                F::new(1.0),
                a.raw_buf(),
                (j0 + jb) + (j0 + jb) * lda,
                lda,
            );
        }

        j0 += jb;
    }

    // Single host readback of final column permutation `jpvt`.
    let jpvt_bytes = client
        .read_one(jpvt_u32)
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let jpvt: Vec<usize> = u32::from_bytes(&jpvt_bytes)[..n]
        .iter()
        .map(|&j| j as usize)
        .collect();

    Ok(Geqp3Result { tau, jpvt })
}

fn determine_r_rank<F: Float + num_traits::Float>(
    r_diag: &[F],
    m: usize,
    n: usize,
    rcond: Option<f64>,
) -> usize {
    if r_diag.is_empty() {
        return 0;
    }
    let r0 = r_diag[0].to_f64().unwrap_or(0.0).abs();
    if !r0.is_finite() || r0 <= 0.0 {
        return 0;
    }
    let eps = if size_of::<F>() == 4 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    };
    let rcond_eff = rcond
        .filter(|&r| r.is_finite() && r >= 0.0)
        .unwrap_or_else(|| (m.max(n) as f64) * eps);
    let thresh = rcond_eff * r0;
    let mut rank = 0usize;
    for &d in r_diag {
        if d.to_f64().unwrap_or(0.0).abs() > thresh {
            rank += 1;
        } else {
            break;
        }
    }
    rank
}

/// Solves the single-right-hand-side linear least-squares problem `min_x ||A x - b||_2`
/// via rank-revealing column-pivoted QR factorization, without mutating `a` or `b`.
///
/// Handles full-rank, rank-deficient, square, overdetermined (`m > n`), and underdetermined
/// (`m < n`) systems. The solver computes `A P = Q R` via [`geqp3`], determines the effective
/// numerical rank `r` as the number of leading diagonal entries of `R` satisfying
/// `|R[i, i]| > rcond * |R[0, 0]|`, applies `Qᵀ` to `b` via [`ormqr_vec`], solves the
/// leading `r × r` upper-triangular system `R[0..r, 0..r] y_1 = (Qᵀ b)[0..r]`, sets the
/// remaining `n - r` free variables `y[r..n] = 0` (yielding a basic least-squares solution
/// with at most `r` nonzeros), and unpermutes `x = P y`.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to allocate workspace and launch kernels.
/// - `a`: Dense `m × n` column-major coefficient matrix on device (not modified).
/// - `b`: Device right-hand-side vector of length `m` (not modified).
/// - `rcond`: Optional relative condition tolerance for rank determination; a diagonal entry
///   `R[i, i]` is treated as nonzero if `|R[i, i]| > rcond * |R[0, 0]|`. If `None` (or
///   negative/non-finite), defaults to `max(m, n) * ε`, where `ε` is the machine epsilon of
///   `F`.
///
/// # Returns
///
/// A [`QrPivotedSolveResult`] containing the length-`n` basic least-squares solution `x`,
/// the effective numerical `rank`, and the 0-based column permutation `jpvt`. If
/// `min(m, n) == 0` or `rank == 0`, returns a zero vector of length `n` with `rank = 0`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `b.len() != a.nrows()`.
/// - [`LibreSparseError::DeviceError`] if reading back the column permutation or diagonal
///   of `R` from device memory fails.
///
/// # References
///
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), Section 5.5.6
///   (Basic Solutions via QR with Column Pivoting). Johns Hopkins University Press.
/// - Quintana-Ortí, G., Sun, X., & Bischof, C. H. (1998). A BLAS-3 version of the QR
///   factorization with column pivoting. *SIAM J. Sci. Comput.*, 19(5), 1486–1494.
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), routines `xGEQP3` and
///   `xGELSY`. SIAM.
pub fn qr_pivoted_solve<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DeviceVec<F>,
    rcond: Option<f64>,
) -> Result<QrPivotedSolveResult<F>> {
    crate::context::require_float_support::<F>(client, "qr_pivoted_solve")?;
    let m = a.nrows();
    let n = a.ncols();
    if b.len() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "qr_pivoted_solve b length",
            expected: m,
            actual: b.len(),
        });
    }
    let k = m.min(n);
    if k == 0 {
        return Ok(QrPivotedSolveResult {
            x: DeviceVec::zeros(client, n),
            rank: 0,
            jpvt: (0..n).collect(),
        });
    }

    let mut qr = a.clone_device(client);
    let res = geqp3(client, &mut qr)?;

    // Extract diagonal of R to determine numerical rank.
    let diag_dev = DeviceVec::<F>::uninit(client, k);
    let (cc_k, cd_k) = launch_config_1d(k);
    unsafe {
        extract_diag_kernel::launch_unchecked::<F>(
            client,
            cc_k,
            cd_k,
            qr.as_array_arg(),
            diag_dev.as_array_arg(),
            qr.ld() as u32,
            k as u32,
        );
    }
    let r_diag = diag_dev.to_vec(client)?;
    let rank = determine_r_rank(&r_diag, m, n, rcond);

    if rank == 0 {
        return Ok(QrPivotedSolveResult {
            x: DeviceVec::zeros(client, n),
            rank: 0,
            jpvt: res.jpvt,
        });
    }

    let mut rhs = b.clone_device(client);
    ormqr_vec(client, Transpose::Trans, &qr, &res.tau, &mut rhs)?;

    // Solve R[0..rank, 0..rank] * y_top = rhs[0..rank].
    trsv_submatrix::<F>(
        client,
        Uplo::Upper,
        Transpose::NoTrans,
        Diag::NonUnit,
        rank,
        qr.raw_buf(),
        0,
        qr.ld(),
        RawBuf::new(rhs.handle(), rhs.len()),
        0,
    );

    // Unpermute x[jpvt[j]] = (j < rank) ? rhs[j] : 0.
    let jpvt_u32: Vec<u32> = res.jpvt.iter().map(|&p| p as u32).collect();
    let jpvt_handle = client.create_from_slice(u32::as_bytes(&jpvt_u32));
    let x = DeviceVec::<F>::uninit(client, n);
    let (cc_n, cd_n) = launch_config_1d(n);
    unsafe {
        unpermute_vec_kernel::launch_unchecked::<F>(
            client,
            cc_n,
            cd_n,
            rhs.as_array_arg(),
            BufferArg::from_raw_parts(jpvt_handle, n),
            x.as_array_arg(),
            n as u32,
            rank as u32,
        );
    }

    Ok(QrPivotedSolveResult {
        x,
        rank,
        jpvt: res.jpvt,
    })
}

/// Solves the multi-right-hand-side linear least-squares problem `min_X ||A X - B||_F`
/// via rank-revealing column-pivoted QR factorization, without mutating `a` or `b`.
///
/// Handles full-rank, rank-deficient, square, overdetermined (`m > n`), and underdetermined
/// (`m < n`) systems across multiple right-hand sides simultaneously. The solver computes
/// `A P = Q R` via [`geqp3`], determines the effective numerical rank `r` from
/// `|R[i, i]| > rcond * |R[0, 0]|`, applies `Qᵀ` to `B` via [`ormqr`], solves the leading
/// `r × r` upper-triangular system `R[0..r, 0..r] Y_1 = (Qᵀ B)[0..r, :]` via BLAS-3 `TRSM`,
/// zeroes the remaining `n - r` free rows `Y[r..n, :] = 0` (yielding basic least-squares
/// solutions), and unpermutes rows `X = P Y`.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to allocate workspace and launch kernels.
/// - `a`: Dense `m × n` column-major coefficient matrix on device (not modified).
/// - `b`: Dense `m × nrhs` column-major right-hand-side matrix on device (not modified).
/// - `rcond`: Optional relative condition tolerance for rank determination; a diagonal entry
///   `R[i, i]` is treated as nonzero if `|R[i, i]| > rcond * |R[0, 0]|`. If `None` (or
///   negative/non-finite), defaults to `max(m, n) * ε`, where `ε` is the machine epsilon of
///   `F`.
///
/// # Returns
///
/// A [`QrPivotedSolveMatResult`] containing the `n × nrhs` basic least-squares solution
/// matrix `x`, the effective numerical `rank`, and the 0-based column permutation `jpvt`.
/// If `min(m, n) == 0`, `nrhs == 0`, or `rank == 0`, returns an `n × nrhs` zero matrix with
/// `rank = 0`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != a.nrows()`.
/// - [`LibreSparseError::DeviceError`] if reading back the column permutation or diagonal
///   of `R` from device memory fails.
///
/// # References
///
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), Section 5.5.6
///   (Basic Solutions via QR with Column Pivoting). Johns Hopkins University Press.
/// - Quintana-Ortí, G., Sun, X., & Bischof, C. H. (1998). A BLAS-3 version of the QR
///   factorization with column pivoting. *SIAM J. Sci. Comput.*, 19(5), 1486–1494.
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), routines `xGEQP3` and
///   `xGELSY`. SIAM.
pub fn qr_pivoted_solve_mat<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DenseMatrix<F>,
    rcond: Option<f64>,
) -> Result<QrPivotedSolveMatResult<F>> {
    crate::context::require_float_support::<F>(client, "qr_pivoted_solve_mat")?;
    let m = a.nrows();
    let n = a.ncols();
    let nrhs = b.ncols();
    if b.nrows() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "qr_pivoted_solve_mat B nrows",
            expected: m,
            actual: b.nrows(),
        });
    }
    let k = m.min(n);
    if k == 0 || nrhs == 0 {
        return Ok(QrPivotedSolveMatResult {
            x: DenseMatrix::zeros(client, n, nrhs),
            rank: 0,
            jpvt: (0..n).collect(),
        });
    }

    let mut qr = a.clone_device(client);
    let res = geqp3(client, &mut qr)?;

    let diag_dev = DeviceVec::<F>::uninit(client, k);
    let (cc_k, cd_k) = launch_config_1d(k);
    unsafe {
        extract_diag_kernel::launch_unchecked::<F>(
            client,
            cc_k,
            cd_k,
            qr.as_array_arg(),
            diag_dev.as_array_arg(),
            qr.ld() as u32,
            k as u32,
        );
    }
    let r_diag = diag_dev.to_vec(client)?;
    let rank = determine_r_rank(&r_diag, m, n, rcond);

    if rank == 0 {
        return Ok(QrPivotedSolveMatResult {
            x: DenseMatrix::zeros(client, n, nrhs),
            rank: 0,
            jpvt: res.jpvt,
        });
    }

    let mut rhs = b.clone_device(client);
    ormqr(client, Transpose::Trans, &qr, &res.tau, &mut rhs)?;

    trsm_submatrix(
        client,
        Side::Left,
        Uplo::Upper,
        Transpose::NoTrans,
        Diag::NonUnit,
        rank,
        nrhs,
        F::new(1.0),
        qr.raw_buf(),
        0,
        qr.ld(),
        rhs.raw_buf(),
        0,
        rhs.ld(),
    );

    let jpvt_u32: Vec<u32> = res.jpvt.iter().map(|&p| p as u32).collect();
    let jpvt_handle = client.create_from_slice(u32::as_bytes(&jpvt_u32));
    let x = DenseMatrix::<F>::uninit(client, n, nrhs);
    let (cc, cd) = launch_config_1d(n * nrhs);
    unsafe {
        unpermute_mat_rows_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            rhs.as_array_arg(),
            BufferArg::from_raw_parts(jpvt_handle, n),
            x.as_array_arg(),
            n as u32,
            nrhs as u32,
            rank as u32,
            rhs.ld() as u32,
            x.ld() as u32,
        );
    }

    Ok(QrPivotedSolveMatResult {
        x,
        rank,
        jpvt: res.jpvt,
    })
}
