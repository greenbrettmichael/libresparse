//! Blocked BLAS-3 Column-Pivoted Householder QR factorization (`geqp3`, Quintana-Ortí, Sun &
//! Bischof / LAPACK `dgeqp3` & `sgeqp3`) and rank-revealing QR least-squares solvers
//! ([`qr_pivoted_solve`], [`qr_pivoted_solve_mat`]).
//!
//! Computes $A P = Q R$ in-place on a column-major `m x n` [`DenseMatrix`] where:
//! - Upper triangle (`row <= col`) holds $R$ with monotonically non-increasing diagonal magnitudes
//!   $|R_{0,0}| \ge |R_{1,1}| \ge \dots \ge |R_{k-1,k-1}|$.
//! - Strictly lower triangle (`row > col`, `col < min(m, n)`) holds essential Householder vectors
//!   (implicit unit diagonal), 100% compatible with [`ormqr`](crate::ormqr) and
//!   [`ormqr_vec`](crate::ormqr_vec).
//! - `jpvt` (`Vec<usize>`, length `n`) stores the 0-based column permutation such that
//!   $(A P)_{:, j} = A_{:, \text{jpvt}[j]}$.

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
const GEQP3_NB: usize = 32;

/// Output of [`geqp3`]: Householder scalars `tau` and 0-based column permutation `jpvt`
/// satisfying `(A P)[:, j] = A[:, jpvt[j]] = (Q R)[:, j]`.
pub struct Geqp3Result<R: Runtime, F: Float> {
    /// Householder scalar factors $\tau_0, \dots, \tau_{k-1}$ (`k = min(m, n)`).
    pub tau: DeviceVec<R, F>,
    /// 0-based column permutation of length `n` (`(A P)[:, j] = A[:, jpvt[j]]`).
    pub jpvt: Vec<usize>,
}

/// Result of single-RHS rank-revealing pivoted QR least-squares solve ([`qr_pivoted_solve`]).
pub struct QrPivotedSolveResult<R: Runtime, F: Float> {
    /// Basic least-squares solution vector `x` (length `n`, with `n - rank` free variables zeroed).
    pub x: DeviceVec<R, F>,
    /// Effective numerical rank determined from `|R[i, i]| > rcond * |R[0, 0]|`.
    pub rank: usize,
    /// 0-based column permutation produced by [`geqp3`].
    pub jpvt: Vec<usize>,
}

/// Result of multi-RHS rank-revealing pivoted QR least-squares solve ([`qr_pivoted_solve_mat`]).
pub struct QrPivotedSolveMatResult<R: Runtime, F: Float> {
    /// Basic least-squares solution matrix `X` (`n x nrhs`).
    pub x: DenseMatrix<R, F>,
    /// Effective numerical rank determined from `|R[i, i]| > rcond * |R[0, 0]|`.
    pub rank: usize,
    /// 0-based column permutation produced by [`geqp3`].
    pub jpvt: Vec<usize>,
}

// ============================================================================
// GPU Kernels for Blocked Column-Pivoted QR
// ============================================================================

/// Compute exact partial column 2-norms `vn1[j] = vn2[j] = ||A[r_start..m, j]||_2` for columns
/// `j in c_start..n` (if `only_flagged == 1`, only columns where `flags[j] != 0` are recomputed,
/// and their flag is cleared). 1 workgroup per column `j - c_start`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn col_norms_range_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    vn1: &mut Array<F>,
    vn2: &mut Array<F>,
    flags: &mut Array<u32>,
    m_u32: u32,
    ld_u32: u32,
    r_start_u32: u32,
    c_start_u32: u32,
    only_flagged_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let col = c_start_u32 as usize + CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let m = m_u32 as usize;
    let ld = ld_u32 as usize;
    let r_start = r_start_u32 as usize;

    let mut s_buf = SharedMemory::<F>::new(block_size);

    if only_flagged_u32 != 0u32 && flags[col] == 0u32 {
        terminate!();
    }

    // Two-pass scaled norm to prevent overflow/underflow on extreme entries.
    let col_base = col * ld;
    let mut max_v = F::new(0.0);
    let mut r = r_start + tid;
    while r < m {
        let av = F::abs(a[col_base + r]);
        max_v = F::max(max_v, av);
        r += block_size;
    }
    // Block max reduction via shared memory.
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
    let scale = s_buf[0usize];
    if scale == F::new(0.0) {
        if tid == 0usize {
            vn1[col] = F::new(0.0);
            vn2[col] = F::new(0.0);
            flags[col] = 0u32;
        }
        terminate!();
    }

    let inv_scale = F::new(1.0) / scale;
    let mut sum_sq = F::new(0.0);
    let mut r2 = r_start + tid;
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
        flags[col] = 0u32;
    }
}

/// Find the 0-based column index `pvt in c_start..n` maximizing `vn1[j]` (single workgroup).
#[cube(launch_unchecked)]
fn argmax_vn1_kernel<F: Float + CubeElement>(
    vn1: &Array<F>,
    out_idx: &mut Array<u32>,
    c_start_u32: u32,
    n_u32: u32,
    #[comptime] block_size: usize,
) {
    let tid = UNIT_POS_X as usize;
    let c_start = c_start_u32 as usize;
    let n = n_u32 as usize;

    let mut s_val = SharedMemory::<F>::new(block_size);
    let mut s_idx = SharedMemory::<u32>::new(block_size);

    let mut best_v = F::new(-1.0);
    let mut best_i = c_start as u32;
    let mut j = c_start + tid;
    while j < n {
        let v = vn1[j];
        if v > best_v || (v == best_v && (j as u32) < best_i) {
            best_v = v;
            best_i = j as u32;
        }
        j += block_size;
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    sync_cube();

    #[unroll]
    for step in 0..8usize {
        let s = block_size >> (step + 1);
        if comptime!(s > 0) {
            if tid < s {
                let v1 = s_val[tid];
                let i1 = s_idx[tid];
                let v2 = s_val[tid + s];
                let i2 = s_idx[tid + s];
                if v2 > v1 || (v2 == v1 && i2 < i1) {
                    s_val[tid] = v2;
                    s_idx[tid] = i2;
                }
            }
            sync_cube();
        }
    }
    if tid == 0usize {
        out_idx[0usize] = s_idx[0usize];
    }
}

/// Swap two columns `c1` and `c2` of `A` (`m` rows, `ld`), plus `vn1`/`vn2`/`flags`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn swap_cols_and_norms_kernel<F: Float + CubeElement>(
    a: &mut Array<F>,
    vn1: &mut Array<F>,
    vn2: &mut Array<F>,
    flags: &mut Array<u32>,
    m_u32: u32,
    ld_u32: u32,
    c1_u32: u32,
    c2_u32: u32,
) {
    let m = m_u32 as usize;
    let ld = ld_u32 as usize;
    let c1 = c1_u32 as usize;
    let c2 = c2_u32 as usize;
    let base1 = c1 * ld;
    let base2 = c2 * ld;

    let mut r = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while r < m {
        let tmp = a[base1 + r];
        a[base1 + r] = a[base2 + r];
        a[base2 + r] = tmp;
        r += stride;
    }
    if ABSOLUTE_POS == 0usize {
        let t1 = vn1[c1];
        vn1[c1] = vn1[c2];
        vn1[c2] = t1;
        let t2 = vn2[c1];
        vn2[c1] = vn2[c2];
        vn2[c2] = t2;
        let tf = flags[c1];
        flags[c1] = flags[c2];
        flags[c2] = tf;
    }
}

/// Swap rows `r1` and `r2` across columns `0..ncols` of column-major `F` (`ldf`).
#[cube(launch_unchecked)]
fn swap_f_rows_kernel<F: Float + CubeElement>(
    f_mat: &mut Array<F>,
    ldf_u32: u32,
    ncols_u32: u32,
    r1_u32: u32,
    r2_u32: u32,
) {
    let ldf = ldf_u32 as usize;
    let ncols = ncols_u32 as usize;
    let r1 = r1_u32 as usize;
    let r2 = r2_u32 as usize;
    let mut c = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while c < ncols {
        let i1 = r1 + c * ldf;
        let i2 = r2 + c * ldf;
        let tmp = f_mat[i1];
        f_mat[i1] = f_mat[i2];
        f_mat[i2] = tmp;
        c += stride;
    }
}

/// Apply delayed panel update to pivot column `col = j0 + c` for rows `r in col..m`:
/// `A[r, col] -= sum_{p=0}^{c-1} A[r, j0 + p] * F[c, p]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn apply_delayed_col_update_kernel<F: Float + CubeElement>(
    a: &mut Array<F>,
    f_mat: &Array<F>,
    m_u32: u32,
    lda_u32: u32,
    ldf_u32: u32,
    j0_u32: u32,
    c_u32: u32,
) {
    let m = m_u32 as usize;
    let lda = lda_u32 as usize;
    let ldf = ldf_u32 as usize;
    let j0 = j0_u32 as usize;
    let c = c_u32 as usize;
    let col = j0 + c;
    let nrows = m - col;

    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < nrows {
        let r = col + idx;
        let mut acc = F::new(0.0);
        let mut p = 0usize;
        while p < c {
            acc += a[r + (j0 + p) * lda] * f_mat[c + p * ldf];
            p += 1usize;
        }
        a[r + col * lda] -= acc;
        idx += stride;
    }
}

/// Single-workgroup Householder reflector generator for `A[col..m, col]`:
/// - Writes `R[col, col] = beta` into `A[col, col]`.
/// - Writes essential reflector `v[1..]` into `A[col+1..m, col]`.
/// - Writes `tau[col]` into `tau[col]`.
/// - Writes full unit-diagonal reflector `[1.0, v[1..]]` into `aux_v[0..m-col]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn householder_col_kernel<F: Float + CubeElement>(
    a: &mut Array<F>,
    tau: &mut Array<F>,
    aux_v: &mut Array<F>,
    m_u32: u32,
    lda_u32: u32,
    col_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let m = m_u32 as usize;
    let lda = lda_u32 as usize;
    let col = col_u32 as usize;
    let col_base = col * lda;
    let len = m - col;

    let mut s_buf = SharedMemory::<F>::new(block_size);
    // s_sc[0] = v_scale
    let mut s_sc = SharedMemory::<F>::new(4usize);

    if len <= 1usize {
        if tid == 0usize {
            tau[col] = F::new(0.0);
            if len == 1usize {
                aux_v[0usize] = F::new(1.0);
            }
        }
        terminate!();
    }

    // Pass 1: find max_abs over A[col..m, col] for overflow/underflow-safe norm.
    let mut max_v = F::new(0.0);
    let mut idx = tid;
    while idx < len {
        max_v = F::max(max_v, F::abs(a[col_base + col + idx]));
        idx += block_size;
    }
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
    let scale = s_buf[0usize];
    if scale == F::new(0.0) {
        if tid == 0usize {
            tau[col] = F::new(0.0);
            aux_v[0usize] = F::new(1.0);
        }
        let mut i2 = tid + 1usize;
        while i2 < len {
            aux_v[i2] = F::new(0.0);
            i2 += block_size;
        }
        terminate!();
    }

    // Pass 2: scaled sum of squares of sub-diagonal entries A[col+1..m, col].
    let inv_scale = F::new(1.0) / scale;
    let mut sub_sq = F::new(0.0);
    let mut idx2 = tid + 1usize;
    while idx2 < len {
        let v = a[col_base + col + idx2] * inv_scale;
        sub_sq += v * v;
        idx2 += block_size;
    }
    let total_sub_sq = block_reduce_sum::<F>(sub_sq, block_size, use_plane, num_warps);

    if tid == 0usize {
        let alpha = a[col_base + col];
        if total_sub_sq == F::new(0.0) {
            tau[col] = F::new(0.0);
            s_sc[0usize] = F::new(0.0); // v_scale = 0
        } else {
            let alpha_s = alpha * inv_scale;
            let norm_s = F::sqrt(alpha_s * alpha_s + total_sub_sq);
            let beta = if alpha >= F::new(0.0) {
                -(scale * norm_s)
            } else {
                scale * norm_s
            };
            let tau_val = (beta - alpha) / beta;
            let v_scale = F::new(1.0) / (alpha - beta);
            a[col_base + col] = beta;
            tau[col] = tau_val;
            s_sc[0usize] = v_scale;
        }
        aux_v[0usize] = F::new(1.0);
    }
    sync_cube();

    let v_scale = s_sc[0usize];
    let mut idx3 = tid + 1usize;
    while idx3 < len {
        let v_i = if v_scale == F::new(0.0) {
            F::new(0.0)
        } else {
            a[col_base + col + idx3] * v_scale
        };
        a[col_base + col + idx3] = v_i;
        aux_v[idx3] = v_i;
        idx3 += block_size;
    }
}

/// Update pivot row `A[col, col+1..n]` from panel `(Y, F)` and perform Drmac–Bujanovic safe
/// column-norm downdate on `vn1[col+1..n]`. Sets `flags[j] = 1` and `any_flag[0] = 1` whenever
/// cancellation requires exact norm recomputation.
///
/// Uses 6 storage buffers (`a`, `f_mat`, `vn1`, `vn2`, `flags`, `any_flag`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn update_row_and_downdate_norms_kernel<F: Float + CubeElement>(
    a: &mut Array<F>,
    f_mat: &Array<F>,
    vn1: &mut Array<F>,
    vn2: &Array<F>,
    flags: &mut Array<u32>,
    any_flag: &mut Array<u32>,
    n_u32: u32,
    lda_u32: u32,
    ldf_u32: u32,
    j0_u32: u32,
    c_u32: u32,
    tol3z: F,
) {
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let ldf = ldf_u32 as usize;
    let j0 = j0_u32 as usize;
    let c = c_u32 as usize;
    let col = j0 + c;
    let n_trail = n - (col + 1usize);

    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < n_trail {
        let j = col + 1usize + idx;
        let f_row = j - j0;

        // A[col, j] -= sum_{p=0}^{c-1} A[col, j0 + p] * F[f_row, p] + 1.0 * F[f_row, c]
        let mut acc = f_mat[f_row + c * ldf];
        let mut p = 0usize;
        while p < c {
            acc += a[col + (j0 + p) * lda] * f_mat[f_row + p * ldf];
            p += 1usize;
        }
        let r_val = a[col + j * lda] - acc;
        a[col + j * lda] = r_val;

        // Drmac–Bujanovic safe norm downdate (exact LAPACK dlaqps formula).
        let old_vn1 = vn1[j];
        if old_vn1 != F::new(0.0) {
            let ratio = F::abs(r_val) / old_vn1;
            let mut temp = F::new(1.0) - ratio * ratio;
            if temp < F::new(0.0) {
                temp = F::new(0.0);
            }
            let ratio2 = old_vn1 / vn2[j];
            let temp2 = temp * (ratio2 * ratio2);
            if temp2 <= tol3z {
                flags[j] = 1u32;
                any_flag[0usize] = 1u32;
                vn1[j] = F::new(0.0);
            } else {
                vn1[j] = old_vn1 * F::sqrt(temp);
            }
        }
        idx += stride;
    }
}

/// Extract the diagonal entries `R[i, i]` (`0 <= i < k`) from a dense matrix.
#[cube(launch_unchecked)]
fn extract_diag_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    diag: &mut Array<F>,
    ld_u32: u32,
    k_u32: u32,
) {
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
    y: &Array<F>,
    jpvt: &Array<u32>,
    x: &mut Array<F>,
    n_u32: u32,
    rank_u32: u32,
) {
    let n = n_u32 as usize;
    let rank = rank_u32 as usize;
    let mut j = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while j < n {
        let dst = jpvt[j] as usize;
        x[dst] = if j < rank { y[j] } else { F::new(0.0) };
        j += stride;
    }
}

/// Scatter rows of column-major `Y` (`m x nrhs`, `ld_y`) into `X` (`n x nrhs`, `ld_x`):
/// `X[jpvt[j], c] = (j < rank) ? Y[j, c] : 0`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn unpermute_mat_rows_kernel<F: Float + CubeElement>(
    y: &Array<F>,
    jpvt: &Array<u32>,
    x: &mut Array<F>,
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
            F::new(0.0)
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

/// In-place blocked BLAS-3 Column-Pivoted Householder QR factorization $A P = Q R$
/// (matching LAPACK `dgeqp3` / `sgeqp3`).
///
/// Overwrites `a` (`m x n`) with upper-triangular $R$ and essential Householder reflectors
/// compatible with [`ormqr`] and [`ormqr_vec`], returning [`Geqp3Result`] (`tau`, `jpvt`).
pub fn geqp3<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut DenseMatrix<R, F>,
) -> Result<Geqp3Result<R, F>> {
    let m = a.nrows();
    let n = a.ncols();
    let k = m.min(n);
    let mut jpvt: Vec<usize> = (0..n).collect();
    if k == 0 {
        return Ok(Geqp3Result {
            tau: DeviceVec::zeros(client, 0),
            jpvt,
        });
    }

    let lda = a.ld();
    let tau = DeviceVec::<R, F>::zeros(client, k);
    let vn1 = DeviceVec::<R, F>::zeros(client, n);
    let vn2 = DeviceVec::<R, F>::zeros(client, n);
    let flags = client.create_from_slice(u32::as_bytes(&vec![0u32; n]));
    let any_flag = client.create_from_slice(u32::as_bytes(&[0u32]));
    let pvt_buf = client.create_from_slice(u32::as_bytes(&[0u32]));
    let aux_v = DeviceVec::<R, F>::zeros(client, m);
    let f_mat = DenseMatrix::<R, F>::zeros(client, n, GEQP3_NB);
    let panel_y_dot = DeviceVec::<R, F>::zeros(client, GEQP3_NB);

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
        col_norms_range_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(n as u32, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            a.as_array_arg(),
            vn1.as_array_arg(),
            vn2.as_array_arg(),
            ArrayArg::from_raw_parts(flags.clone(), n),
            m as u32,
            lda as u32,
            0u32,
            0u32,
            0u32,
            reduce_bs,
            use_plane,
            num_warps,
        );
    }

    let mut j0 = 0usize;
    while j0 < k {
        let jb = (k - j0).min(GEQP3_NB);
        let n_rem = n - j0;
        let ldf = f_mat.ld();

        // Clear any_flag before panel.
        let zero_u32 = client.create_from_slice(u32::as_bytes(&[0u32]));
        let _ = &zero_u32;
        let mut need_recompute = false;
        let mut kb = 0usize;

        for c in 0..jb {
            let col = j0 + c;

            // 1. Pivot selection: argmax_{j in col..n} vn1[j].
            unsafe {
                argmax_vn1_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    vn1.as_array_arg(),
                    ArrayArg::from_raw_parts(pvt_buf.clone(), 1),
                    col as u32,
                    n as u32,
                    reduce_bs,
                );
            }
            let pvt_bytes = client
                .read_one(pvt_buf.clone())
                .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
            let pvt = u32::from_bytes(&pvt_bytes)[0] as usize;

            // 2. Column swap (A, vn1, vn2, flags, jpvt, and rows of F[:, 0..c]).
            if pvt != col {
                jpvt.swap(col, pvt);
                let (cc_m, cd_m) = launch_config_1d(m);
                unsafe {
                    swap_cols_and_norms_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_m,
                        cd_m,
                        a.as_array_arg(),
                        vn1.as_array_arg(),
                        vn2.as_array_arg(),
                        ArrayArg::from_raw_parts(flags.clone(), n),
                        m as u32,
                        lda as u32,
                        col as u32,
                        pvt as u32,
                    );
                }
                if c > 0 {
                    let (cc_c, cd_c) = launch_config_1d(c);
                    unsafe {
                        swap_f_rows_kernel::launch_unchecked::<F, R>(
                            client,
                            cc_c,
                            cd_c,
                            f_mat.as_array_arg(),
                            ldf as u32,
                            c as u32,
                            c as u32,
                            (pvt - j0) as u32,
                        );
                    }
                }
            }

            // 3. Apply delayed panel updates to pivot column `col` (rows `col..m`).
            if c > 0 {
                let nrows = m - col;
                let (cc_r, cd_r) = launch_config_1d(nrows);
                unsafe {
                    apply_delayed_col_update_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_r,
                        cd_r,
                        a.as_array_arg(),
                        f_mat.as_array_arg(),
                        m as u32,
                        lda as u32,
                        ldf as u32,
                        j0 as u32,
                        c as u32,
                    );
                }
            }

            // 4. Compute Householder reflector for A[col..m, col].
            unsafe {
                householder_col_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    a.as_array_arg(),
                    tau.as_array_arg(),
                    aux_v.as_array_arg(),
                    m as u32,
                    lda as u32,
                    col as u32,
                    reduce_bs,
                    use_plane,
                    num_warps,
                );
            }

            kb = c + 1;
            let n_trail = n - (col + 1);
            if n_trail > 0 {
                // Read scalar tau[col] (tiny 4/8-byte read; avoids an extra scale kernel).
                let tau_bytes = client
                    .read_one(tau.handle().clone())
                    .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
                let tau_c = F::from_bytes(&tau_bytes)[col];

                let m_sub = m - col;
                let f_col_off = (c + 1) + c * ldf;

                // 5a. F[c+1..n_rem, c] = tau_c * A[col..m, col+1..n]^T * aux_v[0..m_sub]
                gemv_submatrix(
                    client,
                    Transpose::Trans,
                    m_sub,
                    n_trail,
                    tau_c,
                    a.raw_buf(),
                    col + (col + 1) * lda,
                    lda,
                    RawBuf::new(aux_v.handle(), aux_v.len()),
                    0,
                    F::new(0.0),
                    f_mat.raw_buf(),
                    f_col_off,
                );

                // 5b. Subtract previous panel contributions if c > 0:
                //     panel_y_dot[0..c] = A[col..m, j0..col]^T * aux_v[0..m_sub]
                //     F[c+1..n_rem, c] -= tau_c * F[c+1..n_rem, 0..c] * panel_y_dot[0..c]
                if c > 0 {
                    gemv_submatrix(
                        client,
                        Transpose::Trans,
                        m_sub,
                        c,
                        F::new(1.0),
                        a.raw_buf(),
                        col + j0 * lda,
                        lda,
                        RawBuf::new(aux_v.handle(), aux_v.len()),
                        0,
                        F::new(0.0),
                        RawBuf::new(panel_y_dot.handle(), panel_y_dot.len()),
                        0,
                    );
                    gemv_submatrix(
                        client,
                        Transpose::NoTrans,
                        n_trail,
                        c,
                        -tau_c,
                        f_mat.raw_buf(),
                        c + 1,
                        ldf,
                        RawBuf::new(panel_y_dot.handle(), panel_y_dot.len()),
                        0,
                        F::new(1.0),
                        f_mat.raw_buf(),
                        f_col_off,
                    );
                }

                // 5c. Update pivot row A[col, col+1..n] & safe norm downdate on vn1[col+1..n].
                let any_flag_step = client.create_from_slice(u32::as_bytes(&[0u32]));
                let (cc_t, cd_t) = launch_config_1d(n_trail);
                unsafe {
                    update_row_and_downdate_norms_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_t,
                        cd_t,
                        a.as_array_arg(),
                        f_mat.as_array_arg(),
                        vn1.as_array_arg(),
                        vn2.as_array_arg(),
                        ArrayArg::from_raw_parts(flags.clone(), n),
                        ArrayArg::from_raw_parts(any_flag_step.clone(), 1),
                        n as u32,
                        lda as u32,
                        ldf as u32,
                        j0 as u32,
                        c as u32,
                        tol3z,
                    );
                }

                // If any column suffered norm cancellation, terminate panel early so BLAS-3 GEMM
                // brings the trailing matrix up to date before exact norm recomputation.
                if c + 1 < jb {
                    let flg_bytes = client
                        .read_one(any_flag_step)
                        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
                    if u32::from_bytes(&flg_bytes)[0] != 0 {
                        need_recompute = true;
                        break;
                    }
                } else {
                    let flg_bytes = client
                        .read_one(any_flag_step)
                        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
                    if u32::from_bytes(&flg_bytes)[0] != 0 {
                        need_recompute = true;
                    }
                }
            }
        }

        // 6. BLAS-3 trailing update:
        //    A[j0+kb..m, j0+kb..n] -= A[j0+kb..m, j0..j0+kb] * F[kb..n_rem, 0..kb]^T
        let m_bot = m.saturating_sub(j0 + kb);
        let n_right = n.saturating_sub(j0 + kb);
        if m_bot > 0 && n_right > 0 {
            gemm_submatrix(
                client,
                Transpose::NoTrans,
                Transpose::Trans,
                m_bot,
                n_right,
                kb,
                F::new(-1.0),
                a.raw_buf(),
                (j0 + kb) + j0 * lda,
                lda,
                f_mat.raw_buf(),
                kb,
                ldf,
                F::new(1.0),
                a.raw_buf(),
                (j0 + kb) + (j0 + kb) * lda,
                lda,
            );
        }

        // 7. Recompute exact column norms for any flagged trailing columns.
        if need_recompute && n_right > 0 && m_bot > 0 {
            unsafe {
                col_norms_range_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(n_right as u32, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    a.as_array_arg(),
                    vn1.as_array_arg(),
                    vn2.as_array_arg(),
                    ArrayArg::from_raw_parts(flags.clone(), n),
                    m as u32,
                    lda as u32,
                    (j0 + kb) as u32,
                    (j0 + kb) as u32,
                    1u32,
                    reduce_bs,
                    use_plane,
                    num_warps,
                );
            }
        }
        let _ = (n_rem, &any_flag);
        j0 += kb;
    }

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

/// Rank-revealing column-pivoted QR least-squares solver for $\min_x \|A x - b\|_2$
/// (handles full-rank, rank-deficient, square, overdetermined, and underdetermined matrices).
///
/// Computes $A P = Q R$ via [`geqp3`], determines effective numerical `rank` using
/// `|R[i, i]| > rcond * |R[0, 0]|`, solves $R_{11} y_1 = (Q^T b)_{1..r}$, sets free variables
/// $y_{r+1..n} = 0$ (basic least-squares solution), and unpermutes $x = P y$.
pub fn qr_pivoted_solve<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    b: &DeviceVec<R, F>,
    rcond: Option<f64>,
) -> Result<QrPivotedSolveResult<R, F>> {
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
    let diag_dev = DeviceVec::<R, F>::uninit(client, k);
    let (cc_k, cd_k) = launch_config_1d(k);
    unsafe {
        extract_diag_kernel::launch_unchecked::<F, R>(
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
    trsv_submatrix::<R, F>(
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
    let x = DeviceVec::<R, F>::uninit(client, n);
    let (cc_n, cd_n) = launch_config_1d(n);
    unsafe {
        unpermute_vec_kernel::launch_unchecked::<F, R>(
            client,
            cc_n,
            cd_n,
            rhs.as_array_arg(),
            ArrayArg::from_raw_parts(jpvt_handle, n),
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

/// Multi-RHS rank-revealing column-pivoted QR least-squares solver for $\min_X \|A X - B\|_F$.
pub fn qr_pivoted_solve_mat<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    b: &DenseMatrix<R, F>,
    rcond: Option<f64>,
) -> Result<QrPivotedSolveMatResult<R, F>> {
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

    let diag_dev = DeviceVec::<R, F>::uninit(client, k);
    let (cc_k, cd_k) = launch_config_1d(k);
    unsafe {
        extract_diag_kernel::launch_unchecked::<F, R>(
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
    let x = DenseMatrix::<R, F>::uninit(client, n, nrhs);
    let (cc, cd) = launch_config_1d(n * nrhs);
    unsafe {
        unpermute_mat_rows_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            rhs.as_array_arg(),
            ArrayArg::from_raw_parts(jpvt_handle, n),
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
