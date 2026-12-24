//! Large-scale sparse low-rank Lyapunov and Sylvester equation solvers.
//!
//! For large sparse dynamical systems (discretized PDEs, circuit/thermal networks, structural
//! mechanics, and large-scale control systems where `n ≫ 1`), the dense `n × n` solution `X`
//! of a Lyapunov or Sylvester equation cannot be stored explicitly, yet its singular values
//! typically decay exponentially whenever the right-hand side has low rank `p ≪ n`. This
//! module computes compressed low-rank factors directly on GPU:
//! - [`lyap_low_rank_eksm`]: Simoncini's (2007) Extended Krylov Subspace Method (EKSM) for
//!   `A X + X Aᵀ + B Bᵀ = 0` (`X ≈ Z Zᵀ`), alternating GPU [`csr_spmm`] and a single GPU
//!   [`SparseCholesky`] (for SPD `-A`) or [`SparseLu`] factorization.
//! - [`lyap_low_rank_adi`]: Residual-based Low-Rank Cholesky-Factor ADI (LRCF-ADI) for
//!   `A X + X Aᵀ + B Bᵀ = 0` with automatic Wachspress elliptic shift generation, symbolic
//!   analysis reuse across shifts, exact `O(p² n)` GPU residual monitoring, and QR+SVD
//!   column compression.
//! - [`sylvester_low_rank_eksm`]: Coupled Extended Krylov Subspace Method for large-scale
//!   sparse Sylvester equations `A X + X B + E Fᵀ = 0` (`X ≈ Z_A Y Z_Bᵀ`).
//!
//! ## Typical Applications
//! Balanced truncation and Hankel-norm model order reduction (computing low-rank
//! controllability and observability Gramians), large-scale LQR / Newton–Kleinman Riccati
//! iterations, stochastic PDE covariance estimation, and discretized multi-dimensional
//! separable PDEs (via sparse Sylvester equations).
//!
//! All GPU kernels are 100% portable across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.
//!
//! ## References
//! - V. Simoncini (2007), *A New Iterative Method for Solving Large-Scale Lyapunov Matrix
//!   Equations*, SIAM Journal on Scientific Computing 29(3), 1268–1288.
//! - T. Penzl (2000), *A Cyclic Low-Rank Smith Method for Large Sparse Lyapunov Equations*,
//!   SIAM Journal on Scientific Computing 21(4), 1401–1418.
//! - J.-R. Li & J. White (2002), *Low Rank Solution of Lyapunov Equations*, SIAM Journal on
//!   Matrix Analysis and Applications 24(1), 260–280.
//! - P. Benner, P. Kürschner & J. Saak (2014), *Self-Generating and Efficient Shift
//!   Parameters in ADI Methods for Large Lyapunov and Sylvester Equations*, Electronic
//!   Transactions on Numerical Analysis 43, 142–162.
//! - V. Simoncini (2016), *Computational Methods for Linear Matrix Equations*, SIAM Review
//!   58(3), 377–441.

use core::mem::size_of;

use cubecl::prelude::*;

use crate::blas1::{block_reduce_sum, plane_reduce_params};
use crate::blas3::gemm;
use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::mat_eq::{solve_dense_lyap_host_f64, solve_dense_sylvester_host_f64};
use crate::ordering::Ordering;
use crate::sparse_cholesky::SparseCholesky;
use crate::sparse_lu::SparseLu;
use crate::spectral_common::{
    cpu_small_svd, cpu_sym_eigen, dense_to_f64_col_major, f64_col_major_to_dense,
    thin_qr_orthonormalize_host_r,
};
use crate::spmm::csr_spmm;
use crate::types::{CsrMatrix, DeviceVec, WORKGROUP_SIZE, launch_config_1d};

// ============================================================================
// Public Configuration & Result Types
// ============================================================================

/// Configuration for the Extended Krylov Subspace Method ([`lyap_low_rank_eksm`] and
/// [`sylvester_low_rank_eksm`]).
///
/// Controls stopping tolerance, Krylov subspace expansion budget, low-rank compression,
/// and sparse direct solver selection (Cholesky for symmetric negative-definite PDE/control
/// operators vs. general sparse LU). Commonly tuned for balanced truncation model order
/// reduction and large-scale Gramian computation.
#[derive(Debug, Clone)]
pub struct EksmConfig {
    /// Relative Frobenius residual tolerance `‖R(X)‖_F / ‖B Bᵀ‖_F` (or `‖E Fᵀ‖_F` for
    /// Sylvester). When `<= 0.0`, defaults to `1e-10` (`f64`) or `1e-4` (`f32`).
    pub tol: f64,
    /// Maximum number of extended Krylov expansion iterations. Default: `40`.
    pub max_iters: usize,
    /// Relative truncation tolerance for compressing the low-rank solution factor via
    /// eigendecomposition (Lyapunov) or SVD (Sylvester). When `<= 0.0`, uses `tol`.
    pub trunc_tol: f64,
    /// Optional hard cap on the returned low-rank factor column count (`0` = unlimited).
    pub max_rank: usize,
    /// Set `true` when `-A` (and `-B` for [`sylvester_low_rank_eksm`]) is symmetric positive
    /// definite, enabling GPU [`SparseCholesky`] instead of [`SparseLu`] for faster
    /// factorization and triangular solves. Default: `false`.
    pub symmetric_negative_definite: bool,
    /// Fill-reducing ordering for the sparse direct factorization. Default: [`Ordering::Amd`].
    pub ordering: Ordering,
}

impl Default for EksmConfig {
    fn default() -> Self {
        Self {
            tol: 0.0,
            max_iters: 40,
            trunc_tol: 0.0,
            max_rank: 0,
            symmetric_negative_definite: false,
            ordering: Ordering::Amd,
        }
    }
}

/// Configuration for Low-Rank Cholesky-Factor ADI ([`lyap_low_rank_adi`]).
///
/// Controls convergence tolerance, shift selection (automatic Wachspress elliptic shifts or
/// user-provided real negative shifts), low-rank QR+SVD compression, and sparse direct
/// factorization options. Well suited to large-scale control Gramians and discretized
/// parabolic/elliptic PDE Lyapunov equations.
#[derive(Debug, Clone)]
pub struct LowRankAdiConfig {
    /// Relative Frobenius residual tolerance `‖W_kᵀ W_k‖_F / ‖Bᵀ B‖_F`.
    /// When `<= 0.0`, defaults to `1e-10` (`f64`) or `1e-4` (`f32`).
    pub tol: f64,
    /// Maximum number of ADI iterations. Default: `60`.
    pub max_iters: usize,
    /// Optional user-supplied real strictly negative ADI shifts (`p_j < 0`). When empty,
    /// optimal Wachspress elliptic shifts are generated automatically from estimated spectral
    /// bounds of `-A`.
    pub shifts: Vec<f64>,
    /// Number of automatic Wachspress shifts to generate when `shifts` is empty (clamped to
    /// at least `4` internally). Default: `12`.
    pub num_auto_shifts: usize,
    /// Relative singular-value truncation tolerance for final QR+SVD column compression.
    /// When `<= 0.0`, uses `tol`.
    pub trunc_tol: f64,
    /// Optional hard cap on the returned low-rank factor column count (`0` = unlimited).
    pub max_rank: usize,
    /// Set `true` when `-A` is symmetric positive definite, enabling GPU [`SparseCholesky`]
    /// on `(-A) + (-p_j) I` with symbolic analysis reuse across all shifts. Default: `false`.
    pub symmetric_negative_definite: bool,
    /// Fill-reducing ordering for the sparse direct factorization. Default: [`Ordering::Amd`].
    pub ordering: Ordering,
}

impl Default for LowRankAdiConfig {
    fn default() -> Self {
        Self {
            tol: 0.0,
            max_iters: 60,
            shifts: Vec::new(),
            num_auto_shifts: 12,
            trunc_tol: 0.0,
            max_rank: 0,
            symmetric_negative_definite: false,
            ordering: Ordering::Amd,
        }
    }
}

/// Low-rank solution returned by [`lyap_low_rank_eksm`] and [`lyap_low_rank_adi`].
///
/// Stores the compressed Cholesky-like factor `Z` approximating `X ≈ Z Zᵀ` for use in
/// balanced truncation, Hankel singular-value analysis, and low-rank Riccati/Kalman updates.
pub struct LowRankLyapResult<R: Runtime, F: Float> {
    /// Low-rank Cholesky factor `Z ∈ ℝ^(n × r)` such that `X ≈ Z Zᵀ`.
    pub z: DenseMatrix<R, F>,
    /// Final relative Lyapunov residual norm `‖A Z Zᵀ + Z Zᵀ Aᵀ + B Bᵀ‖_F / ‖B Bᵀ‖_F`.
    pub residual_norm: f64,
    /// Number of outer EKSM or ADI iterations performed.
    pub iterations: usize,
    /// Numerical rank `r` (number of columns of `z`).
    pub rank: usize,
    /// `true` if the solver reached `tol`.
    pub converged: bool,
}

/// Low-rank solution returned by [`sylvester_low_rank_eksm`].
///
/// Stores the SVD-compressed factored representation `X ≈ Z_A Y Z_Bᵀ` for large-scale sparse
/// Sylvester equations arising in separable PDEs and multi-physics model order reduction.
pub struct LowRankSylvesterResult<R: Runtime, F: Float> {
    /// Left low-rank factor `Z_A ∈ ℝ^(n_A × r)` with orthonormal columns.
    pub z_a: DenseMatrix<R, F>,
    /// Diagonal core coupling matrix `Y ∈ ℝ^(r × r)` holding the retained singular values.
    pub y: DenseMatrix<R, F>,
    /// Right low-rank factor `Z_B ∈ ℝ^(n_B × r)` with orthonormal columns, such that
    /// `X ≈ Z_A Y Z_Bᵀ`.
    pub z_b: DenseMatrix<R, F>,
    /// Final relative Sylvester residual norm `‖A X + X B + E Fᵀ‖_F / ‖E Fᵀ‖_F`.
    pub residual_norm: f64,
    /// Number of outer EKSM iterations performed.
    pub iterations: usize,
    /// Numerical rank `r` (shared dimension of `z_a`, `y`, and `z_b`).
    pub rank: usize,
    /// `true` if the solver reached `tol`.
    pub converged: bool,
}

// ============================================================================
// Portable GPU Helper Kernels
// ============================================================================

/// Scale CSR values into a newly allocated values buffer: `dst[i] = alpha * src[i]`.
#[cube(launch_unchecked)]
fn csr_scale_vals_kernel<F: Float + CubeElement>(
    src: &Array<F>,
    dst: &mut Array<F>,
    alpha: F,
    nnz_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nnz = nnz_u32 as usize;
    while idx < nnz {
        dst[idx] = alpha * src[idx];
        idx += stride;
    }
}

/// Form `dst_vals = scale * src_vals + shift * I` on a CSR matrix whose diagonal entries exist.
#[cube(launch_unchecked)]
fn csr_scale_add_diag_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    src_vals: &Array<F>,
    dst_vals: &mut Array<F>,
    scale: F,
    shift: F,
    n_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while row < n {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let row_i32 = row as i32;
        let mut idx = start;
        while idx < end {
            let mut v = scale * src_vals[idx];
            if col_ind[idx] == row_i32 {
                v += shift;
            }
            dst_vals[idx] = v;
            idx += 1;
        }
        row += stride;
    }
}

/// Copy `ncols` columns from `src` (`nrows x ncols`, tightly packed) into columns
/// `[col_offset .. col_offset + ncols)` of `dst` (`nrows x dst_ncols`, tightly packed), scaled by
/// `alpha`.
#[cube(launch_unchecked)]
fn copy_cols_into_kernel<F: Float + CubeElement>(
    src: &Array<F>,
    dst: &mut Array<F>,
    alpha: F,
    nrows_u32: u32,
    ncols_u32: u32,
    col_offset_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = nrows_u32 as usize;
    let total = m * (ncols_u32 as usize);
    let offset = (col_offset_u32 as usize) * m;
    while idx < total {
        dst[offset + idx] = alpha * src[idx];
        idx += stride;
    }
}

/// Extract columns `[col_start .. col_start + ncols)` from `src` (`nrows x src_ncols`) into `dst`
/// (`nrows x ncols`).
#[cube(launch_unchecked)]
fn slice_cols_kernel<F: Float + CubeElement>(
    src: &Array<F>,
    dst: &mut Array<F>,
    nrows_u32: u32,
    ncols_u32: u32,
    col_start_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = nrows_u32 as usize;
    let total = m * (ncols_u32 as usize);
    let offset = (col_start_u32 as usize) * m;
    while idx < total {
        dst[idx] = src[offset + idx];
        idx += stride;
    }
}

/// Elementwise `y = alpha * x + beta * y`.
#[cube(launch_unchecked)]
fn lyap_axpby_kernel<F: Float + CubeElement>(
    x: &Array<F>,
    y: &mut Array<F>,
    alpha: F,
    beta: F,
    total_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = total_u32 as usize;
    while idx < total {
        y[idx] = alpha * x[idx] + beta * y[idx];
        idx += stride;
    }
}

/// Partial sum of squares for Frobenius norm `||A||_F^2`.
#[cube(launch_unchecked)]
fn lyap_fro_sq_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    partials: &mut Array<F>,
    total_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut acc = F::new(0.0);
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = total_u32 as usize;
    while idx < total {
        let v = a[idx];
        acc += v * v;
        idx += stride;
    }
    let reduced = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if UNIT_POS == 0 {
        partials[CUBE_POS] = reduced;
    }
}

#[inline]
fn f_from<F: Float + CubeElement + num_traits::Float>(v: f64) -> F {
    <F as num_traits::NumCast>::from(v).unwrap_or_else(|| F::new(0.0))
}

fn dense_fro_norm_gpu<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
) -> Result<f64> {
    let total = a.nrows() * a.ncols();
    if total == 0 {
        return Ok(0.0);
    }
    let (use_plane, num_warps) = plane_reduce_params(client);
    let num_blocks = total.div_ceil(WORKGROUP_SIZE as usize).clamp(1, 1024);
    let partials = DeviceVec::<R, F>::zeros(client, num_blocks);
    unsafe {
        lyap_fro_sq_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(num_blocks as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            a.as_array_arg(),
            partials.as_array_arg(),
            total as u32,
            WORKGROUP_SIZE as usize,
            use_plane,
            num_warps,
        );
    }
    let host = partials.to_vec(client)?;
    let sum_sq: f64 = host
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .sum();
    Ok(sum_sq.max(0.0).sqrt())
}

fn dense_axpby_gpu<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    alpha: F,
    x: &DenseMatrix<R, F>,
    beta: F,
    y: &mut DenseMatrix<R, F>,
) {
    let total = y.nrows() * y.ncols();
    if total == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        lyap_axpby_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            x.as_array_arg(),
            y.as_array_arg(),
            alpha,
            beta,
            total as u32,
        );
    }
}

fn copy_cols_into_gpu<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &DenseMatrix<R, F>,
    dst: &mut DenseMatrix<R, F>,
    alpha: F,
    col_offset: usize,
) {
    let m = src.nrows();
    let k = src.ncols();
    if m == 0 || k == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(m * k);
    unsafe {
        copy_cols_into_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            src.as_array_arg(),
            dst.as_array_arg(),
            alpha,
            m as u32,
            k as u32,
            col_offset as u32,
        );
    }
}

fn slice_cols_gpu<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &DenseMatrix<R, F>,
    col_start: usize,
    ncols: usize,
) -> DenseMatrix<R, F> {
    let m = src.nrows();
    let out = DenseMatrix::<R, F>::zeros(client, m, ncols);
    if m == 0 || ncols == 0 {
        return out;
    }
    let (cc, cd) = launch_config_1d(m * ncols);
    unsafe {
        slice_cols_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            src.as_array_arg(),
            out.as_array_arg(),
            m as u32,
            ncols as u32,
            col_start as u32,
        );
    }
    out
}

/// Concatenate `[a, b]` horizontally on GPU (`nrows x (a.ncols() + b.ncols())`).
fn hstack_gpu<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    b: &DenseMatrix<R, F>,
) -> DenseMatrix<R, F> {
    let m = a.nrows();
    let na = a.ncols();
    let nb = b.ncols();
    let mut out = DenseMatrix::<R, F>::zeros(client, m, na + nb);
    copy_cols_into_gpu(client, a, &mut out, F::new(1.0), 0);
    copy_cols_into_gpu(client, b, &mut out, F::new(1.0), na);
    out
}

/// Scale a CSR matrix's values on GPU, reusing the exact sparsity pattern (`pattern_id`).
fn csr_scale_gpu<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    alpha: F,
) -> CsrMatrix<R, F> {
    let nnz = a.nnz();
    let new_vals = client.empty(nnz.max(1) * size_of::<F>());
    if nnz > 0 {
        let (cc, cd) = launch_config_1d(nnz);
        unsafe {
            let dst_arg: ArrayArg<R> = ArrayArg::from_raw_parts(new_vals.clone(), nnz);
            csr_scale_vals_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                a.values_arg(),
                dst_arg,
                alpha,
                nnz as u32,
            );
        }
    }
    CsrMatrix::from_raw_parts_with_meta(
        a.nrows(),
        a.ncols(),
        nnz,
        a.pattern_id(),
        a.is_sorted(),
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        new_vals,
    )
}

/// Ensure every diagonal entry `(i, i)` is explicitly present in a square CSR matrix (so that
/// subsequent shifted matrices `scale * A + shift * I` can be generated purely on GPU with
/// identical `pattern_id` and symbolic-analysis reuse).
fn csr_ensure_explicit_diagonal<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
) -> Result<CsrMatrix<R, F>> {
    let n = a.nrows();
    let (row_ptr, col_ind) = a.pattern_to_host(client)?;
    let mut all_present = true;
    for i in 0..n {
        let start = row_ptr[i] as usize;
        let end = row_ptr[i + 1] as usize;
        let row_i = i as i32;
        if !col_ind[start..end].contains(&row_i) {
            all_present = false;
            break;
        }
    }
    if all_present {
        return Ok(csr_scale_gpu(client, a, F::new(1.0)));
    }

    let (_, _, vals) = a.to_host(client)?;
    let mut new_rp = Vec::with_capacity(n + 1);
    let mut new_ci = Vec::with_capacity(a.nnz() + n);
    let mut new_vals = Vec::with_capacity(a.nnz() + n);
    new_rp.push(0i32);
    for i in 0..n {
        let start = row_ptr[i] as usize;
        let end = row_ptr[i + 1] as usize;
        let row_i = i as i32;
        let mut inserted = false;
        for k in start..end {
            let c = col_ind[k];
            if !inserted && c > row_i {
                new_ci.push(row_i);
                new_vals.push(F::new(0.0));
                inserted = true;
            }
            if c == row_i {
                inserted = true;
            }
            new_ci.push(c);
            new_vals.push(vals[k]);
        }
        if !inserted {
            new_ci.push(row_i);
            new_vals.push(F::new(0.0));
        }
        new_rp.push(new_ci.len() as i32);
    }
    CsrMatrix::from_host(client, n, n, &new_rp, &new_ci, &new_vals)
}

/// Produce `scale * base + shift * I` on GPU, preserving `base`'s exact `pattern_id`.
/// Requires `base` to have all diagonal entries explicitly stored.
fn csr_scale_add_diag_gpu<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    base: &CsrMatrix<R, F>,
    scale: F,
    shift: F,
) -> CsrMatrix<R, F> {
    let n = base.nrows();
    let nnz = base.nnz();
    let new_vals = client.empty(nnz.max(1) * size_of::<F>());
    if n > 0 && nnz > 0 {
        let (cc, cd) = launch_config_1d(n);
        unsafe {
            let dst_arg: ArrayArg<R> = ArrayArg::from_raw_parts(new_vals.clone(), nnz);
            csr_scale_add_diag_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                base.row_ptr_arg(),
                base.col_ind_arg(),
                base.values_arg(),
                dst_arg,
                scale,
                shift,
                n as u32,
            );
        }
    }
    CsrMatrix::from_raw_parts_with_meta(
        n,
        n,
        nnz,
        base.pattern_id(),
        base.is_sorted(),
        base.row_ptr_handle().clone(),
        base.col_ind_handle().clone(),
        new_vals,
    )
}

/// Compute `||B B^T||_F = ||B^T B||_F` on GPU without forming the `n x n` matrix `B B^T`.
fn low_rank_sym_fro_norm<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    b: &DenseMatrix<R, F>,
) -> Result<f64> {
    let p = b.ncols();
    if p == 0 || b.nrows() == 0 {
        return Ok(0.0);
    }
    let mut gram = DenseMatrix::<R, F>::zeros(client, p, p);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        b,
        b,
        F::new(0.0),
        &mut gram,
    )?;
    dense_fro_norm_gpu(client, &gram)
}

/// Compute `||E F^T||_F = sqrt(tr((E^T E)(F^T F)))` on GPU without forming `E F^T`.
fn low_rank_rect_fro_norm<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    e: &DenseMatrix<R, F>,
    f: &DenseMatrix<R, F>,
) -> Result<f64> {
    let p = e.ncols();
    if p == 0 || e.nrows() == 0 || f.nrows() == 0 {
        return Ok(0.0);
    }
    let mut ge = DenseMatrix::<R, F>::zeros(client, p, p);
    let mut gf = DenseMatrix::<R, F>::zeros(client, p, p);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        e,
        e,
        F::new(0.0),
        &mut ge,
    )?;
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        f,
        f,
        F::new(0.0),
        &mut gf,
    )?;
    let ge_h = dense_to_f64_col_major(client, &ge)?;
    let gf_h = dense_to_f64_col_major(client, &gf)?;
    let mut tr = 0.0_f64;
    for i in 0..p {
        for j in 0..p {
            tr += ge_h[i + j * p] * gf_h[j + i * p];
        }
    }
    Ok(tr.max(0.0).sqrt())
}

// ============================================================================
// Orthogonalization & Basis Compression Helpers
// ============================================================================

/// Orthonormalize `w` (`n x k`) against existing orthonormal `v_prev` (`n x d`, optional) via
/// double Classical Gram–Schmidt (CGS2) on GPU, then thin-QR orthonormalize `w` and drop any
/// near-zero columns (`sigma_j <= drop_tol * max_sigma`).
///
/// Returns `(q_new, kept_cols)` where `q_new` has orthonormal columns (`n x kept_cols`), strictly
/// orthogonal to `v_prev`.
fn ortho_block_against_basis<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    v_prev: Option<&DenseMatrix<R, F>>,
    w_in: &DenseMatrix<R, F>,
    drop_tol: f64,
) -> Result<(DenseMatrix<R, F>, usize)> {
    let n = w_in.nrows();
    let k = w_in.ncols();
    if n == 0 || k == 0 {
        return Ok((DenseMatrix::zeros(client, n, 0), 0));
    }
    let one = F::new(1.0);
    let zero = F::new(0.0);
    let mut w = w_in.clone_device(client);

    // Double Classical Gram-Schmidt (CGS2) against V_prev on GPU.
    if let Some(vp) = v_prev {
        let d = vp.ncols();
        if d > 0 {
            let mut h = DenseMatrix::<R, F>::zeros(client, d, k);
            for _ in 0..2 {
                gemm(
                    client,
                    Transpose::Trans,
                    Transpose::NoTrans,
                    one,
                    vp,
                    &w,
                    zero,
                    &mut h,
                )?;
                gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    F::new(-1.0),
                    vp,
                    &h,
                    one,
                    &mut w,
                )?;
            }
        }
    }

    let w_norm = dense_fro_norm_gpu(client, &w)?;
    if w_norm <= drop_tol {
        return Ok((DenseMatrix::zeros(client, n, 0), 0));
    }

    // Thin QR of w (`n x k`) on GPU + SVD of small `k x k` R on host for exact rank revealing.
    let (q_qr, r_opt) = thin_qr_orthonormalize_host_r(client, &mut w, true, true)?;
    let r_h = r_opt.expect("want_r=true returns R");
    let (s_vals, u_r, _vt_r) = cpu_small_svd(k, &r_h);
    let s_max = s_vals.first().copied().unwrap_or(0.0);
    if s_max <= drop_tol {
        return Ok((DenseMatrix::zeros(client, n, 0), 0));
    }
    let kept = s_vals
        .iter()
        .take_while(|&&sv| sv > drop_tol.max(1e-13 * s_max))
        .count();
    if kept == 0 {
        return Ok((DenseMatrix::zeros(client, n, 0), 0));
    }

    // Q_new = Q_qr * U_r[:, 0..kept] (preserves exact orthonormality and drops null directions).
    let mut u_keep = vec![0.0_f64; k * kept];
    for c in 0..kept {
        for r in 0..k {
            u_keep[r + c * k] = u_r[r + c * k];
        }
    }
    let u_dev = f64_col_major_to_dense::<R, F>(client, k, kept, &u_keep)?;
    let mut q_new = DenseMatrix::<R, F>::zeros(client, n, kept);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        one,
        &q_qr,
        &u_dev,
        zero,
        &mut q_new,
    )?;

    // One final re-orthogonalization pass against V_prev if needed to guarantee machine ortho.
    if let Some(vp) = v_prev {
        let d = vp.ncols();
        if d > 0 {
            let mut h = DenseMatrix::<R, F>::zeros(client, d, kept);
            gemm(
                client,
                Transpose::Trans,
                Transpose::NoTrans,
                one,
                vp,
                &q_new,
                zero,
                &mut h,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(-1.0),
                vp,
                &h,
                one,
                &mut q_new,
            )?;
            let (q_final, _) = thin_qr_orthonormalize_host_r(client, &mut q_new, false, true)?;
            q_new = q_final;
        }
    }

    Ok((q_new, kept))
}

/// Compress a low-rank matrix `Z_raw` (`n x c`) via GPU thin QR + host small SVD truncation.
fn compress_low_rank_factor<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    z_raw: &DenseMatrix<R, F>,
    trunc_tol: f64,
    max_rank: usize,
) -> Result<(DenseMatrix<R, F>, usize)> {
    let n = z_raw.nrows();
    let c = z_raw.ncols();
    if n == 0 || c == 0 {
        return Ok((DenseMatrix::zeros(client, n, 0), 0));
    }
    if c > n {
        // Rare case for very small `n`: form `X = Z_raw * Z_raw^T` (`n x n`) and eigendecompose.
        let mut gram = DenseMatrix::<R, F>::zeros(client, n, n);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::Trans,
            F::new(1.0),
            z_raw,
            z_raw,
            F::new(0.0),
            &mut gram,
        )?;
        let gram_h = dense_to_f64_col_major(client, &gram)?;
        let (eigvals, eigvecs) = cpu_sym_eigen(n, &gram_h);
        let lam_max = eigvals.last().copied().unwrap_or(0.0).max(0.0);
        if lam_max <= 0.0 {
            return Ok((DenseMatrix::zeros(client, n, 0), 0));
        }
        let cutoff = (trunc_tol * trunc_tol).max(1e-30) * lam_max;
        let mut kept: Vec<usize> = (0..n).rev().filter(|&i| eigvals[i] > cutoff).collect();
        if kept.is_empty() {
            kept.push(n - 1);
        }
        if max_rank > 0 && kept.len() > max_rank {
            kept.truncate(max_rank);
        }
        let rank = kept.len();
        let mut z_h = vec![0.0_f64; n * rank];
        for (col, &idx) in kept.iter().enumerate() {
            let s = eigvals[idx].sqrt();
            for row in 0..n {
                z_h[row + col * n] = eigvecs[row + idx * n] * s;
            }
        }
        return Ok((f64_col_major_to_dense::<R, F>(client, n, rank, &z_h)?, rank));
    }
    let mut z_work = z_raw.clone_device(client);
    let (q, r_opt) = thin_qr_orthonormalize_host_r(client, &mut z_work, true, true)?;
    let r_h = r_opt.expect("want_r=true returns R");
    let (s_vals, u_r, _vt_r) = cpu_small_svd(c, &r_h);
    let s_max = s_vals.first().copied().unwrap_or(0.0);
    if s_max <= 0.0 {
        return Ok((DenseMatrix::zeros(client, n, 0), 0));
    }

    let mut rank = s_vals
        .iter()
        .take_while(|&&sv| sv > trunc_tol * s_max)
        .count()
        .max(1);
    if max_rank > 0 {
        rank = rank.min(max_rank);
    }

    let mut us = vec![0.0_f64; c * rank];
    for col in 0..rank {
        let sv = s_vals[col];
        for row in 0..c {
            us[row + col * c] = u_r[row + col * c] * sv;
        }
    }
    let us_dev = f64_col_major_to_dense::<R, F>(client, c, rank, &us)?;
    let mut z = DenseMatrix::<R, F>::zeros(client, n, rank);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        &q,
        &us_dev,
        F::new(0.0),
        &mut z,
    )?;
    Ok((z, rank))
}

// ============================================================================
// Sparse Direct Solver Wrapper (Cholesky for SPD -A, LU for general A)
// ============================================================================

enum SparseLinearSolver<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    NegCholesky(Box<SparseCholesky<R, F>>),
    Lu(Box<SparseLu<R, F>>),
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> SparseLinearSolver<R, F> {
    fn factorize(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        symmetric_neg_def: bool,
        ordering: Ordering,
    ) -> Result<Self> {
        if symmetric_neg_def {
            let neg_a = csr_scale_gpu(client, a, F::new(-1.0));
            let mut chol = SparseCholesky::analyze_csr(client, &neg_a, ordering)?;
            chol.factorize(client, &neg_a)?;
            Ok(Self::NegCholesky(Box::new(chol)))
        } else {
            let mut lu = SparseLu::analyze_csr(client, a, ordering)?;
            lu.factorize(client, a)?;
            Ok(Self::Lu(Box::new(lu)))
        }
    }

    /// Solve `op(A) * X = B` on GPU.
    fn solve_mat_op(
        &mut self,
        client: &ComputeClient<R>,
        trans: Transpose,
        b: &DenseMatrix<R, F>,
        x: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        match self {
            Self::NegCholesky(chol) => {
                // (-A) is symmetric so (-A)^T = -A; solve (-A) * X = -B => A * X = B.
                let mut neg_b = b.clone_device(client);
                dense_axpby_gpu(client, F::new(0.0), b, F::new(-1.0), &mut neg_b);
                chol.solve_mat(client, &neg_b, x)
            }
            Self::Lu(lu) => lu.solve_mat_op(client, trans, b, x),
        }
    }
}

// ============================================================================
// Wachspress Optimal Real ADI Shift Generator
// ============================================================================

/// Complete elliptic integral of the first kind `K(k)` via Arithmetic–Geometric Mean (AGM).
fn elliptic_k(k_prime: f64) -> f64 {
    let mut a = 1.0_f64;
    let mut b = k_prime.clamp(1e-15, 1.0);
    for _ in 0..40 {
        let a_next = 0.5 * (a + b);
        let b_next = (a * b).sqrt();
        if (a_next - b_next).abs() <= 1e-15 * a_next {
            return core::f64::consts::FRAC_PI_2 / a_next;
        }
        a = a_next;
        b = b_next;
    }
    core::f64::consts::FRAC_PI_2 / a
}

/// Jacobi elliptic function `dn(u, k)` via descending Landen / AGM transformation.
fn jacobi_dn(u: f64, k_prime: f64) -> f64 {
    let kp = k_prime.clamp(1e-15, 1.0);
    if kp >= 1.0 - 1e-15 {
        return 1.0;
    }
    let mut a_seq = Vec::with_capacity(24);
    let mut c_seq = Vec::with_capacity(24);
    let mut a = 1.0_f64;
    let mut b = kp;
    let mut c = (1.0 - kp * kp).max(0.0).sqrt();
    a_seq.push(a);
    c_seq.push(c);
    for _ in 0..24 {
        let a_next = 0.5 * (a + b);
        let b_next = (a * b).sqrt();
        let c_next = 0.5 * (a - b);
        a = a_next;
        b = b_next;
        c = c_next;
        a_seq.push(a);
        c_seq.push(c);
        if c <= 1e-15 * a {
            break;
        }
    }
    let n = a_seq.len() - 1;
    let mut phi = (1u64 << n) as f64 * a_seq[n] * u;
    for i in (1..=n).rev() {
        let ratio = (c_seq[i] / a_seq[i] * phi.sin()).clamp(-1.0, 1.0);
        phi = 0.5 * (phi + ratio.asin());
    }
    let k2 = (1.0 - kp * kp).max(0.0);
    (1.0 - k2 * phi.sin().powi(2)).max(0.0).sqrt()
}

/// Generate `num_shifts` optimal real Wachspress ADI shifts in `[-b, -a]` for a Hurwitz matrix `A`
/// whose spectrum lies in `[-b, -a]` (`0 < a <= b`).
fn generate_wachspress_shifts(a_min: f64, b_max: f64, num_shifts: usize) -> Vec<f64> {
    let j_count = num_shifts.max(1);
    let a = a_min.max(1e-12);
    let b = b_max.max(a);
    if b <= a * 1.0001 {
        return vec![-(a * b).sqrt(); j_count];
    }
    let k_prime = (a / b).clamp(1e-12, 1.0 - 1e-12);
    let big_k = elliptic_k(k_prime);
    let mut shifts = Vec::with_capacity(j_count);
    for idx in 0..j_count {
        let u = (2.0 * (idx as f64) + 1.0) * big_k / (2.0 * (j_count as f64));
        let dn = jacobi_dn(u, k_prime);
        let p = -(b * dn).clamp(a, b);
        shifts.push(p);
    }
    shifts
}

/// Estimate spectral bounds `[a_min, b_max]` of `-A` (`0 < a_min <= b_max`) using short GPU power
/// iteration on `A` (for `b_max`) and inverse power iteration on `A^{-1}` (for `a_min`).
fn estimate_spectral_bounds<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    solver: &mut SparseLinearSolver<R, F>,
    seed_rhs: &DenseMatrix<R, F>,
) -> Result<(f64, f64)> {
    let n = a.nrows();
    let one = F::new(1.0);
    let zero = F::new(0.0);

    // Start from first column of seed_rhs (normalized).
    let mut v = slice_cols_gpu(client, seed_rhs, 0, 1);
    let n0 = dense_fro_norm_gpu(client, &v)?;
    if n0 <= 1e-30 {
        return Ok((1.0, 100.0));
    }
    dense_axpby_gpu(
        client,
        zero,
        &v.clone_device(client),
        f_from(1.0 / n0),
        &mut v,
    );

    // Power iteration on A for largest magnitude eigenvalue b_max.
    let mut w = DenseMatrix::<R, F>::zeros(client, n, 1);
    let mut b_est = 1.0_f64;
    let mut v_pow = v.clone_device(client);
    for _ in 0..12 {
        csr_spmm(client, Transpose::NoTrans, one, a, &v_pow, zero, &mut w)?;
        let wn = dense_fro_norm_gpu(client, &w)?;
        if wn <= 1e-30 || !wn.is_finite() {
            break;
        }
        b_est = wn;
        let inv = f_from::<F>(1.0 / wn);
        dense_axpby_gpu(client, inv, &w, zero, &mut v_pow);
    }

    // Inverse power iteration on A^{-1} for smallest magnitude eigenvalue a_min.
    let mut a_est = b_est;
    let mut v_inv = v;
    for _ in 0..12 {
        solver.solve_mat_op(client, Transpose::NoTrans, &v_inv, &mut w)?;
        let wn = dense_fro_norm_gpu(client, &w)?;
        if wn <= 1e-30 || !wn.is_finite() {
            break;
        }
        a_est = 1.0 / wn;
        let inv = f_from::<F>(1.0 / wn);
        dense_axpby_gpu(client, inv, &w, zero, &mut v_inv);
    }

    let a_min = (a_est * 0.9).max(1e-12);
    let b_max = (b_est * 1.1).max(a_min * 1.01);
    Ok((a_min, b_max))
}

// ============================================================================
// 1. Extended Krylov Subspace Method for Sparse Lyapunov: `lyap_low_rank_eksm`
// ============================================================================

/// Solve the large-scale sparse continuous-time Lyapunov equation
/// `A X + X Aᵀ + B Bᵀ = 0` for a low-rank Cholesky factor `Z ∈ ℝ^(n × r)` (`X ≈ Z Zᵀ`) via
/// Simoncini's Extended Krylov Subspace Method (EKSM).
///
/// ## Algorithm
/// Builds an orthonormal basis `V` of the extended Krylov subspace
/// `K_k(A, B) + K_k(A⁻¹, B)` on GPU:
/// 1. Factorizes `A` **once** on GPU using [`SparseCholesky`] on `-A` (when
///    `config.symmetric_negative_definite` is `true`) or [`SparseLu`] otherwise.
/// 2. At each outer iteration, projects the Lyapunov equation onto `V` (`T = Vᵀ A V`,
///    `Q_proj = (Vᵀ B)(Vᵀ B)ᵀ`), solves the small `d × d` dense projected Lyapunov equation
///    `T Y + Y Tᵀ + Q_proj = 0` via Bartels–Stewart in `f64`, and evaluates the exact
///    Frobenius residual norm `‖R‖_F = √2 ‖(A V) Y - V (T Y)‖_F` on GPU without ever
///    forming an `n × n` matrix.
/// 3. Expands `V` with both `A V_pos` (via [`csr_spmm`]) and `A⁻¹ V_neg` (via cached sparse
///    triangular solves), orthonormalized with double Classical Gram–Schmidt (CGS2) and
///    rank-revealing thin QR+SVD.
/// 4. Compresses the final symmetric positive-semidefinite projected solution
///    `Y = Q Λ Qᵀ` by dropping eigenvalues below `trunc_tol² · λ_max` (and enforcing
///    `config.max_rank`), forming `Z = V Q_r Λ_r^(1/2)` on GPU.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: Square `n × n` sparse CSR Hurwitz-stable matrix `A` (`Re(λ(A)) < 0`).
/// - `b`: Dense `n × p` low-rank right-hand-side factor `B` (`p ≪ n`).
/// - `config`: Solver options ([`EksmConfig`]) controlling tolerance, iteration limit,
///   truncation tolerance, maximum rank, SPD `-A` fast path, and fill-reducing ordering.
///
/// # Returns
/// A [`LowRankLyapResult`] holding the compressed factor `z` (`n × r`), final relative
/// residual norm, iteration count, numerical rank `r`, and convergence status. Returns a
/// zero-column factor immediately if `n == 0`, `p == 0`, or `B == 0`.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `b.nrows() != a.nrows()`.
/// - [`LibreSparseError::NotPositiveDefinite`] if `config.symmetric_negative_definite` is
///   `true` and `-A` fails [`SparseCholesky`] factorization.
/// - [`LibreSparseError::SingularMatrix`] if `A` is singular during [`SparseLu`]
///   factorization or if the projected Lyapunov system is singular.
/// - Propagates any GPU SpMM, GEMM, or sparse triangular-solve error.
///
/// # References
/// - V. Simoncini (2007), *A New Iterative Method for Solving Large-Scale Lyapunov Matrix
///   Equations*, SIAM Journal on Scientific Computing 29(3), 1268–1288.
/// - V. Simoncini (2016), *Computational Methods for Linear Matrix Equations*, SIAM Review
///   58(3), 377–441.
pub fn lyap_low_rank_eksm<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    b: &DenseMatrix<R, F>,
    config: &EksmConfig,
) -> Result<LowRankLyapResult<R, F>> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "lyap_low_rank_eksm: A must be square",
            expected: n,
            actual: a.ncols(),
        });
    }
    if b.nrows() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "lyap_low_rank_eksm: B must have n rows",
            expected: n,
            actual: b.nrows(),
        });
    }
    let p = b.ncols();
    if n == 0 || p == 0 {
        return Ok(LowRankLyapResult {
            z: DenseMatrix::zeros(client, n, 0),
            residual_norm: 0.0,
            iterations: 0,
            rank: 0,
            converged: true,
        });
    }

    let is_f64 = size_of::<F>() >= 8;
    let tol = if config.tol > 0.0 {
        config.tol
    } else if is_f64 {
        1e-10
    } else {
        1e-4
    };
    let trunc_tol = if config.trunc_tol > 0.0 {
        config.trunc_tol
    } else {
        tol
    };
    let max_iters = config.max_iters.max(1);
    let drop_tol = if is_f64 { 1e-13 } else { 1e-6 };
    let one = F::new(1.0);
    let zero = F::new(0.0);

    let bbt_norm = low_rank_sym_fro_norm(client, b)?;
    if bbt_norm == 0.0 {
        return Ok(LowRankLyapResult {
            z: DenseMatrix::zeros(client, n, 0),
            residual_norm: 0.0,
            iterations: 0,
            rank: 0,
            converged: true,
        });
    }

    // 1. Single GPU sparse factorization of A (or -A).
    let mut solver = SparseLinearSolver::factorize(
        client,
        a,
        config.symmetric_negative_definite,
        config.ordering.clone(),
    )?;

    // 2. Initial extended Krylov block: V_pos = orth(B), V_neg = orth(A^{-1} B against V_pos).
    let (v_pos0, k_pos0) = ortho_block_against_basis(client, None, b, drop_tol)?;
    if k_pos0 == 0 {
        return Ok(LowRankLyapResult {
            z: DenseMatrix::zeros(client, n, 0),
            residual_norm: 0.0,
            iterations: 0,
            rank: 0,
            converged: true,
        });
    }
    let mut a_inv_b = DenseMatrix::<R, F>::zeros(client, n, p);
    solver.solve_mat_op(client, Transpose::NoTrans, b, &mut a_inv_b)?;
    let (v_neg0, k_neg0) = ortho_block_against_basis(client, Some(&v_pos0), &a_inv_b, drop_tol)?;

    let mut v_basis = if k_neg0 > 0 {
        hstack_gpu(client, &v_pos0, &v_neg0)
    } else {
        v_pos0.clone_device(client)
    };
    let mut av_basis = DenseMatrix::<R, F>::zeros(client, n, v_basis.ncols());
    csr_spmm(
        client,
        Transpose::NoTrans,
        one,
        a,
        &v_basis,
        zero,
        &mut av_basis,
    )?;

    let mut cur_pos = v_pos0;
    let mut cur_neg = v_neg0;

    let mut best_y = Vec::<f64>::new();
    let mut rel_res = f64::INFINITY;
    let mut converged = false;
    let mut iters = 0usize;

    for iter in 0..max_iters {
        iters = iter + 1;
        let d = v_basis.ncols();

        // Projected operator T = V^T * (A V) (`d x d`) and projected RHS B_proj = V^T * B (`d x p`).
        let mut t_dev = DenseMatrix::<R, F>::zeros(client, d, d);
        gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            one,
            &v_basis,
            &av_basis,
            zero,
            &mut t_dev,
        )?;
        let mut bp_dev = DenseMatrix::<R, F>::zeros(client, d, p);
        gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            one,
            &v_basis,
            b,
            zero,
            &mut bp_dev,
        )?;

        let t_h = dense_to_f64_col_major(client, &t_dev)?;
        let bp_h = dense_to_f64_col_major(client, &bp_dev)?;

        // Form Q_proj = B_proj * B_proj^T (`d x d`, symmetric).
        let mut q_proj = vec![0.0_f64; d * d];
        for c in 0..d {
            for r in 0..d {
                let mut sum = 0.0_f64;
                for j in 0..p {
                    sum += bp_h[r + j * d] * bp_h[c + j * d];
                }
                q_proj[r + c * d] = sum;
            }
        }

        // Solve small projected Lyapunov: T * Y + Y * T^T + Q_proj = 0 on host.
        let y_h = solve_dense_lyap_host_f64(d, &t_h, &q_proj)?;
        let y_dev = f64_col_major_to_dense::<R, F>(client, d, d, &y_h)?;

        // Exact Lyapunov residual norm on GPU without forming n x n:
        //   W_perp * Y = (A V) * Y - V * (T * Y)
        //   ||R||_F = sqrt(2) * ||W_perp * Y||_F
        let mut ty_dev = DenseMatrix::<R, F>::zeros(client, d, d);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            one,
            &t_dev,
            &y_dev,
            zero,
            &mut ty_dev,
        )?;
        let mut wy = DenseMatrix::<R, F>::zeros(client, n, d);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            one,
            &av_basis,
            &y_dev,
            zero,
            &mut wy,
        )?;
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(-1.0),
            &v_basis,
            &ty_dev,
            one,
            &mut wy,
        )?;

        let wy_norm = dense_fro_norm_gpu(client, &wy)?;
        rel_res = (2.0_f64.sqrt() * wy_norm) / bbt_norm;
        best_y = y_h;

        if rel_res <= tol {
            converged = true;
            break;
        }
        if d >= n || iter + 1 == max_iters {
            break;
        }

        // Expand extended Krylov subspace: W_pos = A * cur_pos, W_neg = A^{-1} * cur_neg.
        let mut next_pos = DenseMatrix::<R, F>::zeros(client, n, 0);
        let mut next_neg = DenseMatrix::<R, F>::zeros(client, n, 0);

        if cur_pos.ncols() > 0 {
            let mut w_pos = DenseMatrix::<R, F>::zeros(client, n, cur_pos.ncols());
            csr_spmm(
                client,
                Transpose::NoTrans,
                one,
                a,
                &cur_pos,
                zero,
                &mut w_pos,
            )?;
            let (q_pos, k_pos) =
                ortho_block_against_basis(client, Some(&v_basis), &w_pos, drop_tol)?;
            if k_pos > 0 {
                let mut av_pos = DenseMatrix::<R, F>::zeros(client, n, k_pos);
                csr_spmm(
                    client,
                    Transpose::NoTrans,
                    one,
                    a,
                    &q_pos,
                    zero,
                    &mut av_pos,
                )?;
                v_basis = hstack_gpu(client, &v_basis, &q_pos);
                av_basis = hstack_gpu(client, &av_basis, &av_pos);
                next_pos = q_pos;
            }
        }

        if cur_neg.ncols() > 0 && v_basis.ncols() < n {
            let mut w_neg = DenseMatrix::<R, F>::zeros(client, n, cur_neg.ncols());
            solver.solve_mat_op(client, Transpose::NoTrans, &cur_neg, &mut w_neg)?;
            let (q_neg, k_neg) =
                ortho_block_against_basis(client, Some(&v_basis), &w_neg, drop_tol)?;
            if k_neg > 0 {
                let mut av_neg = DenseMatrix::<R, F>::zeros(client, n, k_neg);
                csr_spmm(
                    client,
                    Transpose::NoTrans,
                    one,
                    a,
                    &q_neg,
                    zero,
                    &mut av_neg,
                )?;
                v_basis = hstack_gpu(client, &v_basis, &q_neg);
                av_basis = hstack_gpu(client, &av_basis, &av_neg);
                next_neg = q_neg;
            }
        }

        if next_pos.ncols() == 0 && next_neg.ncols() == 0 {
            // Invariant subspace reached!
            break;
        }
        cur_pos = next_pos;
        cur_neg = next_neg;
    }

    // 3. Compress Y = Q * Lambda * Q^T and form Z = V * Q_r * Lambda_r^{1/2} on GPU.
    let d = v_basis.ncols();
    let (eigvals, eigvecs) = cpu_sym_eigen(d, &best_y);
    // `cpu_sym_eigen` returns eigenvalues in ascending order; keep largest positive ones.
    let lam_max = eigvals.last().copied().unwrap_or(0.0).max(0.0);
    if lam_max <= 0.0 {
        return Ok(LowRankLyapResult {
            z: DenseMatrix::zeros(client, n, 0),
            residual_norm: rel_res,
            iterations: iters,
            rank: 0,
            converged,
        });
    }

    let cutoff = (trunc_tol * trunc_tol).max(1e-30) * lam_max;
    let mut kept_indices: Vec<usize> = (0..d).rev().filter(|&i| eigvals[i] > cutoff).collect();
    if kept_indices.is_empty() {
        kept_indices.push(d - 1);
    }
    if config.max_rank > 0 && kept_indices.len() > config.max_rank {
        kept_indices.truncate(config.max_rank);
    }

    let rank = kept_indices.len();
    let mut s_h = vec![0.0_f64; d * rank];
    for (col, &idx) in kept_indices.iter().enumerate() {
        let scale = eigvals[idx].sqrt();
        for row in 0..d {
            s_h[row + col * d] = eigvecs[row + idx * d] * scale;
        }
    }
    let s_dev = f64_col_major_to_dense::<R, F>(client, d, rank, &s_h)?;
    let mut z = DenseMatrix::<R, F>::zeros(client, n, rank);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        one,
        &v_basis,
        &s_dev,
        zero,
        &mut z,
    )?;

    Ok(LowRankLyapResult {
        z,
        residual_norm: rel_res,
        iterations: iters,
        rank,
        converged,
    })
}

// ============================================================================
// 2. Low-Rank Cholesky-Factor ADI: `lyap_low_rank_adi`
// ============================================================================

/// Solve the large-scale sparse continuous-time Lyapunov equation
/// `A X + X Aᵀ + B Bᵀ = 0` for a low-rank Cholesky factor `Z ∈ ℝ^(n × r)` (`X ≈ Z Zᵀ`) via
/// residual-based Low-Rank Cholesky-Factor ADI (LRCF-ADI).
///
/// ## Algorithm
/// Performs the residual-based Cholesky-factor ADI iteration on GPU:
/// 1. Ensures explicit diagonal entries in `A` so all shifted systems `A + p_j I` share an
///    identical sparsity pattern (`pattern_id`) and reuse a single symbolic sparse analysis
///    ([`SparseCholesky`] on `-A` when `config.symmetric_negative_definite` is `true`, or
///    [`SparseLu`] on `A` otherwise).
/// 2. If `config.shifts` is empty, estimates spectral bounds `[a_min, b_max]` of `-A` via
///    short GPU power and inverse-power iterations and generates `config.num_auto_shifts`
///    optimal real Wachspress elliptic shifts in `[-b_max, -a_min]`.
/// 3. At each iteration `j`, solves `(A + p_j I) V_j = W_{j-1}` (cyclic over the shift
///    list), appends `√(-2 p_j) V_j` to the factor blocks, updates the low-rank residual
///    `W_j = W_{j-1} - 2 p_j V_j`, and evaluates the exact relative Frobenius residual norm
///    `‖W_jᵀ W_j‖_F / ‖Bᵀ B‖_F` in `O(p² n)` work on GPU.
/// 4. Compresses the accumulated factor via GPU thin QR and host SVD truncation using
///    `config.trunc_tol` and `config.max_rank`.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: Square `n × n` sparse CSR Hurwitz-stable matrix `A` (`Re(λ(A)) < 0`).
/// - `b`: Dense `n × p` low-rank right-hand-side factor `B` (`p ≪ n`).
/// - `config`: Solver options ([`LowRankAdiConfig`]) controlling tolerance, iteration limit,
///   explicit or automatic Wachspress shifts, truncation tolerance, maximum rank, SPD `-A`
///   fast path, and fill-reducing ordering.
///
/// # Returns
/// A [`LowRankLyapResult`] holding the compressed factor `z` (`n × r`), final relative
/// residual norm, iteration count, numerical rank `r`, and convergence status. Returns a
/// zero-column factor immediately if `n == 0`, `p == 0`, or `B == 0`.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `b.nrows() != a.nrows()`.
/// - [`LibreSparseError::InvalidConfig`] if any user-supplied shift in `config.shifts` is
///   non-finite or non-negative (`p_j >= 0`).
/// - [`LibreSparseError::NotPositiveDefinite`] if `config.symmetric_negative_definite` is
///   `true` and `-A` or `-(A + p_j I)` fails [`SparseCholesky`] factorization.
/// - [`LibreSparseError::SingularMatrix`] if `A` or `A + p_j I` is singular during
///   [`SparseLu`] factorization.
/// - Propagates any GPU SpMM, GEMM, QR, or sparse triangular-solve error.
///
/// # References
/// - J.-R. Li & J. White (2002), *Low Rank Solution of Lyapunov Equations*, SIAM Journal on
///   Matrix Analysis and Applications 24(1), 260–280.
/// - P. Benner, P. Kürschner & J. Saak (2013), *An Improved Numerical Method for Balanced
///   Truncation for Symmetric Second-Order Systems*, Mathematical and Computer Modelling of
///   Dynamical Systems 19(6), 597–615.
/// - E. L. Wachspress (2013), *The ADI Model Problem*, Springer.
pub fn lyap_low_rank_adi<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    b: &DenseMatrix<R, F>,
    config: &LowRankAdiConfig,
) -> Result<LowRankLyapResult<R, F>> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "lyap_low_rank_adi: A must be square",
            expected: n,
            actual: a.ncols(),
        });
    }
    if b.nrows() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "lyap_low_rank_adi: B must have n rows",
            expected: n,
            actual: b.nrows(),
        });
    }
    let p = b.ncols();
    if n == 0 || p == 0 {
        return Ok(LowRankLyapResult {
            z: DenseMatrix::zeros(client, n, 0),
            residual_norm: 0.0,
            iterations: 0,
            rank: 0,
            converged: true,
        });
    }

    let is_f64 = size_of::<F>() >= 8;
    let tol = if config.tol > 0.0 {
        config.tol
    } else if is_f64 {
        1e-10
    } else {
        1e-4
    };
    let trunc_tol = if config.trunc_tol > 0.0 {
        config.trunc_tol
    } else {
        tol
    };
    let max_iters = config.max_iters.max(1);
    let one = F::new(1.0);

    let bbt_norm = low_rank_sym_fro_norm(client, b)?;
    if bbt_norm == 0.0 {
        return Ok(LowRankLyapResult {
            z: DenseMatrix::zeros(client, n, 0),
            residual_norm: 0.0,
            iterations: 0,
            rank: 0,
            converged: true,
        });
    }

    // Ensure explicit diagonal entries so all shifted matrices share the exact same `pattern_id`.
    let base_a = csr_ensure_explicit_diagonal(client, a)?;

    // Build reusable symbolic sparse solver (either SparseCholesky on -A or SparseLu on A).
    let mut chol_opt: Option<SparseCholesky<R, F>> = None;
    let mut lu_opt: Option<SparseLu<R, F>> = None;

    let shifts: Vec<f64> = if !config.shifts.is_empty() {
        if config.shifts.iter().any(|&s| !s.is_finite() || s >= 0.0) {
            return Err(LibreSparseError::InvalidConfig(
                "lyap_low_rank_adi: all ADI shifts must be strictly negative real numbers"
                    .to_string(),
            ));
        }
        if config.symmetric_negative_definite {
            let neg_a = csr_scale_gpu(client, &base_a, F::new(-1.0));
            chol_opt = Some(SparseCholesky::analyze_csr(
                client,
                &neg_a,
                config.ordering.clone(),
            )?);
        } else {
            lu_opt = Some(SparseLu::analyze_csr(
                client,
                &base_a,
                config.ordering.clone(),
            )?);
        }
        config.shifts.clone()
    } else {
        // Factorize A (or -A) once to estimate spectral bounds [a_min, b_max], reusing the same
        // symbolic analysis for all subsequent shifted factorizations.
        let mut init_solver = SparseLinearSolver::factorize(
            client,
            &base_a,
            config.symmetric_negative_definite,
            config.ordering.clone(),
        )?;
        let (a_min, b_max) = estimate_spectral_bounds(client, &base_a, &mut init_solver, b)?;
        match init_solver {
            SparseLinearSolver::NegCholesky(c) => chol_opt = Some(*c),
            SparseLinearSolver::Lu(l) => lu_opt = Some(*l),
        }
        generate_wachspress_shifts(a_min, b_max, config.num_auto_shifts.max(4))
    };

    // Residual-based LRCF-ADI loop:
    //   (A + p_j I) V_j = W_{j-1}
    //   Z_j = [Z_{j-1}, sqrt(-2 p_j) V_j]
    //   W_j = W_{j-1} - 2 p_j V_j
    //   ||R_j||_F = ||W_j^T W_j||_F
    let mut w = b.clone_device(client);
    let mut v = DenseMatrix::<R, F>::zeros(client, n, p);
    let mut z_blocks: Vec<DenseMatrix<R, F>> = Vec::with_capacity(max_iters);

    let mut rel_res = 1.0_f64;
    let mut converged = false;
    let mut iters = 0usize;

    for iter in 0..max_iters {
        iters = iter + 1;
        let pj = shifts[iter % shifts.len()];

        if let Some(chol) = chol_opt.as_mut() {
            // Solve (-(A + p_j I)) * V = -W  <=>  ((-A) + (-p_j) I) * V = -W
            let shifted_neg =
                csr_scale_add_diag_gpu(client, &base_a, F::new(-1.0), f_from::<F>(-pj));
            chol.factorize(client, &shifted_neg)?;
            let mut neg_w = w.clone_device(client);
            dense_axpby_gpu(client, F::new(0.0), &w, F::new(-1.0), &mut neg_w);
            chol.solve_mat(client, &neg_w, &mut v)?;
        } else if let Some(lu) = lu_opt.as_mut() {
            // Solve (A + p_j I) * V = W
            let shifted = csr_scale_add_diag_gpu(client, &base_a, one, f_from::<F>(pj));
            lu.factorize(client, &shifted)?;
            lu.solve_mat(client, &w, &mut v)?;
        }

        // Append sqrt(-2 p_j) * V to Z.
        let alpha_z = f_from::<F>((-2.0 * pj).sqrt());
        let mut z_block = DenseMatrix::<R, F>::zeros(client, n, p);
        dense_axpby_gpu(client, alpha_z, &v, F::new(0.0), &mut z_block);
        z_blocks.push(z_block);

        // Update W <- W - 2 p_j * V.
        dense_axpby_gpu(client, f_from::<F>(-2.0 * pj), &v, one, &mut w);

        let r_norm = low_rank_sym_fro_norm(client, &w)?;
        rel_res = r_norm / bbt_norm;
        if rel_res <= tol {
            converged = true;
            break;
        }
    }

    // Assemble Z_raw (`n x (iters * p)`) on GPU and compress via thin QR + SVD truncation.
    let total_cols = z_blocks.len() * p;
    let mut z_raw = DenseMatrix::<R, F>::zeros(client, n, total_cols);
    for (idx, blk) in z_blocks.iter().enumerate() {
        copy_cols_into_gpu(client, blk, &mut z_raw, one, idx * p);
    }

    let (z, rank) = compress_low_rank_factor(client, &z_raw, trunc_tol, config.max_rank)?;

    Ok(LowRankLyapResult {
        z,
        residual_norm: rel_res,
        iterations: iters,
        rank,
        converged,
    })
}

// ============================================================================
// 3. Coupled Extended Krylov Subspace Method for Sparse Sylvester: `sylvester_low_rank_eksm`
// ============================================================================

/// Solve the large-scale sparse Sylvester equation `A X + X B + E Fᵀ = 0` for a compressed
/// factored low-rank solution `X ≈ Z_A Y Z_Bᵀ` via coupled Extended Krylov Subspace Methods
/// (EKSM).
///
/// ## Algorithm
/// Builds two orthonormal extended Krylov bases `V` (for `(A, E)`) and `W` (for `(Bᵀ, F)`)
/// simultaneously on GPU:
/// 1. Factorizes `A` and `B` **once** each on GPU using [`SparseCholesky`] on `-A` and `-B`
///    (when `config.symmetric_negative_definite` is `true`) or [`SparseLu`] otherwise.
/// 2. At each outer iteration, projects onto `V` and `W` (`T_A = Vᵀ A V`, `H_B = Wᵀ Bᵀ W`,
///    `E_proj = Vᵀ E`, `F_proj = Wᵀ F`), solves the small `d_A × d_B` projected Sylvester
///    equation `T_A Y + Y H_Bᵀ = -E_proj F_projᵀ` in `f64`, and evaluates the exact
///    relative Frobenius residual norm
///    `√(‖(A V) Y - V (T_A Y)‖_F² + ‖(Bᵀ W) Yᵀ - W (H_B Yᵀ)‖_F²) / ‖E Fᵀ‖_F` on GPU.
/// 3. Expands `V` with `A V_pos` and `A⁻¹ V_neg`, and `W` with `Bᵀ W_pos` and `B⁻ᵀ W_neg`,
///    each orthonormalized via CGS2 and rank-revealing thin QR+SVD.
/// 4. Compresses the core matrix `Y = U Σ Ṽᵀ` via SVD truncation (`σ_j > trunc_tol · σ_max`,
///    capped by `config.max_rank`), returning orthonormal factors `Z_A = V U_r`,
///    `Z_B = W Ṽ_r`, and diagonal core `Y = diag(σ₁, …, σ_r)`.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: Square `n_A × n_A` sparse CSR coefficient matrix `A`.
/// - `b`: Square `n_B × n_B` sparse CSR coefficient matrix `B`.
/// - `e`: Dense `n_A × p` left low-rank right-hand-side factor `E`.
/// - `f`: Dense `n_B × p` right low-rank right-hand-side factor `F`.
/// - `config`: Solver options ([`EksmConfig`]) controlling tolerance, iteration limit,
///   truncation tolerance, maximum rank, SPD `-A`/`-B` fast path, and fill-reducing ordering.
///
/// # Returns
/// A [`LowRankSylvesterResult`] containing `z_a` (`n_A × r`), diagonal `y` (`r × r`), `z_b`
/// (`n_B × r`), final relative residual norm, iteration count, numerical rank `r`, and
/// convergence flag. Returns empty zero-column factors if `n_A == 0`, `n_B == 0`, `p == 0`,
/// or `E Fᵀ == 0`.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` or `b` is not square, `e.nrows() != n_A`,
///   `f.nrows() != n_B`, or `e.ncols() != f.ncols()`.
/// - [`LibreSparseError::NotPositiveDefinite`] if `config.symmetric_negative_definite` is
///   `true` and `-A` or `-B` fails [`SparseCholesky`] factorization.
/// - [`LibreSparseError::SingularMatrix`] if `A` or `B` is singular during [`SparseLu`]
///   factorization, or if the projected Sylvester operator is singular.
/// - Propagates any GPU SpMM, GEMM, or sparse triangular-solve error.
///
/// # References
/// - V. Simoncini (2007), *A New Iterative Method for Solving Large-Scale Lyapunov Matrix
///   Equations*, SIAM Journal on Scientific Computing 29(3), 1268–1288.
/// - V. Simoncini (2016), *Computational Methods for Linear Matrix Equations*, SIAM Review
///   58(3), 377–441.
/// - S. Breitenbach, C. Heinkenschloss & P. Benner (2014), *Extended Krylov Subspace
///   Methods for Sylvester Equations*.
pub fn sylvester_low_rank_eksm<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    b: &CsrMatrix<R, F>,
    e: &DenseMatrix<R, F>,
    f: &DenseMatrix<R, F>,
    config: &EksmConfig,
) -> Result<LowRankSylvesterResult<R, F>> {
    let na = a.nrows();
    let nb = b.nrows();
    if a.ncols() != na {
        return Err(LibreSparseError::DimensionMismatch {
            context: "sylvester_low_rank_eksm: A must be square",
            expected: na,
            actual: a.ncols(),
        });
    }
    if b.ncols() != nb {
        return Err(LibreSparseError::DimensionMismatch {
            context: "sylvester_low_rank_eksm: B must be square",
            expected: nb,
            actual: b.ncols(),
        });
    }
    if e.nrows() != na {
        return Err(LibreSparseError::DimensionMismatch {
            context: "sylvester_low_rank_eksm: E must have n_A rows",
            expected: na,
            actual: e.nrows(),
        });
    }
    if f.nrows() != nb {
        return Err(LibreSparseError::DimensionMismatch {
            context: "sylvester_low_rank_eksm: F must have n_B rows",
            expected: nb,
            actual: f.nrows(),
        });
    }
    let p = e.ncols();
    if f.ncols() != p {
        return Err(LibreSparseError::DimensionMismatch {
            context: "sylvester_low_rank_eksm: E and F must have the same number of columns",
            expected: p,
            actual: f.ncols(),
        });
    }
    if na == 0 || nb == 0 || p == 0 {
        return Ok(LowRankSylvesterResult {
            z_a: DenseMatrix::zeros(client, na, 0),
            y: DenseMatrix::zeros(client, 0, 0),
            z_b: DenseMatrix::zeros(client, nb, 0),
            residual_norm: 0.0,
            iterations: 0,
            rank: 0,
            converged: true,
        });
    }

    let is_f64 = size_of::<F>() >= 8;
    let tol = if config.tol > 0.0 {
        config.tol
    } else if is_f64 {
        1e-10
    } else {
        1e-4
    };
    let trunc_tol = if config.trunc_tol > 0.0 {
        config.trunc_tol
    } else {
        tol
    };
    let max_iters = config.max_iters.max(1);
    let drop_tol = if is_f64 { 1e-13 } else { 1e-6 };
    let one = F::new(1.0);
    let zero = F::new(0.0);

    let ef_norm = low_rank_rect_fro_norm(client, e, f)?;
    if ef_norm == 0.0 {
        return Ok(LowRankSylvesterResult {
            z_a: DenseMatrix::zeros(client, na, 0),
            y: DenseMatrix::zeros(client, 0, 0),
            z_b: DenseMatrix::zeros(client, nb, 0),
            residual_norm: 0.0,
            iterations: 0,
            rank: 0,
            converged: true,
        });
    }

    // 1. Single GPU sparse factorizations of A and B.
    let mut solver_a = SparseLinearSolver::factorize(
        client,
        a,
        config.symmetric_negative_definite,
        config.ordering.clone(),
    )?;
    let mut solver_b = SparseLinearSolver::factorize(
        client,
        b,
        config.symmetric_negative_definite,
        config.ordering.clone(),
    )?;

    // 2. Initialize left basis V for (A, E) and right basis W for (B^T, F).
    let (v_pos0, kvp0) = ortho_block_against_basis(client, None, e, drop_tol)?;
    let (w_pos0, kwp0) = ortho_block_against_basis(client, None, f, drop_tol)?;
    if kvp0 == 0 || kwp0 == 0 {
        return Ok(LowRankSylvesterResult {
            z_a: DenseMatrix::zeros(client, na, 0),
            y: DenseMatrix::zeros(client, 0, 0),
            z_b: DenseMatrix::zeros(client, nb, 0),
            residual_norm: 0.0,
            iterations: 0,
            rank: 0,
            converged: true,
        });
    }

    let mut a_inv_e = DenseMatrix::<R, F>::zeros(client, na, p);
    solver_a.solve_mat_op(client, Transpose::NoTrans, e, &mut a_inv_e)?;
    let (v_neg0, kvn0) = ortho_block_against_basis(client, Some(&v_pos0), &a_inv_e, drop_tol)?;

    let mut bt_inv_f = DenseMatrix::<R, F>::zeros(client, nb, p);
    solver_b.solve_mat_op(client, Transpose::Trans, f, &mut bt_inv_f)?;
    let (w_neg0, kwn0) = ortho_block_against_basis(client, Some(&w_pos0), &bt_inv_f, drop_tol)?;

    let mut v_basis = if kvn0 > 0 {
        hstack_gpu(client, &v_pos0, &v_neg0)
    } else {
        v_pos0.clone_device(client)
    };
    let mut av_basis = DenseMatrix::<R, F>::zeros(client, na, v_basis.ncols());
    csr_spmm(
        client,
        Transpose::NoTrans,
        one,
        a,
        &v_basis,
        zero,
        &mut av_basis,
    )?;

    let mut w_basis = if kwn0 > 0 {
        hstack_gpu(client, &w_pos0, &w_neg0)
    } else {
        w_pos0.clone_device(client)
    };
    let mut btw_basis = DenseMatrix::<R, F>::zeros(client, nb, w_basis.ncols());
    csr_spmm(
        client,
        Transpose::Trans,
        one,
        b,
        &w_basis,
        zero,
        &mut btw_basis,
    )?;

    let mut cur_vp = v_pos0;
    let mut cur_vn = v_neg0;
    let mut cur_wp = w_pos0;
    let mut cur_wn = w_neg0;

    let mut best_y = Vec::<f64>::new();
    let mut rel_res = f64::INFINITY;
    let mut converged = false;
    let mut iters = 0usize;

    for iter in 0..max_iters {
        iters = iter + 1;
        let da = v_basis.ncols();
        let db = w_basis.ncols();

        // T_A = V^T (A V) (`da x da`), H_B = W^T (B^T W) (`db x db`), so W^T B W = H_B^T.
        let mut ta_dev = DenseMatrix::<R, F>::zeros(client, da, da);
        gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            one,
            &v_basis,
            &av_basis,
            zero,
            &mut ta_dev,
        )?;
        let mut hb_dev = DenseMatrix::<R, F>::zeros(client, db, db);
        gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            one,
            &w_basis,
            &btw_basis,
            zero,
            &mut hb_dev,
        )?;

        let mut ep_dev = DenseMatrix::<R, F>::zeros(client, da, p);
        gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            one,
            &v_basis,
            e,
            zero,
            &mut ep_dev,
        )?;
        let mut fp_dev = DenseMatrix::<R, F>::zeros(client, db, p);
        gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            one,
            &w_basis,
            f,
            zero,
            &mut fp_dev,
        )?;

        let ta_h = dense_to_f64_col_major(client, &ta_dev)?;
        let hb_h = dense_to_f64_col_major(client, &hb_dev)?;
        let ep_h = dense_to_f64_col_major(client, &ep_dev)?;
        let fp_h = dense_to_f64_col_major(client, &fp_dev)?;

        // H_B^T (`db x db`) and RHS = -E_proj * F_proj^T (`da x db`).
        let mut hb_t = vec![0.0_f64; db * db];
        for c in 0..db {
            for r in 0..db {
                hb_t[r + c * db] = hb_h[c + r * db];
            }
        }
        let mut rhs_h = vec![0.0_f64; da * db];
        for c in 0..db {
            for r in 0..da {
                let mut sum = 0.0_f64;
                for j in 0..p {
                    sum += ep_h[r + j * da] * fp_h[c + j * db];
                }
                rhs_h[r + c * da] = -sum;
            }
        }

        // Solve T_A * Y + Y * H_B^T = -E_proj * F_proj^T on host.
        let y_h = solve_dense_sylvester_host_f64(da, db, &ta_h, &hb_t, &rhs_h)?;
        let y_dev = f64_col_major_to_dense::<R, F>(client, da, db, &y_h)?;

        // Exact Sylvester residual norm on GPU:
        //   P_perp * Y   = (A V) * Y   - V * (T_A * Y)     (`na x db`)
        //   Q_perp * Y^T = (B^T W) Y^T - W * (H_B * Y^T)   (`nb x da`)
        //   ||R||_F = sqrt(||P_perp * Y||_F^2 + ||Q_perp * Y^T||_F^2)
        let mut tay = DenseMatrix::<R, F>::zeros(client, da, db);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            one,
            &ta_dev,
            &y_dev,
            zero,
            &mut tay,
        )?;
        let mut py = DenseMatrix::<R, F>::zeros(client, na, db);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            one,
            &av_basis,
            &y_dev,
            zero,
            &mut py,
        )?;
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(-1.0),
            &v_basis,
            &tay,
            one,
            &mut py,
        )?;

        let mut hbyt = DenseMatrix::<R, F>::zeros(client, db, da);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::Trans,
            one,
            &hb_dev,
            &y_dev,
            zero,
            &mut hbyt,
        )?;
        let mut qyt = DenseMatrix::<R, F>::zeros(client, nb, da);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::Trans,
            one,
            &btw_basis,
            &y_dev,
            zero,
            &mut qyt,
        )?;
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(-1.0),
            &w_basis,
            &hbyt,
            one,
            &mut qyt,
        )?;

        let py_norm = dense_fro_norm_gpu(client, &py)?;
        let qyt_norm = dense_fro_norm_gpu(client, &qyt)?;
        rel_res = py_norm.hypot(qyt_norm) / ef_norm;
        best_y = y_h;

        if rel_res <= tol {
            converged = true;
            break;
        }
        if (da >= na && db >= nb) || iter + 1 == max_iters {
            break;
        }

        // Expand V basis for (A, E).
        let mut next_vp = DenseMatrix::<R, F>::zeros(client, na, 0);
        let mut next_vn = DenseMatrix::<R, F>::zeros(client, na, 0);
        if cur_vp.ncols() > 0 && v_basis.ncols() < na {
            let mut wp = DenseMatrix::<R, F>::zeros(client, na, cur_vp.ncols());
            csr_spmm(client, Transpose::NoTrans, one, a, &cur_vp, zero, &mut wp)?;
            let (qp, kp) = ortho_block_against_basis(client, Some(&v_basis), &wp, drop_tol)?;
            if kp > 0 {
                let mut avp = DenseMatrix::<R, F>::zeros(client, na, kp);
                csr_spmm(client, Transpose::NoTrans, one, a, &qp, zero, &mut avp)?;
                v_basis = hstack_gpu(client, &v_basis, &qp);
                av_basis = hstack_gpu(client, &av_basis, &avp);
                next_vp = qp;
            }
        }
        if cur_vn.ncols() > 0 && v_basis.ncols() < na {
            let mut wn = DenseMatrix::<R, F>::zeros(client, na, cur_vn.ncols());
            solver_a.solve_mat_op(client, Transpose::NoTrans, &cur_vn, &mut wn)?;
            let (qn, kn) = ortho_block_against_basis(client, Some(&v_basis), &wn, drop_tol)?;
            if kn > 0 {
                let mut avn = DenseMatrix::<R, F>::zeros(client, na, kn);
                csr_spmm(client, Transpose::NoTrans, one, a, &qn, zero, &mut avn)?;
                v_basis = hstack_gpu(client, &v_basis, &qn);
                av_basis = hstack_gpu(client, &av_basis, &avn);
                next_vn = qn;
            }
        }

        // Expand W basis for (B^T, F).
        let mut next_wp = DenseMatrix::<R, F>::zeros(client, nb, 0);
        let mut next_wn = DenseMatrix::<R, F>::zeros(client, nb, 0);
        if cur_wp.ncols() > 0 && w_basis.ncols() < nb {
            let mut wp = DenseMatrix::<R, F>::zeros(client, nb, cur_wp.ncols());
            csr_spmm(client, Transpose::Trans, one, b, &cur_wp, zero, &mut wp)?;
            let (qp, kp) = ortho_block_against_basis(client, Some(&w_basis), &wp, drop_tol)?;
            if kp > 0 {
                let mut bwp = DenseMatrix::<R, F>::zeros(client, nb, kp);
                csr_spmm(client, Transpose::Trans, one, b, &qp, zero, &mut bwp)?;
                w_basis = hstack_gpu(client, &w_basis, &qp);
                btw_basis = hstack_gpu(client, &btw_basis, &bwp);
                next_wp = qp;
            }
        }
        if cur_wn.ncols() > 0 && w_basis.ncols() < nb {
            let mut wn = DenseMatrix::<R, F>::zeros(client, nb, cur_wn.ncols());
            solver_b.solve_mat_op(client, Transpose::Trans, &cur_wn, &mut wn)?;
            let (qn, kn) = ortho_block_against_basis(client, Some(&w_basis), &wn, drop_tol)?;
            if kn > 0 {
                let mut bwn = DenseMatrix::<R, F>::zeros(client, nb, kn);
                csr_spmm(client, Transpose::Trans, one, b, &qn, zero, &mut bwn)?;
                w_basis = hstack_gpu(client, &w_basis, &qn);
                btw_basis = hstack_gpu(client, &btw_basis, &bwn);
                next_wn = qn;
            }
        }

        if next_vp.ncols() == 0
            && next_vn.ncols() == 0
            && next_wp.ncols() == 0
            && next_wn.ncols() == 0
        {
            break;
        }
        cur_vp = next_vp;
        cur_vn = next_vn;
        cur_wp = next_wp;
        cur_wn = next_wn;
    }

    // 3. Compress Y (`da x db`) via padded square SVD on host, then form Z_A, Y_diag, Z_B on GPU.
    let da = v_basis.ncols();
    let db = w_basis.ncols();
    let dmax = da.max(db);
    let mut y_pad = vec![0.0_f64; dmax * dmax];
    for c in 0..db {
        for r in 0..da {
            y_pad[r + c * dmax] = best_y[r + c * da];
        }
    }
    let (s_vals, u_pad, vt_pad) = cpu_small_svd(dmax, &y_pad);
    let s_max = s_vals.first().copied().unwrap_or(0.0);
    if s_max <= 0.0 {
        return Ok(LowRankSylvesterResult {
            z_a: DenseMatrix::zeros(client, na, 0),
            y: DenseMatrix::zeros(client, 0, 0),
            z_b: DenseMatrix::zeros(client, nb, 0),
            residual_norm: rel_res,
            iterations: iters,
            rank: 0,
            converged,
        });
    }

    let mut rank = s_vals
        .iter()
        .take(da.min(db))
        .take_while(|&&sv| sv > trunc_tol * s_max)
        .count()
        .max(1);
    if config.max_rank > 0 {
        rank = rank.min(config.max_rank);
    }

    // U_keep (`da x rank`), V_keep (`db x rank` from rows of VT), Y_diag (`rank x rank`).
    let mut u_keep = vec![0.0_f64; da * rank];
    let mut v_keep = vec![0.0_f64; db * rank];
    let mut y_diag = vec![0.0_f64; rank * rank];
    for k in 0..rank {
        y_diag[k + k * rank] = s_vals[k];
        for r in 0..da {
            u_keep[r + k * da] = u_pad[r + k * dmax];
        }
        for c in 0..db {
            // VT is dmax x dmax column-major; row k, col c is vt_pad[k + c * dmax].
            v_keep[c + k * db] = vt_pad[k + c * dmax];
        }
    }

    let u_dev = f64_col_major_to_dense::<R, F>(client, da, rank, &u_keep)?;
    let v_dev = f64_col_major_to_dense::<R, F>(client, db, rank, &v_keep)?;
    let y_out = f64_col_major_to_dense::<R, F>(client, rank, rank, &y_diag)?;

    let mut z_a = DenseMatrix::<R, F>::zeros(client, na, rank);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        one,
        &v_basis,
        &u_dev,
        zero,
        &mut z_a,
    )?;
    let mut z_b = DenseMatrix::<R, F>::zeros(client, nb, rank);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        one,
        &w_basis,
        &v_dev,
        zero,
        &mut z_b,
    )?;

    Ok(LowRankSylvesterResult {
        z_a,
        y: y_out,
        z_b,
        residual_norm: rel_res,
        iterations: iters,
        rank,
        converged,
    })
}
