//! Continuous-time and discrete-time Algebraic Riccati Equation solvers (`care`, `dare`).
//!
//! Conventions follow SLICOT / MATLAB / optimal LQR control standards:
//! - [`care`]: solves the continuous-time Algebraic Riccati Equation (CARE)
//!   $$A^T X + X A - X B R^{-1} B^T X + Q = 0$$
//!   for the unique stabilizing symmetric positive-semidefinite solution $X$ and optimal feedback
//!   gain $K = R^{-1} B^T X$, supporting both:
//!   - **Laub's Hamiltonian Schur method** ([`CareMethod::Schur`]): real Schur decomposition of
//!     the $2n \times 2n$ Hamiltonian matrix $H$ via [`gees`], invariant subspace reordering
//!     ($\operatorname{Re}(\lambda) < 0$), and GPU LU extraction $U_{11}^T X = U_{21}^T$.
//!   - **Matrix Sign Function iteration** ([`CareMethod::SignFunction`]): 100% GPU-resident
//!     Roberts/Byers determinantal-scaled Newton sign iteration on $H$ via `getrf`/`getrs` and
//!     GPU overdetermined QR solve (`qr_solve_mat`).
//!   - Optional **Kleinman–Newton defect-correction polish** via [`lyap`].
//! - [`dare`]: solves the discrete-time Algebraic Riccati Equation (DARE)
//!   $$A^T X A - X - (A^T X B)(R + B^T X B)^{-1}(B^T X A) + Q = 0$$
//!   and optimal feedback gain $K = (R + B^T X B)^{-1} B^T X A$ via the 100% GPU-resident
//!   **Structure-Preserving Doubling Algorithm (SDA)** (Chu–Fan–Lin–Wang 2004), achieving
//!   quadratic convergence in $O(n^3)$ GPU BLAS-3/LAPACK work per doubling step.
//!
//! All GPU kernels are 100% portable across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.

use core::mem::size_of;

use cubecl::prelude::*;

use crate::blas1::{block_reduce_sum, plane_reduce_params};
use crate::blas3::gemm;
use crate::cholesky::{potrf_uplo, potrs_uplo};
use crate::dense::DenseMatrix;
use crate::descriptors::{Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::geev::{SchurJob, gees};
use crate::lu::{getrf, getrs};
use crate::mat_eq::{lyap, symmetrize_dense_gpu};
use crate::qr::qr_solve_mat;
use crate::spectral_common::{
    cpu_reorder_real_schur_select, dense_to_f64_col_major, dense_transpose_gpu,
    extract_schur_eigenvalues, f64_col_major_to_dense,
};
use crate::types::{DeviceVec, WORKGROUP_SIZE, launch_config_1d};

// ============================================================================
// Public Configuration & Result Types
// ============================================================================

/// Algorithm choice for solving the continuous-time Algebraic Riccati Equation ([`care`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CareMethod {
    /// Automatically choose [`CareMethod::Schur`] for small problems (`n <= 128`) and
    /// [`CareMethod::SignFunction`] for larger problems (`n > 128`).
    #[default]
    Auto,
    /// Laub's (1979) $2n \times 2n$ Hamiltonian real Schur invariant-subspace method.
    Schur,
    /// Roberts (1980) / Byers (1987) 100% GPU-resident Matrix Sign Function iteration.
    SignFunction,
}

/// Configuration for [`care`] and [`dare`].
#[derive(Debug, Clone)]
pub struct RiccatiConfig {
    /// Solver method for [`care`] (ignored by [`dare`], which always uses GPU SDA).
    pub care_method: CareMethod,
    /// Relative convergence tolerance. When `<= 0.0`, defaults to `1e-12` (`f64`) or `1e-5` (`f32`).
    pub tol: f64,
    /// Maximum iterations for iterative solvers (Matrix Sign Function in [`care`] or SDA in
    /// [`dare`]). Default: `100`.
    pub max_iters: usize,
    /// Maximum Kleinman–Newton defect-correction polish iterations after the initial CARE solve
    /// (`0` disables polishing; skipped automatically when the residual already satisfies `tol`).
    /// Default: `2`.
    pub newton_polish_steps: usize,
}

impl Default for RiccatiConfig {
    fn default() -> Self {
        Self {
            care_method: CareMethod::Auto,
            tol: 0.0,
            max_iters: 100,
            newton_polish_steps: 2,
        }
    }
}

/// Solution returned by [`care`] and [`dare`].
pub struct RiccatiResult<R: Runtime, F: Float> {
    /// Stabilizing symmetric solution matrix $X \in \mathbb{R}^{n \times n}$.
    pub x: DenseMatrix<R, F>,
    /// Optimal state-feedback gain matrix $K \in \mathbb{R}^{m \times n}$.
    pub gain: DenseMatrix<R, F>,
    /// Relative Riccati equation residual norm $\|R(X)\|_F / \max(\|Q\|_F, \|X\|_F, 1)$.
    pub residual_norm: f64,
    /// Number of solver iterations performed (Sign Function / SDA iterations, or `1` for Schur).
    pub iterations: usize,
    /// `true` if the solver converged within tolerance.
    pub converged: bool,
}

// ============================================================================
// Portable GPU Helper Kernels
// ============================================================================

/// Assemble the $2n \times 2n$ Hamiltonian matrix
/// $$H = \begin{bmatrix} A & -G \\ -Q & -A^T \end{bmatrix}$$
/// in column-major layout on GPU.
#[cube(launch_unchecked)]
fn assemble_hamiltonian_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    g: &Array<F>,
    q: &Array<F>,
    h: &mut Array<F>,
    n_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let n2 = 2 * n;
    let total = n2 * n2;
    while idx < total {
        let r = idx % n2;
        let c = idx / n2;
        let val = if r < n && c < n {
            a[r + c * n]
        } else if r < n && c >= n {
            -g[r + (c - n) * n]
        } else if r >= n && c < n {
            -q[(r - n) + c * n]
        } else {
            // Bottom-right block is -A^T: entry (r-n, c-n) = -A[c-n, r-n].
            -a[(c - n) + (r - n) * n]
        };
        h[idx] = val;
        idx += stride;
    }
}

/// Extract the $2n \times n$ least-squares system from $W = \operatorname{sign}(H)$:
/// $$L = \begin{bmatrix} W_{12} \\ W_{22} + I \end{bmatrix}, \quad R = -\begin{bmatrix} W_{11} + I \\ W_{21} \end{bmatrix}.$$
#[cube(launch_unchecked)]
fn extract_sign_ls_kernel<F: Float + CubeElement>(
    w: &Array<F>,
    lhs: &mut Array<F>,
    rhs: &mut Array<F>,
    n_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let n2 = 2 * n;
    let total = n2 * n;
    while idx < total {
        let r = idx % n2;
        let c = idx / n2;
        if r < n {
            // Top half: L[r, c] = W[r, c + n], R[r, c] = -(W[r, c] + delta_{r,c})
            lhs[idx] = w[r + (c + n) * n2];
            let mut rv = w[r + c * n2];
            if r == c {
                rv += F::new(1.0);
            }
            rhs[idx] = -rv;
        } else {
            // Bottom half: r2 = r - n; L[r, c] = W[r, c + n] + delta_{r2,c}, R[r, c] = -W[r, c]
            let r2 = r - n;
            let mut lv = w[r + (c + n) * n2];
            if r2 == c {
                lv += F::new(1.0);
            }
            lhs[idx] = lv;
            rhs[idx] = -w[r + c * n2];
        }
        idx += stride;
    }
}

/// Set an $n \times n$ column-major matrix to the identity matrix $I_n$.
#[cube(launch_unchecked)]
fn riccati_set_eye_kernel<F: Float + CubeElement>(a: &mut Array<F>, n_u32: u32) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let total = n * n;
    while idx < total {
        let r = idx % n;
        let c = idx / n;
        a[idx] = if r == c { F::new(1.0) } else { F::new(0.0) };
        idx += stride;
    }
}

/// Elementwise `y = alpha * x + beta * y`.
#[cube(launch_unchecked)]
fn riccati_axpby_kernel<F: Float + CubeElement>(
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

/// Extract diagonal entries `diag[i] = A[i, i]` of a square column-major matrix.
#[cube(launch_unchecked)]
fn riccati_extract_diag_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    diag: &mut Array<F>,
    n_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        diag[i] = a[i + i * n];
        i += stride;
    }
}

/// Add scalar `shift` to the diagonal of an $n \times n$ column-major matrix in place.
#[cube(launch_unchecked)]
fn riccati_add_diag_kernel<F: Float + CubeElement>(a: &mut Array<F>, shift: F, n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        a[i + i * n] += shift;
        i += stride;
    }
}

/// Partial sum of squares for Frobenius norm `||A||_F^2`.
#[cube(launch_unchecked)]
fn riccati_fro_sq_kernel<F: Float + CubeElement>(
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

/// Partial sum of squared differences for `||A - B||_F^2`.
#[cube(launch_unchecked)]
fn riccati_diff_fro_sq_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    b: &Array<F>,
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
        let d = a[idx] - b[idx];
        acc += d * d;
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

fn dense_eye_gpu<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    n: usize,
) -> DenseMatrix<R, F> {
    let out = DenseMatrix::<R, F>::zeros(client, n, n);
    if n == 0 {
        return out;
    }
    let (cc, cd) = launch_config_1d(n * n);
    unsafe {
        riccati_set_eye_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            out.as_array_arg(),
            n as u32,
        );
    }
    out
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
        riccati_axpby_kernel::launch_unchecked::<F, R>(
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
        riccati_fro_sq_kernel::launch_unchecked::<F, R>(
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

fn dense_diff_fro_norm_gpu<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    b: &DenseMatrix<R, F>,
) -> Result<f64> {
    let total = a.nrows() * a.ncols();
    if total == 0 {
        return Ok(0.0);
    }
    let (use_plane, num_warps) = plane_reduce_params(client);
    let num_blocks = total.div_ceil(WORKGROUP_SIZE as usize).clamp(1, 1024);
    let partials = DeviceVec::<R, F>::zeros(client, num_blocks);
    unsafe {
        riccati_diff_fro_sq_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(num_blocks as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            a.as_array_arg(),
            b.as_array_arg(),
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

fn log_abs_det_from_lu_gpu<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    lu: &DenseMatrix<R, F>,
) -> Result<Option<f64>> {
    let n = lu.nrows();
    if n == 0 {
        return Ok(Some(0.0));
    }
    let diag = DeviceVec::<R, F>::zeros(client, n);
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        riccati_extract_diag_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            lu.as_array_arg(),
            diag.as_array_arg(),
            n as u32,
        );
    }
    let host = diag.to_vec(client)?;
    let mut sum = 0.0_f64;
    for v in host {
        let a = num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0).abs();
        if a <= 0.0 || !a.is_finite() {
            return Ok(None);
        }
        sum += a.ln();
    }
    Ok(Some(sum))
}

/// Compute CARE residual matrix $R(X) = A^T X + X A - X G X + Q$ on GPU and its relative norm.
fn care_residual_gpu<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    g: &DenseMatrix<R, F>,
    q: &DenseMatrix<R, F>,
    x: &DenseMatrix<R, F>,
    q_norm: f64,
) -> Result<(DenseMatrix<R, F>, f64)> {
    let n = a.nrows();
    let one = F::new(1.0);
    let zero = F::new(0.0);

    // res = Q + A^T X + X A - X (G X)
    let mut res = q.clone_device(client);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        one,
        a,
        x,
        one,
        &mut res,
    )?;
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        one,
        x,
        a,
        one,
        &mut res,
    )?;
    let mut gx = DenseMatrix::<R, F>::zeros(client, n, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        one,
        g,
        x,
        zero,
        &mut gx,
    )?;
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(-1.0),
        x,
        &gx,
        one,
        &mut res,
    )?;
    let res_sym = symmetrize_dense_gpu(client, &res);
    let r_norm = dense_fro_norm_gpu(client, &res_sym)?;
    let x_norm = dense_fro_norm_gpu(client, x)?;
    let scale = q_norm.max(x_norm).max(1.0);
    Ok((res_sym, r_norm / scale))
}

/// Compute DARE residual norm $\|A^T X A - X - (A^T X B)(R + B^T X B)^{-1}(B^T X A) + Q\|_F / \text{scale}$
/// and optimal gain $K = (R + B^T X B)^{-1} B^T X A$ on GPU.
fn dare_gain_and_residual_gpu<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    b: &DenseMatrix<R, F>,
    q: &DenseMatrix<R, F>,
    r_mat: &DenseMatrix<R, F>,
    x: &DenseMatrix<R, F>,
    q_norm: f64,
) -> Result<(DenseMatrix<R, F>, f64)> {
    let n = a.nrows();
    let m = b.ncols();
    let one = F::new(1.0);
    let zero = F::new(0.0);

    // XB = X * B (`n x m`)
    let mut xb = DenseMatrix::<R, F>::zeros(client, n, m);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        one,
        x,
        b,
        zero,
        &mut xb,
    )?;

    // S = R + B^T * XB (`m x m`, SPD)
    let mut s_mat = r_mat.clone_device(client);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        one,
        b,
        &xb,
        one,
        &mut s_mat,
    )?;
    let mut s_sym = symmetrize_dense_gpu(client, &s_mat);

    // rhs = B^T * X * A = (XB)^T * A (`m x n`)
    let mut btxa = DenseMatrix::<R, F>::zeros(client, m, n);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        one,
        &xb,
        a,
        zero,
        &mut btxa,
    )?;

    // Solve S * K = B^T X A via Cholesky (fallback to LU if mildly ill-conditioned).
    let mut gain = btxa.clone_device(client);
    if potrf_uplo(client, Uplo::Lower, &mut s_sym).is_ok() {
        potrs_uplo(client, Uplo::Lower, &s_sym, &mut gain)?;
    } else {
        let mut s_lu = symmetrize_dense_gpu(client, &s_mat);
        let piv = getrf(client, &mut s_lu)?;
        getrs(client, Transpose::NoTrans, &s_lu, &piv, &mut gain)?;
    }

    // res = Q - X + A^T * (X * A) - (B^T X A)^T * K
    let mut xa = DenseMatrix::<R, F>::zeros(client, n, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        one,
        x,
        a,
        zero,
        &mut xa,
    )?;
    let mut res = q.clone_device(client);
    dense_axpby_gpu(client, F::new(-1.0), x, one, &mut res);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        one,
        a,
        &xa,
        one,
        &mut res,
    )?;
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(-1.0),
        &btxa,
        &gain,
        one,
        &mut res,
    )?;

    let r_norm = dense_fro_norm_gpu(client, &res)?;
    let x_norm = dense_fro_norm_gpu(client, x)?;
    let scale = q_norm.max(x_norm).max(1.0);
    Ok((gain, r_norm / scale))
}

// ============================================================================
// CARE Sub-Solvers: Laub Hamiltonian Schur & GPU Matrix Sign Function
// ============================================================================

fn care_schur_solve<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    h: &DenseMatrix<R, F>,
    n: usize,
) -> Result<DenseMatrix<R, F>> {
    let n2 = 2 * n;
    let schur = gees(client, h, SchurJob::SchurAndVectors)?;
    let u_dev = schur
        .schur_vectors
        .as_ref()
        .expect("SchurAndVectors produces U");

    let mut s_h = dense_to_f64_col_major(client, &schur.schur_form)?;
    let mut u_h = dense_to_f64_col_major(client, u_dev)?;

    let (eigs_re, _) = extract_schur_eigenvalues(n2, &s_h);
    let select: Vec<bool> = eigs_re.iter().map(|&re| re < 0.0).collect();
    let kept = cpu_reorder_real_schur_select(n2, &mut s_h, &mut u_h, &select);
    if kept != n {
        return Err(LibreSparseError::InvalidConfig(format!(
            "care (Schur): Hamiltonian has {kept} eigenvalues in open LHP (expected {n}); \
             system may not be stabilizable/detectable or has imaginary-axis eigenvalues"
        )));
    }

    // Extract U11^T (`n x n`) and U21^T (`n x n`) to solve U11^T * X = U21^T on GPU.
    let mut u11_t = vec![0.0_f64; n * n];
    let mut u21_t = vec![0.0_f64; n * n];
    for c in 0..n {
        for r in 0..n {
            // U11[r, c] = u_h[r + c * n2] -> U11^T[c, r] = u11_t[c + r * n]
            u11_t[c + r * n] = u_h[r + c * n2];
            // U21[r, c] = u_h[(r + n) + c * n2] -> U21^T[c, r] = u21_t[c + r * n]
            u21_t[c + r * n] = u_h[(r + n) + c * n2];
        }
    }

    let mut lhs = f64_col_major_to_dense::<R, F>(client, n, n, &u11_t)?;
    let mut x = f64_col_major_to_dense::<R, F>(client, n, n, &u21_t)?;
    let piv = getrf(client, &mut lhs)?;
    getrs(client, Transpose::NoTrans, &lhs, &piv, &mut x)?;
    Ok(symmetrize_dense_gpu(client, &x))
}

fn care_sign_function_solve<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    h: &DenseMatrix<R, F>,
    n: usize,
    tol: f64,
    max_iters: usize,
) -> Result<(DenseMatrix<R, F>, usize, bool)> {
    let n2 = 2 * n;
    let eye = dense_eye_gpu::<R, F>(client, n2);
    let mut w = h.clone_device(client);

    let mut converged = false;
    let mut iters = 0usize;

    for k in 0..max_iters {
        iters = k + 1;

        let mut w_lu = w.clone_device(client);
        let piv = getrf(client, &mut w_lu)?;

        // Determinantal scaling: gamma = |det(W)|^(-1 / (2n))
        let gamma = match log_abs_det_from_lu_gpu(client, &w_lu)? {
            Some(ld) => {
                let g = (-ld / (n2 as f64)).exp();
                if g.is_finite() && g > 1e-6 && g < 1e6 {
                    g
                } else {
                    1.0
                }
            }
            None => 1.0,
        };

        let mut w_inv = eye.clone_device(client);
        getrs(client, Transpose::NoTrans, &w_lu, &piv, &mut w_inv)?;

        let w_prev = w.clone_device(client);
        let c_w = f_from::<F>(0.5 * gamma);
        let c_inv = f_from::<F>(0.5 / gamma);
        dense_axpby_gpu(client, c_inv, &w_inv, c_w, &mut w);

        let diff = dense_diff_fro_norm_gpu(client, &w, &w_prev)?;
        let w_norm = dense_fro_norm_gpu(client, &w)?.max(1.0);
        if diff / w_norm <= tol {
            converged = true;
            break;
        }
    }

    // Form overdetermined 2n x n least-squares system:
    //   [ W12; W22 + I ] * X = -[ W11 + I; W21 ]
    let lhs = DenseMatrix::<R, F>::zeros(client, n2, n);
    let rhs = DenseMatrix::<R, F>::zeros(client, n2, n);
    let (cc, cd) = launch_config_1d(n2 * n);
    unsafe {
        extract_sign_ls_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            w.as_array_arg(),
            lhs.as_array_arg(),
            rhs.as_array_arg(),
            n as u32,
        );
    }

    let x_raw = qr_solve_mat(client, &lhs, &rhs)?;
    let x = symmetrize_dense_gpu(client, &x_raw);
    Ok((x, iters, converged))
}

// ============================================================================
// Public API: `care` and `dare`
// ============================================================================

/// Solve the continuous-time Algebraic Riccati Equation (CARE):
/// $$A^T X + X A - X B R^{-1} B^T X + Q = 0$$
/// for the unique stabilizing symmetric solution $X \in \mathbb{R}^{n \times n}$ and optimal LQR
/// feedback gain $K = R^{-1} B^T X \in \mathbb{R}^{m \times n}$.
///
/// Requires $A, Q \in \mathbb{R}^{n \times n}$ ($Q = Q^T \succeq 0$),
/// $B \in \mathbb{R}^{n \times m}$, and $R \in \mathbb{R}^{m \times m}$ ($R = R^T \succ 0$),
/// with $(A, B)$ stabilizable and $(A, Q^{1/2})$ detectable.
pub fn care<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    b: &DenseMatrix<R, F>,
    q: &DenseMatrix<R, F>,
    r_mat: &DenseMatrix<R, F>,
    config: &RiccatiConfig,
) -> Result<RiccatiResult<R, F>> {
    let n = a.nrows();
    let m = b.ncols();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "care: A must be square",
            expected: n,
            actual: a.ncols(),
        });
    }
    if b.nrows() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "care: B must have n rows",
            expected: n,
            actual: b.nrows(),
        });
    }
    if q.nrows() != n || q.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "care: Q must be n x n",
            expected: n * n,
            actual: q.nrows() * q.ncols(),
        });
    }
    if r_mat.nrows() != m || r_mat.ncols() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "care: R must be m x m",
            expected: m * m,
            actual: r_mat.nrows() * r_mat.ncols(),
        });
    }
    if n == 0 {
        return Ok(RiccatiResult {
            x: DenseMatrix::zeros(client, 0, 0),
            gain: DenseMatrix::zeros(client, m, 0),
            residual_norm: 0.0,
            iterations: 0,
            converged: true,
        });
    }

    let is_f64 = size_of::<F>() >= 8;
    let tol = if config.tol > 0.0 {
        config.tol
    } else if is_f64 {
        1e-12
    } else {
        1e-5
    };
    let one = F::new(1.0);
    let zero = F::new(0.0);

    let q_sym = symmetrize_dense_gpu(client, q);
    let q_norm = dense_fro_norm_gpu(client, &q_sym)?;

    // Compute R^{-1} B^T (`m x n`) and G = B R^{-1} B^T (`n x n`, symmetric).
    let (r_inv_bt, g_sym) = if m == 0 {
        (
            DenseMatrix::<R, F>::zeros(client, 0, n),
            DenseMatrix::<R, F>::zeros(client, n, n),
        )
    } else {
        let mut r_chol = symmetrize_dense_gpu(client, r_mat);
        potrf_uplo(client, Uplo::Lower, &mut r_chol)?;
        let mut r_inv_bt = dense_transpose_gpu(client, b);
        potrs_uplo(client, Uplo::Lower, &r_chol, &mut r_inv_bt)?;

        let mut g_raw = DenseMatrix::<R, F>::zeros(client, n, n);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            one,
            b,
            &r_inv_bt,
            zero,
            &mut g_raw,
        )?;
        (r_inv_bt, symmetrize_dense_gpu(client, &g_raw))
    };

    // Assemble 2n x 2n Hamiltonian H = [A, -G; -Q, -A^T] on GPU.
    let n2 = 2 * n;
    let h = DenseMatrix::<R, F>::zeros(client, n2, n2);
    let (cc, cd) = launch_config_1d(n2 * n2);
    unsafe {
        assemble_hamiltonian_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            g_sym.as_array_arg(),
            q_sym.as_array_arg(),
            h.as_array_arg(),
            n as u32,
        );
    }

    let method = match config.care_method {
        CareMethod::Auto => {
            if n <= 128 {
                CareMethod::Schur
            } else {
                CareMethod::SignFunction
            }
        }
        other => other,
    };

    let (mut x, iterations, mut converged) = match method {
        CareMethod::Schur | CareMethod::Auto => (care_schur_solve(client, &h, n)?, 1usize, true),
        CareMethod::SignFunction => {
            care_sign_function_solve(client, &h, n, tol, config.max_iters.max(1))?
        }
    };

    let (mut res_mat, mut rel_res) = care_residual_gpu(client, a, &g_sym, &q_sym, &x, q_norm)?;

    // Optional Kleinman-Newton defect-correction polish:
    //   A_cl = A - G * X
    //   A_cl^T * dX + dX * A_cl + R(X) = 0  (solved via `lyap(A_cl^T, R(X))`)
    if rel_res > tol && config.newton_polish_steps > 0 {
        for _ in 0..config.newton_polish_steps {
            let mut a_cl = a.clone_device(client);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(-1.0),
                &g_sym,
                &x,
                one,
                &mut a_cl,
            )?;
            let a_cl_t = dense_transpose_gpu(client, &a_cl);
            let Ok(dx) = lyap(client, &a_cl_t, &res_mat) else {
                break;
            };
            let mut x_cand = x.clone_device(client);
            dense_axpby_gpu(client, one, &dx, one, &mut x_cand);
            let x_cand = symmetrize_dense_gpu(client, &x_cand);
            let (cand_res_mat, cand_rel_res) =
                care_residual_gpu(client, a, &g_sym, &q_sym, &x_cand, q_norm)?;
            if cand_rel_res < rel_res {
                x = x_cand;
                res_mat = cand_res_mat;
                rel_res = cand_rel_res;
                if rel_res <= tol {
                    break;
                }
            } else {
                break;
            }
        }
    }

    // Optimal feedback gain K = R^{-1} B^T X (`m x n`).
    let mut gain = DenseMatrix::<R, F>::zeros(client, m, n);
    if m > 0 {
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            one,
            &r_inv_bt,
            &x,
            zero,
            &mut gain,
        )?;
    }

    if rel_res <= tol * 100.0 {
        converged = true;
    }

    Ok(RiccatiResult {
        x,
        gain,
        residual_norm: rel_res,
        iterations,
        converged,
    })
}

/// Solve the discrete-time Algebraic Riccati Equation (DARE):
/// $$A^T X A - X - (A^T X B)(R + B^T X B)^{-1}(B^T X A) + Q = 0$$
/// for the unique stabilizing symmetric solution $X \in \mathbb{R}^{n \times n}$ and optimal
/// discrete-time LQR feedback gain $K = (R + B^T X B)^{-1} B^T X A \in \mathbb{R}^{m \times n}$.
///
/// Uses the 100% GPU-resident Structure-Preserving Doubling Algorithm (SDA, Chu–Fan–Lin–Wang 2004),
/// which achieves quadratic convergence using only GPU `gemm` and `getrf`/`getrs` calls.
pub fn dare<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    b: &DenseMatrix<R, F>,
    q: &DenseMatrix<R, F>,
    r_mat: &DenseMatrix<R, F>,
    config: &RiccatiConfig,
) -> Result<RiccatiResult<R, F>> {
    let n = a.nrows();
    let m = b.ncols();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "dare: A must be square",
            expected: n,
            actual: a.ncols(),
        });
    }
    if b.nrows() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "dare: B must have n rows",
            expected: n,
            actual: b.nrows(),
        });
    }
    if q.nrows() != n || q.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "dare: Q must be n x n",
            expected: n * n,
            actual: q.nrows() * q.ncols(),
        });
    }
    if r_mat.nrows() != m || r_mat.ncols() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "dare: R must be m x m",
            expected: m * m,
            actual: r_mat.nrows() * r_mat.ncols(),
        });
    }
    if n == 0 {
        return Ok(RiccatiResult {
            x: DenseMatrix::zeros(client, 0, 0),
            gain: DenseMatrix::zeros(client, m, 0),
            residual_norm: 0.0,
            iterations: 0,
            converged: true,
        });
    }

    let is_f64 = size_of::<F>() >= 8;
    let tol = if config.tol > 0.0 {
        config.tol
    } else if is_f64 {
        1e-12
    } else {
        1e-5
    };
    let max_iters = config.max_iters.max(1);
    let one = F::new(1.0);
    let zero = F::new(0.0);

    let q_sym = symmetrize_dense_gpu(client, q);
    let q_norm = dense_fro_norm_gpu(client, &q_sym)?;
    let r_sym = symmetrize_dense_gpu(client, r_mat);

    // G_0 = B R^{-1} B^T (`n x n`, symmetric PSD)
    let mut g_k = if m == 0 {
        DenseMatrix::<R, F>::zeros(client, n, n)
    } else {
        let mut r_chol = r_sym.clone_device(client);
        potrf_uplo(client, Uplo::Lower, &mut r_chol)?;
        let mut r_inv_bt = dense_transpose_gpu(client, b);
        potrs_uplo(client, Uplo::Lower, &r_chol, &mut r_inv_bt)?;
        let mut g_raw = DenseMatrix::<R, F>::zeros(client, n, n);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            one,
            b,
            &r_inv_bt,
            zero,
            &mut g_raw,
        )?;
        symmetrize_dense_gpu(client, &g_raw)
    };

    let mut a_k = a.clone_device(client);
    let mut h_k = q_sym.clone_device(client);

    // Reusable GPU scratch buffers for SDA.
    let mut m_lu = DenseMatrix::<R, F>::zeros(client, n, n);
    let mut tmp_n = DenseMatrix::<R, F>::zeros(client, n, n);
    let mut a_next = DenseMatrix::<R, F>::zeros(client, n, n);

    let mut converged = false;
    let mut iters = 0usize;

    for k in 0..max_iters {
        iters = k + 1;

        // M_k = I + G_k * H_k
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            one,
            &g_k,
            &h_k,
            zero,
            &mut m_lu,
        )?;
        let (cc_d, cd_d) = launch_config_1d(n);
        unsafe {
            riccati_add_diag_kernel::launch_unchecked::<F, R>(
                client,
                cc_d,
                cd_d,
                m_lu.as_array_arg(),
                one,
                n as u32,
            );
        }

        let piv = getrf(client, &mut m_lu)?;

        // P_k = M_k^{-1} * A_k
        let mut p_k = a_k.clone_device(client);
        getrs(client, Transpose::NoTrans, &m_lu, &piv, &mut p_k)?;

        // W_G = M_k^{-1} * G_k
        let mut w_g = g_k.clone_device(client);
        getrs(client, Transpose::NoTrans, &m_lu, &piv, &mut w_g)?;

        // A_{k+1} = A_k * P_k
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            one,
            &a_k,
            &p_k,
            zero,
            &mut a_next,
        )?;

        // H_{k+1} = H_k + A_k^T * (H_k * P_k)
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            one,
            &h_k,
            &p_k,
            zero,
            &mut tmp_n,
        )?;
        let mut h_next = h_k.clone_device(client);
        gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            one,
            &a_k,
            &tmp_n,
            one,
            &mut h_next,
        )?;
        let h_next = symmetrize_dense_gpu(client, &h_next);

        // G_{k+1} = G_k + (A_k * W_G) * A_k^T
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            one,
            &a_k,
            &w_g,
            zero,
            &mut tmp_n,
        )?;
        let mut g_next = g_k.clone_device(client);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::Trans,
            one,
            &tmp_n,
            &a_k,
            one,
            &mut g_next,
        )?;
        let g_next = symmetrize_dense_gpu(client, &g_next);

        let diff_h = dense_diff_fro_norm_gpu(client, &h_next, &h_k)?;
        let h_norm = dense_fro_norm_gpu(client, &h_next)?.max(1.0);
        let a_norm = dense_fro_norm_gpu(client, &a_next)?;

        core::mem::swap(&mut a_k, &mut a_next);
        h_k = h_next;
        g_k = g_next;

        if diff_h / h_norm <= tol && (a_norm <= tol.sqrt() || diff_h == 0.0) {
            converged = true;
            break;
        }
    }

    let (gain, rel_res) = if m == 0 {
        // Pure discrete Lyapunov fallback residual: ||A^T X A - X + Q||_F / scale
        let mut xa = DenseMatrix::<R, F>::zeros(client, n, n);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            one,
            &h_k,
            a,
            zero,
            &mut xa,
        )?;
        let mut res = q_sym.clone_device(client);
        dense_axpby_gpu(client, F::new(-1.0), &h_k, one, &mut res);
        gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            one,
            a,
            &xa,
            one,
            &mut res,
        )?;
        let r_norm = dense_fro_norm_gpu(client, &res)?;
        let x_norm = dense_fro_norm_gpu(client, &h_k)?;
        (
            DenseMatrix::zeros(client, 0, n),
            r_norm / q_norm.max(x_norm).max(1.0),
        )
    } else {
        dare_gain_and_residual_gpu(client, a, b, &q_sym, &r_sym, &h_k, q_norm)?
    };

    if rel_res <= tol * 100.0 {
        converged = true;
    }

    Ok(RiccatiResult {
        x: h_k,
        gain,
        residual_norm: rel_res,
        iterations: iters,
        converged,
    })
}
