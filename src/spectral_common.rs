//! Shared types, portable GPU helpers, and small-dimension `f64` dense spectral kernels used by
//! Tier 9 sparse eigensolvers ([`crate::lobpcg`], [`crate::krylov_eigen`], [`crate::shift_invert`])
//! and randomized SVD ([`crate::rsvd`]).
//!
//! All GPU kernels in this module are strictly portable across CUDA, Vulkan SPIR-V, and
//! WebGPU/WGSL: pure-`u32` PRNG (no `u64` in shaders), zero float atomics, `<= 6` storage buffers,
//! and `<= 4 KB` shared memory.

use core::mem::size_of;

use cubecl::prelude::*;

use crate::blas1::{REDUCE_BLOCK_SIZE, block_reduce_sum, plane_reduce_params};
use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::qr::{geqrf, ormqr};
use crate::types::{DeviceVec, MAX_GRID_BLOCKS, launch_config_1d};

// ============================================================================
// Public Spectral Enums & Result Containers
// ============================================================================

/// Which part of the real spectrum to compute for symmetric sparse eigensolvers
/// ([`crate::lobpcg_solve`], [`crate::lanczos_eig`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EigenTarget {
    /// Smallest algebraic eigenvalues ($\lambda_0 \le \lambda_1 \le \dots$).
    SmallestAlgebraic,
    /// Largest algebraic eigenvalues ($\lambda_0 \ge \lambda_1 \ge \dots$).
    LargestAlgebraic,
    /// Largest magnitude eigenvalues ($|\lambda_0| \ge |\lambda_1| \ge \dots$).
    LargestMagnitude,
    /// Smallest magnitude eigenvalues ($|\lambda_0| \le |\lambda_1| \le \dots$).
    SmallestMagnitude,
}

/// Which part of the complex spectrum to compute for non-symmetric sparse eigensolvers
/// ([`crate::arnoldi_eig`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NonSymEigenTarget {
    /// Largest magnitude ($|\lambda|$ descending, ARPACK `"LM"`).
    LargestMagnitude,
    /// Smallest magnitude ($|\lambda|$ ascending, ARPACK `"SM"`).
    SmallestMagnitude,
    /// Largest real part ($\operatorname{Re}(\lambda)$ descending, ARPACK `"LR"`).
    LargestReal,
    /// Smallest real part ($\operatorname{Re}(\lambda)$ ascending, ARPACK `"SR"`).
    SmallestReal,
    /// Largest imaginary magnitude ($|\operatorname{Im}(\lambda)|$ descending, ARPACK `"LI"`).
    LargestImag,
}

/// Result of a symmetric sparse iterative eigensolver (`LOBPCG`, Thick-Restart Lanczos, or
/// symmetric Shift-and-Invert).
pub struct SparseEigenResult<R: Runtime, F: Float> {
    /// Computed eigenvalues sorted according to the requested [`EigenTarget`] (or distance from
    /// shift $\sigma$ for shift-and-invert).
    pub eigenvalues: Vec<f64>,
    /// Column-major GPU matrix (`n x k`) whose column `j` is the eigenvector corresponding to
    /// `eigenvalues[j]` (Euclidean-orthonormal for standard problems, $B$-orthonormal for
    /// generalized $A x = \lambda B x$).
    pub eigenvectors: DenseMatrix<R, F>,
    /// Residual 2-norms $\|A x_j - \lambda_j B x_j\|_2$ for each returned eigenpair.
    pub residual_norms: Vec<f64>,
    /// `true` if all requested eigenpairs met the convergence tolerance.
    pub converged: bool,
    /// Number of eigenpairs that satisfied the convergence tolerance.
    pub num_converged: usize,
    /// Number of outer iterations / restarts executed.
    pub iterations: usize,
    /// Total single-vector equivalent operator applications of `A`.
    pub matvecs: usize,
}

/// Result of a non-symmetric sparse iterative eigensolver (Krylov–Schur / Arnoldi or non-symmetric
/// Shift-and-Invert).
///
/// Complex conjugate eigenpairs $(\alpha + i \beta, \alpha - i \beta)$ follow the standard LAPACK
/// `dgeev` real-storage convention:
/// - If `eigenvalues_im[j] == 0.0`, column `j` of `eigenvectors` is the real eigenvector.
/// - If `eigenvalues_im[j] > 0.0`, `eigenvalues_im[j + 1] == -eigenvalues_im[j]` and columns `j`
///   and `j + 1` of `eigenvectors` hold the real and imaginary parts $(v_r, v_i)$ of the conjugate
///   eigenvector pair $v_r \pm i v_i$.
pub struct NonSymEigenResult<R: Runtime, F: Float> {
    /// Real parts of the computed eigenvalues.
    pub eigenvalues_re: Vec<f64>,
    /// Imaginary parts of the computed eigenvalues (conjugate pairs stored consecutively as
    /// `+im, -im`).
    pub eigenvalues_im: Vec<f64>,
    /// Column-major GPU matrix (`n x ncols`) storing real and complex-pair eigenvectors using
    /// LAPACK `dgeev` packing.
    pub eigenvectors: DenseMatrix<R, F>,
    /// Residual 2-norms for each returned eigenpair.
    pub residual_norms: Vec<f64>,
    /// `true` if all requested eigenpairs met the convergence tolerance.
    pub converged: bool,
    /// Number of eigenpairs that satisfied the convergence tolerance.
    pub num_converged: usize,
    /// Number of Krylov–Schur restart cycles executed.
    pub iterations: usize,
    /// Total single-vector operator applications of `A`.
    pub matvecs: usize,
}

// ============================================================================
// Portable GPU Helper Kernels (Pure-u32 Box-Muller PRNG, Block Residuals, Norms)
// ============================================================================

/// Pure-`u32` finalizer hash (MurmurHash3 fmix32) — 100% WebGPU/WGSL portable (no `u64`).
#[cube]
#[allow(clippy::assign_op_pattern)]
fn hash_u32(x_in: u32) -> u32 {
    let mut x = x_in;
    x = x ^ (x >> 16u32);
    x = x * 0x7feb_352du32;
    x = x ^ (x >> 15u32);
    x = x * 0x846c_a68bu32;
    x = x ^ (x >> 16u32);
    x
}

/// Deterministic GPU standard-normal `N(0, 1)` fill via pure-`u32` hash + Box–Muller transform.
///
/// Transcendentals (`ln`, `cos`, `sqrt`) execute in `f32` before casting to `F` because Vulkan
/// SPIR-V `GLSL.std.450` restricts `Log`/`Cos` to 16/32-bit floats (not `f64`).
#[cube(launch_unchecked)]
fn fill_gaussian_1d_kernel<F: Float>(
    out: &mut Array<F>,
    len_u32: u32,
    seed_lo: u32,
    seed_hi: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let len = len_u32 as usize;
    let inv_u32 = f32::new(2.3283064e-10); // 2^-32
    let eps = f32::new(1.0e-7);
    let one_minus_eps = f32::new(1.0) - eps;
    let two_pi = f32::new(6.2831855);
    let neg_two = f32::new(-2.0);

    while idx < len {
        let i = idx as u32;
        let h1 = hash_u32((i * 2u32) ^ seed_lo ^ hash_u32(seed_hi + i));
        let h2 = hash_u32((i * 2u32 + 1u32) ^ seed_hi ^ hash_u32(seed_lo ^ (i * 0x9e37_79b9u32)));
        let u1 = f32::cast_from(h1) * inv_u32 * one_minus_eps + eps;
        let u2 = f32::cast_from(h2) * inv_u32;
        let r = f32::sqrt(neg_two * f32::ln(u1));
        let theta = two_pi * u2;
        out[idx] = F::cast_from(r * f32::cos(theta));
        idx += stride;
    }
}

/// Deterministic GPU standard-normal `N(0, 1)` fill for a column-major matrix (`nrows x ncols`, `ld`).
#[cube(launch_unchecked)]
fn fill_gaussian_mat_kernel<F: Float>(
    out: &mut Array<F>,
    nrows_u32: u32,
    ncols_u32: u32,
    ld_u32: u32,
    seed_lo: u32,
    seed_hi: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = nrows_u32 as usize;
    let total = m * (ncols_u32 as usize);
    let ld = ld_u32 as usize;
    let inv_u32 = f32::new(2.3283064e-10);
    let eps = f32::new(1.0e-7);
    let one_minus_eps = f32::new(1.0) - eps;
    let two_pi = f32::new(6.2831855);
    let neg_two = f32::new(-2.0);

    while idx < total {
        let col = idx / m;
        let row = idx - col * m;
        let i = idx as u32;
        let h1 = hash_u32((i * 2u32) ^ seed_lo ^ hash_u32(seed_hi + i));
        let h2 = hash_u32((i * 2u32 + 1u32) ^ seed_hi ^ hash_u32(seed_lo ^ (i * 0x9e37_79b9u32)));
        let u1 = f32::cast_from(h1) * inv_u32 * one_minus_eps + eps;
        let u2 = f32::cast_from(h2) * inv_u32;
        let r = f32::sqrt(neg_two * f32::ln(u1));
        let theta = two_pi * u2;
        out[row + col * ld] = F::cast_from(r * f32::cos(theta));
        idx += stride;
    }
}

/// Allocate and fill a GPU vector of length `n` with deterministic standard-normal `N(0, 1)` draws.
pub(crate) fn random_gaussian_vec<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    n: usize,
    seed: u64,
) -> DeviceVec<R, F> {
    let out = DeviceVec::<R, F>::uninit(client, n);
    if n > 0 {
        let (cc, cd) = launch_config_1d(n);
        unsafe {
            fill_gaussian_1d_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                out.as_array_arg(),
                n as u32,
                (seed & 0xFFFF_FFFF) as u32,
                (seed >> 32) as u32,
            );
        }
    }
    out
}

/// Allocate and fill a tightly packed `nrows x ncols` GPU matrix with deterministic `N(0, 1)` draws.
pub(crate) fn random_gaussian_matrix<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    nrows: usize,
    ncols: usize,
    seed: u64,
) -> DenseMatrix<R, F> {
    let out = DenseMatrix::<R, F>::uninit(client, nrows, ncols);
    let total = nrows * ncols;
    if total > 0 {
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            fill_gaussian_mat_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                out.as_array_arg(),
                nrows as u32,
                ncols as u32,
                out.ld() as u32,
                (seed & 0xFFFF_FFFF) as u32,
                (seed >> 32) as u32,
            );
        }
    }
    out
}

/// Transpose column-major `src` (`m x n`, `ld_src`) into tightly packed `dst` (`n x m`, `ld = n`).
#[cube(launch_unchecked)]
fn spectral_transpose_kernel<F: Float>(
    src: &Array<F>,
    dst: &mut Array<F>,
    m_u32: u32,
    n_u32: u32,
    ld_src_u32: u32,
) {
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let ld_src = ld_src_u32 as usize;
    let total = m * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let c = idx / m;
        let r = idx - c * m;
        dst[c + r * n] = src[r + c * ld_src];
        idx += stride;
    }
}

/// Transpose `src` (`m x n`) into a new tightly packed `n x m` [`DenseMatrix`] on GPU.
pub(crate) fn dense_transpose_gpu<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &DenseMatrix<R, F>,
) -> DenseMatrix<R, F> {
    let m = src.nrows();
    let n = src.ncols();
    let dst = DenseMatrix::<R, F>::uninit(client, n, m);
    let total = m * n;
    if total > 0 {
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            spectral_transpose_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                src.as_array_arg(),
                dst.as_array_arg(),
                m as u32,
                n as u32,
                src.ld() as u32,
            );
        }
    }
    dst
}

/// Fill an `m x k` (`m >= k`) matrix with the first `k` columns of the `m x m` identity matrix.
#[cube(launch_unchecked)]
fn thin_identity_kernel<F: Float>(out: &mut Array<F>, m_u32: u32, k_u32: u32, ld_u32: u32) {
    let m = m_u32 as usize;
    let k = k_u32 as usize;
    let ld = ld_u32 as usize;
    let total = m * k;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let c = idx / m;
        let r = idx - c * m;
        out[r + c * ld] = if r == c { F::new(1.0) } else { F::new(0.0) };
        idx += stride;
    }
}

/// Extract upper-triangular `R` (`k x k`, tightly packed) from a `geqrf` matrix (`m x k`, `ld_qr`).
#[cube(launch_unchecked)]
fn extract_upper_r_small_kernel<F: Float>(
    qr: &Array<F>,
    r_out: &mut Array<F>,
    k_u32: u32,
    ld_qr_u32: u32,
) {
    let k = k_u32 as usize;
    let ld_qr = ld_qr_u32 as usize;
    let total = k * k;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let c = idx / k;
        let r = idx - c * k;
        r_out[r + c * k] = if r <= c {
            qr[r + c * ld_qr]
        } else {
            F::new(0.0)
        };
        idx += stride;
    }
}

/// Host `f64` upper-triangular Cholesky factorization `G = R^T R` (column-major `k x k`).
///
/// Returns `Some((R, diag_min, diag_max))` on success, or `None` if any pivot is non-positive or
/// non-finite.
fn cpu_cholesky_upper(k: usize, g: &[f64]) -> Option<(Vec<f64>, f64, f64)> {
    let mut r = vec![0.0f64; k * k];
    let mut d_min = f64::INFINITY;
    let mut d_max = 0.0f64;
    for j in 0..k {
        for i in 0..j {
            let mut sum = 0.5 * (g[i + j * k] + g[j + i * k]);
            for t in 0..i {
                sum -= r[t + i * k] * r[t + j * k];
            }
            let diag = r[i + i * k];
            if diag <= 0.0 || !diag.is_finite() {
                return None;
            }
            r[i + j * k] = sum / diag;
        }
        let mut diag_sq = g[j + j * k];
        for t in 0..j {
            let v = r[t + j * k];
            diag_sq -= v * v;
        }
        if !diag_sq.is_finite() || diag_sq <= 0.0 {
            return None;
        }
        let diag = diag_sq.sqrt();
        r[j + j * k] = diag;
        d_min = d_min.min(diag);
        d_max = d_max.max(diag);
    }
    if d_max <= 0.0 || !d_max.is_finite() {
        return None;
    }
    Some((r, d_min, d_max))
}

/// Invert a `k x k` upper-triangular column-major matrix `R` in `f64`.
fn cpu_invert_upper_tri(k: usize, r: &[f64]) -> Option<Vec<f64>> {
    let mut inv = vec![0.0f64; k * k];
    for j in 0..k {
        let diag = r[j + j * k];
        if diag.abs() <= 1.0e-300 || !diag.is_finite() {
            return None;
        }
        inv[j + j * k] = 1.0 / diag;
        for i in (0..j).rev() {
            let mut sum = 0.0f64;
            for t in (i + 1)..=j {
                sum += r[i + t * k] * inv[t + j * k];
            }
            let d_i = r[i + i * k];
            if d_i.abs() <= 1.0e-300 || !d_i.is_finite() {
                return None;
            }
            inv[i + j * k] = -sum / d_i;
        }
    }
    Some(inv)
}

/// Multiply two `k x k` upper-triangular column-major matrices: `C = A * B`.
fn cpu_upper_tri_mul(k: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0f64; k * k];
    for j in 0..k {
        for i in 0..=j {
            let mut sum = 0.0f64;
            for t in i..=j {
                sum += a[i + t * k] * b[t + j * k];
            }
            c[i + j * k] = sum;
        }
    }
    c
}

/// Compute thin QR orthonormalization of tall-skinny `y` (`m x k`, `m >= k`) on GPU, returning
/// `(Q, Option<R_host_f64>)`.
///
/// Uses BLAS-3 **Cholesky-QR2** (Yamamoto et al. 2015) whenever `m >= 4 * k && k <= 128` and
/// `Y` is well-conditioned ($\kappa(Y) \ll \epsilon^{-1/2}$), replacing `k` sequential panel
/// reductions with 2–4 tall-skinny Split-K GEMMs. Automatically falls back to Householder
/// [`geqrf`] + [`ormqr`] on unmodified `y` whenever `Y` is ill-conditioned or rank-deficient.
///
/// When `strict_ortho` is `false` (intermediate subspace power iterations), a single Cholesky-QR
/// pass is accepted if `cond(Y) < 20` (`f64`) / `< 4` (`f32`); otherwise Pass 2 always runs for
/// full machine-precision orthogonality $\|Q^T Q - I\|_F = O(\epsilon)$.
#[allow(clippy::type_complexity)]
pub(crate) fn thin_qr_orthonormalize_host_r<
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
>(
    client: &ComputeClient<R>,
    y: &mut DenseMatrix<R, F>,
    want_r: bool,
    strict_ortho: bool,
) -> Result<(DenseMatrix<R, F>, Option<Vec<f64>>)> {
    let m = y.nrows();
    let k = y.ncols();
    if m < k {
        return Err(LibreSparseError::InvalidConfig(format!(
            "thin_qr_orthonormalize requires m >= k (got {m} x {k})"
        )));
    }
    if m == 0 || k == 0 {
        let q = DenseMatrix::<R, F>::zeros(client, m, k);
        return Ok((q, if want_r { Some(Vec::new()) } else { None }));
    }

    // Fast BLAS-3 Cholesky-QR2 path for tall-skinny matrices (leaves `y` intact on fallback).
    if m >= 4 * k && k <= 128 {
        let is_f32 = size_of::<F>() <= 4;
        // Require kappa(Y) safely below eps^{-1/2}: 1e6 for f64 (eps^{-1/2} ~ 6.7e7),
        // 1e2 for f32 (eps^{-1/2} ~ 2.9e3).
        let cond_floor = if is_f32 { 1.0e-2 } else { 1.0e-6 };
        let single_pass_floor = if is_f32 { 0.25 } else { 0.05 };

        let mut g_dev = DenseMatrix::<R, F>::uninit(client, k, k);
        crate::blas3::gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            F::new(1.0),
            y,
            y,
            F::new(0.0),
            &mut g_dev,
        )?;
        let g1 = dense_to_f64_col_major(client, &g_dev)?;

        if let Some((r1, d_min1, d_max1)) = cpu_cholesky_upper(k, &g1)
            && d_min1 > cond_floor * d_max1
            && let Some(r1_inv) = cpu_invert_upper_tri(k, &r1)
        {
            let r1_inv_dev = f64_col_major_to_dense::<R, F>(client, k, k, &r1_inv)?;
            let mut q1 = DenseMatrix::<R, F>::uninit(client, m, k);
            crate::blas3::gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                y,
                &r1_inv_dev,
                F::new(0.0),
                &mut q1,
            )?;

            if !strict_ortho && !want_r && d_min1 > single_pass_floor * d_max1 {
                return Ok((q1, None));
            }

            // Pass 2: re-orthonormalize Q1 for machine-precision orthogonality ||Q^T Q - I|| ~ eps.
            crate::blas3::gemm(
                client,
                Transpose::Trans,
                Transpose::NoTrans,
                F::new(1.0),
                &q1,
                &q1,
                F::new(0.0),
                &mut g_dev,
            )?;
            let g2 = dense_to_f64_col_major(client, &g_dev)?;
            if let Some((r2, d_min2, d_max2)) = cpu_cholesky_upper(k, &g2)
                && d_min2 > 1.0e-3 * d_max2
                && let Some(r2_inv) = cpu_invert_upper_tri(k, &r2)
            {
                let r2_inv_dev = f64_col_major_to_dense::<R, F>(client, k, k, &r2_inv)?;
                let mut q2 = DenseMatrix::<R, F>::uninit(client, m, k);
                crate::blas3::gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    F::new(1.0),
                    &q1,
                    &r2_inv_dev,
                    F::new(0.0),
                    &mut q2,
                )?;
                let r_host = if want_r {
                    Some(cpu_upper_tri_mul(k, &r2, &r1))
                } else {
                    None
                };
                return Ok((q2, r_host));
            }
        }
    }

    // Unconditionally stable Householder QR fallback.
    let tau = geqrf(client, y)?;
    let r_host = if want_r {
        let r_out = DenseMatrix::<R, F>::uninit(client, k, k);
        let (cc, cd) = launch_config_1d(k * k);
        unsafe {
            extract_upper_r_small_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                y.as_array_arg(),
                r_out.as_array_arg(),
                k as u32,
                y.ld() as u32,
            );
        }
        Some(dense_to_f64_col_major(client, &r_out)?)
    } else {
        None
    };

    let mut q = DenseMatrix::<R, F>::uninit(client, m, k);
    let (cc, cd) = launch_config_1d(m * k);
    unsafe {
        thin_identity_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            q.as_array_arg(),
            m as u32,
            k as u32,
            q.ld() as u32,
        );
    }
    ormqr(client, Transpose::NoTrans, y, &tau, &mut q)?;
    Ok((q, r_host))
}

/// Compute thin QR orthonormalization of tall-skinny `y` (`m x k`, `m >= k`) on GPU, returning
/// GPU `(Q, Option<R>)`.
#[allow(dead_code, clippy::type_complexity)]
pub(crate) fn thin_qr_orthonormalize<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    y: &mut DenseMatrix<R, F>,
    want_r: bool,
) -> Result<(DenseMatrix<R, F>, Option<DenseMatrix<R, F>>)> {
    let k = y.ncols();
    let (q, r_host) = thin_qr_orthonormalize_host_r(client, y, want_r, true)?;
    let r_mat = match r_host {
        Some(r_f64) => Some(f64_col_major_to_dense::<R, F>(client, k, k, &r_f64)?),
        None => None,
    };
    Ok((q, r_mat))
}

/// Convert an `f64` value into scalar type `F` without losing `f64` precision.
#[inline]
pub(crate) fn f64_to_scalar<F: Float + num_traits::Float>(v: f64) -> F {
    <F as num_traits::NumCast>::from(v).unwrap_or_else(|| F::new(v as f32))
}

/// Fused LOBPCG block residual: `R[:, j] = AX[:, j] - lambda[j] * BX[:, j]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn block_residual_kernel<F: Float>(
    ax: &Array<F>,
    bx: &Array<F>,
    lambdas: &Array<F>,
    r_out: &mut Array<F>,
    n_u32: u32,
    k_u32: u32,
    ld_ax_u32: u32,
    ld_bx_u32: u32,
    ld_r_u32: u32,
) {
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let ld_ax = ld_ax_u32 as usize;
    let ld_bx = ld_bx_u32 as usize;
    let ld_r = ld_r_u32 as usize;
    let total = n * k;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let col = idx / n;
        let row = idx - col * n;
        let lam = lambdas[col];
        r_out[row + col * ld_r] = ax[row + col * ld_ax] - lam * bx[row + col * ld_bx];
        idx += stride;
    }
}

/// Compute `R[:, j] = AX[:, j] - lambdas[j] * BX[:, j]` on GPU in a single launch.
pub(crate) fn compute_block_residual<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    ax: &DenseMatrix<R, F>,
    bx: &DenseMatrix<R, F>,
    lambdas: &[f64],
    r_out: &mut DenseMatrix<R, F>,
) -> Result<()> {
    let n = ax.nrows();
    let k = ax.ncols();
    if lambdas.len() != k || bx.nrows() != n || bx.ncols() != k || r_out.nrows() != n || r_out.ncols() != k {
        return Err(LibreSparseError::DimensionMismatch {
            context: "compute_block_residual",
            expected: n * k,
            actual: r_out.nrows() * r_out.ncols(),
        });
    }
    if n == 0 || k == 0 {
        return Ok(());
    }
    let lam_f: Vec<F> = lambdas.iter().map(|&v| f64_to_scalar::<F>(v)).collect();
    let lam_dev = DeviceVec::<R, F>::from_slice(client, &lam_f);
    let (cc, cd) = launch_config_1d(n * k);
    unsafe {
        block_residual_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            ax.as_array_arg(),
            bx.as_array_arg(),
            lam_dev.as_array_arg(),
            r_out.as_array_arg(),
            n as u32,
            k as u32,
            ax.ld() as u32,
            bx.ld() as u32,
            r_out.ld() as u32,
        );
    }
    Ok(())
}

/// Gather selected columns `cols[0..k_out]` of `src` into tightly packed `dst` (`n x k_out`).
#[cube(launch_unchecked)]
fn gather_cols_kernel<F: Float>(
    src: &Array<F>,
    cols: &Array<u32>,
    dst: &mut Array<F>,
    n_u32: u32,
    k_out_u32: u32,
    ld_src_u32: u32,
    ld_dst_u32: u32,
) {
    let n = n_u32 as usize;
    let k_out = k_out_u32 as usize;
    let ld_src = ld_src_u32 as usize;
    let ld_dst = ld_dst_u32 as usize;
    let total = n * k_out;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let out_c = idx / n;
        let row = idx - out_c * n;
        let src_c = cols[out_c] as usize;
        dst[row + out_c * ld_dst] = src[row + src_c * ld_src];
        idx += stride;
    }
}

/// Gather selected column indices from `src` into a new tightly packed [`DenseMatrix`] on GPU.
pub(crate) fn gather_dense_cols<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &DenseMatrix<R, F>,
    cols: &[usize],
) -> Result<DenseMatrix<R, F>> {
    let n = src.nrows();
    let k_out = cols.len();
    for &c in cols {
        if c >= src.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "gather_dense_cols",
                expected: src.ncols(),
                actual: c,
            });
        }
    }
    let dst = DenseMatrix::<R, F>::uninit(client, n, k_out);
    if n == 0 || k_out == 0 {
        return Ok(dst);
    }
    let cols_u32: Vec<u32> = cols.iter().map(|&c| c as u32).collect();
    let cols_handle = client.create_from_slice(u32::as_bytes(&cols_u32));
    let (cc, cd) = launch_config_1d(n * k_out);
    unsafe {
        gather_cols_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            src.as_array_arg(),
            ArrayArg::from_raw_parts(cols_handle, k_out),
            dst.as_array_arg(),
            n as u32,
            k_out as u32,
            src.ld() as u32,
            dst.ld() as u32,
        );
    }
    Ok(dst)
}

/// One-CTA-per-column squared Euclidean norm reduction for `k` columns of `mat` (`n x k`).
#[cube(launch_unchecked)]
fn dense_col_norms_sq_kernel<F: Float>(
    mat: &Array<F>,
    out_sq: &mut Array<F>,
    n_u32: u32,
    ld_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let col = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;
    let base = col * ld;

    let mut acc = F::new(0.0);
    let mut row = tid;
    while row < n {
        let v = mat[base + row];
        acc += v * v;
        row += block_size;
    }

    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if tid == 0 {
        out_sq[col] = total;
    }
}

/// Compute Euclidean 2-norms of all `k` columns of `mat` in one GPU launch + single `k`-float read.
pub(crate) fn dense_col_norms<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    mat: &DenseMatrix<R, F>,
) -> Result<Vec<f64>> {
    let n = mat.nrows();
    let k = mat.ncols();
    if k == 0 {
        return Ok(Vec::new());
    }
    if n == 0 {
        return Ok(vec![0.0; k]);
    }
    if k <= MAX_GRID_BLOCKS as usize {
        let out_sq = DeviceVec::<R, F>::uninit(client, k);
        let (use_plane, num_warps) = plane_reduce_params(client);
        unsafe {
            dense_col_norms_sq_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(k as u32, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                mat.as_array_arg(),
                out_sq.as_array_arg(),
                n as u32,
                mat.ld() as u32,
                REDUCE_BLOCK_SIZE as usize,
                use_plane,
                num_warps,
            );
        }
        let sq = out_sq.to_vec(client)?;
        Ok(sq
            .into_iter()
            .map(|v| {
                let x = num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0);
                x.max(0.0).sqrt()
            })
            .collect())
    } else {
        // Fallback for > 65535 columns (not expected for spectral blocks).
        let mut norms = Vec::with_capacity(k);
        let mut col_vec = DeviceVec::<R, F>::uninit(client, n);
        for j in 0..k {
            mat.copy_col_to_vec(client, j, &mut col_vec)?;
            let nrm = crate::blas1::nrm2(client, &col_vec)?;
            norms.push(num_traits::ToPrimitive::to_f64(&nrm).unwrap_or(0.0));
        }
        Ok(norms)
    }
}

/// Helper to convert a `DenseMatrix<R, F>` to a host `Vec<f64>` in column-major order.
pub(crate) fn dense_to_f64_col_major<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    mat: &DenseMatrix<R, F>,
) -> Result<Vec<f64>> {
    let raw = mat.to_col_major_vec(client)?;
    Ok(raw
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .collect())
}

/// Helper to upload a host `f64` column-major slice into a GPU `DenseMatrix<R, F>`.
pub(crate) fn f64_col_major_to_dense<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    nrows: usize,
    ncols: usize,
    data: &[f64],
) -> Result<DenseMatrix<R, F>> {
    let converted: Vec<F> = data.iter().map(|&v| f64_to_scalar::<F>(v)).collect();
    DenseMatrix::from_col_major(client, nrows, ncols, &converted)
}

/// Machine epsilon for scalar type `F` (used for rank-drop thresholds and convergence floors).
#[inline]
pub(crate) fn scalar_eps<F: Float>() -> f64 {
    if size_of::<F>() <= 4 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    }
}

/// Helper: compare two real eigenvalues according to [`EigenTarget`] (returns `true` if `a` is
/// preferred ahead of `b`).
pub(crate) fn sym_target_better(target: EigenTarget, a: f64, b: f64) -> bool {
    match target {
        EigenTarget::SmallestAlgebraic => a < b,
        EigenTarget::LargestAlgebraic => a > b,
        EigenTarget::LargestMagnitude => a.abs() > b.abs(),
        EigenTarget::SmallestMagnitude => a.abs() < b.abs(),
    }
}

/// Helper: compare two complex eigenvalues `(re, im)` according to [`NonSymEigenTarget`] (returns
/// `true` if `a` is preferred ahead of `b`).
pub(crate) fn nonsym_target_better(
    target: NonSymEigenTarget,
    a: (f64, f64),
    b: (f64, f64),
) -> bool {
    match target {
        NonSymEigenTarget::LargestMagnitude => a.0.hypot(a.1) > b.0.hypot(b.1),
        NonSymEigenTarget::SmallestMagnitude => a.0.hypot(a.1) < b.0.hypot(b.1),
        NonSymEigenTarget::LargestReal => a.0 > b.0,
        NonSymEigenTarget::SmallestReal => a.0 < b.0,
        NonSymEigenTarget::LargestImag => a.1.abs() > b.1.abs(),
    }
}

// ============================================================================
// Small CPU f64 Symmetric Eigensolver (Householder Tridiagonal + Implicit QL)
// ============================================================================

/// Compute all eigenvalues (ascending) and orthonormal eigenvectors (column-major) of a small
/// symmetric `n x n` matrix `a_col_major` in `f64` (exact to ~1e-15).
pub(crate) fn cpu_sym_eigen(n: usize, a_col_major: &[f64]) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![a_col_major[0]], vec![1.0]);
    }

    // Symmetrize input into z (column-major).
    let mut z = vec![0.0f64; n * n];
    for c in 0..n {
        for r in 0..=c {
            let v = 0.5 * (a_col_major[r + c * n] + a_col_major[c + r * n]);
            z[r + c * n] = v;
            z[c + r * n] = v;
        }
    }

    let mut d = vec![0.0f64; n];
    let mut e = vec![0.0f64; n];

    // Householder reduction to symmetric tridiagonal form (EISPACK tred2, column-major).
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0f64;
        let mut scale = 0.0f64;
        if l > 0 {
            for k in 0..=l {
                scale += z[i + k * n].abs();
            }
            if scale == 0.0 {
                e[i] = z[i + l * n];
            } else {
                for k in 0..=l {
                    z[i + k * n] /= scale;
                    h += z[i + k * n] * z[i + k * n];
                }
                let f = z[i + l * n];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z[i + l * n] = f - g;
                let mut f_acc = 0.0f64;
                for j in 0..=l {
                    z[j + i * n] = z[i + j * n] / h;
                    let mut g_acc = 0.0f64;
                    for k in 0..=j {
                        g_acc += z[j + k * n] * z[i + k * n];
                    }
                    for k in (j + 1)..=l {
                        g_acc += z[k + j * n] * z[i + k * n];
                    }
                    e[j] = g_acc / h;
                    f_acc += e[j] * z[i + j * n];
                }
                let hh = f_acc / (h + h);
                for j in 0..=l {
                    let f_j = z[i + j * n];
                    let g_j = e[j] - hh * f_j;
                    e[j] = g_j;
                    for k in 0..=j {
                        z[j + k * n] -= f_j * e[k] + g_j * z[i + k * n];
                    }
                }
            }
        } else {
            e[i] = z[i + l * n];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;

    // Accumulate Householder transformations into z.
    for i in 0..n {
        if d[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0f64;
                for k in 0..i {
                    g += z[i + k * n] * z[k + j * n];
                }
                for k in 0..i {
                    z[k + j * n] -= g * z[k + i * n];
                }
            }
        }
        d[i] = z[i + i * n];
        z[i + i * n] = 1.0;
        for j in 0..i {
            z[j + i * n] = 0.0;
            z[i + j * n] = 0.0;
        }
    }

    // Shift subdiagonal e[1..n] -> e[0..n-1], e[n-1] = 0.
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    // Implicit QL algorithm with Wilkinson shifts (EISPACK tql2).
    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                break;
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let mut s = 1.0f64;
            let mut c = 1.0f64;
            let mut p = 0.0f64;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for k in 0..n {
                    let fk = z[k + (i + 1) * n];
                    z[k + (i + 1) * n] = s * z[k + i * n] + c * fk;
                    z[k + i * n] = c * z[k + i * n] - s * fk;
                }
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }

    // Sort eigenvalues and eigenvectors in ascending order.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[i].total_cmp(&d[j]));
    let mut evals = Vec::with_capacity(n);
    let mut evecs = vec![0.0f64; n * n];
    for (new_c, &old_c) in order.iter().enumerate() {
        evals.push(d[old_c]);
        for r in 0..n {
            evecs[r + new_c * n] = z[r + old_c * n];
        }
    }
    (evals, evecs)
}

// ============================================================================
// Small CPU f64 Real Schur Decomposition (Francis Double-Shift QR, Reordering, Eigenvectors)
// ============================================================================

/// LAPACK `dlanv2`: compute real Schur factorization of a 2x2 matrix `[a, b; c, d]`.
/// Returns `(a', b', c', d', rt1r, rt1i, rt2r, rt2i, cs, sn)` such that
/// `[cs, sn; -sn, cs]^T * [a, b; c, d] * [cs, sn; -sn, cs] = [a', b'; c', d']`
/// is in standard real Schur form (either `c' == 0` with real eigenvalues, or
/// `a' == d'` and `b' * c' < 0` with complex conjugate eigenvalues `a' +- i * sqrt(-b'*c')`).
#[allow(clippy::type_complexity)]
pub(crate) fn cpu_dlanv2(
    mut a: f64,
    mut b: f64,
    mut c: f64,
    mut d: f64,
) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    let eps = f64::EPSILON;
    let mut cs;
    let mut sn;

    if c == 0.0 {
        cs = 1.0;
        sn = 0.0;
    } else if b == 0.0 {
        cs = 0.0;
        sn = 1.0;
        core::mem::swap(&mut d, &mut a);
        b = -c;
        c = 0.0;
    } else if (a - d) == 0.0 && b.signum() != c.signum() {
        cs = 1.0;
        sn = 0.0;
    } else {
        let temp = a - d;
        let p = 0.5 * temp;
        let bcmax = b.abs().max(c.abs());
        let bcmis = b.abs().min(c.abs()) * b.signum() * c.signum();
        let scale = p.abs().max(bcmax);
        let z = (p / scale) * p + (bcmax / scale) * bcmis;
        if z >= 4.0 * eps {
            let z = p + (scale.sqrt() * z.sqrt()).copysign(p);
            a = d + z;
            d -= (bcmax / z) * bcmis;
            let tau = c.hypot(z);
            cs = z / tau;
            sn = c / tau;
            b -= c;
            c = 0.0;
        } else {
            let sigma = b + c;
            let tau = sigma.hypot(temp);
            cs = (0.5 * (1.0 + sigma.abs() / tau)).sqrt();
            sn = -(p / (tau * cs)) * sigma.signum();
            let aa = a * cs + b * sn;
            let bb = -a * sn + b * cs;
            let cc = c * cs + d * sn;
            let dd = -c * sn + d * cs;
            a = aa * cs + cc * sn;
            b = bb * cs + dd * sn;
            c = -aa * sn + cc * cs;
            d = -bb * sn + dd * cs;
            let avg = 0.5 * (a + d);
            a = avg;
            d = avg;
            if c != 0.0 {
                if b != 0.0 {
                    if b.signum() == c.signum() {
                        let sab = b.abs().sqrt();
                        let sac = c.abs().sqrt();
                        let p2 = (sab * sac).copysign(c);
                        let tau2 = 1.0 / (b + c).abs().sqrt();
                        a = avg + p2;
                        d = avg - p2;
                        b -= c;
                        c = 0.0;
                        let cs1 = sab * tau2;
                        let sn1 = sac * tau2;
                        let cs_new = cs * cs1 - sn * sn1;
                        let sn_new = cs * sn1 + sn * cs1;
                        cs = cs_new;
                        sn = sn_new;
                    }
                } else {
                    b = -c;
                    c = 0.0;
                    let tmp_cs = cs;
                    cs = -sn;
                    sn = tmp_cs;
                }
            }
        }
    }

    let rt1r = a;
    let rt2r = d;
    let (rt1i, rt2i) = if c == 0.0 {
        (0.0, 0.0)
    } else {
        let im = b.abs().sqrt() * c.abs().sqrt();
        (im, -im)
    };
    (a, b, c, d, rt1r, rt1i, rt2r, rt2i, cs, sn)
}

/// Reduce a general `n x n` real matrix `h` (column-major) to upper Hessenberg form in-place via
/// Householder reflections, accumulating the orthogonal similarity matrix into `q` (initialized to
/// identity).
fn cpu_hessenberg_reduce(n: usize, h: &mut [f64], q: &mut [f64]) {
    // Initialize q = I_n.
    q.fill(0.0);
    for i in 0..n {
        q[i + i * n] = 1.0;
    }
    if n <= 2 {
        return;
    }
    let mut v = vec![0.0f64; n];
    for k in 0..(n - 2) {
        let mut scale = 0.0f64;
        for i in (k + 1)..n {
            scale = scale.max(h[i + k * n].abs());
        }
        if scale == 0.0 {
            continue;
        }
        let mut sigma = 0.0f64;
        for i in (k + 1)..n {
            let val = h[i + k * n] / scale;
            v[i] = val;
            sigma += val * val;
        }
        let norm = sigma.sqrt();
        let v0 = v[k + 1];
        let beta = if v0 >= 0.0 { -norm } else { norm };
        v[k + 1] = v0 - beta;
        let denom = sigma - v0 * beta;
        if denom == 0.0 {
            continue;
        }
        let tau = 1.0 / denom;

        // Left update: H[k+1..n, k..n] <- (I - tau v v^T) H[k+1..n, k..n]
        for j in k..n {
            let mut dot = 0.0f64;
            for i in (k + 1)..n {
                dot += v[i] * h[i + j * n];
            }
            let s = tau * dot;
            for i in (k + 1)..n {
                h[i + j * n] -= s * v[i];
            }
        }
        // Clean exact zeros below subdiagonal in column k.
        h[(k + 1) + k * n] = scale * beta;
        for i in (k + 2)..n {
            h[i + k * n] = 0.0;
        }

        // Right update: H[0..n, k+1..n] <- H[0..n, k+1..n] (I - tau v v^T)
        for i in 0..n {
            let mut dot = 0.0f64;
            for j in (k + 1)..n {
                dot += h[i + j * n] * v[j];
            }
            let s = tau * dot;
            for j in (k + 1)..n {
                h[i + j * n] -= s * v[j];
            }
        }

        // Accumulate into Q: Q[0..n, k+1..n] <- Q[0..n, k+1..n] (I - tau v v^T)
        for i in 0..n {
            let mut dot = 0.0f64;
            for j in (k + 1)..n {
                dot += q[i + j * n] * v[j];
            }
            let s = tau * dot;
            for j in (k + 1)..n {
                q[i + j * n] -= s * v[j];
            }
        }
    }
}

/// Apply a 2x2 Givens rotation `G = [cs, -sn; sn, cs]` (so `G^T = [cs, sn; -sn, cs]`) to rows
/// `(r1, r2)` from left and columns `(r1, r2)` from right of `h` and columns `(r1, r2)` of `q`.
#[allow(clippy::too_many_arguments)]
fn apply_givens_similarity(
    n: usize,
    h: &mut [f64],
    q: &mut [f64],
    r1: usize,
    r2: usize,
    cs: f64,
    sn: f64,
    col_start: usize,
    row_end: usize,
) {
    // Left: [cs, sn; -sn, cs] * [h[r1, j]; h[r2, j]]
    for j in col_start..n {
        let t1 = h[r1 + j * n];
        let t2 = h[r2 + j * n];
        h[r1 + j * n] = cs * t1 + sn * t2;
        h[r2 + j * n] = -sn * t1 + cs * t2;
    }
    // Right: [h[i, r1], h[i, r2]] * [cs, -sn; sn, cs]
    for i in 0..row_end {
        let t1 = h[i + r1 * n];
        let t2 = h[i + r2 * n];
        h[i + r1 * n] = cs * t1 + sn * t2;
        h[i + r2 * n] = -sn * t1 + cs * t2;
    }
    // Accumulate into Q from right.
    for i in 0..n {
        let t1 = q[i + r1 * n];
        let t2 = q[i + r2 * n];
        q[i + r1 * n] = cs * t1 + sn * t2;
        q[i + r2 * n] = -sn * t1 + cs * t2;
    }
}

/// Compute real Schur decomposition `H = Q * S * Q^T` of a general small `n x n` real matrix `H`
/// (column-major) in `f64` using Householder Hessenberg reduction + Francis double-shift implicit
/// QR iteration (`dhseqr`).
///
/// Returns `(s, q, eigs_re, eigs_im)`.
pub(crate) fn cpu_real_schur(
    n: usize,
    h_in: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    let mut h = h_in.to_vec();
    let mut q = vec![0.0f64; n * n];
    cpu_hessenberg_reduce(n, &mut h, &mut q);

    let eps = f64::EPSILON;
    let smlnum = f64::MIN_POSITIVE * (n as f64) / eps;
    let max_total_iters = 60 * n.max(1);
    let mut total_iters = 0usize;

    let mut ihi = n; // active upper-left block is 0..ihi
    let mut its_at_ihi = 0usize;

    while ihi > 0 && total_iters < max_total_iters {
        // 1. Find smallest ilo in 0..ihi such that h[ilo, ilo-1] is negligible.
        let mut ilo = ihi - 1;
        while ilo > 0 {
            let sub = h[ilo + (ilo - 1) * n].abs();
            if sub <= smlnum {
                h[ilo + (ilo - 1) * n] = 0.0;
                break;
            }
            let tst = h[(ilo - 1) + (ilo - 1) * n].abs() + h[ilo + ilo * n].abs();
            let tst = if tst == 0.0 {
                // Fallback to neighboring entries if diagonal vanishes.
                let mut f = 0.0f64;
                if ilo >= 2 {
                    f += h[(ilo - 1) + (ilo - 2) * n].abs();
                }
                if ilo + 1 < ihi {
                    f += h[(ilo + 1) + ilo * n].abs();
                }
                f
            } else {
                tst
            };
            if sub <= (eps * tst).max(smlnum) {
                h[ilo + (ilo - 1) * n] = 0.0;
                break;
            }
            ilo -= 1;
        }

        let block_len = ihi - ilo;
        if block_len == 1 {
            // 1x1 block converged at ihi - 1.
            ihi -= 1;
            its_at_ihi = 0;
            continue;
        }
        if block_len == 2 {
            // 2x2 block at (ilo, ilo+1): standardize with dlanv2!
            let i1 = ilo;
            let i2 = ilo + 1;
            let (a, b, c, d, _, _, _, _, cs, sn) = cpu_dlanv2(
                h[i1 + i1 * n],
                h[i1 + i2 * n],
                h[i2 + i1 * n],
                h[i2 + i2 * n],
            );
            apply_givens_similarity(n, &mut h, &mut q, i1, i2, cs, sn, i1, i2 + 1);
            h[i1 + i1 * n] = a;
            h[i1 + i2 * n] = b;
            h[i2 + i1 * n] = c;
            h[i2 + i2 * n] = d;
            ihi -= 2;
            its_at_ihi = 0;
            continue;
        }

        // 2. Francis double-shift QR step on active submatrix ilo..ihi (size >= 3).
        its_at_ihi += 1;
        total_iters += 1;

        let m2 = ihi - 2;
        let m1 = ihi - 1;
        let (h11, h12, h21, h22) = if its_at_ihi == 10 || its_at_ihi == 20 {
            // Exceptional Wilkinson-style shift to break symmetry/limit cycles.
            let s = h[m1 + m2 * n].abs() + h[m2 + (m2 - 1) * n].abs();
            let a = 0.75 * s + h[m1 + m1 * n];
            (a, -0.4375 * s, s, a)
        } else {
            (
                h[m2 + m2 * n],
                h[m2 + m1 * n],
                h[m1 + m2 * n],
                h[m1 + m1 * n],
            )
        };

        // Compute first column of (H - s1 I)(H - s2 I) without forming complex shifts.
        // Look for two consecutive small subdiagonals to start bulge chasing late (LAPACK dlahqr).
        let mut m_start = ilo;
        let mut v0 = 0.0f64;
        let mut v1 = 0.0f64;
        let mut v2 = 0.0f64;
        for m in (ilo..=(ihi - 3)).rev() {
            let hmm = h[m + m * n];
            let h_mp1_m = h[(m + 1) + m * n];
            let h_m_mp1 = h[m + (m + 1) * n];
            let h_mp1_mp1 = h[(m + 1) + (m + 1) * n];
            let h_mp2_mp1 = h[(m + 2) + (m + 1) * n];

            let t_tr = h11 + h22;
            let t_det = h11 * h22 - h12 * h21;
            let c0 = (hmm * hmm - t_tr * hmm + t_det) + h_m_mp1 * h_mp1_m;
            let c1 = h_mp1_m * (hmm + h_mp1_mp1 - t_tr);
            let c2 = h_mp1_m * h_mp2_mp1;
            let sc = c0.abs() + c1.abs() + c2.abs();
            if sc == 0.0 {
                v0 = 1.0;
                v1 = 0.0;
                v2 = 0.0;
                m_start = m;
                break;
            }
            v0 = c0 / sc;
            v1 = c1 / sc;
            v2 = c2 / sc;
            m_start = m;
            if m > ilo {
                let lhs = h[m + (m - 1) * n].abs() * (v1.abs() + v2.abs());
                let rhs = v0.abs()
                    * (h[(m - 1) + (m - 1) * n].abs() + hmm.abs() + h_mp1_mp1.abs());
                if lhs <= eps * rhs {
                    break;
                }
            }
        }

        // Chase the 3x3 Householder bulge from k = m_start to ihi - 2.
        for k in m_start..(ihi - 1) {
            let nr = (ihi - k).min(3);
            let mut u = [0.0f64; 3];
            if k == m_start {
                u[0] = v0;
                u[1] = v1;
                if nr == 3 {
                    u[2] = v2;
                }
            } else {
                for r in 0..nr {
                    u[r] = h[(k + r) + (k - 1) * n];
                }
            }

            let norm_tail_sq = if nr == 3 {
                u[1] * u[1] + u[2] * u[2]
            } else {
                u[1] * u[1]
            };
            if norm_tail_sq == 0.0 {
                continue;
            }
            let norm = (u[0] * u[0] + norm_tail_sq).sqrt();
            let beta = if u[0] >= 0.0 { -norm } else { norm };
            let alpha = u[0] - beta;
            let w = [
                1.0f64,
                u[1] / alpha,
                if nr == 3 { u[2] / alpha } else { 0.0 },
            ];
            let w_norm_sq = 1.0 + w[1] * w[1] + w[2] * w[2];
            let tau = if w_norm_sq > 0.0 {
                2.0 / w_norm_sq
            } else {
                -alpha / beta
            };

            if k > m_start {
                h[k + (k - 1) * n] = beta;
                h[(k + 1) + (k - 1) * n] = 0.0;
                if nr == 3 {
                    h[(k + 2) + (k - 1) * n] = 0.0;
                }
            } else if m_start > ilo {
                h[k + (k - 1) * n] = -h[k + (k - 1) * n];
            }

            // Left reflection on rows k..k+nr, cols k..n.
            for j in k..n {
                let mut dot = h[k + j * n] + w[1] * h[(k + 1) + j * n];
                if nr == 3 {
                    dot += w[2] * h[(k + 2) + j * n];
                }
                let s = tau * dot;
                h[k + j * n] -= s;
                h[(k + 1) + j * n] -= s * w[1];
                if nr == 3 {
                    h[(k + 2) + j * n] -= s * w[2];
                }
            }

            // Right reflection on rows 0..min(k+4, ihi), cols k..k+nr.
            let r_lim = (k + nr + 1).min(ihi);
            for i in 0..r_lim {
                let mut dot = h[i + k * n] + w[1] * h[i + (k + 1) * n];
                if nr == 3 {
                    dot += w[2] * h[i + (k + 2) * n];
                }
                let s = tau * dot;
                h[i + k * n] -= s;
                h[i + (k + 1) * n] -= s * w[1];
                if nr == 3 {
                    h[i + (k + 2) * n] -= s * w[2];
                }
            }

            // Accumulate into Q: rows 0..n, cols k..k+nr.
            for i in 0..n {
                let mut dot = q[i + k * n] + w[1] * q[i + (k + 1) * n];
                if nr == 3 {
                    dot += w[2] * q[i + (k + 2) * n];
                }
                let s = tau * dot;
                q[i + k * n] -= s;
                q[i + (k + 1) * n] -= s * w[1];
                if nr == 3 {
                    q[i + (k + 2) * n] -= s * w[2];
                }
            }
        }
    }

    // Zero strict lower triangle below quasi-diagonal and extract eigenvalues.
    let (eigs_re, eigs_im) = extract_schur_eigenvalues(n, &h);
    (h, q, eigs_re, eigs_im)
}

/// Extract eigenvalues `(re, im)` from a real quasi-upper-triangular Schur matrix `s`.
pub(crate) fn extract_schur_eigenvalues(n: usize, s: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    let mut i = 0usize;
    while i < n {
        if i + 1 < n && s[(i + 1) + i * n] != 0.0 {
            let a = s[i + i * n];
            let b = s[i + (i + 1) * n];
            let c = s[(i + 1) + i * n];
            let d = s[(i + 1) + (i + 1) * n];
            let avg = 0.5 * (a + d);
            let disc = 0.25 * (a - d) * (a - d) + b * c;
            if disc < 0.0 {
                let beta = (-disc).sqrt();
                re[i] = avg;
                im[i] = beta;
                re[i + 1] = avg;
                im[i + 1] = -beta;
            } else {
                let r = disc.sqrt();
                re[i] = avg + r;
                re[i + 1] = avg - r;
            }
            i += 2;
        } else {
            re[i] = s[i + i * n];
            im[i] = 0.0;
            i += 1;
        }
    }
    (re, im)
}

/// Solve a tiny `d x d` (`d <= 4`) real linear system `A x = b` via Gaussian elimination with
/// complete pivoting in `f64`. Returns `(x, scale)` where `A x = scale * b` and `scale in (0, 1]`.
fn solve_tiny_linear(d: usize, mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> ([f64; 4], f64) {
    let mut col_perm = [0usize, 1, 2, 3];
    let tiny = 1.0e-300f64;

    for k in 0..d {
        let mut piv_r = k;
        let mut piv_c = k;
        let mut piv_val = 0.0f64;
        for (r, row) in a.iter().enumerate().take(d).skip(k) {
            for (c, &val) in row.iter().enumerate().take(d).skip(k) {
                if val.abs() > piv_val {
                    piv_val = val.abs();
                    piv_r = r;
                    piv_c = c;
                }
            }
        }
        if piv_r != k {
            a.swap(k, piv_r);
            b.swap(k, piv_r);
        }
        if piv_c != k {
            for row in a.iter_mut().take(d) {
                row.swap(k, piv_c);
            }
            col_perm.swap(k, piv_c);
        }
        let piv = if a[k][k].abs() < tiny {
            tiny.copysign(a[k][k])
        } else {
            a[k][k]
        };
        a[k][k] = piv;
        for r in (k + 1)..d {
            let factor = a[r][k] / piv;
            a[r][k] = 0.0;
            #[allow(clippy::needless_range_loop)]
            for c in (k + 1)..d {
                a[r][c] -= factor * a[k][c];
            }
            b[r] -= factor * b[k];
        }
    }

    let mut y = [0.0f64; 4];
    for k in (0..d).rev() {
        let mut sum = b[k];
        for c in (k + 1)..d {
            sum -= a[k][c] * y[c];
        }
        let piv = if a[k][k].abs() < tiny {
            tiny.copysign(a[k][k])
        } else {
            a[k][k]
        };
        y[k] = sum / piv;
    }

    let mut x = [0.0f64; 4];
    for k in 0..d {
        x[col_perm[k]] = y[k];
    }

    let max_x = x.iter().take(d).fold(0.0f64, |acc, &v| acc.max(v.abs()));
    if max_x > 1.0 && max_x.is_finite() {
        let scale = 1.0 / max_x;
        for v in x.iter_mut().take(d) {
            *v *= scale;
        }
        (x, scale)
    } else if !max_x.is_finite() {
        ([0.0; 4], 1.0)
    } else {
        (x, 1.0)
    }
}

/// Swap two adjacent real-Schur diagonal blocks at `j1` of sizes `n1` and `n2` (`n1, n2 in {1, 2}`)
/// in-place in `(s, q)` using the Bai–Demmel / LAPACK `dlaexc` Sylvester + Householder QR method.
fn swap_schur_blocks(n: usize, s: &mut [f64], q: &mut [f64], j1: usize, n1: usize, n2: usize) {
    let m = n1 + n2; // <= 4
    let j2 = j1 + n1;

    // 1. Solve Sylvester equation T11 * X - X * T22 = -scale * T12 (d = n1 * n2 <= 4).
    let d = n1 * n2;
    let mut sys = [[0.0f64; 4]; 4];
    let mut rhs = [0.0f64; 4];
    for j in 0..n2 {
        for i in 0..n1 {
            let eq = i + j * n1;
            for r in 0..n1 {
                sys[eq][r + j * n1] += s[(j1 + i) + (j1 + r) * n];
            }
            for c in 0..n2 {
                sys[eq][i + c * n1] -= s[(j2 + c) + (j2 + j) * n];
            }
            rhs[eq] = -s[(j1 + i) + (j2 + j) * n];
        }
    }
    let (x_vec, scale) = solve_tiny_linear(d, sys, rhs);

    // 2. Form m x n2 matrix V = [X; scale * I_{n2}] and compute full QR: V = U * R (U is m x m).
    let mut v = [[0.0f64; 2]; 4];
    for j in 0..n2 {
        for i in 0..n1 {
            v[i][j] = x_vec[i + j * n1];
        }
        for i in 0..n2 {
            v[n1 + i][j] = if i == j { scale } else { 0.0 };
        }
    }
    let mut u = [[0.0f64; 4]; 4];
    for (i, row) in u.iter_mut().enumerate().take(m) {
        row[i] = 1.0;
    }

    for col in 0..n2 {
        let mut norm_sq = 0.0f64;
        for row in v.iter().take(m).skip(col) {
            norm_sq += row[col] * row[col];
        }
        if norm_sq == 0.0 {
            continue;
        }
        let norm = norm_sq.sqrt();
        let v0 = v[col][col];
        let beta = if v0 >= 0.0 { -norm } else { norm };
        let mut hh = [0.0f64; 4];
        hh[col] = v0 - beta;
        for r in (col + 1)..m {
            hh[r] = v[r][col];
        }
        let mut hh_norm_sq = 0.0f64;
        for &val in hh.iter().take(m).skip(col) {
            hh_norm_sq += val * val;
        }
        if hh_norm_sq == 0.0 {
            continue;
        }
        let tau = 2.0 / hh_norm_sq;

        // Apply H = I - tau * hh * hh^T to remaining columns of V from left.
        #[allow(clippy::needless_range_loop)]
        for c in col..n2 {
            let mut dot = 0.0f64;
            for r in col..m {
                dot += hh[r] * v[r][c];
            }
            let f = tau * dot;
            for r in col..m {
                v[r][c] -= f * hh[r];
            }
        }
        // Accumulate U <- U * H from right.
        for row in u.iter_mut().take(m) {
            let mut dot = 0.0f64;
            for c in col..m {
                dot += row[c] * hh[c];
            }
            let f = tau * dot;
            for c in col..m {
                row[c] -= f * hh[c];
            }
        }
    }

    // 3. Apply orthogonal similarity S <- U^T S U on block [j1..j1+m] and Q <- Q U.
    // Left: S[j1..j1+m, j1..n] <- U^T * S[j1..j1+m, j1..n]
    for col in j1..n {
        let mut tmp = [0.0f64; 4];
        for r in 0..m {
            let mut acc = 0.0f64;
            for (k, u_row) in u.iter().enumerate().take(m) {
                acc += u_row[r] * s[(j1 + k) + col * n];
            }
            tmp[r] = acc;
        }
        for (r, &val) in tmp.iter().enumerate().take(m) {
            s[(j1 + r) + col * n] = val;
        }
    }
    // Right: S[0..j1+m, j1..j1+m] <- S[0..j1+m, j1..j1+m] * U
    for row in 0..(j1 + m) {
        let mut tmp = [0.0f64; 4];
        for c in 0..m {
            let mut acc = 0.0f64;
            for (k, u_row) in u.iter().enumerate().take(m) {
                acc += s[row + (j1 + k) * n] * u_row[c];
            }
            tmp[c] = acc;
        }
        for (c, &val) in tmp.iter().enumerate().take(m) {
            s[row + (j1 + c) * n] = val;
        }
    }
    // Right: Q[0..n, j1..j1+m] <- Q[0..n, j1..j1+m] * U
    for row in 0..n {
        let mut tmp = [0.0f64; 4];
        for c in 0..m {
            let mut acc = 0.0f64;
            for (k, u_row) in u.iter().enumerate().take(m) {
                acc += q[row + (j1 + k) * n] * u_row[c];
            }
            tmp[c] = acc;
        }
        for (c, &val) in tmp.iter().enumerate().take(m) {
            q[row + (j1 + c) * n] = val;
        }
    }

    // 4. Clean exact zeros in the lower-left (n1 x n2) sub-block after swapping.
    for r in n2..m {
        for c in 0..n2 {
            s[(j1 + r) + (j1 + c) * n] = 0.0;
        }
    }

    // 5. Re-standardize any 2x2 diagonal blocks via dlanv2.
    if n2 == 2 {
        let (a, b, c, d, _, _, _, _, cs, sn) = cpu_dlanv2(
            s[j1 + j1 * n],
            s[j1 + (j1 + 1) * n],
            s[(j1 + 1) + j1 * n],
            s[(j1 + 1) + (j1 + 1) * n],
        );
        apply_givens_similarity(n, s, q, j1, j1 + 1, cs, sn, j1, j1 + 2);
        s[j1 + j1 * n] = a;
        s[j1 + (j1 + 1) * n] = b;
        s[(j1 + 1) + j1 * n] = c;
        s[(j1 + 1) + (j1 + 1) * n] = d;
    }
    if n1 == 2 {
        let b2 = j1 + n2;
        let (a, b, c, d, _, _, _, _, cs, sn) = cpu_dlanv2(
            s[b2 + b2 * n],
            s[b2 + (b2 + 1) * n],
            s[(b2 + 1) + b2 * n],
            s[(b2 + 1) + (b2 + 1) * n],
        );
        apply_givens_similarity(n, s, q, b2, b2 + 1, cs, sn, b2, b2 + 2);
        s[b2 + b2 * n] = a;
        s[b2 + (b2 + 1) * n] = b;
        s[(b2 + 1) + b2 * n] = c;
        s[(b2 + 1) + (b2 + 1) * n] = d;
    }
}

/// Reorder a real Schur decomposition `(s, q)` so that the `want_count` most-wanted eigenvalues
/// (according to `target`) occupy the top-left `kept x kept` block of `s`.
///
/// Returns `kept` (`kept == want_count`, or `want_count + 1` if a 2x2 complex-conjugate block
/// straddles the boundary so conjugate pairs are never split).
pub(crate) fn cpu_reorder_real_schur(
    n: usize,
    s: &mut [f64],
    q: &mut [f64],
    want_count: usize,
    target: NonSymEigenTarget,
) -> usize {
    if want_count == 0 || n == 0 {
        return 0;
    }
    let want_count = want_count.min(n);

    // Enumerate diagonal blocks `(start, size, eig_re, eig_im)`.
    let mut blocks: Vec<(usize, usize, f64, f64)> = Vec::new();
    let mut i = 0usize;
    while i < n {
        if i + 1 < n && s[(i + 1) + i * n] != 0.0 {
            let a = s[i + i * n];
            let b = s[i + (i + 1) * n];
            let c = s[(i + 1) + i * n];
            let d = s[(i + 1) + (i + 1) * n];
            let avg = 0.5 * (a + d);
            let disc = 0.25 * (a - d) * (a - d) + b * c;
            let im = if disc < 0.0 { (-disc).sqrt() } else { 0.0 };
            blocks.push((i, 2, avg, im));
            i += 2;
        } else {
            blocks.push((i, 1, s[i + i * n], 0.0));
            i += 1;
        }
    }

    // Sort block indices by `target` to decide which blocks belong in the top-left.
    let mut ranked: Vec<usize> = (0..blocks.len()).collect();
    ranked.sort_by(|&bi, &bj| {
        let a = (blocks[bi].2, blocks[bi].3);
        let b = (blocks[bj].2, blocks[bj].3);
        if nonsym_target_better(target, a, b) {
            core::cmp::Ordering::Less
        } else if nonsym_target_better(target, b, a) {
            core::cmp::Ordering::Greater
        } else {
            bi.cmp(&bj)
        }
    });

    // Bubble the top-ranked blocks in sorted priority order to the top-left!
    // Track each block's current position in the active block list.
    let mut selected_order: Vec<usize> = Vec::new();
    let mut kept = 0usize;
    for &bidx in &ranked {
        if kept >= want_count {
            break;
        }
        selected_order.push(bidx);
        kept += blocks[bidx].1;
    }

    // Represent current sequence of block IDs and sizes `(orig_id, size)`.
    let mut cur: Vec<(usize, usize)> = blocks.iter().enumerate().map(|(id, b)| (id, b.1)).collect();
    for (dest_slot, &target_id) in selected_order.iter().enumerate() {
        let pos = cur
            .iter()
            .position(|&(id, _)| id == target_id)
            .expect("selected block exists");
        for p in (dest_slot..pos).rev() {
            // Compute matrix row index of cur[p].
            let j1: usize = cur[..p].iter().map(|&(_, sz)| sz).sum();
            let n1 = cur[p].1;
            let n2 = cur[p + 1].1;
            swap_schur_blocks(n, s, q, j1, n1, n2);
            cur.swap(p, p + 1);
            // If a 2x2 block split into two 1x1 blocks during dlanv2 standardization, keep total
            // size consistent (size 2 still occupies 2 rows/cols cleanly).
        }
    }

    kept.min(n)
}

/// Compute right eigenvectors of the top-left `p x p` real quasi-upper-triangular Schur block
/// `s_top` (`p x p` embedded in leading dimension `ld_s`) via LAPACK `dtrevc` back-substitution.
///
/// Returns `(eigs_re, eigs_im, vecs_col_major)` where `vecs_col_major` is `p x p` column-major
/// using LAPACK `dgeev` real/imag column packing for complex conjugate pairs.
pub(crate) fn cpu_schur_eigenvectors(
    p: usize,
    s: &[f64],
    ld_s: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut eigs_re = vec![0.0f64; p];
    let mut eigs_im = vec![0.0f64; p];
    let mut vecs = vec![0.0f64; p * p];
    if p == 0 {
        return (eigs_re, eigs_im, vecs);
    }

    // Compute matrix norm for near-zero diagonal safeguard.
    let mut s_norm = 0.0f64;
    for c in 0..p {
        for r in 0..p {
            s_norm = s_norm.max(s[r + c * ld_s].abs());
        }
    }
    let tiny = (f64::EPSILON * s_norm).max(1.0e-300);

    // Identify block structure of 0..p: `block_start[i]` gives the start of the block containing i.
    let mut is_2x2_first = vec![false; p];
    {
        let mut i = 0usize;
        while i < p {
            if i + 1 < p && s[(i + 1) + i * ld_s] != 0.0 {
                is_2x2_first[i] = true;
                i += 2;
            } else {
                i += 1;
            }
        }
    }

    let mut k = 0usize;
    while k < p {
        if !is_2x2_first[k] {
            // Real 1x1 eigenvalue at k.
            let lam = s[k + k * ld_s];
            eigs_re[k] = lam;
            eigs_im[k] = 0.0;

            let mut x = vec![0.0f64; p];
            x[k] = 1.0;

            let mut i = k;
            while i > 0 {
                if i >= 2 && is_2x2_first[i - 2] {
                    // 2x2 block at (i-2, i-1).
                    let r0 = i - 2;
                    let r1 = i - 1;
                    let mut rhs0 = 0.0f64;
                    let mut rhs1 = 0.0f64;
                    for (m, &xm) in x.iter().enumerate().take(k + 1).skip(i) {
                        rhs0 -= s[r0 + m * ld_s] * xm;
                        rhs1 -= s[r1 + m * ld_s] * xm;
                    }
                    let mut sys = [[0.0f64; 4]; 4];
                    sys[0][0] = s[r0 + r0 * ld_s] - lam;
                    sys[0][1] = s[r0 + r1 * ld_s];
                    sys[1][0] = s[r1 + r0 * ld_s];
                    sys[1][1] = s[r1 + r1 * ld_s] - lam;
                    let (sol, sc) = solve_tiny_linear(2, sys, [rhs0, rhs1, 0.0, 0.0]);
                    if sc != 1.0 {
                        for xm in x.iter_mut().take(k + 1).skip(i) {
                            *xm *= sc;
                        }
                    }
                    x[r0] = sol[0];
                    x[r1] = sol[1];
                    i -= 2;
                } else {
                    let r0 = i - 1;
                    let mut rhs = 0.0f64;
                    for (m, &xm) in x.iter().enumerate().take(k + 1).skip(i) {
                        rhs -= s[r0 + m * ld_s] * xm;
                    }
                    let mut diag = s[r0 + r0 * ld_s] - lam;
                    if diag.abs() < tiny {
                        diag = tiny.copysign(diag);
                    }
                    let val = rhs / diag;
                    if val.abs() > 1.0e100 {
                        let sc = 1.0 / val.abs();
                        for xm in x.iter_mut().take(k + 1).skip(i) {
                            *xm *= sc;
                        }
                        x[r0] = val * sc;
                    } else {
                        x[r0] = val;
                    }
                    i -= 1;
                }
            }

            let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
            let inv = if norm > 0.0 { 1.0 / norm } else { 1.0 };
            for r in 0..p {
                vecs[r + k * p] = x[r] * inv;
            }
            k += 1;
        } else {
            // Complex conjugate 2x2 block at (k, k+1).
            let a = s[k + k * ld_s];
            let b = s[k + (k + 1) * ld_s];
            let c = s[(k + 1) + k * ld_s];
            let d = s[(k + 1) + (k + 1) * ld_s];
            let alpha = 0.5 * (a + d);
            let disc = 0.25 * (a - d) * (a - d) + b * c;
            let beta = if disc < 0.0 { (-disc).sqrt() } else { 0.0 };

            eigs_re[k] = alpha;
            eigs_im[k] = beta;
            eigs_re[k + 1] = alpha;
            eigs_im[k + 1] = -beta;

            let mut xr = vec![0.0f64; p];
            let mut xi = vec![0.0f64; p];

            if b.abs() >= c.abs() {
                xr[k] = b;
                xi[k] = 0.0;
                xr[k + 1] = alpha - a;
                xi[k + 1] = beta;
            } else {
                xr[k] = alpha - d;
                xi[k] = beta;
                xr[k + 1] = c;
                xi[k + 1] = 0.0;
            }

            let mut i = k;
            while i > 0 {
                if i >= 2 && is_2x2_first[i - 2] {
                    // 2x2 block at (i-2, i-1) -> 4x4 real system for [xr0, xr1, xi0, xi1].
                    let r0 = i - 2;
                    let r1 = i - 1;
                    let mut rhs = [0.0f64; 4];
                    for m in i..=(k + 1) {
                        rhs[0] -= s[r0 + m * ld_s] * xr[m];
                        rhs[1] -= s[r1 + m * ld_s] * xr[m];
                        rhs[2] -= s[r0 + m * ld_s] * xi[m];
                        rhs[3] -= s[r1 + m * ld_s] * xi[m];
                    }
                    let t00 = s[r0 + r0 * ld_s] - alpha;
                    let t01 = s[r0 + r1 * ld_s];
                    let t10 = s[r1 + r0 * ld_s];
                    let t11 = s[r1 + r1 * ld_s] - alpha;
                    // (T - alpha I) xr + beta xi = rhs_r
                    // -beta xr + (T - alpha I) xi = rhs_i
                    let sys = [
                        [t00, t01, beta, 0.0],
                        [t10, t11, 0.0, beta],
                        [-beta, 0.0, t00, t01],
                        [0.0, -beta, t10, t11],
                    ];
                    let (sol, sc) = solve_tiny_linear(4, sys, rhs);
                    if sc != 1.0 {
                        for m in i..=(k + 1) {
                            xr[m] *= sc;
                            xi[m] *= sc;
                        }
                    }
                    xr[r0] = sol[0];
                    xr[r1] = sol[1];
                    xi[r0] = sol[2];
                    xi[r1] = sol[3];
                    i -= 2;
                } else {
                    // 1x1 block at i-1 -> complex scalar division: ((s_ii - alpha) - i*beta) * (xr + i*xi) = rhs_r + i*rhs_i
                    let r0 = i - 1;
                    let mut rhs_r = 0.0f64;
                    let mut rhs_i = 0.0f64;
                    for m in i..=(k + 1) {
                        rhs_r -= s[r0 + m * ld_s] * xr[m];
                        rhs_i -= s[r0 + m * ld_s] * xi[m];
                    }
                    let dr = s[r0 + r0 * ld_s] - alpha;
                    let di = -beta;
                    let mut denom = dr * dr + di * di;
                    if denom < tiny * tiny {
                        denom = tiny * tiny;
                    }
                    let vr = (rhs_r * dr + rhs_i * di) / denom;
                    let vi = (rhs_i * dr - rhs_r * di) / denom;
                    let mag = vr.hypot(vi);
                    if mag > 1.0e100 {
                        let sc = 1.0 / mag;
                        for m in i..=(k + 1) {
                            xr[m] *= sc;
                            xi[m] *= sc;
                        }
                        xr[r0] = vr * sc;
                        xi[r0] = vi * sc;
                    } else {
                        xr[r0] = vr;
                        xi[r0] = vi;
                    }
                    i -= 1;
                }
            }

            let norm = (xr.iter().map(|v| v * v).sum::<f64>()
                + xi.iter().map(|v| v * v).sum::<f64>())
            .sqrt();
            let inv = if norm > 0.0 { 1.0 / norm } else { 1.0 };
            for r in 0..p {
                vecs[r + k * p] = xr[r] * inv;
                vecs[r + (k + 1) * p] = xi[r] * inv;
            }
            k += 2;
        }
    }

    (eigs_re, eigs_im, vecs)
}

/// Compute the thin SVD $A = U \operatorname{diag}(\sigma) V^T$ of a small square `n x n`
/// column-major `f64` matrix on CPU via one-sided Hestenes Jacobi rotations.
///
/// Returns `(sigma, u, vt)` where:
/// - `sigma`: length `n`, descending non-negative singular values,
/// - `u`: `n x n` column-major orthogonal matrix ($U^T U = I_n$),
/// - `vt`: `n x n` column-major orthogonal matrix ($V^T V = I_n$).
pub(crate) fn cpu_small_svd(n: usize, a: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let mut w = a.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i + i * n] = 1.0;
    }

    // One-sided Hestenes Jacobi sweeps orthogonalizing columns of W = A * V.
    for _sweep in 0..40 {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut alpha = 0.0f64;
                let mut beta = 0.0f64;
                let mut gamma = 0.0f64;
                let p_off = p * n;
                let q_off = q * n;
                for r in 0..n {
                    let wp = w[r + p_off];
                    let wq = w[r + q_off];
                    alpha += wp * wp;
                    beta += wq * wq;
                    gamma += wp * wq;
                }
                let scale = (alpha * beta).sqrt();
                if scale == 0.0 || gamma.abs() <= 1.0e-15 * scale {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let sgn = if zeta >= 0.0 { 1.0 } else { -1.0 };
                let t = sgn / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                for r in 0..n {
                    let wp = w[r + p_off];
                    let wq = w[r + q_off];
                    w[r + p_off] = c * wp - s * wq;
                    w[r + q_off] = s * wp + c * wq;

                    let vp = v[r + p_off];
                    let vq = v[r + q_off];
                    v[r + p_off] = c * vp - s * vq;
                    v[r + q_off] = s * vp + c * vq;
                }
            }
        }
        if !rotated {
            break;
        }
    }

    // Column norms give singular values; sort descending.
    let mut norms = vec![0.0f64; n];
    for j in 0..n {
        let mut s2 = 0.0f64;
        for r in 0..n {
            let x = w[r + j * n];
            s2 += x * x;
        }
        norms[j] = s2.sqrt();
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]));

    let sigma_max = norms[order[0]];
    let zero_floor = 1.0e-14 * sigma_max;

    let mut sigma = Vec::with_capacity(n);
    let mut u = vec![0.0f64; n * n];
    let mut vt = vec![0.0f64; n * n];
    let mut valid_u_cols = 0usize;

    for (out_j, &src_j) in order.iter().enumerate() {
        let s = norms[src_j];
        sigma.push(s);
        // Vt row `out_j` = column `src_j` of V transposed.
        for col in 0..n {
            vt[out_j + col * n] = v[col + src_j * n];
        }
        if s > zero_floor {
            let inv_s = 1.0 / s;
            for r in 0..n {
                u[r + out_j * n] = w[r + src_j * n] * inv_s;
            }
            valid_u_cols = out_j + 1;
        }
    }

    // Orthonormal completion for any numerically zero singular values so U^T U = I_n exactly.
    if valid_u_cols < n {
        let mut cand_idx = 0usize;
        for out_j in valid_u_cols..n {
            while cand_idx < n {
                let mut vec_u = vec![0.0f64; n];
                vec_u[cand_idx] = 1.0;
                cand_idx += 1;
                for _pass in 0..2 {
                    for prev in 0..out_j {
                        let mut dot = 0.0f64;
                        for r in 0..n {
                            dot += u[r + prev * n] * vec_u[r];
                        }
                        for r in 0..n {
                            vec_u[r] -= dot * u[r + prev * n];
                        }
                    }
                }
                let nrm = vec_u.iter().map(|&x| x * x).sum::<f64>().sqrt();
                if nrm > 1.0e-7 {
                    let inv = 1.0 / nrm;
                    for r in 0..n {
                        u[r + out_j * n] = vec_u[r] * inv;
                    }
                    break;
                }
            }
        }
    }

    (sigma, u, vt)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matmul_col_major(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
        let mut c = vec![0.0f64; n * n];
        for col in 0..n {
            for k in 0..n {
                let bkc = b[k + col * n];
                for row in 0..n {
                    c[row + col * n] += a[row + k * n] * bkc;
                }
            }
        }
        c
    }

    fn matmul_at_b(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
        let mut c = vec![0.0f64; n * n];
        for col in 0..n {
            for row in 0..n {
                let mut acc = 0.0;
                for k in 0..n {
                    acc += a[k + row * n] * b[k + col * n];
                }
                c[row + col * n] = acc;
            }
        }
        c
    }

    #[test]
    fn cpu_real_schur_reorder_and_eigenvectors_exact() {
        // Construct a general 10x10 non-symmetric matrix with mixed real and complex conjugate
        // eigenvalues (covers 1/1, 1/2, 2/1, and 2/2 block swaps!).
        let n = 10usize;
        let mut a = vec![0.0f64; n * n];
        let mut x = 0x1234_5678_9abc_def0u64;
        for c in 0..n {
            for r in 0..n {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = ((x >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
                a[r + c * n] = v + if r == c { 0.5 * (r as f64) } else { 0.0 };
            }
        }
        // Strengthen skew-symmetric part to guarantee multiple 2x2 complex conjugate blocks.
        for c in 0..n {
            for r in 0..c {
                a[r + c * n] += 2.0 * (((r + c) % 3) as f64 - 1.0);
                a[c + r * n] -= 2.0 * (((r + c) % 3) as f64 - 1.0);
            }
        }

        let (mut s, mut q, _, _) = cpu_real_schur(n, &a);

        // Verify Q^T Q = I and ||A Q - Q S||_F < 1e-12.
        let qtq = matmul_at_b(n, &q, &q);
        let mut ortho_err = 0.0f64;
        for c in 0..n {
            for r in 0..n {
                let d = qtq[r + c * n] - if r == c { 1.0 } else { 0.0 };
                ortho_err += d * d;
            }
        }
        assert!(ortho_err.sqrt() < 1e-12, "Q ortho err = {:.3e}", ortho_err.sqrt());

        let aq = matmul_col_major(n, &a, &q);
        let qs = matmul_col_major(n, &q, &s);
        let schur_err: f64 = aq
            .iter()
            .zip(qs.iter())
            .map(|(u, v)| (u - v) * (u - v))
            .sum::<f64>()
            .sqrt();
        assert!(schur_err < 1e-12, "||A Q - Q S||_F = {schur_err:.3e}");

        // Reorder for LargestMagnitude, LargestImag, and SmallestReal and check invariance + evecs!
        for target in [
            NonSymEigenTarget::LargestMagnitude,
            NonSymEigenTarget::LargestImag,
            NonSymEigenTarget::SmallestReal,
        ] {
            let p = cpu_reorder_real_schur(n, &mut s, &mut q, 5, target);
            assert!(p == 5 || p == 6);

            let aq2 = matmul_col_major(n, &a, &q);
            let qs2 = matmul_col_major(n, &q, &s);
            let err2: f64 = aq2
                .iter()
                .zip(qs2.iter())
                .map(|(u, v)| (u - v) * (u - v))
                .sum::<f64>()
                .sqrt();
            assert!(
                err2 < 1e-11,
                "After reorder({target:?}): ||A Q - Q S||_F = {err2:.3e}"
            );

            // Check top-p Schur eigenvectors: ||S_top * y - lambda * y|| < 1e-12.
            let (re, im, y) = cpu_schur_eigenvectors(p, &s, n);
            let mut k = 0;
            while k < p {
                if im[k] > 0.0 && k + 1 < p {
                    let mut rr2 = 0.0;
                    let mut ri2 = 0.0;
                    for r in 0..p {
                        let mut sr = 0.0;
                        let mut si = 0.0;
                        for c in 0..p {
                            sr += s[r + c * n] * y[c + k * p];
                            si += s[r + c * n] * y[c + (k + 1) * p];
                        }
                        let dr = sr - (re[k] * y[r + k * p] - im[k] * y[r + (k + 1) * p]);
                        let di = si - (im[k] * y[r + k * p] + re[k] * y[r + (k + 1) * p]);
                        rr2 += dr * dr;
                        ri2 += di * di;
                    }
                    assert!(
                        (rr2 + ri2).sqrt() < 1e-11,
                        "Complex Schur evec residual at {k}: {:.3e}",
                        (rr2 + ri2).sqrt()
                    );
                    k += 2;
                } else {
                    let mut r2 = 0.0;
                    for r in 0..p {
                        let mut sr = 0.0;
                        for c in 0..p {
                            sr += s[r + c * n] * y[c + k * p];
                        }
                        let d = sr - re[k] * y[r + k * p];
                        r2 += d * d;
                    }
                    assert!(
                        r2.sqrt() < 1e-11,
                        "Real Schur evec residual at {k}: {:.3e}",
                        r2.sqrt()
                    );
                    k += 1;
                }
            }
        }
    }
}
