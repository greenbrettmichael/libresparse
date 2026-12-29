//! Canonical spectral target selectors, result containers, portable GPU primitives, and
//! small-dimension `f64` dense spectral kernels shared across sparse iterative eigensolvers
//! ([`crate::lobpcg_solve`], [`crate::lanczos_eig`], [`crate::arnoldi_eig`],
//! [`crate::shift_invert_sym_eig`]), randomized SVD ([`crate::rsvd_operator`]), and randomized
//! Nyström methods ([`crate::nystrom_approx`]).
//!
//! # Public Types
//! - [`EigenTarget`]: Selects which part of the real spectrum to compute in symmetric sparse
//!   eigensolvers (`SmallestAlgebraic`, `LargestAlgebraic`, `LargestMagnitude`, `SmallestMagnitude`).
//! - [`NonSymEigenTarget`]: Selects which part of the complex spectrum to compute in
//!   non-symmetric Krylov–Schur / Arnoldi eigensolvers (`LargestMagnitude`, `SmallestMagnitude`,
//!   `LargestReal`, `SmallestReal`, `LargestImag`).
//! - [`SparseEigenResult`]: Unified result container returned by LOBPCG, Thick-Restart Lanczos,
//!   and symmetric Shift-and-Invert solvers.
//! - [`NonSymEigenResult`]: Unified result container returned by Krylov–Schur / Arnoldi and
//!   non-symmetric Shift-and-Invert solvers, using LAPACK `dgeev` real/imaginary column packing
//!   for complex conjugate eigenpairs.
//!
//! # Portability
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

/// Selects which part of the real spectrum to compute for symmetric sparse eigensolvers
/// ([`crate::lobpcg_solve`], [`crate::lobpcg_solve_generalized`], [`crate::lanczos_eig`], and
/// [`crate::lanczos_eig_b_inner`]).
///
/// Mirrors ARPACK's symmetric `WHICH` parameter (`"SA"`, `"LA"`, `"LM"`, `"SM"`).
///
/// Note: For interior or smallest-magnitude eigenvalues of indefinite or strongly clustered
/// matrices, standard Krylov/LOBPCG methods converge slowly; prefer [`crate::shift_invert_sym_eig`]
/// with a shift `σ` near the region of interest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EigenTarget {
    /// Smallest algebraic eigenvalues (`λ₀ ≤ λ₁ ≤ …`, ARPACK `"SA"`). Common for ground states,
    /// lowest vibrational modes, and graph Laplacian Fiedler vectors.
    SmallestAlgebraic,
    /// Largest algebraic eigenvalues (`λ₀ ≥ λ₁ ≥ …`, ARPACK `"LA"`). Common for principal
    /// components and leading covariance/kernel modes.
    LargestAlgebraic,
    /// Largest magnitude eigenvalues (`|λ₀| ≥ |λ₁| ≥ …`, ARPACK `"LM"`). Used for spectral radius
    /// estimation and shift-and-invert back-transformation.
    LargestMagnitude,
    /// Smallest magnitude eigenvalues (`|λ₀| ≤ |λ₁| ≤ …`, ARPACK `"SM"`). Targets eigenvalues
    /// closest to zero.
    SmallestMagnitude,
}

/// Selects which part of the complex spectrum to compute for non-symmetric sparse eigensolvers
/// ([`crate::arnoldi_eig`]).
///
/// Mirrors ARPACK's non-symmetric `WHICH` parameter (`"LM"`, `"SM"`, `"LR"`, `"SR"`, `"LI"`).
/// For interior eigenvalues near a target shift `σ ∈ ℝ`, prefer
/// [`crate::shift_invert_nonsym_eig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NonSymEigenTarget {
    /// Largest magnitude (`|λ|` descending, ARPACK `"LM"`). Used for spectral radius, dominant
    /// Markov modes, and shift-and-invert spectral transformation.
    LargestMagnitude,
    /// Smallest magnitude (`|λ|` ascending, ARPACK `"SM"`). Targets eigenvalues closest to the
    /// origin.
    SmallestMagnitude,
    /// Largest real part (`Re(λ)` descending, ARPACK `"LR"`). Used for continuous-time linear
    /// stability analysis (rightmost poles / spectral abscissa).
    LargestReal,
    /// Smallest real part (`Re(λ)` ascending, ARPACK `"SR"`). Targets leftmost eigenvalues in the
    /// complex plane.
    SmallestReal,
    /// Largest imaginary magnitude (`|Im(λ)|` descending, ARPACK `"LI"`). Targets highest-frequency
    /// oscillatory modes.
    LargestImag,
}

/// Canonical result container for symmetric sparse iterative eigensolvers: LOBPCG
/// ([`crate::lobpcg_solve`], [`crate::lobpcg_solve_generalized`]), Thick-Restart Lanczos
/// ([`crate::lanczos_eig`], [`crate::lanczos_eig_b_inner`]), and symmetric Shift-and-Invert
/// ([`crate::shift_invert_sym_eig`], [`crate::shift_invert_sym_eig_with_operator`]).
///
/// Carries the converged (or best available) eigenvalues on host in `f64`, the corresponding
/// column-major eigenvector matrix on device, per-eigenpair residual norms, and convergence
/// telemetry.
pub struct SparseEigenResult<F: Float> {
    /// Computed eigenvalues on host (`f64`), sorted according to the requested [`EigenTarget`]
    /// (or ascending distance `|λ - σ|` from the shift `σ` for shift-and-invert).
    pub eigenvalues: Vec<f64>,
    /// Column-major GPU matrix (`n × k`) whose column `j` is the eigenvector corresponding to
    /// `eigenvalues[j]`: Euclidean-orthonormal (`Vᵀ V = I`) for standard problems `A x = λ x`, or
    /// `B`-orthonormal (`Vᵀ B V = I`) for generalized symmetric-definite problems `A x = λ B x`.
    pub eigenvectors: DenseMatrix<F>,
    /// Residual 2-norms `‖A xⱼ - λⱼ B xⱼ‖₂` (with `B = I` for standard problems) for each
    /// returned eigenpair.
    pub residual_norms: Vec<f64>,
    /// `true` if all requested eigenpairs met the convergence tolerance within the iteration or
    /// restart budget.
    pub converged: bool,
    /// Number of returned eigenpairs that individually satisfied the convergence tolerance.
    pub num_converged: usize,
    /// Number of outer iterations (LOBPCG) or restart cycles (Lanczos / Shift-and-Invert)
    /// executed.
    pub iterations: usize,
    /// Total single-vector equivalent applications of the primary operator `A` (or shift-invert
    /// operator `T = (A - σ B)⁻¹ B`).
    pub matvecs: usize,
}

/// Canonical result container for non-symmetric sparse iterative eigensolvers: Krylov–Schur /
/// Arnoldi ([`crate::arnoldi_eig`]) and non-symmetric Shift-and-Invert
/// ([`crate::shift_invert_nonsym_eig`], [`crate::shift_invert_nonsym_eig_with_operator`]).
///
/// Complex conjugate eigenpairs `(α + i β, α − i β)` follow the standard LAPACK `dgeev`
/// real-storage column-packing convention:
/// - If `eigenvalues_im[j] == 0.0`, column `j` of `eigenvectors` is the real eigenvector.
/// - If `eigenvalues_im[j] > 0.0`, `eigenvalues_im[j + 1] == -eigenvalues_im[j]` and columns `j`
///   and `j + 1` of `eigenvectors` hold the real and imaginary parts `(v_r, v_i)` of the conjugate
///   eigenvector pair `v_r ± i v_i`.
///
/// Note that when the requested `k` cuts across a complex conjugate pair, the solver includes both
/// members of the pair so the returned count (`eigenvalues_re.len()`) may be `k + 1`.
pub struct NonSymEigenResult<F: Float> {
    /// Real parts of the computed eigenvalues on host (`f64`), ordered by [`NonSymEigenTarget`]
    /// (or ascending `|λ - σ|` for shift-and-invert).
    pub eigenvalues_re: Vec<f64>,
    /// Imaginary parts of the computed eigenvalues on host (`f64`), with complex conjugate pairs
    /// stored consecutively as `+β, −β` (`β > 0`).
    pub eigenvalues_im: Vec<f64>,
    /// Column-major GPU matrix (`n × ncols`) storing real and complex-conjugate eigenvectors in
    /// LAPACK `dgeev` real/imaginary column packing.
    pub eigenvectors: DenseMatrix<F>,
    /// Residual 2-norms `‖A vⱼ - λⱼ vⱼ‖₂` (evaluated over complex arithmetic for conjugate pairs)
    /// for each returned eigenpair.
    pub residual_norms: Vec<f64>,
    /// `true` if all requested eigenpairs met the convergence tolerance within the restart budget.
    pub converged: bool,
    /// Number of returned eigenpairs that individually satisfied the convergence tolerance.
    pub num_converged: usize,
    /// Number of Krylov–Schur restart cycles executed.
    pub iterations: usize,
    /// Total single-vector applications of `A` (or shift-invert operator `(A - σ I)⁻¹`).
    pub matvecs: usize,
}

// ============================================================================
// Portable GPU Helper Kernels (Pure-u32 Box-Muller PRNG, Block Residuals, Norms)
// ============================================================================

/// Pure-`u32` finalizer hash (MurmurHash3 fmix32) — 100% WebGPU/WGSL portable (no `u64`).
#[cube]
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
fn fill_gaussian_1d_kernel<F: Float>(out: &mut [F], len_u32: u32, seed_lo: u32, seed_hi: u32) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let len = len_u32 as usize;
    let inv_u32 = f32::new(2.3283064e-10_f32); // 2^-32
    let eps = f32::new(1.0e-7_f32);
    let one_minus_eps = f32::new(1.0_f32) - eps;
    let two_pi = f32::new(6.2831855_f32);
    let neg_two = f32::new(-2.0_f32);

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
    out: &mut [F],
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
    let inv_u32 = f32::new(2.3283064e-10_f32);
    let eps = f32::new(1.0e-7_f32);
    let one_minus_eps = f32::new(1.0_f32) - eps;
    let two_pi = f32::new(6.2831855_f32);
    let neg_two = f32::new(-2.0_f32);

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
pub(crate) fn random_gaussian_vec<F: Float + CubeElement>(
    client: &Client,
    n: usize,
    seed: u64,
) -> DeviceVec<F> {
    let out = DeviceVec::<F>::uninit(client, n);
    if n > 0 {
        let (cc, cd) = launch_config_1d(n);
        unsafe {
            fill_gaussian_1d_kernel::launch_unchecked::<F>(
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
pub(crate) fn random_gaussian_matrix<F: Float + CubeElement>(
    client: &Client,
    nrows: usize,
    ncols: usize,
    seed: u64,
) -> DenseMatrix<F> {
    let out = DenseMatrix::<F>::uninit(client, nrows, ncols);
    let total = nrows * ncols;
    if total > 0 {
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            fill_gaussian_mat_kernel::launch_unchecked::<F>(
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
    src: &[F],
    dst: &mut [F],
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
pub(crate) fn dense_transpose_gpu<F: Float + CubeElement>(
    client: &Client,
    src: &DenseMatrix<F>,
) -> DenseMatrix<F> {
    let m = src.nrows();
    let n = src.ncols();
    let dst = DenseMatrix::<F>::uninit(client, n, m);
    let total = m * n;
    if total > 0 {
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            spectral_transpose_kernel::launch_unchecked::<F>(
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
fn thin_identity_kernel<F: Float>(out: &mut [F], m_u32: u32, k_u32: u32, ld_u32: u32) {
    let m = m_u32 as usize;
    let k = k_u32 as usize;
    let ld = ld_u32 as usize;
    let total = m * k;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let c = idx / m;
        let r = idx - c * m;
        out[r + c * ld] = if r == c {
            F::new(1.0_f32)
        } else {
            F::new(0.0_f32)
        };
        idx += stride;
    }
}

/// Extract upper-triangular `R` (`k x k`, tightly packed) from a `geqrf` matrix (`m x k`, `ld_qr`).
#[cube(launch_unchecked)]
fn extract_upper_r_small_kernel<F: Float>(qr: &[F], r_out: &mut [F], k_u32: u32, ld_qr_u32: u32) {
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
            F::new(0.0_f32)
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
pub(crate) fn thin_qr_orthonormalize_host_r<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    y: &mut DenseMatrix<F>,
    want_r: bool,
    strict_ortho: bool,
) -> Result<(DenseMatrix<F>, Option<Vec<f64>>)> {
    let m = y.nrows();
    let k = y.ncols();
    if m < k {
        return Err(LibreSparseError::InvalidConfig(format!(
            "thin_qr_orthonormalize requires m >= k (got {m} x {k})"
        )));
    }
    if m == 0 || k == 0 {
        let q = DenseMatrix::<F>::zeros(client, m, k);
        return Ok((q, if want_r { Some(Vec::new()) } else { None }));
    }

    // Fast BLAS-3 Cholesky-QR2 / Shifted Cholesky-QR3 path for tall-skinny matrices
    // (leaves `y` intact on Householder fallback).
    if m >= 4 * k && k <= 128 {
        let is_f32 = size_of::<F>() <= 4;
        // Unshifted CholQR2 requires kappa(Y) safely below eps^{-1/2}:
        // ~1e6 for f64 (eps^{-1/2} ~ 6.7e7), ~1e2 for f32 (eps^{-1/2} ~ 2.9e3).
        let cond_floor = if is_f32 { 1.0e-2 } else { 1.0e-6 };
        let single_pass_floor = if is_f32 { 0.25 } else { 0.05 };
        // Shifted CholQR3 pass-2 acceptance threshold (on Q1 after shifted pass 1):
        // kappa(Q1) <= 500 in f32 (kappa(Q1)^2 * eps ~ 0.03) or <= 1e6 in f64.
        let shifted_p2_floor = if is_f32 { 2.0e-3 } else { 1.0e-6 };

        let mut g_dev = DenseMatrix::<F>::uninit(client, k, k);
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

        // Try unshifted Cholesky-QR first; if ill-conditioned (common for decaying low-rank
        // spectra in f32, e.g. kappa(Y) ~ 1e3..1e5), use Shifted Cholesky-QR3 (Fukaya et al. 2020).
        let mut used_shift = false;
        let pass1 = match cpu_cholesky_upper(k, &g1) {
            Some((r1, d_min1, d_max1)) if d_min1 > cond_floor * d_max1 => {
                cpu_invert_upper_tri(k, &r1).map(|r1_inv| (r1, r1_inv, d_min1, d_max1))
            }
            _ => {
                let mut trace = 0.0f64;
                for i in 0..k {
                    let d = g1[i + i * k];
                    if d.is_finite() && d > 0.0 {
                        trace += d;
                    }
                }
                if trace > 0.0 && trace.is_finite() {
                    let eps = if is_f32 {
                        1.192_092_9e-7_f64
                    } else {
                        2.220_446_049_250_313e-16_f64
                    };
                    let mut shift =
                        (16.0 * eps * ((m as f64).sqrt() + k as f64) * trace).max(1.0e-300);
                    let mut g1_shifted = g1.clone();
                    let mut found = None;
                    for _ in 0..4 {
                        for i in 0..k {
                            g1_shifted[i + i * k] = g1[i + i * k] + shift;
                        }
                        if let Some((r1, d_min1, d_max1)) = cpu_cholesky_upper(k, &g1_shifted)
                            && d_min1 > 1.0e-6 * d_max1
                            && let Some(r1_inv) = cpu_invert_upper_tri(k, &r1)
                        {
                            used_shift = true;
                            found = Some((r1, r1_inv, d_min1, d_max1));
                            break;
                        }
                        shift *= 16.0;
                    }
                    found
                } else {
                    None
                }
            }
        };

        if let Some((r1, r1_inv, d_min1, d_max1)) = pass1 {
            let r1_inv_dev = f64_col_major_to_dense::<F>(client, k, k, &r1_inv)?;
            let mut q1 = DenseMatrix::<F>::uninit(client, m, k);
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

            if !used_shift && !strict_ortho && !want_r && d_min1 > single_pass_floor * d_max1 {
                return Ok((q1, None));
            }

            // Pass 2: unshifted Cholesky-QR on Q1.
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
            let p2_floor = if used_shift { shifted_p2_floor } else { 1.0e-3 };
            if let Some((r2, d_min2, d_max2)) = cpu_cholesky_upper(k, &g2)
                && d_min2 > p2_floor * d_max2
                && let Some(r2_inv) = cpu_invert_upper_tri(k, &r2)
            {
                let r2_inv_dev = f64_col_major_to_dense::<F>(client, k, k, &r2_inv)?;
                let mut q2 = DenseMatrix::<F>::uninit(client, m, k);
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

                // Pass 3 (only if shifted pass 1 left kappa(Q1) > 10 and strict orthogonality or R is requested).
                let q_final = if used_shift && (strict_ortho || want_r) && d_min2 <= 0.1 * d_max2 {
                    crate::blas3::gemm(
                        client,
                        Transpose::Trans,
                        Transpose::NoTrans,
                        F::new(1.0),
                        &q2,
                        &q2,
                        F::new(0.0),
                        &mut g_dev,
                    )?;
                    let g3 = dense_to_f64_col_major(client, &g_dev)?;
                    if let Some((r3, d_min3, d_max3)) = cpu_cholesky_upper(k, &g3)
                        && d_min3 > 1.0e-2 * d_max3
                        && let Some(r3_inv) = cpu_invert_upper_tri(k, &r3)
                    {
                        let r3_inv_dev = f64_col_major_to_dense::<F>(client, k, k, &r3_inv)?;
                        let mut q3 = DenseMatrix::<F>::uninit(client, m, k);
                        crate::blas3::gemm(
                            client,
                            Transpose::NoTrans,
                            Transpose::NoTrans,
                            F::new(1.0),
                            &q2,
                            &r3_inv_dev,
                            F::new(0.0),
                            &mut q3,
                        )?;
                        Some(q3)
                    } else {
                        None
                    }
                } else {
                    Some(q2)
                };

                if let Some(qf) = q_final {
                    let r_host = if want_r {
                        if !used_shift {
                            Some(cpu_upper_tri_mul(k, &r2, &r1))
                        } else {
                            // Compute R = upper(Q_final^T * Y) directly for 1*eps backward error
                            // without kappa(R1) rounding amplification.
                            crate::blas3::gemm(
                                client,
                                Transpose::Trans,
                                Transpose::NoTrans,
                                F::new(1.0),
                                &qf,
                                y,
                                F::new(0.0),
                                &mut g_dev,
                            )?;
                            let mut r_mat = dense_to_f64_col_major(client, &g_dev)?;
                            for col in 0..k {
                                for row in (col + 1)..k {
                                    r_mat[row + col * k] = 0.0;
                                }
                            }
                            Some(r_mat)
                        }
                    } else {
                        None
                    };
                    return Ok((qf, r_host));
                }
            }
        }
    }

    // Unconditionally stable Householder QR fallback.
    let tau = geqrf(client, y)?;
    let r_host = if want_r {
        let r_out = DenseMatrix::<F>::uninit(client, k, k);
        let (cc, cd) = launch_config_1d(k * k);
        unsafe {
            extract_upper_r_small_kernel::launch_unchecked::<F>(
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

    let mut q = DenseMatrix::<F>::uninit(client, m, k);
    let (cc, cd) = launch_config_1d(m * k);
    unsafe {
        thin_identity_kernel::launch_unchecked::<F>(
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
pub(crate) fn thin_qr_orthonormalize<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    y: &mut DenseMatrix<F>,
    want_r: bool,
) -> Result<(DenseMatrix<F>, Option<DenseMatrix<F>>)> {
    let k = y.ncols();
    let (q, r_host) = thin_qr_orthonormalize_host_r(client, y, want_r, true)?;
    let r_mat = match r_host {
        Some(r_f64) => Some(f64_col_major_to_dense::<F>(client, k, k, &r_f64)?),
        None => None,
    };
    Ok((q, r_mat))
}

/// Maximum column count `k` supported by the single-CTA GPU Cholesky-QR workspace (`56 × 56`
/// fits within `12.5 KB` of shared memory in `f32`, strictly below WebGPU's `16 KB` limit).
pub(crate) const ASYNC_CHOL_MAX_K: usize = 56;

/// Portable Split-K tall-skinny Gram kernel computing `G = A^T * B` (`k × k`, `k <= 64`)
/// for tall-skinny column-major matrices `A`, `B` (`m × k`) with 100% coalesced 32-row warp loads.
///
/// When `same_ab == true`, launches only the `nb*(nb+1)/2` upper-triangular `16×16` blocks
/// (via 1D `CUBE_POS_X`, `slice = CUBE_POS_Y`) and loads `A` once on diagonal blocks.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn tall_skinny_gram_splitk_kernel<F: Float>(
    a: &[F],
    b: &[F],
    partials: &mut [F],
    m_u32: u32,
    k_u32: u32,
    lda_u32: u32,
    ldb_u32: u32,
    m_chunk_u32: u32,
    nb_u32: u32,
    #[comptime] same_ab: bool,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;

    let m = m_u32 as usize;
    let k = k_u32 as usize;
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let m_chunk = m_chunk_u32 as usize;
    let nb = nb_u32 as usize;

    let (bx, by, slice) = if comptime!(same_ab) {
        let mut bx_u = 0usize;
        let mut rem = CUBE_POS_X as usize;
        while rem >= nb - bx_u {
            rem -= nb - bx_u;
            bx_u += 1;
        }
        (bx_u, bx_u + rem, CUBE_POS_Y as usize)
    } else {
        (
            CUBE_POS_X as usize,
            CUBE_POS_Y as usize,
            CUBE_POS_Z as usize,
        )
    };

    let r_start = slice * m_chunk;
    let mut r_end = r_start + m_chunk;
    if r_end > m {
        r_end = m;
    }

    let col_a_base = bx * 16;
    let col_b_base = by * 16;

    // 32 rows × 16 cols with padded stride 33 (zero bank conflicts, 4.2 KB total smem in f32).
    let mut sa = Shared::<[F]>::new_slice(528usize);
    let mut sb = Shared::<[F]>::new_slice(528usize);

    let r_off = tid & 31;
    let c_off0 = tid >> 5usize;
    let c_off1 = c_off0 + 8;

    let diag_block = comptime!(same_ab) && bx == by;
    let mut acc = F::new(0.0_f32);

    let mut r0 = r_start;
    while r0 < r_end {
        let gr = r0 + r_off;
        let in_r = gr < r_end;

        let ca0 = col_a_base + c_off0;
        let ca1 = col_a_base + c_off1;
        sa[r_off + c_off0 * 33] = if in_r && ca0 < k {
            a[gr + ca0 * lda]
        } else {
            F::new(0.0_f32)
        };
        sa[r_off + c_off1 * 33] = if in_r && ca1 < k {
            a[gr + ca1 * lda]
        } else {
            F::new(0.0_f32)
        };

        if !diag_block {
            let cb0 = col_b_base + c_off0;
            let cb1 = col_b_base + c_off1;
            sb[r_off + c_off0 * 33] = if in_r && cb0 < k {
                b[gr + cb0 * ldb]
            } else {
                F::new(0.0_f32)
            };
            sb[r_off + c_off1 * 33] = if in_r && cb1 < k {
                b[gr + cb1 * ldb]
            } else {
                F::new(0.0_f32)
            };
        }

        sync_cube();

        if diag_block {
            let base_a = tx * 33;
            let base_b = ty * 33;
            #[unroll]
            for t in 0..32usize {
                acc += sa[t + base_a] * sa[t + base_b];
            }
        } else {
            let base_a = tx * 33;
            let base_b = ty * 33;
            #[unroll]
            for t in 0..32usize {
                acc += sa[t + base_a] * sb[t + base_b];
            }
        }

        sync_cube();
        r0 += 32;
    }

    let out_r = col_a_base + tx;
    let out_c = col_b_base + ty;
    if out_r < k && out_c < k {
        partials[slice * (k * k) + out_r + out_c * k] = acc;
    }
}

/// Reduce Split-K partials of `tall_skinny_gram_splitk_kernel` (`Q_B^T * B^T`) directly into
/// upper-triangular `R_B` (`out[0..k*k]`, zeroing the strict lower triangle) and pack the sticky
/// `status[0]` failure flag into `out[k*k]` so the host performs a SINGLE readback synchronization.
#[cube(launch_unchecked)]
fn tall_skinny_gram_reduce_final_r_kernel<F: Float>(
    partials: &[F],
    status: &[u32],
    out: &mut [F],
    k_u32: u32,
    slices_u32: u32,
) {
    let idx = ABSOLUTE_POS;
    let k = k_u32 as usize;
    let kk = k * k;
    if idx < kk {
        let col = idx / k;
        let row = idx - col * k;
        if row <= col {
            let slices = slices_u32 as usize;
            let mut sum = F::new(0.0_f32);
            let mut s = 0usize;
            while s < slices {
                sum += partials[s * kk + idx];
                s += 1;
            }
            out[idx] = sum;
        } else {
            out[idx] = F::new(0.0_f32);
        }
    } else if idx == kk {
        out[kk] = if status[0] == 0u32 {
            F::new(0.0_f32)
        } else {
            F::new(1.0_f32)
        };
    }
}

/// Portable GPU right upper-triangular multiply `Q = Y * R_inv` (`m × k`, `k <= 64`).
///
/// Exploits upper-triangularity of `R_inv` (2× fewer FMAs), caches 16 columns of `R_inv` in
/// 4 KB shared memory (`f32`), and processes `128 rows × 16 cols` per CTA (halving `Y` reads).
#[cube(launch_unchecked)]
fn tall_skinny_trmm_upper_kernel<F: Float>(
    y: &[F],
    r_inv: &[F],
    q: &mut [F],
    m_u32: u32,
    k_u32: u32,
    ldy_u32: u32,
    ldq_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let m = m_u32 as usize;
    let k = k_u32 as usize;
    let ldy = ldy_u32 as usize;
    let ldq = ldq_u32 as usize;

    let row = (CUBE_POS_X as usize) * 128 + tid;
    let c_base = (CUBE_POS_Y as usize) * 16;
    let mut k_max = c_base + 16;
    if k_max > k {
        k_max = k;
    }

    // 16 cols × 64 rows = 1024 elements (4 KB in f32, 8 KB in f64 — strictly < 16 KB WebGPU limit).
    let mut s_rinv = Shared::<[F]>::new_slice(1024usize);
    let mut l_idx = tid;
    while l_idx < 1024 {
        let j = l_idx >> 6usize;
        let r = l_idx & 63usize;
        let col = c_base + j;
        s_rinv[l_idx] = if col < k && r <= col {
            r_inv[r + col * k]
        } else {
            F::new(0.0_f32)
        };
        l_idx += 128;
    }

    sync_cube();

    if row < m {
        let mut a0 = F::new(0.0_f32);
        let mut a1 = F::new(0.0_f32);
        let mut a2 = F::new(0.0_f32);
        let mut a3 = F::new(0.0_f32);
        let mut a4 = F::new(0.0_f32);
        let mut a5 = F::new(0.0_f32);
        let mut a6 = F::new(0.0_f32);
        let mut a7 = F::new(0.0_f32);
        let mut a8 = F::new(0.0_f32);
        let mut a9 = F::new(0.0_f32);
        let mut a10 = F::new(0.0_f32);
        let mut a11 = F::new(0.0_f32);
        let mut a12 = F::new(0.0_f32);
        let mut a13 = F::new(0.0_f32);
        let mut a14 = F::new(0.0_f32);
        let mut a15 = F::new(0.0_f32);

        let mut t = 0usize;
        while t < k_max {
            let yv = y[row + t * ldy];
            a0 += yv * s_rinv[t];
            a1 += yv * s_rinv[t + 64];
            a2 += yv * s_rinv[t + 128];
            a3 += yv * s_rinv[t + 192];
            a4 += yv * s_rinv[t + 256];
            a5 += yv * s_rinv[t + 320];
            a6 += yv * s_rinv[t + 384];
            a7 += yv * s_rinv[t + 448];
            a8 += yv * s_rinv[t + 512];
            a9 += yv * s_rinv[t + 576];
            a10 += yv * s_rinv[t + 640];
            a11 += yv * s_rinv[t + 704];
            a12 += yv * s_rinv[t + 768];
            a13 += yv * s_rinv[t + 832];
            a14 += yv * s_rinv[t + 896];
            a15 += yv * s_rinv[t + 960];
            t += 1;
        }

        if c_base < k {
            q[row + c_base * ldq] = a0;
        }
        if c_base + 1 < k {
            q[row + (c_base + 1) * ldq] = a1;
        }
        if c_base + 2 < k {
            q[row + (c_base + 2) * ldq] = a2;
        }
        if c_base + 3 < k {
            q[row + (c_base + 3) * ldq] = a3;
        }
        if c_base + 4 < k {
            q[row + (c_base + 4) * ldq] = a4;
        }
        if c_base + 5 < k {
            q[row + (c_base + 5) * ldq] = a5;
        }
        if c_base + 6 < k {
            q[row + (c_base + 6) * ldq] = a6;
        }
        if c_base + 7 < k {
            q[row + (c_base + 7) * ldq] = a7;
        }
        if c_base + 8 < k {
            q[row + (c_base + 8) * ldq] = a8;
        }
        if c_base + 9 < k {
            q[row + (c_base + 9) * ldq] = a9;
        }
        if c_base + 10 < k {
            q[row + (c_base + 10) * ldq] = a10;
        }
        if c_base + 11 < k {
            q[row + (c_base + 11) * ldq] = a11;
        }
        if c_base + 12 < k {
            q[row + (c_base + 12) * ldq] = a12;
        }
        if c_base + 13 < k {
            q[row + (c_base + 13) * ldq] = a13;
        }
        if c_base + 14 < k {
            q[row + (c_base + 14) * ldq] = a14;
        }
        if c_base + 15 < k {
            q[row + (c_base + 15) * ldq] = a15;
        }
    }
}

/// Fused single-CTA 256-thread (`16 × 16`) Split-K Gram reduction + 2D-parallel Cholesky
/// factorization + upper-triangular inversion (`G + s*I = R^T R`, `r_inv_out = R^{-1}`) for
/// `k <= ASYNC_CHOL_MAX_K` (56).
///
/// Reduces Split-K `partials` directly into shared memory across 256 threads, runs the trailing
/// Cholesky rank-1 update in 2D across `16 × 16` threads with fused next-pivot updates (`2k`
/// barriers), and keeps every `sync_cube()` in statically uniform control flow for full WGSL
/// compliance.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gram_reduce_and_chol_inv_kernel<F: Float + CubeElement>(
    partials: &[F],
    r_inv_out: &mut [F],
    status: &mut [u32],
    k_u32: u32,
    slices_u32: u32,
    shift_scale: InputScalar,
    cond_floor: InputScalar,
    #[comptime] allow_shift: bool,
    #[comptime] reset_status: bool,
) {
    let shift_scale = shift_scale.get::<F>();
    let cond_floor = cond_floor.get::<F>();
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;
    let k = k_u32 as usize;
    let kk = k * k;
    let slices = slices_u32 as usize;

    // 56 × 56 = 3136 elements (12.5 KB in f32, strictly < 16 KB WebGPU limit).
    // Upper triangle (row <= col) stores G -> R; strict lower triangle caches columns of R^{-1}.
    let mut s_r = Shared::<[F]>::new_slice(3136usize);
    let mut s_diag = Shared::<[F]>::new_slice(64usize);
    // s_meta[0] = ok (1.0 or 0.0)
    let mut s_meta = Shared::<[F]>::new_slice(4usize);

    if comptime!(reset_status) && tid == 0 {
        status[0] = 0u32;
    }

    // 1. Reduce upper triangle of Split-K partials directly into shared memory across 256 threads.
    let mut idx = tid;
    while idx < kk {
        let col = idx / k;
        let row = idx - col * k;
        if row <= col {
            let mut sum = F::new(0.0_f32);
            let mut s = 0usize;
            while s < slices {
                sum += partials[s * kk + idx];
                s += 1;
            }
            s_r[idx] = sum;
        }
        idx += 256;
    }
    sync_cube();

    // 2. Apply optional Fukaya diagonal shift and factor pivot p = 0.
    if tid == 0 {
        if comptime!(allow_shift) {
            let mut trace = F::new(0.0_f32);
            let mut i = 0usize;
            while i < k {
                let d = s_r[i + i * k];
                if d > F::new(0.0_f32) {
                    trace += d;
                }
                i += 1;
            }
            let shift = shift_scale * trace;
            let mut j = 0usize;
            while j < k {
                s_r[j + j * k] = s_r[j + j * k] + shift;
                j += 1;
            }
        }
        let d2 = s_r[0];
        if d2 > F::new(0.0_f32) {
            let d = F::sqrt(d2);
            s_r[0] = d;
            s_diag[0] = F::new(1.0_f32) / d;
            s_meta[0] = F::new(1.0_f32);
        } else {
            s_diag[0] = F::new(1.0_f32);
            s_meta[0] = F::new(0.0_f32);
        }
    }
    sync_cube();

    // 3. 2D-parallel Cholesky factorization with fused next-pivot update (only 2 barriers/column).
    let mut p = 0usize;
    while p + 1 < k {
        let ok = s_meta[0] != F::new(0.0_f32);
        if ok {
            let j = p + 1 + tid;
            if j < k {
                s_r[p + j * k] = s_r[p + j * k] * s_diag[p];
            }
        }
        sync_cube();

        if ok {
            let mut j = p + 1 + ty;
            while j < k {
                let r_pj = s_r[p + j * k];
                let mut i = p + 1 + tx;
                while i <= j {
                    s_r[i + j * k] = s_r[i + j * k] - s_r[p + i * k] * r_pj;
                    i += 16;
                }
                j += 16;
            }
            if tid == 0 {
                // Thread (0, 0) owns (p+1, p+1), so it immediately computes the next pivot.
                let np = p + 1;
                let d2 = s_r[np + np * k];
                if d2 > F::new(0.0_f32) {
                    let d = F::sqrt(d2);
                    s_r[np + np * k] = d;
                    s_diag[np] = F::new(1.0_f32) / d;
                } else {
                    s_meta[0] = F::new(0.0_f32);
                    s_diag[np] = F::new(1.0_f32);
                }
            }
        }
        sync_cube();
        p += 1;
    }

    // 4. Verify diagonal conditioning ratio.
    if tid == 0 && s_meta[0] != F::new(0.0_f32) {
        let mut d_min = s_r[0];
        let mut d_max = s_r[0];
        let mut i = 1usize;
        while i < k {
            let d = s_r[i + i * k];
            if d < d_min {
                d_min = d;
            }
            if d > d_max {
                d_max = d;
            }
            i += 1;
        }
        if !(d_max > F::new(0.0_f32) && d_min > cond_floor * d_max) {
            s_meta[0] = F::new(0.0_f32);
        }
    }
    sync_cube();

    // 5. Barrier-free parallel column back-substitution for R^{-1}.
    if s_meta[0] != F::new(0.0_f32) {
        let j = tid;
        if j < k {
            let dj = s_diag[j];
            r_inv_out[j + j * k] = dj;
            let mut lo = j + 1;
            while lo < k {
                r_inv_out[lo + j * k] = F::new(0.0_f32);
                lo += 1;
            }
            let mut ii = j;
            while ii > 0 {
                ii -= 1;
                let mut sum = s_r[ii + j * k] * dj;
                let mut t = ii + 1;
                while t < j {
                    sum += s_r[ii + t * k] * s_r[j + t * k];
                    t += 1;
                }
                let val = (F::new(0.0_f32) - sum) * s_diag[ii];
                s_r[j + ii * k] = val;
                r_inv_out[ii + j * k] = val;
            }
        }
    } else {
        if tid == 0 {
            status[0] = 1u32;
        }
        let mut widx = tid;
        while widx < kk {
            let col = widx / k;
            let row = widx - col * k;
            r_inv_out[widx] = if row == col {
                F::new(1.0_f32)
            } else {
                F::new(0.0_f32)
            };
            widx += 256;
        }
    }
}

/// Reusable GPU workspace for zero-host-sync Shifted Cholesky-QR3 orthonormalization
/// (`k <= ASYNC_CHOL_MAX_K`).
pub(crate) struct AsyncCholQrWorkspace<F: Float> {
    k: usize,
    r_inv_dev: DenseMatrix<F>,
    r_and_status: cubecl::server::Handle,
    partials: cubecl::server::Handle,
    max_slices: usize,
    status: cubecl::server::Handle,
    _marker: core::marker::PhantomData<F>,
}

impl<F: Float + CubeElement + num_traits::Float> AsyncCholQrWorkspace<F> {
    pub(crate) fn new(client: &Client, max_rows: usize, k: usize) -> Self {
        let nb = k.div_ceil(16);
        let blocks_2d = nb * (nb + 1) / 2;
        // Keep partials small (~16-32 slices) so single-CTA reduction stays under ~5 us while
        // still launching >= 96 CTAs to saturate the GPU during tall-skinny Gram computation.
        let max_slices = 128usize
            .div_ceil(blocks_2d.max(1))
            .clamp(1, (max_rows / 128).clamp(1, 32));
        let partials_elems = (max_slices * k * k).max(1);
        let partials = client.empty(partials_elems * size_of::<F>());
        let r_and_status = client.empty((k * k + 1) * size_of::<F>());
        let status = client.empty(size_of::<u32>());
        Self {
            k,
            r_inv_dev: DenseMatrix::uninit(client, k, k),
            r_and_status,
            partials,
            max_slices,
            status,
            _marker: core::marker::PhantomData,
        }
    }

    fn launch_gram_splitk(
        &self,
        client: &Client,
        a: &DenseMatrix<F>,
        b: &DenseMatrix<F>,
        same_ab: bool,
    ) -> usize {
        let m = a.nrows();
        let k = self.k;
        let nb = k.div_ceil(16);
        let blocks_2d = if same_ab { nb * (nb + 1) / 2 } else { nb * nb };
        let slices = 128usize
            .div_ceil(blocks_2d.max(1))
            .clamp(1, (m / 128).clamp(1, self.max_slices));
        let m_chunk = m.div_ceil(slices).div_ceil(32) * 32;
        let p_len = slices * k * k;
        let p_arg = unsafe { BufferArg::from_raw_parts(self.partials.clone(), p_len.max(1)) };
        let grid = if same_ab {
            CubeCount::Static(blocks_2d as u32, slices as u32, 1)
        } else {
            CubeCount::Static(nb as u32, nb as u32, slices as u32)
        };
        unsafe {
            tall_skinny_gram_splitk_kernel::launch_unchecked::<F>(
                client,
                grid,
                CubeDim::new_2d(16, 16),
                a.as_array_arg(),
                b.as_array_arg(),
                p_arg,
                m as u32,
                k as u32,
                a.ld() as u32,
                b.ld() as u32,
                m_chunk as u32,
                nb as u32,
                same_ab,
            );
        }
        slices
    }

    fn gram_chol_inv(
        &self,
        client: &Client,
        a: &DenseMatrix<F>,
        shift_scale: f64,
        cond_floor: f64,
        allow_shift: bool,
        reset_status: bool,
    ) {
        let slices = self.launch_gram_splitk(client, a, a, true);
        let p_len = slices * self.k * self.k;
        let p_arg = unsafe { BufferArg::from_raw_parts(self.partials.clone(), p_len.max(1)) };
        let status_arg = unsafe { BufferArg::from_raw_parts(self.status.clone(), 1) };
        unsafe {
            gram_reduce_and_chol_inv_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_2d(16, 16),
                p_arg,
                self.r_inv_dev.as_array_arg(),
                status_arg,
                self.k as u32,
                slices as u32,
                InputScalar::new(f64_to_scalar::<F>(shift_scale), F::elem_type_native()),
                InputScalar::new(f64_to_scalar::<F>(cond_floor), F::elem_type_native()),
                allow_shift,
                reset_status,
            );
        }
    }

    fn trmm_upper(&self, client: &Client, y: &DenseMatrix<F>, q: &DenseMatrix<F>) {
        let m = y.nrows();
        let k = self.k;
        unsafe {
            tall_skinny_trmm_upper_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(m.div_ceil(128) as u32, k.div_ceil(16) as u32, 1),
                CubeDim::new_1d(128),
                y.as_array_arg(),
                self.r_inv_dev.as_array_arg(),
                q.as_array_arg(),
                m as u32,
                k as u32,
                y.ld() as u32,
                q.ld() as u32,
            );
        }
    }

    /// Orthonormalize `src` (`m × k`) into `dst` (`m × k`) asynchronously using `tmp` (`m × k`)
    /// as scratch, with ZERO host synchronization.
    ///
    /// - When `strict == false` (intermediate subspace power iterations): executes 2 passes
    ///   (shifted Pass 1 `src -> tmp` + unshifted Pass 2 `tmp -> dst`) restoring $\kappa(Q) \approx 1$
    ///   between power iterations so high-condition-number matrices never lose conditioning.
    /// - When `strict == true` (final `Q` and `Q_B`): executes full 3-pass Shifted Cholesky-QR3
    ///   (shifted Pass 1 + 2 unshifted passes) for full $O(\epsilon)$ orthogonality on matrices
    ///   with condition number up to $O(\epsilon^{-1})$.
    ///
    /// Set `reset_status = true` on the very first call in an async pipeline to zero `status[0]`
    /// on GPU without a host-to-device transfer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn orthonormalize_async(
        &self,
        client: &Client,
        src: &DenseMatrix<F>,
        tmp: &DenseMatrix<F>,
        dst: &DenseMatrix<F>,
        strict: bool,
        preserve_src: bool,
        reset_status: bool,
    ) {
        let m = src.nrows();
        let k = self.k;
        let is_f32 = size_of::<F>() <= 4;
        let eps = if is_f32 {
            1.192_092_9e-7_f64
        } else {
            2.220_446_049_250_313e-16_f64
        };
        let shift_scale = 16.0 * eps * ((m as f64).sqrt() + k as f64);
        let p2_floor = if is_f32 { 5.0e-4 } else { 1.0e-7 };
        let p3_floor = if is_f32 { 1.0e-2 } else { 1.0e-4 };

        if !strict {
            // 2 passes: src -> tmp (shifted), tmp -> dst (unshifted).
            self.gram_chol_inv(client, src, shift_scale, 1.0e-6, true, reset_status);
            self.trmm_upper(client, src, tmp);

            self.gram_chol_inv(client, tmp, 0.0, p2_floor, false, false);
            self.trmm_upper(client, tmp, dst);
        } else if !preserve_src {
            // 3 passes: src -> dst (shifted), dst -> src (unshifted), src -> dst (unshifted).
            self.gram_chol_inv(client, src, shift_scale, 1.0e-6, true, reset_status);
            self.trmm_upper(client, src, dst);

            self.gram_chol_inv(client, dst, 0.0, p2_floor, false, false);
            self.trmm_upper(client, dst, src);

            self.gram_chol_inv(client, src, 0.0, p3_floor, false, false);
            self.trmm_upper(client, src, dst);
        } else {
            // 3 passes preserving `src`: src -> dst (shifted), dst -> tmp (unshifted), tmp -> dst (unshifted).
            self.gram_chol_inv(client, src, shift_scale, 1.0e-6, true, reset_status);
            self.trmm_upper(client, src, dst);

            self.gram_chol_inv(client, dst, 0.0, p2_floor, false, false);
            self.trmm_upper(client, dst, tmp);

            self.gram_chol_inv(client, tmp, 0.0, p3_floor, false, false);
            self.trmm_upper(client, tmp, dst);
        }
    }

    /// Compute `R = upper(q^T * src)` on GPU and pack `status[0]` into element `k*k`, then read
    /// both back in a SINGLE host synchronization (`client.read_one`).
    pub(crate) fn finalize_r_and_check(
        &self,
        client: &Client,
        q: &DenseMatrix<F>,
        src: &DenseMatrix<F>,
    ) -> Result<(bool, Vec<f64>)> {
        let k = self.k;
        let kk = k * k;
        let slices = self.launch_gram_splitk(client, q, src, false);
        let p_len = slices * kk;
        let p_arg = unsafe { BufferArg::from_raw_parts(self.partials.clone(), p_len.max(1)) };
        let status_arg = unsafe { BufferArg::from_raw_parts(self.status.clone(), 1) };
        let out_arg = unsafe { BufferArg::from_raw_parts(self.r_and_status.clone(), kk + 1) };
        unsafe {
            tall_skinny_gram_reduce_final_r_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static((kk + 1).div_ceil(256) as u32, 1, 1),
                CubeDim::new_1d(256),
                p_arg,
                status_arg,
                out_arg,
                k as u32,
                slices as u32,
            );
        }
        let bytes = client
            .read_one(self.r_and_status.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let vals = F::from_bytes(&bytes);
        let failed = vals[kk].to_f64().unwrap_or(1.0) != 0.0;
        if failed {
            return Ok((false, Vec::new()));
        }
        let mut r_host = Vec::with_capacity(kk);
        for &v in &vals[..kk] {
            r_host.push(v.to_f64().unwrap_or(0.0));
        }
        Ok((true, r_host))
    }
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
    ax: &[F],
    bx: &[F],
    lambdas: &[F],
    r_out: &mut [F],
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
pub(crate) fn compute_block_residual<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    ax: &DenseMatrix<F>,
    bx: &DenseMatrix<F>,
    lambdas: &[f64],
    r_out: &mut DenseMatrix<F>,
) -> Result<()> {
    let n = ax.nrows();
    let k = ax.ncols();
    if lambdas.len() != k
        || bx.nrows() != n
        || bx.ncols() != k
        || r_out.nrows() != n
        || r_out.ncols() != k
    {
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
    let lam_dev = DeviceVec::<F>::from_slice(client, &lam_f);
    let (cc, cd) = launch_config_1d(n * k);
    unsafe {
        block_residual_kernel::launch_unchecked::<F>(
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
    src: &[F],
    cols: &[u32],
    dst: &mut [F],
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
pub(crate) fn gather_dense_cols<F: Float + CubeElement>(
    client: &Client,
    src: &DenseMatrix<F>,
    cols: &[usize],
) -> Result<DenseMatrix<F>> {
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
    let dst = DenseMatrix::<F>::uninit(client, n, k_out);
    if n == 0 || k_out == 0 {
        return Ok(dst);
    }
    let cols_u32: Vec<u32> = cols.iter().map(|&c| c as u32).collect();
    let cols_handle = client.create_from_slice(u32::as_bytes(&cols_u32));
    let (cc, cd) = launch_config_1d(n * k_out);
    unsafe {
        gather_cols_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            src.as_array_arg(),
            BufferArg::from_raw_parts(cols_handle, k_out),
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
    mat: &[F],
    out_sq: &mut [F],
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

    let mut acc = F::new(0.0_f32);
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
pub(crate) fn dense_col_norms<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    mat: &DenseMatrix<F>,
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
        let out_sq = DeviceVec::<F>::uninit(client, k);
        let (use_plane, num_warps) = plane_reduce_params(client);
        unsafe {
            dense_col_norms_sq_kernel::launch_unchecked::<F>(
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
        let mut col_vec = DeviceVec::<F>::uninit(client, n);
        for j in 0..k {
            mat.copy_col_to_vec(client, j, &mut col_vec)?;
            let nrm = crate::blas1::nrm2(client, &col_vec)?;
            norms.push(num_traits::ToPrimitive::to_f64(&nrm).unwrap_or(0.0));
        }
        Ok(norms)
    }
}

/// Helper to convert a `DenseMatrix<R, F>` to a host `Vec<f64>` in column-major order.
pub(crate) fn dense_to_f64_col_major<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    mat: &DenseMatrix<F>,
) -> Result<Vec<f64>> {
    let raw = mat.to_col_major_vec(client)?;
    Ok(raw
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .collect())
}

/// Helper to upload a host `f64` column-major slice into a GPU `DenseMatrix<R, F>`.
pub(crate) fn f64_col_major_to_dense<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    nrows: usize,
    ncols: usize,
    data: &[f64],
) -> Result<DenseMatrix<F>> {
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
pub(crate) fn cpu_real_schur(n: usize, h_in: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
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
                let rhs = v0.abs() * (h[(m - 1) + (m - 1) * n].abs() + hmm.abs() + h_mp1_mp1.abs());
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
    apply_small_orth_left_f64(n, s, j1, m, &u);
    apply_small_orth_right_f64(n, s, j1 + m, j1, m, &u);
    apply_small_orth_right_f64(n, q, n, j1, m, &u);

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
        if cs != 1.0 || sn != 0.0 {
            apply_givens_similarity(n, s, q, j1, j1 + 1, cs, sn, j1, j1 + 2);
        }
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
        if cs != 1.0 || sn != 0.0 {
            apply_givens_similarity(n, s, q, b2, b2 + 1, cs, sn, b2, b2 + 2);
        }
        s[b2 + b2 * n] = a;
        s[b2 + (b2 + 1) * n] = b;
        s[(b2 + 1) + b2 * n] = c;
        s[(b2 + 1) + (b2 + 1) * n] = d;
    }
}

#[inline]
fn sc_has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_small_orth_left_avx2(
    n: usize,
    s: &mut [f64],
    j1: usize,
    m: usize,
    u: &[[f64; 4]; 4],
) {
    let ptr = s.as_mut_ptr();
    unsafe {
        match m {
            2 => {
                let u00 = u[0][0];
                let u10 = u[1][0];
                let u01 = u[0][1];
                let u11 = u[1][1];
                for col in j1..n {
                    let p = ptr.add(j1 + col * n);
                    let a0 = *p;
                    let a1 = *p.add(1);
                    *p = u00.mul_add(a0, u10 * a1);
                    *p.add(1) = u01.mul_add(a0, u11 * a1);
                }
            }
            3 => {
                let u00 = u[0][0];
                let u10 = u[1][0];
                let u20 = u[2][0];
                let u01 = u[0][1];
                let u11 = u[1][1];
                let u21 = u[2][1];
                let u02 = u[0][2];
                let u12 = u[1][2];
                let u22 = u[2][2];
                for col in j1..n {
                    let p = ptr.add(j1 + col * n);
                    let a0 = *p;
                    let a1 = *p.add(1);
                    let a2 = *p.add(2);
                    *p = u00.mul_add(a0, u10.mul_add(a1, u20 * a2));
                    *p.add(1) = u01.mul_add(a0, u11.mul_add(a1, u21 * a2));
                    *p.add(2) = u02.mul_add(a0, u12.mul_add(a1, u22 * a2));
                }
            }
            _ => {
                let u00 = u[0][0];
                let u10 = u[1][0];
                let u20 = u[2][0];
                let u30 = u[3][0];
                let u01 = u[0][1];
                let u11 = u[1][1];
                let u21 = u[2][1];
                let u31 = u[3][1];
                let u02 = u[0][2];
                let u12 = u[1][2];
                let u22 = u[2][2];
                let u32 = u[3][2];
                let u03 = u[0][3];
                let u13 = u[1][3];
                let u23 = u[2][3];
                let u33 = u[3][3];
                for col in j1..n {
                    let p = ptr.add(j1 + col * n);
                    let a0 = *p;
                    let a1 = *p.add(1);
                    let a2 = *p.add(2);
                    let a3 = *p.add(3);
                    *p = u00.mul_add(a0, u10.mul_add(a1, u20.mul_add(a2, u30 * a3)));
                    *p.add(1) = u01.mul_add(a0, u11.mul_add(a1, u21.mul_add(a2, u31 * a3)));
                    *p.add(2) = u02.mul_add(a0, u12.mul_add(a1, u22.mul_add(a2, u32 * a3)));
                    *p.add(3) = u03.mul_add(a0, u13.mul_add(a1, u23.mul_add(a2, u33 * a3)));
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_small_orth_right_avx2(
    n: usize,
    mat: &mut [f64],
    nrows: usize,
    j1: usize,
    m: usize,
    u: &[[f64; 4]; 4],
) {
    use std::arch::x86_64::*;
    let base = mat.as_mut_ptr();
    unsafe {
        let p0 = base.add(j1 * n);
        let p1 = p0.add(n);
        let mut r = 0usize;
        match m {
            2 => {
                let u00 = _mm256_set1_pd(u[0][0]);
                let u10 = _mm256_set1_pd(u[1][0]);
                let u01 = _mm256_set1_pd(u[0][1]);
                let u11 = _mm256_set1_pd(u[1][1]);
                while r + 4 <= nrows {
                    let a0 = _mm256_loadu_pd(p0.add(r));
                    let a1 = _mm256_loadu_pd(p1.add(r));
                    _mm256_storeu_pd(p0.add(r), _mm256_fmadd_pd(a0, u00, _mm256_mul_pd(a1, u10)));
                    _mm256_storeu_pd(p1.add(r), _mm256_fmadd_pd(a0, u01, _mm256_mul_pd(a1, u11)));
                    r += 4;
                }
                while r < nrows {
                    let a0 = *p0.add(r);
                    let a1 = *p1.add(r);
                    *p0.add(r) = a0.mul_add(u[0][0], a1 * u[1][0]);
                    *p1.add(r) = a0.mul_add(u[0][1], a1 * u[1][1]);
                    r += 1;
                }
            }
            3 => {
                let p2 = p1.add(n);
                let u00 = _mm256_set1_pd(u[0][0]);
                let u10 = _mm256_set1_pd(u[1][0]);
                let u20 = _mm256_set1_pd(u[2][0]);
                let u01 = _mm256_set1_pd(u[0][1]);
                let u11 = _mm256_set1_pd(u[1][1]);
                let u21 = _mm256_set1_pd(u[2][1]);
                let u02 = _mm256_set1_pd(u[0][2]);
                let u12 = _mm256_set1_pd(u[1][2]);
                let u22 = _mm256_set1_pd(u[2][2]);
                while r + 4 <= nrows {
                    let a0 = _mm256_loadu_pd(p0.add(r));
                    let a1 = _mm256_loadu_pd(p1.add(r));
                    let a2 = _mm256_loadu_pd(p2.add(r));
                    let y0 =
                        _mm256_fmadd_pd(a0, u00, _mm256_fmadd_pd(a1, u10, _mm256_mul_pd(a2, u20)));
                    let y1 =
                        _mm256_fmadd_pd(a0, u01, _mm256_fmadd_pd(a1, u11, _mm256_mul_pd(a2, u21)));
                    let y2 =
                        _mm256_fmadd_pd(a0, u02, _mm256_fmadd_pd(a1, u12, _mm256_mul_pd(a2, u22)));
                    _mm256_storeu_pd(p0.add(r), y0);
                    _mm256_storeu_pd(p1.add(r), y1);
                    _mm256_storeu_pd(p2.add(r), y2);
                    r += 4;
                }
                while r < nrows {
                    let a0 = *p0.add(r);
                    let a1 = *p1.add(r);
                    let a2 = *p2.add(r);
                    *p0.add(r) = a0.mul_add(u[0][0], a1.mul_add(u[1][0], a2 * u[2][0]));
                    *p1.add(r) = a0.mul_add(u[0][1], a1.mul_add(u[1][1], a2 * u[2][1]));
                    *p2.add(r) = a0.mul_add(u[0][2], a1.mul_add(u[1][2], a2 * u[2][2]));
                    r += 1;
                }
            }
            _ => {
                let p2 = p1.add(n);
                let p3 = p2.add(n);
                let u00 = _mm256_set1_pd(u[0][0]);
                let u10 = _mm256_set1_pd(u[1][0]);
                let u20 = _mm256_set1_pd(u[2][0]);
                let u30 = _mm256_set1_pd(u[3][0]);
                let u01 = _mm256_set1_pd(u[0][1]);
                let u11 = _mm256_set1_pd(u[1][1]);
                let u21 = _mm256_set1_pd(u[2][1]);
                let u31 = _mm256_set1_pd(u[3][1]);
                let u02 = _mm256_set1_pd(u[0][2]);
                let u12 = _mm256_set1_pd(u[1][2]);
                let u22 = _mm256_set1_pd(u[2][2]);
                let u32 = _mm256_set1_pd(u[3][2]);
                let u03 = _mm256_set1_pd(u[0][3]);
                let u13 = _mm256_set1_pd(u[1][3]);
                let u23 = _mm256_set1_pd(u[2][3]);
                let u33 = _mm256_set1_pd(u[3][3]);
                while r + 4 <= nrows {
                    let a0 = _mm256_loadu_pd(p0.add(r));
                    let a1 = _mm256_loadu_pd(p1.add(r));
                    let a2 = _mm256_loadu_pd(p2.add(r));
                    let a3 = _mm256_loadu_pd(p3.add(r));
                    let y0 = _mm256_fmadd_pd(
                        a0,
                        u00,
                        _mm256_fmadd_pd(a1, u10, _mm256_fmadd_pd(a2, u20, _mm256_mul_pd(a3, u30))),
                    );
                    let y1 = _mm256_fmadd_pd(
                        a0,
                        u01,
                        _mm256_fmadd_pd(a1, u11, _mm256_fmadd_pd(a2, u21, _mm256_mul_pd(a3, u31))),
                    );
                    let y2 = _mm256_fmadd_pd(
                        a0,
                        u02,
                        _mm256_fmadd_pd(a1, u12, _mm256_fmadd_pd(a2, u22, _mm256_mul_pd(a3, u32))),
                    );
                    let y3 = _mm256_fmadd_pd(
                        a0,
                        u03,
                        _mm256_fmadd_pd(a1, u13, _mm256_fmadd_pd(a2, u23, _mm256_mul_pd(a3, u33))),
                    );
                    _mm256_storeu_pd(p0.add(r), y0);
                    _mm256_storeu_pd(p1.add(r), y1);
                    _mm256_storeu_pd(p2.add(r), y2);
                    _mm256_storeu_pd(p3.add(r), y3);
                    r += 4;
                }
                while r < nrows {
                    let a0 = *p0.add(r);
                    let a1 = *p1.add(r);
                    let a2 = *p2.add(r);
                    let a3 = *p3.add(r);
                    *p0.add(r) = a0.mul_add(
                        u[0][0],
                        a1.mul_add(u[1][0], a2.mul_add(u[2][0], a3 * u[3][0])),
                    );
                    *p1.add(r) = a0.mul_add(
                        u[0][1],
                        a1.mul_add(u[1][1], a2.mul_add(u[2][1], a3 * u[3][1])),
                    );
                    *p2.add(r) = a0.mul_add(
                        u[0][2],
                        a1.mul_add(u[1][2], a2.mul_add(u[2][2], a3 * u[3][2])),
                    );
                    *p3.add(r) = a0.mul_add(
                        u[0][3],
                        a1.mul_add(u[1][3], a2.mul_add(u[2][3], a3 * u[3][3])),
                    );
                    r += 1;
                }
            }
        }
    }
}

#[inline]
fn apply_small_orth_left_f64(n: usize, s: &mut [f64], j1: usize, m: usize, u: &[[f64; 4]; 4]) {
    #[cfg(target_arch = "x86_64")]
    if sc_has_avx2_fma() {
        unsafe { apply_small_orth_left_avx2(n, s, j1, m, u) };
        return;
    }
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
}

#[inline]
fn apply_small_orth_right_f64(
    n: usize,
    mat: &mut [f64],
    nrows: usize,
    j1: usize,
    m: usize,
    u: &[[f64; 4]; 4],
) {
    #[cfg(target_arch = "x86_64")]
    if sc_has_avx2_fma() {
        unsafe { apply_small_orth_right_avx2(n, mat, nrows, j1, m, u) };
        return;
    }
    for row in 0..nrows {
        let mut tmp = [0.0f64; 4];
        for c in 0..m {
            let mut acc = 0.0f64;
            for (k, u_row) in u.iter().enumerate().take(m) {
                acc += mat[row + (j1 + k) * n] * u_row[c];
            }
            tmp[c] = acc;
        }
        for (c, &val) in tmp.iter().enumerate().take(m) {
            mat[row + (j1 + c) * n] = val;
        }
    }
}

/// Zero-allocation helper for Aggressive Early Deflation (`dlaqr3`): bubbles the single diagonal
/// Schur block at `b_start` (size `b_size` = 1 or 2) up to block boundary `dest` (`dest < b_start`),
/// returning the new end index `dest + b_size`.
pub(crate) fn cpu_move_schur_block_up(
    n: usize,
    s: &mut [f64],
    q: &mut [f64],
    b_start: usize,
    b_size: usize,
    dest: usize,
) -> usize {
    if dest >= b_start || b_start + b_size > n {
        return dest + b_size;
    }
    // Enumerate block start/size pairs in `[dest, b_start)` on stack (AED `nw <= 128`).
    let mut starts_stack = [0usize; 128];
    let mut sizes_stack = [0usize; 128];
    let mut count = 0usize;
    let mut extra: Vec<(usize, usize)> = Vec::new();
    let mut i = dest;
    while i < b_start {
        let sz = if i + 1 < b_start && s[(i + 1) + i * n] != 0.0 {
            2
        } else {
            1
        };
        if count < 128 {
            starts_stack[count] = i;
            sizes_stack[count] = sz;
            count += 1;
        } else {
            extra.push((i, sz));
        }
        i += sz;
    }
    for &(prev_start, prev_sz) in extra.iter().rev() {
        swap_schur_blocks(n, s, q, prev_start, prev_sz, b_size);
    }
    for p in (0..count).rev() {
        swap_schur_blocks(n, s, q, starts_stack[p], sizes_stack[p], b_size);
    }
    dest + b_size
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

/// Reorder an `n x n` real quasi-upper-triangular Schur form `(s, q)` so that all diagonal blocks
/// marked `true` in `select` (length `n`) are moved to the top-left corner, preserving the
/// relative order of selected blocks.
///
/// Returns the number of rows/columns `kept` now occupied by the selected blocks at the top-left.
pub(crate) fn cpu_reorder_real_schur_select(
    n: usize,
    s: &mut [f64],
    q: &mut [f64],
    select: &[bool],
) -> usize {
    if n == 0 {
        return 0;
    }
    let mut blocks: Vec<(usize, bool)> = Vec::new();
    let mut i = 0usize;
    while i < n {
        if i + 1 < n && s[(i + 1) + i * n] != 0.0 {
            let sel = select[i] || select[i + 1];
            blocks.push((2, sel));
            i += 2;
        } else {
            blocks.push((1, select[i]));
            i += 1;
        }
    }

    let mut cur: Vec<(usize, usize)> = blocks
        .iter()
        .enumerate()
        .map(|(id, &(sz, _))| (id, sz))
        .collect();
    let mut dest_slot = 0usize;
    let mut kept = 0usize;
    for (target_id, &(sz, sel)) in blocks.iter().enumerate() {
        if !sel {
            continue;
        }
        let pos = cur
            .iter()
            .position(|&(id, _)| id == target_id)
            .expect("selected block exists");
        for p in (dest_slot..pos).rev() {
            let j1: usize = cur[..p].iter().map(|&(_, s)| s).sum();
            let n1 = cur[p].1;
            let n2 = cur[p + 1].1;
            swap_schur_blocks(n, s, q, j1, n1, n2);
            cur.swap(p, p + 1);
        }
        dest_slot += 1;
        kept += sz;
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

/// Overflow-free Givens rotation `(cs, sn, r)` satisfying `cs*a + sn*b = r`, `-sn*a + cs*b = 0`.
#[inline]
fn svd_givens(a: f64, b: f64) -> (f64, f64, f64) {
    if b == 0.0 {
        (1.0, 0.0, a)
    } else if a == 0.0 {
        (0.0, b.signum(), b.abs())
    } else if b.abs() > a.abs() {
        let t = a / b;
        let u = (1.0 + t * t).sqrt().copysign(b);
        let sn = 1.0 / u;
        let cs = sn * t;
        (cs, sn, b * u)
    } else {
        let t = b / a;
        let u = (1.0 + t * t).sqrt().copysign(a);
        let cs = 1.0 / u;
        let sn = cs * t;
        (cs, sn, a * u)
    }
}

/// Apply a Givens rotation from the right to columns `c0` and `c1` (`c0 != c1`) of column-major
/// `mat` (`n × n`) using disjoint slices so LLVM auto-vectorizes the loop cleanly:
/// `col_c0' = cs * col_c0 + sn * col_c1`, `col_c1' = -sn * col_c0 + cs * col_c1`.
#[inline]
fn rotate_cols_right(mat: &mut [f64], n: usize, c0: usize, c1: usize, cs: f64, sn: f64) {
    if c0 < c1 {
        let (left, right) = mat.split_at_mut(c1 * n);
        let col0 = &mut left[(c0 * n)..((c0 + 1) * n)];
        let col1 = &mut right[..n];
        for (x, y) in col0.iter_mut().zip(col1.iter_mut()) {
            let a = *x;
            let b = *y;
            *x = cs * a + sn * b;
            *y = -sn * a + cs * b;
        }
    } else {
        let (left, right) = mat.split_at_mut(c0 * n);
        let col1 = &mut left[(c1 * n)..((c1 + 1) * n)];
        let col0 = &mut right[..n];
        for (x, y) in col0.iter_mut().zip(col1.iter_mut()) {
            let a = *x;
            let b = *y;
            *x = cs * a + sn * b;
            *y = -sn * a + cs * b;
        }
    }
}

/// Compute the thin SVD $A = U \operatorname{diag}(\sigma) V^T$ of a small square `n x n`
/// column-major `f64` matrix on CPU via Householder bidiagonalization + Golub–Kahan implicit QR.
///
/// Runs in $\approx \frac{4}{3} n^3$ FLOPs (~10× faster than one-sided Jacobi for `n = 26..128`)
/// with full `f64` machine precision ($O(\epsilon_{64})$) and exact orthogonality of `U` and `Vt`.
///
/// Returns `(sigma, u, vt)` where:
/// - `sigma`: length `n`, descending non-negative singular values,
/// - `u`: `n x n` column-major orthogonal matrix ($U^T U = I_n$),
/// - `vt`: `n x n` column-major orthogonal matrix ($V^T V = I_n$).
pub(crate) fn cpu_small_svd(n: usize, a: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    if n == 1 {
        let x = a[0];
        let s = x.abs();
        let u0 = if x < 0.0 { -1.0 } else { 1.0 };
        return (vec![s], vec![u0], vec![1.0]);
    }

    // 1. Max-abs scaling for overflow/underflow safety.
    let mut anorm = 0.0f64;
    for &x in a.iter().take(n * n) {
        let ax = x.abs();
        if ax > anorm {
            anorm = ax;
        }
    }
    let mut u = vec![0.0f64; n * n];
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        u[i + i * n] = 1.0;
        v[i + i * n] = 1.0;
    }
    if anorm == 0.0 || !anorm.is_finite() {
        return (vec![0.0f64; n], u, v);
    }

    let inv_anorm = 1.0 / anorm;
    let mut b: Vec<f64> = a.iter().take(n * n).map(|&x| x * inv_anorm).collect();
    let mut d = vec![0.0f64; n];
    let mut e = vec![0.0f64; n.saturating_sub(1)];
    let mut tau_u = vec![0.0f64; n];
    let mut tau_v = vec![0.0f64; n.saturating_sub(1)];
    let mut work = vec![0.0f64; n];
    let mut r_vec = vec![0.0f64; n];

    // 2. Householder bidiagonalization: B = U_b^T * A_scaled * V_b.
    for j in 0..n {
        // Left Householder reflector H_j on b[j..n, j].
        let col_j = &b[(j * n + j)..((j + 1) * n)];
        let norm_sq: f64 = col_j.iter().map(|&x| x * x).sum();
        if norm_sq > 0.0 {
            let norm = norm_sq.sqrt();
            let x0 = col_j[0];
            let beta = if x0 >= 0.0 { -norm } else { norm };
            let v0 = x0 - beta;
            let inv_v0 = 1.0 / v0;
            let tau = -v0 / beta;
            d[j] = beta;
            tau_u[j] = tau;

            let (left, right) = b.split_at_mut((j + 1) * n);
            let h_tail = &mut left[(j * n + j + 1)..((j + 1) * n)];
            for val in h_tail.iter_mut() {
                *val *= inv_v0;
            }
            // Apply H_j = I - tau * [1; h_tail] * [1; h_tail]^T to columns j+1..n.
            let m_tail = n - j - 1;
            for c_rel in 0..(n - j - 1) {
                let col_c = &mut right[(c_rel * n + j)..(c_rel * n + n)];
                let mut dot = col_c[0];
                for i in 0..m_tail {
                    dot += h_tail[i] * col_c[i + 1];
                }
                let f = tau * dot;
                col_c[0] -= f;
                for i in 0..m_tail {
                    col_c[i + 1] -= f * h_tail[i];
                }
            }
        } else {
            d[j] = 0.0;
            tau_u[j] = 0.0;
        }

        // Right Householder reflector G_j on row j, cols j+1..n.
        if j + 1 < n {
            let len = n - j - 1;
            let mut r_norm_sq = 0.0f64;
            for c in 0..len {
                let val = b[j + (j + 1 + c) * n];
                r_vec[c] = val;
                r_norm_sq += val * val;
            }
            if r_norm_sq > 0.0 {
                let norm = r_norm_sq.sqrt();
                let x0 = r_vec[0];
                let beta = if x0 >= 0.0 { -norm } else { norm };
                let v0 = x0 - beta;
                let inv_v0 = 1.0 / v0;
                let tau = -v0 / beta;
                e[j] = beta;
                tau_v[j] = tau;

                r_vec[0] = 1.0;
                for c in 1..len {
                    r_vec[c] *= inv_v0;
                    b[j + (j + 1 + c) * n] = r_vec[c];
                }

                // Apply G_j from the right to b[j+1..n, j+1..n] using column-major SIMD loops.
                let m_sub = n - j - 1;
                for w in work.iter_mut().take(m_sub) {
                    *w = 0.0;
                }
                for c in 0..len {
                    let vc = r_vec[c];
                    let col_c = &b[((j + 1 + c) * n + j + 1)..((j + 2 + c) * n)];
                    for i in 0..m_sub {
                        work[i] += vc * col_c[i];
                    }
                }
                for c in 0..len {
                    let f = tau * r_vec[c];
                    let col_c = &mut b[((j + 1 + c) * n + j + 1)..((j + 2 + c) * n)];
                    for i in 0..m_sub {
                        col_c[i] -= f * work[i];
                    }
                }
            } else {
                e[j] = 0.0;
                tau_v[j] = 0.0;
            }
        }
    }

    // 3. Backward accumulation of U_b and V_b.
    for j in (0..n).rev() {
        let tau = tau_u[j];
        if tau != 0.0 {
            let h_tail = &b[(j * n + j + 1)..((j + 1) * n)];
            let m_tail = n - j - 1;
            for c in j..n {
                let col_c = &mut u[(c * n + j)..((c + 1) * n)];
                let mut dot = col_c[0];
                for i in 0..m_tail {
                    dot += h_tail[i] * col_c[i + 1];
                }
                let f = tau * dot;
                col_c[0] -= f;
                for i in 0..m_tail {
                    col_c[i + 1] -= f * h_tail[i];
                }
            }
        }
    }
    for j in (0..(n - 1)).rev() {
        let tau = tau_v[j];
        if tau != 0.0 {
            let len = n - j - 1;
            r_vec[0] = 1.0;
            for c in 1..len {
                r_vec[c] = b[j + (j + 1 + c) * n];
            }
            for c in (j + 1)..n {
                let col_c = &mut v[(c * n + j + 1)..((c + 1) * n)];
                let mut dot = col_c[0];
                for i in 1..len {
                    dot += r_vec[i] * col_c[i];
                }
                let f = tau * dot;
                col_c[0] -= f;
                for i in 1..len {
                    col_c[i] -= f * r_vec[i];
                }
            }
        }
    }

    // 4. Golub–Kahan implicit QR iteration on upper bidiagonal (d, e).
    let eps = f64::EPSILON;
    let mut b_max = 0.0f64;
    for &di in &d {
        b_max = b_max.max(di.abs());
    }
    for &ei in &e {
        b_max = b_max.max(ei.abs());
    }
    let diag_tol = eps * b_max;

    let mut q_hi = n - 1;
    let max_iters = 60 * n;
    let mut iter = 0usize;
    while q_hi > 0 && iter < max_iters {
        // Deflate converged superdiagonals.
        for i in 0..q_hi {
            if e[i].abs() <= eps * (d[i].abs() + d[i + 1].abs()) || e[i].abs() <= 1.0e-300 {
                e[i] = 0.0;
            }
        }
        while q_hi > 0 && e[q_hi - 1] == 0.0 {
            q_hi -= 1;
        }
        if q_hi == 0 {
            break;
        }

        // Find start of unreduced active block [p_lo..=q_hi].
        let mut p_lo = q_hi;
        while p_lo > 0 && e[p_lo - 1] != 0.0 {
            p_lo -= 1;
        }

        // Zero-diagonal decoupling inside [p_lo..q_hi].
        let mut split_idx = None;
        for (i, &di) in d.iter().enumerate().take(q_hi).skip(p_lo) {
            if di.abs() <= diag_tol {
                split_idx = Some(i);
                break;
            }
        }
        if let Some(i) = split_idx {
            d[i] = 0.0;
            let mut f = e[i];
            e[i] = 0.0;
            for k in (i + 1)..=q_hi {
                let (cs, sn, r) = svd_givens(d[k], f);
                d[k] = r;
                if k < q_hi {
                    let ek = e[k];
                    e[k] = cs * ek;
                    f = -sn * ek;
                }
                rotate_cols_right(&mut u, n, k, i, cs, sn);
            }
            continue;
        }

        // Zero trailing diagonal decoupling at q_hi.
        if d[q_hi].abs() <= diag_tol {
            d[q_hi] = 0.0;
            let mut f = e[q_hi - 1];
            e[q_hi - 1] = 0.0;
            for k in (p_lo..q_hi).rev() {
                let (cs, sn, r) = svd_givens(d[k], f);
                d[k] = r;
                if k > p_lo {
                    let ek = e[k - 1];
                    e[k - 1] = cs * ek;
                    f = -sn * ek;
                }
                rotate_cols_right(&mut v, n, k, q_hi, cs, sn);
            }
            continue;
        }

        // Wilkinson shift from trailing 2×2 of B^T B.
        let m1 = q_hi - 1;
        let m2 = q_hi;
        let dm1 = d[m1];
        let dm2 = d[m2];
        let em1 = e[m1];
        let em2 = if m1 > p_lo { e[m1 - 1] } else { 0.0 };
        let t11 = dm1 * dm1 + em2 * em2;
        let t22 = dm2 * dm2 + em1 * em1;
        let t12 = dm1 * em1;
        let delta = 0.5 * (t11 - t22);
        let mu = if t12 == 0.0 {
            t22
        } else {
            let denom = delta + delta.abs().hypot(t12).copysign(delta);
            t22 - (t12 * t12) / denom
        };

        // Implicit Golub–Kahan QR bulge chase across [p_lo..=q_hi].
        let mut y = d[p_lo] * d[p_lo] - mu;
        let mut z = d[p_lo] * e[p_lo];
        for k in p_lo..q_hi {
            // Right Givens on columns (k, k+1) to zero z against y.
            let (cs_r, sn_r, r_r) = svd_givens(y, z);
            if k > p_lo {
                e[k - 1] = r_r;
            }
            let dk = d[k];
            let ek = e[k];
            let dk1 = d[k + 1];
            let y_next = cs_r * dk + sn_r * ek;
            let e_new = -sn_r * dk + cs_r * ek;
            let z_next = sn_r * dk1;
            let d_next = cs_r * dk1;
            rotate_cols_right(&mut v, n, k, k + 1, cs_r, sn_r);

            // Left Givens on rows (k, k+1) to zero z_next against y_next.
            let (cs_l, sn_l, r_l) = svd_givens(y_next, z_next);
            d[k] = r_l;
            y = cs_l * e_new + sn_l * d_next;
            d[k + 1] = -sn_l * e_new + cs_l * d_next;
            if k + 1 < q_hi {
                let ek1 = e[k + 1];
                z = sn_l * ek1;
                e[k + 1] = cs_l * ek1;
            }
            rotate_cols_right(&mut u, n, k, k + 1, cs_l, sn_l);
        }
        e[q_hi - 1] = y;
        iter += 1;
    }

    // 5. Make singular values non-negative, rescale by `anorm`, sort descending, and form `Vt`.
    for i in 0..n {
        if d[i] < 0.0 {
            d[i] = -d[i];
            let col_u = &mut u[(i * n)..((i + 1) * n)];
            for x in col_u.iter_mut() {
                *x = -*x;
            }
        }
        d[i] *= anorm;
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[j].total_cmp(&d[i]));

    let mut sigma = Vec::with_capacity(n);
    let mut u_sorted = vec![0.0f64; n * n];
    let mut vt_sorted = vec![0.0f64; n * n];
    for (out_j, &src_j) in order.iter().enumerate() {
        sigma.push(d[src_j]);
        u_sorted[(out_j * n)..((out_j + 1) * n)]
            .copy_from_slice(&u[(src_j * n)..((src_j + 1) * n)]);
        for col in 0..n {
            vt_sorted[out_j + col * n] = v[col + src_j * n];
        }
    }

    (sigma, u_sorted, vt_sorted)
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
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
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
        assert!(
            ortho_err.sqrt() < 1e-12,
            "Q ortho err = {:.3e}",
            ortho_err.sqrt()
        );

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

    #[test]
    fn cpu_small_svd_edge_cases_and_precision() {
        // Empty and 1x1 edge cases
        let (s0, u0, vt0) = cpu_small_svd(0, &[]);
        assert!(s0.is_empty() && u0.is_empty() && vt0.is_empty());

        let (s1, u1, vt1) = cpu_small_svd(1, &[-3.5]);
        assert!((s1[0] - 3.5).abs() < 1e-15);
        assert!((u1[0] * s1[0] * vt1[0] - (-3.5)).abs() < 1e-15);

        // Zero matrix
        let (sz, uz, vtz) = cpu_small_svd(4, &[0.0; 16]);
        assert!(sz.iter().all(|&x| x == 0.0));
        let uztu = matmul_at_b(4, &uz, &uz);
        let vtztv = matmul_at_b(4, &vtz, &vtz);
        for c in 0..4 {
            for r in 0..4 {
                let target = if r == c { 1.0 } else { 0.0 };
                assert!((uztu[r + c * 4] - target).abs() < 1e-14);
                assert!((vtztv[r + c * 4] - target).abs() < 1e-14);
            }
        }

        // Dense general, lower-triangular, rank-deficient, and ill-conditioned matrices up to n = 42.
        for (n, mode) in [(2, 0), (8, 1), (16, 2), (42, 0), (42, 1)] {
            let mut a = vec![0.0f64; n * n];
            let mut x = 0xDEAD_BEEF_CAFE_BABEu64 ^ ((n as u64) << 16) ^ (mode as u64);
            for c in 0..n {
                for r in 0..n {
                    x = x
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let v = ((x >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
                    a[r + c * n] = match mode {
                        0 => {
                            // Lower-triangular with exponentially decaying rows (like R_B^T in rSVD)
                            if r >= c {
                                v * (0.78f64).powi(r as i32)
                            } else {
                                0.0
                            }
                        }
                        1 => {
                            // Rank-deficient (rank = n / 2)
                            if c < n / 2 { v } else { 0.0 }
                        }
                        _ => v,
                    };
                }
            }
            let (sigma, u, vt) = cpu_small_svd(n, &a);
            for i in 1..n {
                assert!(sigma[i - 1] >= sigma[i] && sigma[i] >= 0.0);
            }
            // Check U^T U = I and Vt Vt^T = I
            let utu = matmul_at_b(n, &u, &u);
            let mut vt_t = vec![0.0f64; n * n];
            for c in 0..n {
                for r in 0..n {
                    vt_t[c + r * n] = vt[r + c * n];
                }
            }
            let vtv = matmul_col_major(n, &vt, &vt_t);
            let mut u_err = 0.0f64;
            let mut v_err = 0.0f64;
            for c in 0..n {
                for r in 0..n {
                    let target = if r == c { 1.0 } else { 0.0 };
                    u_err += (utu[r + c * n] - target).powi(2);
                    v_err += (vtv[r + c * n] - target).powi(2);
                }
            }
            assert!(
                u_err.sqrt() < 1e-12,
                "n={n} mode={mode}: ||U^T U - I|| = {:.3e}",
                u_err.sqrt()
            );
            assert!(
                v_err.sqrt() < 1e-12,
                "n={n} mode={mode}: ||Vt Vt^T - I|| = {:.3e}",
                v_err.sqrt()
            );

            // Check reconstruction ||A - U * diag(sigma) * Vt||_F / ||A||_F < 1e-12
            let mut u_s = vec![0.0f64; n * n];
            for c in 0..n {
                for r in 0..n {
                    u_s[r + c * n] = u[r + c * n] * sigma[c];
                }
            }
            let rec = matmul_col_major(n, &u_s, &vt);
            let a_norm = a.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
            let rec_err = a
                .iter()
                .zip(rec.iter())
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f64>()
                .sqrt()
                / a_norm;
            assert!(
                rec_err < 1e-12,
                "n={n} mode={mode}: rel reconstruction err = {rec_err:.3e}"
            );
        }
    }
}
