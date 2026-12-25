//! Complex preconditioners and Krylov subspace iterative linear solvers on GPU.
//!
//! Choosing the right complex Krylov solver and preconditioner depends critically on the
//! algebraic symmetry of `A` in `A x = b`:
//!
//! - **Hermitian Positive Definite (`A = Aᴴ ≻ 0`)**:
//!   - [`ComplexPcgSolver`] / [`zpcg_solve`] — zero-sync GPU-resident Preconditioned
//!     Conjugate Gradient using the Hermitian inner product `xᴴ y`. Requires a Hermitian
//!     positive-definite preconditioner `M = Mᴴ ≻ 0` such as [`ComplexIc0Preconditioner`],
//!     [`ComplexJacobiPreconditioner`] (when `diag(A)` is strictly positive real), or
//!     [`ComplexIdentityPreconditioner`]. Typical applications include regularized quantum
//!     Hamiltonians, complex covariance systems, and Hermitian SPD PDE blocks.
//! - **Hermitian Indefinite (`A = Aᴴ`, real eigenvalues of both signs)**:
//!   - [`ComplexMinresSolver`] / [`zminres_solve`] — Complex Minimum Residual method based
//!     on the Hermitian Lanczos process with an HPD preconditioner `M = Mᴴ ≻ 0`. Ideal for
//!     shifted Hermitian Hamiltonians `(H − σ I) x = b`, Hermitian saddle-point systems,
//!     and acoustics/quantum mechanics shift-and-invert solves.
//! - **Complex-Symmetric (`A = Aᵀ ≠ Aᴴ`, non-Hermitian symmetric)**:
//!   - [`ComplexCocgSolver`] / [`zcocg_solve`] — Conjugate Orthogonal Conjugate Gradient
//!     (van der Vorst & Melissen 1990) using the unconjugated bilinear form `xᵀ y` with a
//!     complex-symmetric preconditioner `M = Mᵀ` (e.g., [`ComplexJacobiPreconditioner`] or
//!     [`ComplexIdentityPreconditioner`]).
//!   - [`ComplexCsymSolver`] / [`zcsym_solve`] — Complex-Symmetric MINRES (Bunse-Gerstner
//!     & Stöver 1999) minimizing `‖b − A xₖ‖₂` monotonically in `O(n)` memory without
//!     quasi-orthogonal breakdown.
//!   - Both exploit `A = Aᵀ` in a single matrix-vector product per iteration and are
//!     tailored to frequency-domain Maxwell equations, Helmholtz problems with absorbing
//!     boundary conditions or perfectly matched layers (PML), RF/microwave finite elements,
//!     and damped harmonic structural dynamics.
//! - **General Non-Hermitian / Nonsymmetric (`A ≠ Aᴴ`, `A ≠ Aᵀ`)**:
//!   - [`ComplexGmresSolver`] / [`zgmres_solve`] — right-preconditioned restarted
//!     `GMRES(m)` with two-pass BLAS-2 Classical Gram–Schmidt (`CGS2`) orthogonalization.
//!   - [`ComplexBiCgStabSolver`] / [`zbicgstab_solve`] — right-preconditioned short-recurrence
//!     `BiCGSTAB` in `O(n)` memory.
//!   - Pair with [`ComplexIlu0Preconditioner`], [`ComplexJacobiPreconditioner`], or
//!     [`ComplexIdentityPreconditioner`] for non-reciprocal waveguiding, frequency-domain
//!     advection-diffusion, and general coupled multiphysics systems.
//!
//! # Preconditioners
//!
//! - [`ComplexIdentityPreconditioner`] (`M = I`)
//! - [`ComplexJacobiPreconditioner`] (`M = diag(A)`)
//! - [`ComplexIc0Preconditioner`] (Hermitian zero-fill incomplete Cholesky `M = L Lᴴ`)
//! - [`ComplexIlu0Preconditioner`] (general complex zero-fill incomplete LU `M = L U`)

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::complex::{
    Complex, ComplexCsrMatrix, ComplexDenseMatrix, ComplexDeviceVec, ComplexDotScratch,
    ComplexLevelPackedTriangular, ComplexLinearOperator, ComplexOp, ComplexPreconditioner, zaxpby,
    zaxpy, zconj, zdot_into_with_scratch, zdot_with_scratch, zdscal, zgemv_submatrix,
    znrm2_sq_into_with_scratch, znrm2_with_scratch,
};
use crate::descriptors::{Diag, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::krylov::GmresConfig;
use crate::pcg::{IterativeConfig, SolveReport};
use crate::spectral_common::f64_to_scalar;
use crate::types::{DeviceScalar, launch_config_1d};

// ============================================================================
// Fused Complex Krylov Helper Kernels (WGSL-portable, zero aliasing)
// ============================================================================

#[cube(launch_unchecked)]
fn zero_u32_flag_kernel(flag: &mut [u32]) {
    if ABSOLUTE_POS == 0 {
        flag[0] = 0u32;
    }
}

#[cube]
fn zdiv_re<F: Float>(ar: F, ai: F, br: F, bi: F) -> F {
    let ab = F::abs(br);
    let bb = F::abs(bi);
    if ab >= bb {
        let r = bi / br;
        let d = br + bi * r;
        (ar + ai * r) / d
    } else {
        let r = br / bi;
        let d = bi + br * r;
        (ar * r + ai) / d
    }
}

#[cube]
fn zdiv_im<F: Float>(ar: F, ai: F, br: F, bi: F) -> F {
    let ab = F::abs(br);
    let bb = F::abs(bi);
    if ab >= bb {
        let r = bi / br;
        let d = br + bi * r;
        (ai - ar * r) / d
    } else {
        let r = br / bi;
        let d = bi + br * r;
        (ai * r - ar) / d
    }
}

/// Fused zero-sync Complex PCG step: `alpha = rho / pq`, `x += alpha * p`, `r -= alpha * q`.
/// Sets `breakdown_flag[0] = 1` and `alpha = 0` if `pq <= 0` or non-finite.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zpcg_update_x_r_kernel<F: Float>(
    rho_re: &[F],
    pq_re: &[F],
    breakdown_flag: &mut [u32],
    p_re: &[F],
    p_im: &[F],
    q_re: &[F],
    q_im: &[F],
    x_re: &mut [F],
    x_im: &mut [F],
    r_re: &mut [F],
    r_im: &mut [F],
    n_u32: u32,
) {
    let i = ABSOLUTE_POS;
    if i < n_u32 as usize {
        let pq = pq_re[0];
        let rho = rho_re[0];
        let zero = F::new(0.0_f32);
        let alpha = if pq > zero && rho > zero {
            rho / pq
        } else {
            if i == 0 {
                breakdown_flag[0] = 1u32;
            }
            zero
        };
        x_re[i] = x_re[i] + alpha * p_re[i];
        x_im[i] = x_im[i] + alpha * p_im[i];
        r_re[i] = r_re[i] - alpha * q_re[i];
        r_im[i] = r_im[i] - alpha * q_im[i];
    }
}

/// Fused zero-sync Complex PCG direction update: `beta = rho_new / rho`, `p = z + beta * p`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zpcg_update_p_kernel<F: Float>(
    rho_new_re: &[F],
    rho_re: &[F],
    breakdown_flag: &mut [u32],
    z_re: &[F],
    z_im: &[F],
    p_re: &mut [F],
    p_im: &mut [F],
    n_u32: u32,
) {
    let i = ABSOLUTE_POS;
    if i < n_u32 as usize {
        let rn = rho_new_re[0];
        let ro = rho_re[0];
        let zero = F::new(0.0_f32);
        let beta = if rn > zero && ro > zero {
            rn / ro
        } else {
            if i == 0 {
                breakdown_flag[0] = 2u32;
            }
            zero
        };
        p_re[i] = z_re[i] + beta * p_re[i];
        p_im[i] = z_im[i] + beta * p_im[i];
    }
}

/// Fused zero-sync COCG step: complex `alpha = rho / pq`, `x += alpha * p`, `r -= alpha * q`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcocg_update_x_r_kernel<F: Float>(
    rho_re: &[F],
    rho_im: &[F],
    pq_re: &[F],
    pq_im: &[F],
    breakdown_flag: &mut [u32],
    p_re: &[F],
    p_im: &[F],
    q_re: &[F],
    q_im: &[F],
    x_re: &mut [F],
    x_im: &mut [F],
    r_re: &mut [F],
    r_im: &mut [F],
    n_u32: u32,
) {
    let i = ABSOLUTE_POS;
    if i < n_u32 as usize {
        let rr = rho_re[0];
        let ri = rho_im[0];
        let pr = pq_re[0];
        let pi = pq_im[0];
        let zero = F::new(0.0_f32);
        let mut ar = zero;
        let mut ai = zero;
        if pr != zero || pi != zero {
            ar = zdiv_re::<F>(rr, ri, pr, pi);
            ai = zdiv_im::<F>(rr, ri, pr, pi);
        } else if i == 0 {
            breakdown_flag[0] = 1u32;
        }
        let px_r = p_re[i];
        let px_i = p_im[i];
        let qx_r = q_re[i];
        let qx_i = q_im[i];
        x_re[i] = x_re[i] + (ar * px_r - ai * px_i);
        x_im[i] = x_im[i] + (ar * px_i + ai * px_r);
        r_re[i] = r_re[i] - (ar * qx_r - ai * qx_i);
        r_im[i] = r_im[i] - (ar * qx_i + ai * qx_r);
    }
}

/// Fused zero-sync COCG direction update: complex `beta = rho_new / rho`, `p = z + beta * p`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcocg_update_p_kernel<F: Float>(
    rho_new_re: &[F],
    rho_new_im: &[F],
    rho_re: &[F],
    rho_im: &[F],
    breakdown_flag: &mut [u32],
    z_re: &[F],
    z_im: &[F],
    p_re: &mut [F],
    p_im: &mut [F],
    n_u32: u32,
) {
    let i = ABSOLUTE_POS;
    if i < n_u32 as usize {
        let nr = rho_new_re[0];
        let ni = rho_new_im[0];
        let or = rho_re[0];
        let oi = rho_im[0];
        let zero = F::new(0.0_f32);
        let mut br = zero;
        let mut bi = zero;
        if (or != zero || oi != zero) && (nr != zero || ni != zero) {
            br = zdiv_re::<F>(nr, ni, or, oi);
            bi = zdiv_im::<F>(nr, ni, or, oi);
        } else if i == 0 {
            breakdown_flag[0] = 2u32;
        }
        let px_r = p_re[i];
        let px_i = p_im[i];
        p_re[i] = z_re[i] + (br * px_r - bi * px_i);
        p_im[i] = z_im[i] + (br * px_i + bi * px_r);
    }
}

/// Fused scale-and-dual-copy for GMRES Arnoldi normalization:
/// `dst_vec[i] = scale * src[i]` AND `dst_mat[col_off + i] = scale * src[i]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcopy_scale_vec_and_col_kernel<F: Float + CubeElement>(
    src_re: &[F],
    src_im: &[F],
    dst_vec_re: &mut [F],
    dst_vec_im: &mut [F],
    dst_mat_re: &mut [F],
    dst_mat_im: &mut [F],
    scale: InputScalar,
    col_off_u32: u32,
    n_u32: u32,
) {
    let scale = scale.get::<F>();
    let i = ABSOLUTE_POS;
    if i < n_u32 as usize {
        let vr = src_re[i] * scale;
        let vi = src_im[i] * scale;
        dst_vec_re[i] = vr;
        dst_vec_im[i] = vi;
        let dst = col_off_u32 as usize + i;
        dst_mat_re[dst] = vr;
        dst_mat_im[dst] = vi;
    }
}

/// Fused BiCGSTAB `p = r + beta * (p - omega * v)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zbicgstab_update_p_kernel<F: Float + CubeElement>(
    r_re: &[F],
    r_im: &[F],
    v_re: &[F],
    v_im: &[F],
    p_re: &mut [F],
    p_im: &mut [F],
    beta_re: InputScalar,
    beta_im: InputScalar,
    omega_re: InputScalar,
    omega_im: InputScalar,
    n_u32: u32,
) {
    let beta_re = beta_re.get::<F>();
    let beta_im = beta_im.get::<F>();
    let omega_re = omega_re.get::<F>();
    let omega_im = omega_im.get::<F>();
    let i = ABSOLUTE_POS;
    if i < n_u32 as usize {
        let vr = v_re[i];
        let vi = v_im[i];
        let tr = p_re[i] - (omega_re * vr - omega_im * vi);
        let ti = p_im[i] - (omega_re * vi + omega_im * vr);
        p_re[i] = r_re[i] + (beta_re * tr - beta_im * ti);
        p_im[i] = r_im[i] + (beta_re * ti + beta_im * tr);
    }
}

/// Fused BiCGSTAB `s = r - alpha * v`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zbicgstab_form_s_kernel<F: Float + CubeElement>(
    r_re: &[F],
    r_im: &[F],
    v_re: &[F],
    v_im: &[F],
    s_re: &mut [F],
    s_im: &mut [F],
    alpha_re: InputScalar,
    alpha_im: InputScalar,
    n_u32: u32,
) {
    let alpha_re = alpha_re.get::<F>();
    let alpha_im = alpha_im.get::<F>();
    let i = ABSOLUTE_POS;
    if i < n_u32 as usize {
        let vr = v_re[i];
        let vi = v_im[i];
        s_re[i] = r_re[i] - (alpha_re * vr - alpha_im * vi);
        s_im[i] = r_im[i] - (alpha_re * vi + alpha_im * vr);
    }
}

/// Fused BiCGSTAB `x += alpha * p_hat + omega * s_hat` and `r = s - omega * t`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zbicgstab_update_x_r_kernel<F: Float + CubeElement>(
    p_hat_re: &[F],
    p_hat_im: &[F],
    s_hat_re: &[F],
    s_hat_im: &[F],
    s_re: &[F],
    s_im: &[F],
    t_re: &[F],
    t_im: &[F],
    x_re: &mut [F],
    x_im: &mut [F],
    r_re: &mut [F],
    r_im: &mut [F],
    alpha_re: InputScalar,
    alpha_im: InputScalar,
    omega_re: InputScalar,
    omega_im: InputScalar,
    n_u32: u32,
) {
    let alpha_re = alpha_re.get::<F>();
    let alpha_im = alpha_im.get::<F>();
    let omega_re = omega_re.get::<F>();
    let omega_im = omega_im.get::<F>();
    let i = ABSOLUTE_POS;
    if i < n_u32 as usize {
        let phr = p_hat_re[i];
        let phi = p_hat_im[i];
        let shr = s_hat_re[i];
        let shi = s_hat_im[i];
        x_re[i] = x_re[i] + (alpha_re * phr - alpha_im * phi) + (omega_re * shr - omega_im * shi);
        x_im[i] = x_im[i] + (alpha_re * phi + alpha_im * phr) + (omega_re * shi + omega_im * shr);
        let tr = t_re[i];
        let ti = t_im[i];
        r_re[i] = s_re[i] - (omega_re * tr - omega_im * ti);
        r_im[i] = s_im[i] - (omega_re * ti + omega_im * tr);
    }
}

/// Fused MINRES direction & solution update (real scalars):
/// `w_curr = (z_curr - delta2 * w_prev - eps * w_prev2) * inv_gamma2`, `x += phi * w_curr`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zminres_update_w_x_kernel<F: Float + CubeElement>(
    z_re: &[F],
    z_im: &[F],
    wp_re: &[F],
    wp_im: &[F],
    wp2_re: &[F],
    wp2_im: &[F],
    wc_re: &mut [F],
    wc_im: &mut [F],
    x_re: &mut [F],
    x_im: &mut [F],
    delta2: InputScalar,
    eps: InputScalar,
    inv_gamma2: InputScalar,
    phi: InputScalar,
    n_u32: u32,
) {
    let delta2 = delta2.get::<F>();
    let eps = eps.get::<F>();
    let inv_gamma2 = inv_gamma2.get::<F>();
    let phi = phi.get::<F>();
    let i = ABSOLUTE_POS;
    if i < n_u32 as usize {
        let wr = (z_re[i] - delta2 * wp_re[i] - eps * wp2_re[i]) * inv_gamma2;
        let wi = (z_im[i] - delta2 * wp_im[i] - eps * wp2_im[i]) * inv_gamma2;
        wc_re[i] = wr;
        wc_im[i] = wi;
        x_re[i] = x_re[i] + phi * wr;
        x_im[i] = x_im[i] + phi * wi;
    }
}

/// Fused CSYM direction & solution update (complex scalars):
/// `d_curr = (q_conj - delta2 * d_prev - eps * d_prev2) * inv_gamma2`, `x += phi * d_curr`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcsym_update_d_x_kernel<F: Float + CubeElement>(
    qc_re: &[F],
    qc_im: &[F],
    dp_re: &[F],
    dp_im: &[F],
    dp2_re: &[F],
    dp2_im: &[F],
    dc_re: &mut [F],
    dc_im: &mut [F],
    x_re: &mut [F],
    x_im: &mut [F],
    d2_re: InputScalar,
    d2_im: InputScalar,
    eps_re: InputScalar,
    eps_im: InputScalar,
    ig_re: InputScalar,
    ig_im: InputScalar,
    phi_re: InputScalar,
    phi_im: InputScalar,
    n_u32: u32,
) {
    let d2_re = d2_re.get::<F>();
    let d2_im = d2_im.get::<F>();
    let eps_re = eps_re.get::<F>();
    let eps_im = eps_im.get::<F>();
    let ig_re = ig_re.get::<F>();
    let ig_im = ig_im.get::<F>();
    let phi_re = phi_re.get::<F>();
    let phi_im = phi_im.get::<F>();
    let i = ABSOLUTE_POS;
    if i < n_u32 as usize {
        let dpr = dp_re[i];
        let dpi = dp_im[i];
        let dp2r = dp2_re[i];
        let dp2i = dp2_im[i];
        let tr = qc_re[i] - (d2_re * dpr - d2_im * dpi) - (eps_re * dp2r - eps_im * dp2i);
        let ti = qc_im[i] - (d2_re * dpi + d2_im * dpr) - (eps_re * dp2i + eps_im * dp2r);
        let dr = ig_re * tr - ig_im * ti;
        let di = ig_re * ti + ig_im * tr;
        dc_re[i] = dr;
        dc_im[i] = di;
        x_re[i] = x_re[i] + (phi_re * dr - phi_im * di);
        x_im[i] = x_im[i] + (phi_re * di + phi_im * dr);
    }
}

// ============================================================================
// Complex Preconditioners: Identity, Jacobi, IC(0), ILU(0)
// ============================================================================

/// Identity (no-op) complex preconditioner (`M = I`): copies `r` directly into `z`.
///
/// Valid for **all** complex Krylov solvers — Hermitian ([`ComplexPcgSolver`],
/// [`ComplexMinresSolver`]), complex-symmetric ([`ComplexCocgSolver`]), and general
/// non-Hermitian ([`ComplexGmresSolver`], [`ComplexBiCgStabSolver`]) — because `I` is
/// simultaneously Hermitian positive definite (`I = Iᴴ ≻ 0`) and complex-symmetric (`I = Iᵀ`).
/// Use this when solving unpreconditioned systems or benchmarking solver convergence.
#[derive(Debug, Clone, Copy, Default)]
pub struct ComplexIdentityPreconditioner;

impl<F: Float + CubeElement + num_traits::Float> ComplexPreconditioner<F>
    for ComplexIdentityPreconditioner
{
    fn apply(
        &self,
        client: &Client,
        r: &ComplexDeviceVec<F>,
        z: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        z.copy_from(client, r)
    }
}

#[cube(launch_unchecked)]
fn complex_jacobi_apply_kernel<F: Float>(
    inv_re: &[F],
    inv_im: &[F],
    r_re: &[F],
    r_im: &[F],
    z_re: &mut [F],
    z_im: &mut [F],
    n_u32: u32,
) {
    let i = ABSOLUTE_POS;
    if i < n_u32 as usize {
        let dr = inv_re[i];
        let di = inv_im[i];
        let rr = r_re[i];
        let ri = r_im[i];
        z_re[i] = dr * rr - di * ri;
        z_im[i] = dr * ri + di * rr;
    }
}

/// Complex diagonal (Jacobi) preconditioner (`M = diag(A)`, applying `zᵢ = rᵢ / aᵢᵢ`).
///
/// Precomputes and stores the complex reciprocals `1 / aᵢᵢ` on the GPU and applies them in a
/// single coalesced 1-D kernel launch with zero host synchronization.
///
/// # Solver Compatibility
///
/// - **Hermitian SPD ([`ComplexPcgSolver`]) & Hermitian Indefinite ([`ComplexMinresSolver`])**:
///   valid whenever `diag(A)` is strictly real and positive (so `M = Mᴴ ≻ 0`).
/// - **Complex-Symmetric ([`ComplexCocgSolver`])**: always valid (`M = Mᵀ` for any complex
///   diagonal) and often effective for diagonally dominant Helmholtz / PML / RF systems.
/// - **General Non-Hermitian ([`ComplexGmresSolver`], [`ComplexBiCgStabSolver`])**: always
///   valid for arbitrary complex diagonally scaled systems.
///
/// # References
///
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
///   Section 10.2.
pub struct ComplexJacobiPreconditioner<F: Float> {
    inv_diag: ComplexDeviceVec<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexJacobiPreconditioner<F> {
    /// Extract the complex diagonal of a square [`ComplexCsrMatrix`] and precompute `1 / aᵢᵢ`.
    ///
    /// Missing or exact-zero diagonal entries (`|aᵢᵢ|² = 0`) fall back to `1 + 0i` to prevent
    /// division by zero (`NaN`/`Inf`).
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to read the CSR diagonal and upload `inv_diag`.
    /// - `a`: square `n × n` complex sparse matrix in CSR format.
    ///
    /// # Returns
    ///
    /// A GPU-resident [`ComplexJacobiPreconditioner`] ready for use via
    /// [`ComplexPreconditioner::apply`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::DeviceError`] if reading `a` from the device fails.
    ///
    /// # References
    ///
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
    ///   Section 10.2.
    pub fn from_csr(client: &Client, a: &ComplexCsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexJacobiPreconditioner::from_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let n = a.nrows();
        let (rp, ci, vals) = a.to_host(client)?;
        let mut inv = vec![Complex::one(); n];
        for r in 0..n {
            for k in rp[r] as usize..rp[r + 1] as usize {
                if ci[k] as usize == r {
                    let d = vals[k];
                    if d.norm_sqr() > F::zero() {
                        inv[r] = d.inv();
                    }
                    break;
                }
            }
        }
        Ok(Self {
            inv_diag: ComplexDeviceVec::from_slice(client, &inv),
        })
    }
}

impl<F: Float + CubeElement + num_traits::Float> ComplexPreconditioner<F>
    for ComplexJacobiPreconditioner<F>
{
    fn apply(
        &self,
        client: &Client,
        r: &ComplexDeviceVec<F>,
        z: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        let n = self.inv_diag.len();
        if r.len() != n || z.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexJacobiPreconditioner::apply",
                expected: n,
                actual: r.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let (cc, cd) = launch_config_1d(n);
        unsafe {
            complex_jacobi_apply_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                self.inv_diag.re.as_array_arg(),
                self.inv_diag.im.as_array_arg(),
                r.re.as_array_arg(),
                r.im.as_array_arg(),
                z.re.as_array_arg(),
                z.im.as_array_arg(),
                n as u32,
            );
        }
        Ok(())
    }
}

/// Hermitian zero-fill Incomplete Cholesky preconditioner (`M = L Lᴴ`) for Hermitian
/// positive-definite systems (`A = Aᴴ ≻ 0`).
///
/// Computes a sparse lower-triangular factor `L` preserving the exact sparsity pattern of the
/// lower triangle of `A` (`IC(0)`), constructs its conjugate transpose `Lᴴ`, and packs both
/// factors into GPU level-scheduled circular shared-memory ring buffers so every
/// [`ComplexPreconditioner::apply`] solves `L y = r` and `Lᴴ z = y` on the GPU with zero per-call
/// allocations.
///
/// # Solver Compatibility
///
/// - **Use with**: [`ComplexPcgSolver`] (Hermitian SPD `A = Aᴴ ≻ 0`) and
///   [`ComplexMinresSolver`] (Hermitian indefinite `A = Aᴴ`, when constructed from an HPD
///   preconditioning operator `M`). Because `M = L Lᴴ` is Hermitian positive definite by
///   construction, it preserves the Hermitian symmetry and positivity required by PCG and
///   MINRES.
/// - **Do NOT use with**: [`ComplexCocgSolver`] on non-Hermitian complex-symmetric matrices
///   (`A = Aᵀ ≠ Aᴴ`), which requires a complex-symmetric (`M = Mᵀ`) preconditioner; use
///   [`ComplexJacobiPreconditioner`] with COCG or [`ComplexIlu0Preconditioner`] with
///   [`ComplexGmresSolver`] / [`ComplexBiCgStabSolver`].
///
/// # References
///
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
///   Section 10.3.2.
pub struct ComplexIc0Preconditioner<F: Float> {
    l_packed: ComplexLevelPackedTriangular<F>,
    lh_packed: ComplexLevelPackedTriangular<F>,
    l_to_lh: Handle,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexIc0Preconditioner<F> {
    /// Build a Hermitian zero-fill Incomplete Cholesky preconditioner (`M = L Lᴴ`) from a
    /// square Hermitian positive-definite [`ComplexCsrMatrix`].
    ///
    /// # Algorithm
    ///
    /// 1. Extracts the lower triangle (`col ≤ row`) of `a` with real diagonal entries (inserting
    ///    a unit diagonal if missing).
    /// 2. Computes row-by-row complex `IC(0)` in `f64` precision:
    ///    `L[i, k] = (A[i, k] − ∑_{j < k} L[i, j] conj(L[k, j])) / L[k, k]` for `k < i`, and
    ///    `L[i, i] = sqrt(Re(A[i, i] − ∑_{j < i} |L[i, j]|²))` (clamping tiny/non-positive
    ///    pivots `≤ 1e-14` to `sqrt(max(|sum.re|, 1e-6))` to maintain an HPD preconditioner).
    /// 3. Builds the conjugate transpose `Lᴴ` in `O(nnz)` time and uploads both `L` and `Lᴴ` as
    ///    level-packed GPU triangular schedules with a composed permutation between levels.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to read `a` and upload level-packed factors.
    /// - `a`: square `n × n` Hermitian positive-definite [`ComplexCsrMatrix`]. Only the lower
    ///   triangle (`col ≤ row`) is used.
    ///
    /// # Returns
    ///
    /// A GPU-resident [`ComplexIc0Preconditioner`] ready for [`ComplexPreconditioner::apply`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if host readback
    ///   or level-packed triangular schedule construction fails.
    ///
    /// # References
    ///
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
    ///   Section 10.3.2.
    pub fn from_csr(client: &Client, a: &ComplexCsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexIc0Preconditioner::from_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let n = a.nrows();
        let (rp, ci, vals) = a.to_host(client)?;

        // Extract sorted lower-triangle CSR (col <= row) for L.
        let mut l_rp = Vec::with_capacity(n + 1);
        let mut l_ci = Vec::new();
        let mut l_val = Vec::new();
        l_rp.push(0i32);
        for r in 0..n {
            let mut row_entries: Vec<(usize, Complex<f64>)> = Vec::new();
            for k in rp[r] as usize..rp[r + 1] as usize {
                let c = ci[k] as usize;
                if c <= r {
                    row_entries.push((c, vals[k].to_c64()));
                }
            }
            row_entries.sort_unstable_by_key(|&(c, _)| c);
            let mut has_diag = false;
            for (c, v) in row_entries {
                if c == r {
                    has_diag = true;
                    l_ci.push(c as i32);
                    l_val.push(Complex::from_real(v.re));
                } else {
                    l_ci.push(c as i32);
                    l_val.push(v);
                }
            }
            if !has_diag {
                l_ci.push(r as i32);
                l_val.push(Complex::one());
            }
            l_rp.push(l_ci.len() as i32);
        }

        // Row-by-row Hermitian IC(0): L[i, k] = (A[i, k] - sum_{j<k} L[i, j] conj(L[k, j])) / L[k, k].
        let mut diag_val = vec![1.0f64; n];
        for i in 0..n {
            let s_i = l_rp[i] as usize;
            let e_i = l_rp[i + 1] as usize;
            for p_ik in s_i..e_i {
                let k = l_ci[p_ik] as usize;
                let mut sum = l_val[p_ik];
                let s_k = l_rp[k] as usize;
                let e_k = l_rp[k + 1] as usize;
                let mut pi = s_i;
                let mut pk = s_k;
                while pi < p_ik && pk < e_k {
                    let ci_j = l_ci[pi] as usize;
                    let ck_j = l_ci[pk] as usize;
                    if ci_j >= k || ck_j >= k {
                        break;
                    }
                    if ci_j == ck_j {
                        sum -= l_val[pi] * l_val[pk].conj();
                        pi += 1;
                        pk += 1;
                    } else if ci_j < ck_j {
                        pi += 1;
                    } else {
                        pk += 1;
                    }
                }
                if k < i {
                    l_val[p_ik] = sum / diag_val[k];
                } else {
                    let d = if sum.re > 1e-14 {
                        sum.re.sqrt()
                    } else {
                        sum.re.abs().max(1e-6).sqrt()
                    };
                    diag_val[i] = d;
                    l_val[p_ik] = Complex::from_real(d);
                }
            }
        }

        // Build conjugate transpose L^H on host in O(nnz) (columns naturally sorted ascending).
        let nnz_l = l_ci.len();
        let mut lh_counts = vec![0usize; n];
        for &c in &l_ci {
            lh_counts[c as usize] += 1;
        }
        let mut lh_rp = Vec::with_capacity(n + 1);
        lh_rp.push(0i32);
        for &cnt in &lh_counts {
            lh_rp.push(lh_rp.last().copied().unwrap() + cnt as i32);
        }
        let mut lh_cursor: Vec<usize> = lh_rp[..n].iter().map(|&x| x as usize).collect();
        let mut lh_ci = vec![0i32; nnz_l];
        let mut lh_val = vec![Complex::<f64>::zero(); nnz_l];
        for r in 0..n {
            for k in l_rp[r] as usize..l_rp[r + 1] as usize {
                let c = l_ci[k] as usize;
                let dst = lh_cursor[c];
                lh_cursor[c] += 1;
                lh_ci[dst] = r as i32;
                lh_val[dst] = l_val[k].conj();
            }
        }

        let l_packed = ComplexLevelPackedTriangular::<F>::from_host_csr(
            client,
            n,
            &l_rp,
            &l_ci,
            &l_val,
            Uplo::Lower,
            Diag::NonUnit,
        )?;
        let lh_packed = ComplexLevelPackedTriangular::<F>::from_host_csr(
            client,
            n,
            &lh_rp,
            &lh_ci,
            &lh_val,
            Uplo::Upper,
            Diag::NonUnit,
        )?;
        let l_to_lh =
            ComplexLevelPackedTriangular::<F>::build_composed_perm(client, &l_packed, &lh_packed);

        Ok(Self {
            l_packed,
            lh_packed,
            l_to_lh,
        })
    }
}

impl<F: Float + CubeElement + num_traits::Float> ComplexPreconditioner<F>
    for ComplexIc0Preconditioner<F>
{
    fn apply(
        &self,
        client: &Client,
        r: &ComplexDeviceVec<F>,
        z: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        let n = self.l_packed.dim();
        if r.len() != n || z.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexIc0Preconditioner::apply",
                expected: n,
                actual: r.len(),
            });
        }
        ComplexLevelPackedTriangular::solve_pair(
            &self.l_packed,
            &self.lh_packed,
            &self.l_to_lh,
            client,
            r,
            z,
        );
        Ok(())
    }
}

/// General complex zero-fill Incomplete LU preconditioner (`M = L U`) with GPU level-packed
/// triangular solves.
///
/// Computes a unit-lower triangular factor `L` and upper triangular factor `U` restricted to the
/// original sparsity pattern of `A` (`ILU(0)`), and stores both factors in GPU level-scheduled
/// circular shared-memory ring buffers so every [`ComplexPreconditioner::apply`] solves `L y = r`
/// and `U z = y` with zero per-call allocations.
///
/// # Solver Compatibility
///
/// - **Use with**: [`ComplexGmresSolver`] and [`ComplexBiCgStabSolver`] for general
///   non-Hermitian, nonsymmetric, or heavily indefinite complex-symmetric systems (e.g.,
///   frequency-domain Maxwell/Helmholtz with PML, advection-diffusion, and non-reciprocal
///   waveguides).
/// - **Do NOT use with**: [`ComplexPcgSolver`] or [`ComplexMinresSolver`] (which require a
///   Hermitian positive-definite preconditioner `M = Mᴴ ≻ 0`).
///
/// # References
///
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
///   Section 10.3.1.
pub struct ComplexIlu0Preconditioner<F: Float> {
    l_packed: ComplexLevelPackedTriangular<F>,
    u_packed: ComplexLevelPackedTriangular<F>,
    l_to_u: Handle,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexIlu0Preconditioner<F> {
    /// Build a complex zero-fill Incomplete LU preconditioner (`M = L U`) from a square
    /// [`ComplexCsrMatrix`].
    ///
    /// # Algorithm
    ///
    /// 1. Sorts column indices within each row of `a` (inserting a unit diagonal entry `1 + 0i`
    ///    if missing).
    /// 2. Runs the standard `IKJ` zero-fill complex `ILU(0)` factorization in `f64` precision,
    ///    computing `L[i, k] = A[i, k] / U[k, k]` for `k < i` and updating in-pattern entries
    ///    `A[i, j] -= L[i, k] U[k, j]` for `j > k`. Near-zero pivots (`|U[i, i]| ≤ 1e-14`) are
    ///    safeguarded with a small real shift (`1e-6`) to keep triangular solves well-defined.
    /// 3. Packs unit-lower `L` and non-unit upper `U` into level-scheduled GPU triangular
    ///    structures with a fused inter-factor permutation.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to read `a` and upload level-packed factors.
    /// - `a`: square `n × n` general complex [`ComplexCsrMatrix`].
    ///
    /// # Returns
    ///
    /// A GPU-resident [`ComplexIlu0Preconditioner`] ready for [`ComplexPreconditioner::apply`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if host readback
    ///   or level-packed triangular schedule construction fails.
    ///
    /// # References
    ///
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
    ///   Section 10.3.1.
    pub fn from_csr(client: &Client, a: &ComplexCsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexIlu0Preconditioner::from_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let n = a.nrows();
        let (rp, ci, vals) = a.to_host(client)?;

        // Sort columns within each row and ensure diagonal exists.
        let mut lu_rp = Vec::with_capacity(n + 1);
        let mut lu_ci = Vec::with_capacity(ci.len() + n);
        let mut lu_val = Vec::with_capacity(ci.len() + n);
        let mut diag_pos = vec![0usize; n];
        lu_rp.push(0i32);

        for r in 0..n {
            let mut row_entries: Vec<(usize, Complex<f64>)> = Vec::new();
            let mut has_diag = false;
            for k in rp[r] as usize..rp[r + 1] as usize {
                let c = ci[k] as usize;
                if c == r {
                    has_diag = true;
                }
                row_entries.push((c, vals[k].to_c64()));
            }
            if !has_diag {
                row_entries.push((r, Complex::one()));
            }
            row_entries.sort_unstable_by_key(|&(c, _)| c);
            for (c, v) in row_entries {
                if c == r {
                    diag_pos[r] = lu_ci.len();
                }
                lu_ci.push(c as i32);
                lu_val.push(v);
            }
            lu_rp.push(lu_ci.len() as i32);
        }

        // Standard IKJ zero-fill complex ILU(0).
        let mut col_lookup = vec![usize::MAX; n];
        for i in 0..n {
            let s_i = lu_rp[i] as usize;
            let e_i = lu_rp[i + 1] as usize;
            for p in s_i..e_i {
                col_lookup[lu_ci[p] as usize] = p;
            }
            for p_ik in s_i..diag_pos[i] {
                let k = lu_ci[p_ik] as usize;
                let u_kk = lu_val[diag_pos[k]];
                let inv_u = if u_kk.norm() > 1e-14 {
                    u_kk.inv()
                } else {
                    Complex::from_real(1e6)
                };
                let l_ik = lu_val[p_ik] * inv_u;
                lu_val[p_ik] = l_ik;

                let e_k = lu_rp[k + 1] as usize;
                for p_kj in (diag_pos[k] + 1)..e_k {
                    let j = lu_ci[p_kj] as usize;
                    let p_ij = col_lookup[j];
                    if p_ij != usize::MAX {
                        let u_kj = lu_val[p_kj];
                        lu_val[p_ij] -= l_ik * u_kj;
                    }
                }
            }
            if lu_val[diag_pos[i]].norm() <= 1e-14 {
                lu_val[diag_pos[i]] = Complex::from_real(1e-6);
            }
            for p in s_i..e_i {
                col_lookup[lu_ci[p] as usize] = usize::MAX;
            }
        }

        let l_packed = ComplexLevelPackedTriangular::<F>::from_host_csr(
            client,
            n,
            &lu_rp,
            &lu_ci,
            &lu_val,
            Uplo::Lower,
            Diag::Unit,
        )?;
        let u_packed = ComplexLevelPackedTriangular::<F>::from_host_csr(
            client,
            n,
            &lu_rp,
            &lu_ci,
            &lu_val,
            Uplo::Upper,
            Diag::NonUnit,
        )?;
        let l_to_u =
            ComplexLevelPackedTriangular::<F>::build_composed_perm(client, &l_packed, &u_packed);

        Ok(Self {
            l_packed,
            u_packed,
            l_to_u,
        })
    }
}

impl<F: Float + CubeElement + num_traits::Float> ComplexPreconditioner<F>
    for ComplexIlu0Preconditioner<F>
{
    fn apply(
        &self,
        client: &Client,
        r: &ComplexDeviceVec<F>,
        z: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        let n = self.l_packed.dim();
        if r.len() != n || z.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexIlu0Preconditioner::apply",
                expected: n,
                actual: r.len(),
            });
        }
        ComplexLevelPackedTriangular::solve_pair(
            &self.l_packed,
            &self.u_packed,
            &self.l_to_u,
            client,
            r,
            z,
        );
        Ok(())
    }
}

// ============================================================================
// Helper: Compute Initial Residual & Stopping Threshold
// ============================================================================

fn check_dims<F, Op>(
    op: &Op,
    b: &ComplexDeviceVec<F>,
    x: &ComplexDeviceVec<F>,
    ctx: &'static str,
) -> Result<usize>
where
    F: Float + CubeElement + num_traits::Float,
    Op: ComplexLinearOperator<F> + ?Sized,
{
    let n = op.nrows();
    if b.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: ctx,
            expected: n,
            actual: b.len(),
        });
    }
    if x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: ctx,
            expected: n,
            actual: x.len(),
        });
    }
    Ok(n)
}

#[allow(clippy::too_many_arguments)]
fn compute_initial_residual<F, Op>(
    client: &Client,
    op: &Op,
    b: &ComplexDeviceVec<F>,
    x: &ComplexDeviceVec<F>,
    r: &mut ComplexDeviceVec<F>,
    bb_sq: &mut DeviceScalar<F>,
    rr_sq: &mut DeviceScalar<F>,
    scratch: &mut ComplexDotScratch<F>,
) -> Result<(f64, f64)>
where
    F: Float + CubeElement + num_traits::Float,
    Op: ComplexLinearOperator<F> + ?Sized,
{
    znrm2_sq_into_with_scratch(client, b, bb_sq, &mut scratch.dot_scratch);
    op.apply(client, x, r)?;
    // r <- b - A x
    zaxpby(client, Complex::one(), b, Complex::from_real(-F::one()), r)?;
    znrm2_sq_into_with_scratch(client, r, rr_sq, &mut scratch.dot_scratch);
    let reads = client
        .read(vec![bb_sq.handle().clone(), rr_sq.handle().clone()])
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let bb = F::from_bytes(&reads[0])
        .first()
        .and_then(|v| v.to_f64())
        .unwrap_or(0.0);
    let rr = F::from_bytes(&reads[1])
        .first()
        .and_then(|v| v.to_f64())
        .unwrap_or(0.0);
    Ok((bb.max(0.0).sqrt(), rr.max(0.0).sqrt()))
}

fn make_report(
    converged: bool,
    iterations: usize,
    r_norm: f64,
    r0_norm: f64,
    b_norm: f64,
) -> SolveReport {
    let rel = if b_norm > 0.0 {
        r_norm / b_norm
    } else {
        r_norm
    };
    SolveReport {
        converged,
        iterations,
        residual_norm: r_norm,
        initial_residual_norm: r0_norm,
        relative_residual: rel,
    }
}

// ============================================================================
// 1. Complex PCG (Hermitian Positive Definite: A = A^H > 0, zero-sync loop)
// ============================================================================

/// Workspace-reusable GPU-resident Complex Preconditioned Conjugate Gradient (`PCG`) solver
/// for **Hermitian positive-definite** linear systems (`A = Aᴴ ≻ 0`).
///
/// Use this solver when `A` is Hermitian positive definite (such as regularized quantum
/// Hamiltonians, complex covariance systems, or HPD preconditioner blocks in acoustics/EM) and
/// `M` is a Hermitian positive-definite preconditioner (`M = Mᴴ ≻ 0`, e.g.,
/// [`ComplexIc0Preconditioner`], [`ComplexJacobiPreconditioner`] with positive real diagonal,
/// or [`ComplexIdentityPreconditioner`]).
///
/// For Hermitian **indefinite** systems use [`ComplexMinresSolver`]; for non-Hermitian
/// **complex-symmetric** systems (`A = Aᵀ ≠ Aᴴ`) use [`ComplexCocgSolver`] or
/// [`ComplexCsymSolver`]; for general nonsymmetric systems use [`ComplexGmresSolver`] or
/// [`ComplexBiCgStabSolver`].
///
/// # Algorithm & GPU Execution
///
/// Executes the Hermitian Conjugate Gradient recurrence using the conjugated inner product
/// `⟨u, v⟩ = uᴴ v`, keeping scalars (`ρ = rᴴ z`, `pᴴ q`) strictly real on the device and
/// fusing `x ← x + α p`, `r ← r − α q`, and `p ← z + β p` into zero-sync GPU kernels between
/// `config.check_interval` residual norm checks. Pre-allocating a `ComplexPcgSolver` avoids
/// repeated GPU buffer allocations across multiple right-hand sides or time/nonlinear steps.
///
/// # References
///
/// - M. R. Hestenes & E. Stiefel (1952), *Methods of conjugate gradients for solving linear
///   systems*, J. Research Nat. Bur. Standards 49(6), 409–436.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
///   Sections 6.7 and 9.2.
pub struct ComplexPcgSolver<F: Float> {
    r: ComplexDeviceVec<F>,
    z: ComplexDeviceVec<F>,
    p: ComplexDeviceVec<F>,
    q: ComplexDeviceVec<F>,
    scratch: ComplexDotScratch<F>,
    rho_re: DeviceScalar<F>,
    rho_im: DeviceScalar<F>,
    rho_new_re: DeviceScalar<F>,
    rho_new_im: DeviceScalar<F>,
    pq_re: DeviceScalar<F>,
    pq_im: DeviceScalar<F>,
    bb_sq: DeviceScalar<F>,
    rr_sq: DeviceScalar<F>,
    breakdown_flag: Handle,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexPcgSolver<F> {
    /// Pre-allocate GPU working vectors, reduction scratch, and device scalars for a system of
    /// dimension `n`.
    ///
    /// If [`solve`](Self::solve) is later called with a different dimension, the workspace is
    /// automatically reallocated to match.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate device buffers.
    /// - `n`: dimension (number of rows/columns) of the linear system `A x = b`.
    ///
    /// # Returns
    ///
    /// A reusable [`ComplexPcgSolver`] workspace sized for `n`-element complex vectors.
    pub fn new(client: &Client, n: usize) -> Self {
        Self {
            r: ComplexDeviceVec::uninit(client, n),
            z: ComplexDeviceVec::uninit(client, n),
            p: ComplexDeviceVec::uninit(client, n),
            q: ComplexDeviceVec::uninit(client, n),
            scratch: ComplexDotScratch::new(client, n),
            rho_re: DeviceScalar::uninit(client),
            rho_im: DeviceScalar::uninit(client),
            rho_new_re: DeviceScalar::uninit(client),
            rho_new_im: DeviceScalar::uninit(client),
            pq_re: DeviceScalar::uninit(client),
            pq_im: DeviceScalar::uninit(client),
            bb_sq: DeviceScalar::uninit(client),
            rr_sq: DeviceScalar::uninit(client),
            breakdown_flag: client.create_from_slice(u32::as_bytes(&[0u32])),
        }
    }

    /// Solve the Hermitian positive-definite linear system `A x = b` (`A = Aᴴ ≻ 0`), updating
    /// the initial guess `x` in-place.
    ///
    /// # Algorithm
    ///
    /// 1. Computes initial residual `r₀ = b − A x₀` and stopping threshold
    ///    `tol = max(config.atol, config.rtol · ‖b‖₂)`.
    /// 2. Applies `z₀ = M⁻¹ r₀`, sets `p₀ = z₀`, and verifies `ρ₀ = Re(r₀ᴴ z₀) > 0`.
    /// 3. At each iteration `k`, computes `q = A p`, real curvature `pᴴ q`, fused device-resident
    ///    updates `α = ρ / (pᴴ q)`, `x ← x + α p`, `r ← r − α q`, `z = M⁻¹ r`,
    ///    `ρ_new = Re(rᴴ z)`, `β = ρ_new / ρ`, and `p ← z + β p`.
    /// 4. Every `config.check_interval` iterations (and at `max_iters`), reads back `‖r‖₂²` and
    ///    the device breakdown flag in a single host transfer to test convergence or detect
    ///    non-positive curvature (`pᴴ A p ≤ 0`) or non-positive preconditioner (`rᴴ z ≤ 0`).
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU kernels.
    /// - `op`: linear operator representing the `n × n` Hermitian positive-definite matrix `A`.
    /// - `precond`: Hermitian positive-definite preconditioner `M⁻¹` (`M = Mᴴ ≻ 0`).
    /// - `b`: right-hand side complex vector of length `n`.
    /// - `x`: in/out solution vector of length `n`; holds the initial guess on entry and the
    ///   approximate solution on return.
    /// - `config`: stopping tolerances (`rtol`, `atol`), `max_iters`, and `check_interval`.
    ///
    /// # Returns
    ///
    /// A [`SolveReport`] with convergence status (`converged`), iteration count, initial and
    /// final residual 2-norms, and relative residual `‖r‖₂ / ‖b‖₂`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `config.validate()` fails.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != op.nrows()` or
    ///   `x.len() != op.nrows()`, or if `op` / `precond` report a dimension mismatch.
    /// - [`LibreSparseError::NumericalBreakdown`] if `r₀ᴴ z₀ ≤ 0`, curvature `pᴴ A p ≤ 0`,
    ///   `rᴴ z ≤ 0`, or the residual norm becomes non-finite (typically indicating a
    ///   non-Hermitian or indefinite `A` or `M`).
    /// - [`LibreSparseError::DeviceError`] if GPU operations or scalar readbacks fail.
    ///
    /// # References
    ///
    /// - M. R. Hestenes & E. Stiefel (1952), *Methods of conjugate gradients for solving linear
    ///   systems*, J. Research Nat. Bur. Standards 49(6), 409–436.
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
    ///   Sections 6.7 and 9.2.
    pub fn solve<Op, P>(
        &mut self,
        client: &Client,
        op: &Op,
        precond: &P,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
        config: &IterativeConfig,
    ) -> Result<SolveReport>
    where
        Op: ComplexLinearOperator<F> + ?Sized,
        P: ComplexPreconditioner<F> + ?Sized,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
        config.validate()?;
        let n = check_dims(op, b, x, "ComplexPcgSolver::solve")?;
        if n == 0 {
            return Ok(make_report(true, 0, 0.0, 0.0, 0.0));
        }
        if self.r.len() != n {
            *self = Self::new(client, n);
        }

        let (b_norm, r0_norm) = compute_initial_residual(
            client,
            op,
            b,
            x,
            &mut self.r,
            &mut self.bb_sq,
            &mut self.rr_sq,
            &mut self.scratch,
        )?;
        let tol = config.atol.max(config.rtol * b_norm);
        if r0_norm <= tol || config.max_iters == 0 {
            return Ok(make_report(r0_norm <= tol, 0, r0_norm, r0_norm, b_norm));
        }

        precond.apply(client, &self.r, &mut self.z)?;
        self.p.copy_from(client, &self.z)?;
        zdot_into_with_scratch(
            client,
            &self.r,
            &self.z,
            true,
            &mut self.rho_re,
            &mut self.rho_im,
            &mut self.scratch.dot_scratch,
        )?;
        let rho0 = self.rho_re.to_host(client)?.to_f64().unwrap_or(0.0);
        if !rho0.is_finite() || rho0 <= 0.0 {
            return Err(LibreSparseError::NumericalBreakdown {
                iteration: 0,
                reason: format!("Complex PCG non-positive initial r^H z = {rho0:e}"),
            });
        }

        unsafe {
            zero_u32_flag_kernel::launch_unchecked(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                BufferArg::from_raw_parts(self.breakdown_flag.clone(), 1),
            );
        }

        let (cc_n, cd_n) = launch_config_1d(n);
        let mut r_norm = r0_norm;
        for iter in 1..=config.max_iters {
            op.apply(client, &self.p, &mut self.q)?;
            zdot_into_with_scratch(
                client,
                &self.p,
                &self.q,
                true,
                &mut self.pq_re,
                &mut self.pq_im,
                &mut self.scratch.dot_scratch,
            )?;

            unsafe {
                zpcg_update_x_r_kernel::launch_unchecked::<F>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    self.rho_re.as_array_arg(),
                    self.pq_re.as_array_arg(),
                    BufferArg::from_raw_parts(self.breakdown_flag.clone(), 1),
                    self.p.re.as_array_arg(),
                    self.p.im.as_array_arg(),
                    self.q.re.as_array_arg(),
                    self.q.im.as_array_arg(),
                    x.re.as_array_arg(),
                    x.im.as_array_arg(),
                    self.r.re.as_array_arg(),
                    self.r.im.as_array_arg(),
                    n as u32,
                );
            }

            let should_check = iter % config.check_interval == 0 || iter == config.max_iters;
            if should_check {
                znrm2_sq_into_with_scratch(
                    client,
                    &self.r,
                    &mut self.rr_sq,
                    &mut self.scratch.dot_scratch,
                );
                let reads = client
                    .read(vec![
                        self.rr_sq.handle().clone(),
                        self.breakdown_flag.clone(),
                    ])
                    .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
                let rr_val = F::from_bytes(&reads[0])
                    .first()
                    .and_then(|v| v.to_f64())
                    .unwrap_or(f64::NAN);
                let flag = *u32::from_bytes(&reads[1]).first().unwrap_or(&0);
                if !rr_val.is_finite() || rr_val < 0.0 {
                    return Err(LibreSparseError::NumericalBreakdown {
                        iteration: iter,
                        reason: "Complex PCG residual norm became non-finite".to_string(),
                    });
                }
                r_norm = rr_val.sqrt();
                if r_norm <= tol {
                    return Ok(make_report(true, iter, r_norm, r0_norm, b_norm));
                }
                if flag != 0 {
                    return Err(LibreSparseError::NumericalBreakdown {
                        iteration: iter,
                        reason: if flag == 1 {
                            "Complex PCG non-positive curvature p^H A p <= 0".to_string()
                        } else {
                            "Complex PCG non-positive r^H z <= 0".to_string()
                        },
                    });
                }
                if iter == config.max_iters {
                    break;
                }
            }

            precond.apply(client, &self.r, &mut self.z)?;
            zdot_into_with_scratch(
                client,
                &self.r,
                &self.z,
                true,
                &mut self.rho_new_re,
                &mut self.rho_new_im,
                &mut self.scratch.dot_scratch,
            )?;

            unsafe {
                zpcg_update_p_kernel::launch_unchecked::<F>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    self.rho_new_re.as_array_arg(),
                    self.rho_re.as_array_arg(),
                    BufferArg::from_raw_parts(self.breakdown_flag.clone(), 1),
                    self.z.re.as_array_arg(),
                    self.z.im.as_array_arg(),
                    self.p.re.as_array_arg(),
                    self.p.im.as_array_arg(),
                    n as u32,
                );
            }
            core::mem::swap(&mut self.rho_re, &mut self.rho_new_re);
        }

        Ok(make_report(
            false,
            config.max_iters,
            r_norm,
            r0_norm,
            b_norm,
        ))
    }
}

/// One-shot Complex Preconditioned Conjugate Gradient (`PCG`) solve for a Hermitian
/// positive-definite linear system `A x = b` (`A = Aᴴ ≻ 0`).
///
/// Convenience wrapper that allocates a temporary [`ComplexPcgSolver`] and invokes
/// [`ComplexPcgSolver::solve`]. For repeated solves of the same size, prefer reusing a
/// [`ComplexPcgSolver`] instance to avoid repeated device allocations.
///
/// # Parameters
///
/// - `client`: CubeCL compute client used to allocate buffers and launch kernels.
/// - `op`: linear operator representing the `n × n` Hermitian positive-definite matrix `A`.
/// - `precond`: Hermitian positive-definite preconditioner `M⁻¹` (`M = Mᴴ ≻ 0`).
/// - `b`: right-hand side complex vector of length `n`.
/// - `x`: in/out solution vector of length `n`; holds the initial guess on entry and the
///   approximate solution on return.
/// - `config`: iterative solver tolerances, iteration cap, and convergence-check interval.
///
/// # Returns
///
/// A [`SolveReport`] describing convergence, iteration count, and residual norms.
///
/// # Errors
///
/// Returns the same errors as [`ComplexPcgSolver::solve`]:
/// [`LibreSparseError::InvalidConfig`], [`LibreSparseError::DimensionMismatch`],
/// [`LibreSparseError::NumericalBreakdown`], or [`LibreSparseError::DeviceError`].
///
/// # References
///
/// - M. R. Hestenes & E. Stiefel (1952), *Methods of conjugate gradients for solving linear
///   systems*, J. Research Nat. Bur. Standards 49(6), 409–436.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
///   Sections 6.7 and 9.2.
pub fn zpcg_solve<F, Op, P>(
    client: &Client,
    op: &Op,
    precond: &P,
    b: &ComplexDeviceVec<F>,
    x: &mut ComplexDeviceVec<F>,
    config: &IterativeConfig,
) -> Result<SolveReport>
where
    F: Float + CubeElement + num_traits::Float,
    Op: ComplexLinearOperator<F> + ?Sized,
    P: ComplexPreconditioner<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "zpcg_solve")?;
    let mut solver = ComplexPcgSolver::new(client, op.nrows());
    solver.solve(client, op, precond, b, x, config)
}

// ============================================================================
// 2. Complex Restarted GMRES(m) (CGS2 via BLAS-2 zgemv, 1 sync / Arnoldi step)
// ============================================================================

/// Compute unitary complex Givens rotation `G = [[c, s], [-conj(s), c]]` (`c >= 0` real)
/// such that `G * [a; b] = [r; 0]`.
#[inline]
fn complex_givens(a: Complex<f64>, b: Complex<f64>) -> (f64, Complex<f64>, Complex<f64>) {
    let abs_b = b.norm();
    if abs_b == 0.0 {
        return (1.0, Complex::zero(), a);
    }
    let abs_a = a.norm();
    if abs_a == 0.0 {
        return (0.0, b.conj() / abs_b, Complex::from_real(abs_b));
    }
    let nu = abs_a.hypot(abs_b);
    let c = abs_a / nu;
    let sign_a = a / abs_a;
    let s = sign_a * (b.conj() / nu);
    let r = sign_a * nu;
    (c, s, r)
}

/// Workspace-reusable right-preconditioned Complex Restarted `GMRES(m)` solver for **general
/// non-Hermitian / nonsymmetric** complex linear systems (`A x = b`).
///
/// Use `ComplexGmresSolver` when `A` has no usable Hermitian or complex-symmetric structure
/// (e.g., frequency-domain advection-diffusion, non-reciprocal electromagnetic/optical
/// waveguides, coupled multiphysics) or when robust, monotonic residual minimization over
/// `K_m(A M⁻¹, r₀)` is preferred over short-recurrence solvers like [`ComplexBiCgStabSolver`]
/// or [`ComplexCocgSolver`]. Pairs naturally with [`ComplexIlu0Preconditioner`],
/// [`ComplexJacobiPreconditioner`], or [`ComplexIdentityPreconditioner`].
///
/// # Algorithm & GPU Execution
///
/// Maintains a contiguous column-major Arnoldi basis `V` (`n × (m + 1)`) on the GPU and uses
/// two-pass Classical Gram–Schmidt (`CGS2`) expressed as four coalesced BLAS-2 `zgemv` calls
/// with a single batched GPU→CPU readback per Arnoldi step. Because right preconditioning
/// (`A M⁻¹ u = b`, `x = M⁻¹ u`) is used, the minimized residual norm `‖b − A xₖ‖₂` equals the
/// true unpreconditioned residual norm without extra back-solves. Memory scales as `O(m n)`.
///
/// # References
///
/// - Y. Saad & M. H. Schultz (1986), *GMRES: A generalized minimal residual algorithm for
///   solving nonsymmetric linear systems*, SIAM J. Sci. Stat. Comput. 7(3), 856–869.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
///   Sections 6.5 and 9.3.
pub struct ComplexGmresSolver<F: Float> {
    n: usize,
    restart: usize,
    v: ComplexDenseMatrix<F>,
    vj: ComplexDeviceVec<F>,
    w: ComplexDeviceVec<F>,
    z: ComplexDeviceVec<F>,
    r: ComplexDeviceVec<F>,
    h_dev: ComplexDeviceVec<F>,
    dh_dev: ComplexDeviceVec<F>,
    bb_sq: DeviceScalar<F>,
    rr_sq: DeviceScalar<F>,
    scratch: ComplexDotScratch<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexGmresSolver<F> {
    /// Allocate GPU Arnoldi basis and working buffers for system dimension `n` and Krylov
    /// restart length `restart`.
    ///
    /// Values `restart == 0` are clamped to `1`. If [`solve`](Self::solve) is later called with
    /// a different `n` or larger `config.restart`, the workspace is automatically reallocated.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate device memory.
    /// - `n`: dimension of the linear system `A x = b`.
    /// - `restart`: Krylov subspace dimension `m` per restart cycle (allocates `m + 1` basis
    ///   vectors of length `n`).
    ///
    /// # Returns
    ///
    /// A reusable [`ComplexGmresSolver`] workspace.
    pub fn new(client: &Client, n: usize, restart: usize) -> Self {
        let m = restart.max(1);
        Self {
            n,
            restart: m,
            v: ComplexDenseMatrix::uninit(client, n.max(1), m + 1),
            vj: ComplexDeviceVec::uninit(client, n),
            w: ComplexDeviceVec::uninit(client, n),
            z: ComplexDeviceVec::uninit(client, n),
            r: ComplexDeviceVec::uninit(client, n),
            h_dev: ComplexDeviceVec::uninit(client, m + 1),
            dh_dev: ComplexDeviceVec::uninit(client, m + 1),
            bb_sq: DeviceScalar::uninit(client),
            rr_sq: DeviceScalar::uninit(client),
            scratch: ComplexDotScratch::new(client, n),
        }
    }

    /// Solve a general complex linear system `A x = b` with right preconditioning `M⁻¹`,
    /// updating the initial guess `x` in-place.
    ///
    /// # Algorithm
    ///
    /// 1. Computes initial residual `r₀ = b − A x₀` and threshold
    ///    `tol = max(config.atol, config.rtol · ‖b‖₂)`.
    /// 2. In each restart cycle of up to `m = max(config.restart, 1)` steps:
    ///    - Normalizes `v₀ = r / ‖r‖₂` and sets `g = ‖r‖₂ e₀`.
    ///    - Builds the Arnoldi decomposition `A M⁻¹ V_k = V_{k+1} H̄_k` via
    ///      `w = A (M⁻¹ v_j)` and two-pass BLAS-2 `CGS2` reorthogonalization against `V[:, 0..=j]`.
    ///    - Updates the QR factorization of `H̄_k` incrementally using unitary complex Givens
    ///      rotations and tracks the exact residual estimate `|g_{j+1}|`.
    ///    - On convergence, happy breakdown (`h_{j+1, j} == 0`), or end of cycle, solves the
    ///      upper-triangular Hessenberg system `R y = g`, applies `x ← x + M⁻¹ (V_k y)`, and
    ///      recomputes the true residual `r = b − A x`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU kernels.
    /// - `op`: linear operator representing the general square `n × n` complex matrix `A`.
    /// - `precond`: right preconditioner `M⁻¹` (e.g., [`ComplexIlu0Preconditioner`],
    ///   [`ComplexJacobiPreconditioner`], or [`ComplexIdentityPreconditioner`]).
    /// - `b`: right-hand side complex vector of length `n`.
    /// - `x`: in/out solution vector of length `n`; holds the initial guess on entry and the
    ///   approximate solution on return.
    /// - `config`: [`GmresConfig`] specifying `restart` (`m`), `rtol`, `atol`, and `max_iters`.
    ///
    /// # Returns
    ///
    /// A [`SolveReport`] reporting convergence status, total Arnoldi iterations performed,
    /// initial residual norm, final true residual norm, and relative residual `‖r‖₂ / ‖b‖₂`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != op.nrows()` or
    ///   `x.len() != op.nrows()`, or if `op` / `precond` report a dimension mismatch.
    /// - [`LibreSparseError::NumericalBreakdown`] if the rotated upper Hessenberg matrix has a
    ///   zero diagonal entry during back-substitution or the residual norm becomes non-finite.
    /// - [`LibreSparseError::DeviceError`] if underlying GPU operations fail.
    ///
    /// # References
    ///
    /// - Y. Saad & M. H. Schultz (1986), *GMRES: A generalized minimal residual algorithm for
    ///   solving nonsymmetric linear systems*, SIAM J. Sci. Stat. Comput. 7(3), 856–869.
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
    ///   Sections 6.5 and 9.3.
    pub fn solve<Op, P>(
        &mut self,
        client: &Client,
        op: &Op,
        precond: &P,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
        config: &GmresConfig,
    ) -> Result<SolveReport>
    where
        Op: ComplexLinearOperator<F> + ?Sized,
        P: ComplexPreconditioner<F> + ?Sized,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
        let n = check_dims(op, b, x, "ComplexGmresSolver::solve")?;
        if n == 0 {
            return Ok(make_report(true, 0, 0.0, 0.0, 0.0));
        }
        let m = config.restart.max(1);
        if self.n != n || self.restart < m {
            *self = Self::new(client, n, m);
        }

        let (b_norm, r0_norm) = compute_initial_residual(
            client,
            op,
            b,
            x,
            &mut self.r,
            &mut self.bb_sq,
            &mut self.rr_sq,
            &mut self.scratch,
        )?;
        let tol = config.atol.max(config.rtol * b_norm);
        if r0_norm <= tol || config.max_iters == 0 {
            return Ok(make_report(r0_norm <= tol, 0, r0_norm, r0_norm, b_norm));
        }

        let mut total_iters = 0usize;
        let mut r_norm = r0_norm;
        let mut h = vec![Complex::<f64>::zero(); (m + 1) * m];
        let mut cs = vec![0.0f64; m];
        let mut sn = vec![Complex::<f64>::zero(); m];
        let mut g = vec![Complex::<f64>::zero(); m + 1];

        let (cc_n, cd_n) = launch_config_1d(n);
        let c_one = Complex::<F>::one();
        let c_neg_one = Complex::<F>::from_real(-F::one());
        let c_zero = Complex::<F>::zero();
        let v_ld = self.v.ld();

        while total_iters < config.max_iters {
            // Start restart cycle: v[:, 0] = vj = r / ||r||_2 in 1 fused launch.
            let inv_r0 = f64_to_scalar::<F>(1.0 / r_norm);
            {
                let (v_re, v_im) = self.v.raw_bufs();
                unsafe {
                    zcopy_scale_vec_and_col_kernel::launch_unchecked::<F>(
                        client,
                        cc_n.clone(),
                        cd_n,
                        self.r.re.as_array_arg(),
                        self.r.im.as_array_arg(),
                        self.vj.re.as_array_arg(),
                        self.vj.im.as_array_arg(),
                        v_re.as_arg(),
                        v_im.as_arg(),
                        InputScalar::new(inv_r0, F::elem_type_native()),
                        0u32,
                        n as u32,
                    );
                }
            }
            h.fill(Complex::zero());
            g.fill(Complex::zero());
            g[0] = Complex::from_real(r_norm);

            let mut k_done = 0usize;
            for j in 0..m {
                if total_iters >= config.max_iters {
                    break;
                }
                total_iters += 1;
                k_done = j + 1;

                // Right-preconditioned Arnoldi step: w = A (M^{-1} v_j)
                precond.apply(client, &self.vj, &mut self.z)?;
                op.apply(client, &self.z, &mut self.w)?;

                // Two-pass Classical Gram-Schmidt (CGS2) via BLAS-2 zgemv:
                // 4 coalesced launches + 1 single GPU->CPU readback per Arnoldi step.
                {
                    let (v_re, v_im) = self.v.raw_bufs();
                    let (w_re, w_im) = self.w.raw_bufs();
                    let (h_re, h_im) = self.h_dev.raw_bufs();
                    let (dh_re, dh_im) = self.dh_dev.raw_bufs();

                    // Pass 1: h_dev = V[:, 0..=j]^H w; w -= V[:, 0..=j] * h_dev
                    zgemv_submatrix(
                        client,
                        ComplexOp::ConjTrans,
                        n,
                        k_done,
                        c_one,
                        v_re,
                        v_im,
                        0,
                        v_ld,
                        w_re,
                        w_im,
                        0,
                        c_zero,
                        h_re,
                        h_im,
                        0,
                    );
                    zgemv_submatrix(
                        client,
                        ComplexOp::NoTrans,
                        n,
                        k_done,
                        c_neg_one,
                        v_re,
                        v_im,
                        0,
                        v_ld,
                        h_re,
                        h_im,
                        0,
                        c_one,
                        w_re,
                        w_im,
                        0,
                    );

                    // Pass 2 (reorthogonalization): dh_dev = V[:, 0..=j]^H w; w -= V[:, 0..=j] * dh_dev
                    zgemv_submatrix(
                        client,
                        ComplexOp::ConjTrans,
                        n,
                        k_done,
                        c_one,
                        v_re,
                        v_im,
                        0,
                        v_ld,
                        w_re,
                        w_im,
                        0,
                        c_zero,
                        dh_re,
                        dh_im,
                        0,
                    );
                    zgemv_submatrix(
                        client,
                        ComplexOp::NoTrans,
                        n,
                        k_done,
                        c_neg_one,
                        v_re,
                        v_im,
                        0,
                        v_ld,
                        dh_re,
                        dh_im,
                        0,
                        c_one,
                        w_re,
                        w_im,
                        0,
                    );
                }

                znrm2_sq_into_with_scratch(
                    client,
                    &self.w,
                    &mut self.rr_sq,
                    &mut self.scratch.dot_scratch,
                );

                // Single batched GPU->CPU sync for h_dev, dh_dev, and ||w||^2.
                let reads = client
                    .read(vec![
                        self.h_dev.re.handle().clone(),
                        self.h_dev.im.handle().clone(),
                        self.dh_dev.re.handle().clone(),
                        self.dh_dev.im.handle().clone(),
                        self.rr_sq.handle().clone(),
                    ])
                    .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
                let h_re_host = F::from_bytes(&reads[0]);
                let h_im_host = F::from_bytes(&reads[1]);
                let dh_re_host = F::from_bytes(&reads[2]);
                let dh_im_host = F::from_bytes(&reads[3]);
                for i in 0..k_done {
                    let re = h_re_host[i].to_f64().unwrap_or(0.0)
                        + dh_re_host[i].to_f64().unwrap_or(0.0);
                    let im = h_im_host[i].to_f64().unwrap_or(0.0)
                        + dh_im_host[i].to_f64().unwrap_or(0.0);
                    h[i + j * (m + 1)] = Complex::new(re, im);
                }
                let w_sq = F::from_bytes(&reads[4])
                    .first()
                    .and_then(|v| v.to_f64())
                    .unwrap_or(0.0);
                let h_next = w_sq.max(0.0).sqrt();
                h[(j + 1) + j * (m + 1)] = Complex::from_real(h_next);

                if h_next > 0.0 {
                    let inv_h = f64_to_scalar::<F>(1.0 / h_next);
                    let (v_re, v_im) = self.v.raw_bufs();
                    unsafe {
                        zcopy_scale_vec_and_col_kernel::launch_unchecked::<F>(
                            client,
                            cc_n.clone(),
                            cd_n,
                            self.w.re.as_array_arg(),
                            self.w.im.as_array_arg(),
                            self.vj.re.as_array_arg(),
                            self.vj.im.as_array_arg(),
                            v_re.as_arg(),
                            v_im.as_arg(),
                            InputScalar::new(inv_h, F::elem_type_native()),
                            ((j + 1) * v_ld) as u32,
                            n as u32,
                        );
                    }
                }

                // Apply previous Givens rotations to column j of H.
                for i in 0..j {
                    let hi = h[i + j * (m + 1)];
                    let hi1 = h[(i + 1) + j * (m + 1)];
                    h[i + j * (m + 1)] = hi * cs[i] + sn[i] * hi1;
                    h[(i + 1) + j * (m + 1)] = -sn[i].conj() * hi + hi1 * cs[i];
                }

                // Compute new Givens rotation for (j, j+1).
                let (c, s, r_jj) = complex_givens(h[j + j * (m + 1)], h[(j + 1) + j * (m + 1)]);
                cs[j] = c;
                sn[j] = s;
                h[j + j * (m + 1)] = r_jj;
                h[(j + 1) + j * (m + 1)] = Complex::zero();

                let gj = g[j];
                g[j] = gj * c;
                g[j + 1] = -s.conj() * gj;

                r_norm = g[j + 1].norm();
                if r_norm <= tol || h_next == 0.0 {
                    break;
                }
            }

            // Back-substitute upper triangular H[0..k_done, 0..k_done] * y = g[0..k_done].
            let mut y = vec![Complex::<f64>::zero(); k_done];
            for i in (0..k_done).rev() {
                let mut sum = g[i];
                for col in (i + 1)..k_done {
                    sum -= h[i + col * (m + 1)] * y[col];
                }
                let diag = h[i + i * (m + 1)];
                if diag.norm() == 0.0 {
                    return Err(LibreSparseError::NumericalBreakdown {
                        iteration: total_iters,
                        reason: "Complex GMRES zero Hessenberg diagonal".to_string(),
                    });
                }
                y[i] = sum / diag;
            }

            // Form w = V[:, 0..k_done] * y in 1 zgemv launch, then dx = M^{-1} w, x += dx.
            let y_f: Vec<Complex<F>> = y.iter().map(|&v| Complex::from_c64(v)).collect();
            let y_dev = ComplexDeviceVec::from_slice(client, &y_f);
            {
                let (v_re, v_im) = self.v.raw_bufs();
                let (y_re, y_im) = y_dev.raw_bufs();
                let (w_re, w_im) = self.w.raw_bufs();
                zgemv_submatrix(
                    client,
                    ComplexOp::NoTrans,
                    n,
                    k_done,
                    c_one,
                    v_re,
                    v_im,
                    0,
                    v_ld,
                    y_re,
                    y_im,
                    0,
                    c_zero,
                    w_re,
                    w_im,
                    0,
                );
            }
            precond.apply(client, &self.w, &mut self.z)?;
            zaxpy(client, Complex::one(), &self.z, x)?;

            // Recompute true residual r = b - A x.
            op.apply(client, x, &mut self.r)?;
            zaxpby(
                client,
                Complex::one(),
                b,
                Complex::from_real(-F::one()),
                &mut self.r,
            )?;
            r_norm = znrm2_with_scratch(client, &self.r, &mut self.scratch)?
                .to_f64()
                .unwrap_or(f64::NAN);
            if !r_norm.is_finite() {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: total_iters,
                    reason: "Complex GMRES residual became non-finite".to_string(),
                });
            }
            if r_norm <= tol {
                return Ok(make_report(true, total_iters, r_norm, r0_norm, b_norm));
            }
        }

        Ok(make_report(false, total_iters, r_norm, r0_norm, b_norm))
    }
}

/// One-shot right-preconditioned Complex Restarted `GMRES(m)` solve for a general complex
/// linear system `A x = b`.
///
/// Convenience wrapper that allocates a temporary [`ComplexGmresSolver`] and calls
/// [`ComplexGmresSolver::solve`]. For repeated solves of the same dimension and restart length,
/// reuse a [`ComplexGmresSolver`] instance directly.
///
/// # Parameters
///
/// - `client`: CubeCL compute client used to allocate buffers and launch kernels.
/// - `op`: linear operator representing the general square `n × n` complex matrix `A`.
/// - `precond`: right preconditioner `M⁻¹` (e.g., [`ComplexIlu0Preconditioner`],
///   [`ComplexJacobiPreconditioner`], or [`ComplexIdentityPreconditioner`]).
/// - `b`: right-hand side complex vector of length `n`.
/// - `x`: in/out solution vector of length `n`; holds the initial guess on entry and the
///   approximate solution on return.
/// - `config`: [`GmresConfig`] specifying `restart` (`m`), `rtol`, `atol`, and `max_iters`.
///
/// # Returns
///
/// A [`SolveReport`] with convergence status, total Arnoldi iterations, and residual norms.
///
/// # Errors
///
/// Returns the same errors as [`ComplexGmresSolver::solve`]:
/// [`LibreSparseError::DimensionMismatch`], [`LibreSparseError::NumericalBreakdown`], or
/// [`LibreSparseError::DeviceError`].
///
/// # References
///
/// - Y. Saad & M. H. Schultz (1986), *GMRES: A generalized minimal residual algorithm for
///   solving nonsymmetric linear systems*, SIAM J. Sci. Stat. Comput. 7(3), 856–869.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
///   Sections 6.5 and 9.3.
pub fn zgmres_solve<F, Op, P>(
    client: &Client,
    op: &Op,
    precond: &P,
    b: &ComplexDeviceVec<F>,
    x: &mut ComplexDeviceVec<F>,
    config: &GmresConfig,
) -> Result<SolveReport>
where
    F: Float + CubeElement + num_traits::Float,
    Op: ComplexLinearOperator<F> + ?Sized,
    P: ComplexPreconditioner<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "zgmres_solve")?;
    let mut solver = ComplexGmresSolver::new(client, op.nrows(), config.restart);
    solver.solve(client, op, precond, b, x, config)
}

// ============================================================================
// 3. Complex BiCGSTAB (General Non-Hermitian Complex)
// ============================================================================

/// Workspace-reusable right-preconditioned Complex Bi-Conjugate Gradient Stabilized
/// (`BiCGSTAB`) solver for **general non-Hermitian / nonsymmetric** complex linear systems
/// (`A x = b`).
///
/// Use `ComplexBiCgStabSolver` when `A` is general non-Hermitian and memory is constrained
/// (`O(n)` storage with 8 working vectors, compared to `O(m n)` for [`ComplexGmresSolver`]),
/// or when avoiding `GMRES(m)` restart stagnation. Each iteration performs two operator
/// applications (`A`) and two preconditioner applications (`M⁻¹`) without requiring `Aᴴ`.
/// Pairs well with [`ComplexIlu0Preconditioner`], [`ComplexJacobiPreconditioner`], or
/// [`ComplexIdentityPreconditioner`].
///
/// # Algorithm & GPU Execution
///
/// Implements van der Vorst's right-preconditioned BiCGSTAB using the Hermitian inner product
/// `⟨u, v⟩ = uᴴ v` against the shadow residual `r̂ = r₀`. Vector updates
/// (`p = r + β (p − ω v)`, `s = r − α v`, and simultaneous `x += α p̂ + ω ŝ`, `r = s − ω t`)
/// are fused into single GPU kernels, and the stabilization inner products `‖t‖₂²` and `tᴴ s`
/// are fetched in a single batched GPU→CPU readback.
///
/// # References
///
/// - H. A. van der Vorst (1992), *Bi-CGSTAB: A fast and smoothly converging variant of Bi-CG
///   for the solution of nonsymmetric linear systems*, SIAM J. Sci. Stat. Comput. 13(2),
///   631–644.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
///   Section 7.4.2.
pub struct ComplexBiCgStabSolver<F: Float> {
    r: ComplexDeviceVec<F>,
    r_hat: ComplexDeviceVec<F>,
    p: ComplexDeviceVec<F>,
    p_hat: ComplexDeviceVec<F>,
    v: ComplexDeviceVec<F>,
    s: ComplexDeviceVec<F>,
    s_hat: ComplexDeviceVec<F>,
    t: ComplexDeviceVec<F>,
    scratch: ComplexDotScratch<F>,
    bb_sq: DeviceScalar<F>,
    rr_sq: DeviceScalar<F>,
    ts_re: DeviceScalar<F>,
    ts_im: DeviceScalar<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexBiCgStabSolver<F> {
    /// Allocate GPU working vectors, reduction scratch, and device scalars for a system of
    /// dimension `n`.
    ///
    /// If [`solve`](Self::solve) is later called with a different dimension, the workspace is
    /// automatically resized.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate device buffers.
    /// - `n`: dimension of the linear system `A x = b`.
    ///
    /// # Returns
    ///
    /// A reusable [`ComplexBiCgStabSolver`] workspace.
    pub fn new(client: &Client, n: usize) -> Self {
        Self {
            r: ComplexDeviceVec::uninit(client, n),
            r_hat: ComplexDeviceVec::uninit(client, n),
            p: ComplexDeviceVec::uninit(client, n),
            p_hat: ComplexDeviceVec::uninit(client, n),
            v: ComplexDeviceVec::uninit(client, n),
            s: ComplexDeviceVec::uninit(client, n),
            s_hat: ComplexDeviceVec::uninit(client, n),
            t: ComplexDeviceVec::uninit(client, n),
            scratch: ComplexDotScratch::new(client, n),
            bb_sq: DeviceScalar::uninit(client),
            rr_sq: DeviceScalar::uninit(client),
            ts_re: DeviceScalar::uninit(client),
            ts_im: DeviceScalar::uninit(client),
        }
    }

    /// Solve a general non-Hermitian complex linear system `A x = b` with right
    /// preconditioning `M⁻¹`, updating the initial guess `x` in-place.
    ///
    /// # Algorithm
    ///
    /// 1. Computes initial residual `r₀ = b − A x₀`, sets shadow residual `r̂ = r₀`, and
    ///    computes threshold `tol = max(config.atol, config.rtol · ‖b‖₂)`.
    /// 2. At each iteration `k`:
    ///    - Computes `ρ = r̂ᴴ r`, updates `p = r + β (p − ω v)` (or `p = r` on iteration 1),
    ///      applies `p̂ = M⁻¹ p`, `v = A p̂`, `α = ρ / (r̂ᴴ v)`, and `s = r − α v`.
    ///    - Checks early half-step convergence (`‖s‖₂ ≤ tol`); if satisfied, applies
    ///      `x ← x + α p̂` and returns immediately.
    ///    - Otherwise applies `ŝ = M⁻¹ s`, `t = A ŝ`, computes `ω = (tᴴ s) / ‖t‖₂²`,
    ///      performs the fused update `x ← x + α p̂ + ω ŝ` and `r ← s − ω t`, and tests
    ///      `‖r‖₂ ≤ tol`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU kernels.
    /// - `op`: linear operator representing the general square `n × n` complex matrix `A`.
    /// - `precond`: right preconditioner `M⁻¹` (e.g., [`ComplexIlu0Preconditioner`],
    ///   [`ComplexJacobiPreconditioner`], or [`ComplexIdentityPreconditioner`]).
    /// - `b`: right-hand side complex vector of length `n`.
    /// - `x`: in/out solution vector of length `n`; holds the initial guess on entry and the
    ///   approximate solution on return.
    /// - `config`: [`IterativeConfig`] specifying `rtol`, `atol`, and `max_iters`.
    ///
    /// # Returns
    ///
    /// A [`SolveReport`] with convergence status, iteration count, and residual norms.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `config.validate()` fails.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != op.nrows()` or
    ///   `x.len() != op.nrows()`, or if `op` / `precond` report a dimension mismatch.
    /// - [`LibreSparseError::NumericalBreakdown`] if `ρ = r̂ᴴ r == 0`, `r̂ᴴ v == 0`,
    ///   `‖t‖₂ == 0`, `ω == 0`, `β` becomes non-finite, or the residual norm becomes non-finite.
    /// - [`LibreSparseError::DeviceError`] if underlying GPU operations fail.
    ///
    /// # References
    ///
    /// - H. A. van der Vorst (1992), *Bi-CGSTAB: A fast and smoothly converging variant of Bi-CG
    ///   for the solution of nonsymmetric linear systems*, SIAM J. Sci. Stat. Comput. 13(2),
    ///   631–644.
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
    ///   Section 7.4.2.
    pub fn solve<Op, P>(
        &mut self,
        client: &Client,
        op: &Op,
        precond: &P,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
        config: &IterativeConfig,
    ) -> Result<SolveReport>
    where
        Op: ComplexLinearOperator<F> + ?Sized,
        P: ComplexPreconditioner<F> + ?Sized,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
        config.validate()?;
        let n = check_dims(op, b, x, "ComplexBiCgStabSolver::solve")?;
        if n == 0 {
            return Ok(make_report(true, 0, 0.0, 0.0, 0.0));
        }
        if self.r.len() != n {
            *self = Self::new(client, n);
        }

        let (b_norm, r0_norm) = compute_initial_residual(
            client,
            op,
            b,
            x,
            &mut self.r,
            &mut self.bb_sq,
            &mut self.rr_sq,
            &mut self.scratch,
        )?;
        let tol = config.atol.max(config.rtol * b_norm);
        if r0_norm <= tol || config.max_iters == 0 {
            return Ok(make_report(r0_norm <= tol, 0, r0_norm, r0_norm, b_norm));
        }

        self.r_hat.copy_from(client, &self.r)?;
        self.p.fill_zero(client);
        self.v.fill_zero(client);

        let (cc_n, cd_n) = launch_config_1d(n);
        let mut rho_prev = Complex::<f64>::one();
        let mut alpha = Complex::<f64>::one();
        let mut omega = Complex::<f64>::one();
        let mut r_norm = r0_norm;

        for iter in 1..=config.max_iters {
            let rho =
                zdot_with_scratch(client, &self.r_hat, &self.r, true, &mut self.scratch)?.to_c64();
            if !rho.is_finite() || rho.norm() == 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: "Complex BiCGSTAB rho = r_hat^H r vanished".to_string(),
                });
            }

            if iter == 1 {
                self.p.copy_from(client, &self.r)?;
            } else {
                let beta = (rho / rho_prev) * (alpha / omega);
                if !beta.is_finite() {
                    return Err(LibreSparseError::NumericalBreakdown {
                        iteration: iter,
                        reason: "Complex BiCGSTAB beta became non-finite".to_string(),
                    });
                }
                let beta_f = Complex::<F>::from_c64(beta);
                let omega_f = Complex::<F>::from_c64(omega);
                // Fused p = r + beta * (p - omega * v) in 1 launch.
                unsafe {
                    zbicgstab_update_p_kernel::launch_unchecked::<F>(
                        client,
                        cc_n.clone(),
                        cd_n,
                        self.r.re.as_array_arg(),
                        self.r.im.as_array_arg(),
                        self.v.re.as_array_arg(),
                        self.v.im.as_array_arg(),
                        self.p.re.as_array_arg(),
                        self.p.im.as_array_arg(),
                        InputScalar::new(beta_f.re, F::elem_type_native()),
                        InputScalar::new(beta_f.im, F::elem_type_native()),
                        InputScalar::new(omega_f.re, F::elem_type_native()),
                        InputScalar::new(omega_f.im, F::elem_type_native()),
                        n as u32,
                    );
                }
            }

            precond.apply(client, &self.p, &mut self.p_hat)?;
            op.apply(client, &self.p_hat, &mut self.v)?;
            let denom =
                zdot_with_scratch(client, &self.r_hat, &self.v, true, &mut self.scratch)?.to_c64();
            if !denom.is_finite() || denom.norm() == 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: "Complex BiCGSTAB r_hat^H v vanished".to_string(),
                });
            }
            alpha = rho / denom;
            let alpha_f = Complex::<F>::from_c64(alpha);

            // Fused s = r - alpha * v in 1 launch.
            unsafe {
                zbicgstab_form_s_kernel::launch_unchecked::<F>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    self.r.re.as_array_arg(),
                    self.r.im.as_array_arg(),
                    self.v.re.as_array_arg(),
                    self.v.im.as_array_arg(),
                    self.s.re.as_array_arg(),
                    self.s.im.as_array_arg(),
                    InputScalar::new(alpha_f.re, F::elem_type_native()),
                    InputScalar::new(alpha_f.im, F::elem_type_native()),
                    n as u32,
                );
            }
            let s_norm = znrm2_with_scratch(client, &self.s, &mut self.scratch)?
                .to_f64()
                .unwrap_or(f64::NAN);
            if s_norm <= tol {
                zaxpy(client, alpha_f, &self.p_hat, x)?;
                return Ok(make_report(true, iter, s_norm, r0_norm, b_norm));
            }

            precond.apply(client, &self.s, &mut self.s_hat)?;
            op.apply(client, &self.s_hat, &mut self.t)?;

            // Compute tt = ||t||^2 and ts = t^H s with 1 single batched GPU->CPU readback.
            znrm2_sq_into_with_scratch(
                client,
                &self.t,
                &mut self.rr_sq,
                &mut self.scratch.dot_scratch,
            );
            zdot_into_with_scratch(
                client,
                &self.t,
                &self.s,
                true,
                &mut self.ts_re,
                &mut self.ts_im,
                &mut self.scratch.dot_scratch,
            )?;
            let reads = client
                .read(vec![
                    self.rr_sq.handle().clone(),
                    self.ts_re.handle().clone(),
                    self.ts_im.handle().clone(),
                ])
                .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
            let tt = F::from_bytes(&reads[0])
                .first()
                .and_then(|v| v.to_f64())
                .unwrap_or(0.0);
            if !tt.is_finite() || tt == 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: "Complex BiCGSTAB ||t||_2 == 0".to_string(),
                });
            }
            let ts = Complex::new(
                F::from_bytes(&reads[1])
                    .first()
                    .and_then(|v| v.to_f64())
                    .unwrap_or(0.0),
                F::from_bytes(&reads[2])
                    .first()
                    .and_then(|v| v.to_f64())
                    .unwrap_or(0.0),
            );
            omega = ts / tt;
            let omega_f = Complex::<F>::from_c64(omega);

            // Fused x += alpha * p_hat + omega * s_hat AND r = s - omega * t in 1 launch.
            unsafe {
                zbicgstab_update_x_r_kernel::launch_unchecked::<F>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    self.p_hat.re.as_array_arg(),
                    self.p_hat.im.as_array_arg(),
                    self.s_hat.re.as_array_arg(),
                    self.s_hat.im.as_array_arg(),
                    self.s.re.as_array_arg(),
                    self.s.im.as_array_arg(),
                    self.t.re.as_array_arg(),
                    self.t.im.as_array_arg(),
                    x.re.as_array_arg(),
                    x.im.as_array_arg(),
                    self.r.re.as_array_arg(),
                    self.r.im.as_array_arg(),
                    InputScalar::new(alpha_f.re, F::elem_type_native()),
                    InputScalar::new(alpha_f.im, F::elem_type_native()),
                    InputScalar::new(omega_f.re, F::elem_type_native()),
                    InputScalar::new(omega_f.im, F::elem_type_native()),
                    n as u32,
                );
            }

            r_norm = znrm2_with_scratch(client, &self.r, &mut self.scratch)?
                .to_f64()
                .unwrap_or(f64::NAN);
            if !r_norm.is_finite() {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: "Complex BiCGSTAB residual became non-finite".to_string(),
                });
            }
            if r_norm <= tol {
                return Ok(make_report(true, iter, r_norm, r0_norm, b_norm));
            }
            if omega.norm() == 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: "Complex BiCGSTAB omega == 0".to_string(),
                });
            }
            rho_prev = rho;
        }

        Ok(make_report(
            false,
            config.max_iters,
            r_norm,
            r0_norm,
            b_norm,
        ))
    }
}

/// One-shot Complex BiCGSTAB solve for a general non-Hermitian complex linear system
/// `A x = b`.
///
/// Convenience wrapper that allocates a temporary [`ComplexBiCgStabSolver`] and invokes
/// [`ComplexBiCgStabSolver::solve`]. For repeated solves of the same dimension, reuse a
/// [`ComplexBiCgStabSolver`] instance directly.
///
/// # Parameters
///
/// - `client`: CubeCL compute client used to allocate buffers and launch kernels.
/// - `op`: linear operator representing the general square `n × n` complex matrix `A`.
/// - `precond`: right preconditioner `M⁻¹` (e.g., [`ComplexIlu0Preconditioner`],
///   [`ComplexJacobiPreconditioner`], or [`ComplexIdentityPreconditioner`]).
/// - `b`: right-hand side complex vector of length `n`.
/// - `x`: in/out solution vector of length `n`; holds the initial guess on entry and the
///   approximate solution on return.
/// - `config`: [`IterativeConfig`] specifying `rtol`, `atol`, and `max_iters`.
///
/// # Returns
///
/// A [`SolveReport`] with convergence status, iteration count, and residual norms.
///
/// # Errors
///
/// Returns the same errors as [`ComplexBiCgStabSolver::solve`]:
/// [`LibreSparseError::InvalidConfig`], [`LibreSparseError::DimensionMismatch`],
/// [`LibreSparseError::NumericalBreakdown`], or [`LibreSparseError::DeviceError`].
///
/// # References
///
/// - H. A. van der Vorst (1992), *Bi-CGSTAB: A fast and smoothly converging variant of Bi-CG
///   for the solution of nonsymmetric linear systems*, SIAM J. Sci. Stat. Comput. 13(2),
///   631–644.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
///   Section 7.4.2.
pub fn zbicgstab_solve<F, Op, P>(
    client: &Client,
    op: &Op,
    precond: &P,
    b: &ComplexDeviceVec<F>,
    x: &mut ComplexDeviceVec<F>,
    config: &IterativeConfig,
) -> Result<SolveReport>
where
    F: Float + CubeElement + num_traits::Float,
    Op: ComplexLinearOperator<F> + ?Sized,
    P: ComplexPreconditioner<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "zbicgstab_solve")?;
    let mut solver = ComplexBiCgStabSolver::new(client, op.nrows());
    solver.solve(client, op, precond, b, x, config)
}

// ============================================================================
// 4. Complex MINRES (Hermitian Indefinite: A = A^H, HPD Preconditioner M)
// ============================================================================

/// Workspace-reusable Complex Minimum Residual (`MINRES`) solver for **Hermitian indefinite**
/// linear systems (`A = Aᴴ`, real eigenvalues of either sign) with a **Hermitian
/// positive-definite** preconditioner (`M = Mᴴ ≻ 0`).
///
/// Use `ComplexMinresSolver` when `A` is Hermitian (`A = Aᴴ`) but indefinite — where
/// [`ComplexPcgSolver`] would fail due to non-positive curvature `pᴴ A p ≤ 0`. Typical
/// applications include shifted Hermitian Hamiltonians `(H − σ I) x = b` in quantum mechanics
/// and DFT shift-and-invert eigensolvers, Hermitian saddle-point systems, and lossless
/// Hermitian wave/acoustic equations.
///
/// Note: if `A` is **complex-symmetric** (`A = Aᵀ ≠ Aᴴ`, such as frequency-domain Helmholtz
/// with PML or lossy RF/Maxwell finite elements), `A` is NOT Hermitian; use
/// [`ComplexCsymSolver`] or [`ComplexCocgSolver`] instead.
///
/// # Algorithm & GPU Execution
///
/// Runs the preconditioned Hermitian Lanczos three-term recurrence (`A M⁻¹`-Krylov subspace)
/// which produces a strictly real symmetric tridiagonal matrix `T̄_k`, updates its QR
/// factorization incrementally with real Givens rotations, and updates the direction vector `w`
/// and iterate `x` in a fused GPU kernel in `O(n)` memory and 1 matrix-vector product per
/// iteration. Minimizes `‖rₖ‖_{M⁻¹}` monotonically.
///
/// # References
///
/// - C. C. Paige & M. A. Saunders (1975), *Solution of sparse indefinite systems of linear
///   equations*, SIAM J. Numer. Anal. 12(4), 617–629.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
///   Sections 6.6 and 9.2.
pub struct ComplexMinresSolver<F: Float> {
    v_prev: ComplexDeviceVec<F>,
    v_curr: ComplexDeviceVec<F>,
    v_next: ComplexDeviceVec<F>,
    z_curr: ComplexDeviceVec<F>,
    z_next: ComplexDeviceVec<F>,
    w_prev2: ComplexDeviceVec<F>,
    w_prev: ComplexDeviceVec<F>,
    w_curr: ComplexDeviceVec<F>,
    r_chk: ComplexDeviceVec<F>,
    scratch: ComplexDotScratch<F>,
    bb_sq: DeviceScalar<F>,
    rr_sq: DeviceScalar<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexMinresSolver<F> {
    /// Allocate GPU Lanczos and direction vectors for a system of dimension `n`.
    ///
    /// If [`solve`](Self::solve) is later called with a different dimension, the workspace is
    /// automatically reallocated.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate device buffers.
    /// - `n`: dimension of the linear system `A x = b`.
    ///
    /// # Returns
    ///
    /// A reusable [`ComplexMinresSolver`] workspace.
    pub fn new(client: &Client, n: usize) -> Self {
        Self {
            v_prev: ComplexDeviceVec::uninit(client, n),
            v_curr: ComplexDeviceVec::uninit(client, n),
            v_next: ComplexDeviceVec::uninit(client, n),
            z_curr: ComplexDeviceVec::uninit(client, n),
            z_next: ComplexDeviceVec::uninit(client, n),
            w_prev2: ComplexDeviceVec::uninit(client, n),
            w_prev: ComplexDeviceVec::uninit(client, n),
            w_curr: ComplexDeviceVec::uninit(client, n),
            r_chk: ComplexDeviceVec::uninit(client, n),
            scratch: ComplexDotScratch::new(client, n),
            bb_sq: DeviceScalar::uninit(client),
            rr_sq: DeviceScalar::uninit(client),
        }
    }

    /// Solve a Hermitian indefinite linear system `A x = b` (`A = Aᴴ`) with a Hermitian
    /// positive-definite preconditioner `M = Mᴴ ≻ 0`, updating the initial guess `x` in-place.
    ///
    /// # Algorithm
    ///
    /// 1. Computes initial residual `v₁ = b − A x₀`, `z₁ = M⁻¹ v₁`, and `β₁ = sqrt(Re(v₁ᴴ z₁))`
    ///    (failing if `v₁ᴴ z₁ ≤ 0`), normalizing both `v₁` and `z₁` by `1 / β₁`.
    /// 2. At each iteration `k`:
    ///    - Performs one Hermitian Lanczos step: `v_next = A z_curr − β_old v_prev`,
    ///      real diagonal `α = Re(z_currᴴ v_next)`, `v_next ← v_next − α v_curr`,
    ///      `z_next = M⁻¹ v_next`, `β_next = sqrt(max(0, Re(v_nextᴴ z_next)))`.
    ///    - Applies the previous two real Givens rotations and computes the new rotation
    ///      annihilating `β_next` in the tridiagonal column `[β_old, α, β_next]ᵀ`.
    ///    - Executes a fused GPU update of the three-term direction recurrence
    ///      `w_curr = (z_curr − δ₂ w_prev − ε w_prev2) / γ₂` and `x ← x + φ w_curr`.
    /// 3. Verifies the true residual `‖b − A x‖₂` whenever `|φ̄| ≤ tol`, `β_next == 0`, or
    ///    `iter % config.check_interval == 0`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU kernels.
    /// - `op`: linear operator representing the `n × n` Hermitian matrix `A = Aᴴ`.
    /// - `precond`: Hermitian positive-definite preconditioner `M⁻¹` (`M = Mᴴ ≻ 0`, e.g.,
    ///   [`ComplexIdentityPreconditioner`], [`ComplexIc0Preconditioner`] on an HPD
    ///   auxiliary operator, or [`ComplexJacobiPreconditioner`] with positive real diagonal).
    /// - `b`: right-hand side complex vector of length `n`.
    /// - `x`: in/out solution vector of length `n`; holds the initial guess on entry and the
    ///   approximate solution on return.
    /// - `config`: [`IterativeConfig`] specifying `rtol`, `atol`, `max_iters`, and
    ///   `check_interval`.
    ///
    /// # Returns
    ///
    /// A [`SolveReport`] containing convergence status, iteration count, initial residual norm,
    /// final verified true residual norm, and relative residual `‖r‖₂ / ‖b‖₂`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `config.validate()` fails.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != op.nrows()` or
    ///   `x.len() != op.nrows()`, or if `op` / `precond` report a dimension mismatch.
    /// - [`LibreSparseError::NumericalBreakdown`] if `r₀ᴴ M⁻¹ r₀ ≤ 0` (non-HPD preconditioner),
    ///   the projected tridiagonal system is singular (`γ₂ == 0`), or the residual norm becomes
    ///   non-finite.
    /// - [`LibreSparseError::DeviceError`] if underlying GPU operations fail.
    ///
    /// # References
    ///
    /// - C. C. Paige & M. A. Saunders (1975), *Solution of sparse indefinite systems of linear
    ///   equations*, SIAM J. Numer. Anal. 12(4), 617–629.
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
    ///   Sections 6.6 and 9.2.
    pub fn solve<Op, P>(
        &mut self,
        client: &Client,
        op: &Op,
        precond: &P,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
        config: &IterativeConfig,
    ) -> Result<SolveReport>
    where
        Op: ComplexLinearOperator<F> + ?Sized,
        P: ComplexPreconditioner<F> + ?Sized,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
        config.validate()?;
        let n = check_dims(op, b, x, "ComplexMinresSolver::solve")?;
        if n == 0 {
            return Ok(make_report(true, 0, 0.0, 0.0, 0.0));
        }
        if self.v_curr.len() != n {
            *self = Self::new(client, n);
        }

        let (b_norm, r0_norm) = compute_initial_residual(
            client,
            op,
            b,
            x,
            &mut self.v_curr,
            &mut self.bb_sq,
            &mut self.rr_sq,
            &mut self.scratch,
        )?;
        let tol = config.atol.max(config.rtol * b_norm);
        if r0_norm <= tol || config.max_iters == 0 {
            return Ok(make_report(r0_norm <= tol, 0, r0_norm, r0_norm, b_norm));
        }

        precond.apply(client, &self.v_curr, &mut self.z_curr)?;
        let beta1_sq =
            zdot_with_scratch(client, &self.v_curr, &self.z_curr, true, &mut self.scratch)?
                .re
                .to_f64()
                .unwrap_or(0.0);
        if !beta1_sq.is_finite() || beta1_sq <= 0.0 {
            return Err(LibreSparseError::NumericalBreakdown {
                iteration: 0,
                reason: format!(
                    "Complex MINRES non-positive preconditioner r^H M^-1 r = {beta1_sq:e}"
                ),
            });
        }
        let beta1 = beta1_sq.sqrt();
        let inv_beta = f64_to_scalar::<F>(1.0 / beta1);
        zdscal(client, inv_beta, &mut self.v_curr);
        zdscal(client, inv_beta, &mut self.z_curr);

        self.v_prev.fill_zero(client);
        self.w_prev2.fill_zero(client);
        self.w_prev.fill_zero(client);

        let (cc_n, cd_n) = launch_config_1d(n);
        let mut c_old = 1.0f64;
        let mut s_old = 0.0f64;
        let mut c_curr = 1.0f64;
        let mut s_curr = 0.0f64;
        let mut phi_bar = beta1;
        let mut beta_old = 0.0f64;
        let mut true_r_norm = r0_norm;

        for iter in 1..=config.max_iters {
            // Complex Lanczos step: v_next = A z_curr - beta_old * v_prev
            op.apply(client, &self.z_curr, &mut self.v_next)?;
            if iter > 1 {
                zaxpy(
                    client,
                    Complex::from_real(f64_to_scalar::<F>(-beta_old)),
                    &self.v_prev,
                    &mut self.v_next,
                )?;
            }
            let alpha =
                zdot_with_scratch(client, &self.z_curr, &self.v_next, true, &mut self.scratch)?
                    .re
                    .to_f64()
                    .unwrap_or(0.0);
            zaxpy(
                client,
                Complex::from_real(f64_to_scalar::<F>(-alpha)),
                &self.v_curr,
                &mut self.v_next,
            )?;

            precond.apply(client, &self.v_next, &mut self.z_next)?;
            let beta_next_sq =
                zdot_with_scratch(client, &self.v_next, &self.z_next, true, &mut self.scratch)?
                    .re
                    .to_f64()
                    .unwrap_or(0.0);
            let beta_next = if beta_next_sq > 0.0 {
                beta_next_sq.sqrt()
            } else {
                0.0
            };

            // Apply previous two real Givens rotations to column [beta_old, alpha, beta_next].
            let eps = s_old * beta_old;
            let delta1 = c_old * beta_old;
            let delta2 = c_curr * delta1 + s_curr * alpha;
            let gamma1 = -s_curr * delta1 + c_curr * alpha;

            // Compute new real Givens rotation for (gamma1, beta_next).
            let gamma2 = gamma1.hypot(beta_next);
            if gamma2 == 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: "Complex MINRES singular tridiagonal system (gamma2 == 0)".to_string(),
                });
            }
            let c_new = gamma1 / gamma2;
            let s_new = beta_next / gamma2;
            let phi = c_new * phi_bar;
            phi_bar *= -s_new;

            // Fused w_curr = (z_curr - delta2 * w_prev - eps * w_prev2) / gamma2 AND x += phi * w_curr.
            let d2_s = if iter > 1 {
                f64_to_scalar::<F>(delta2)
            } else {
                F::zero()
            };
            let eps_s = if iter > 2 {
                f64_to_scalar::<F>(eps)
            } else {
                F::zero()
            };
            unsafe {
                zminres_update_w_x_kernel::launch_unchecked::<F>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    self.z_curr.re.as_array_arg(),
                    self.z_curr.im.as_array_arg(),
                    self.w_prev.re.as_array_arg(),
                    self.w_prev.im.as_array_arg(),
                    self.w_prev2.re.as_array_arg(),
                    self.w_prev2.im.as_array_arg(),
                    self.w_curr.re.as_array_arg(),
                    self.w_curr.im.as_array_arg(),
                    x.re.as_array_arg(),
                    x.im.as_array_arg(),
                    InputScalar::new(d2_s, F::elem_type_native()),
                    InputScalar::new(eps_s, F::elem_type_native()),
                    InputScalar::new(f64_to_scalar::<F>(1.0 / gamma2), F::elem_type_native()),
                    InputScalar::new(f64_to_scalar::<F>(phi), F::elem_type_native()),
                    n as u32,
                );
            }

            if phi_bar.abs() <= tol || beta_next == 0.0 || iter % config.check_interval == 0 {
                op.apply(client, x, &mut self.r_chk)?;
                zaxpby(
                    client,
                    Complex::one(),
                    b,
                    Complex::from_real(-F::one()),
                    &mut self.r_chk,
                )?;
                true_r_norm = znrm2_with_scratch(client, &self.r_chk, &mut self.scratch)?
                    .to_f64()
                    .unwrap_or(f64::NAN);
                if !true_r_norm.is_finite() {
                    return Err(LibreSparseError::NumericalBreakdown {
                        iteration: iter,
                        reason: "Complex MINRES residual became non-finite".to_string(),
                    });
                }
                if true_r_norm <= tol {
                    return Ok(make_report(true, iter, true_r_norm, r0_norm, b_norm));
                }
            }

            if beta_next == 0.0 {
                break;
            }

            // Advance Lanczos & direction vectors.
            let inv_bn = f64_to_scalar::<F>(1.0 / beta_next);
            zdscal(client, inv_bn, &mut self.v_next);
            zdscal(client, inv_bn, &mut self.z_next);

            core::mem::swap(&mut self.v_prev, &mut self.v_curr);
            core::mem::swap(&mut self.v_curr, &mut self.v_next);
            core::mem::swap(&mut self.z_curr, &mut self.z_next);
            core::mem::swap(&mut self.w_prev2, &mut self.w_prev);
            core::mem::swap(&mut self.w_prev, &mut self.w_curr);

            c_old = c_curr;
            s_old = s_curr;
            c_curr = c_new;
            s_curr = s_new;
            beta_old = beta_next;
        }

        Ok(make_report(
            false,
            config.max_iters,
            true_r_norm,
            r0_norm,
            b_norm,
        ))
    }
}

/// One-shot Complex `MINRES` solve for a Hermitian indefinite linear system `A x = b`
/// (`A = Aᴴ`) with a Hermitian positive-definite preconditioner `M = Mᴴ ≻ 0`.
///
/// Convenience wrapper that allocates a temporary [`ComplexMinresSolver`] and calls
/// [`ComplexMinresSolver::solve`]. For repeated solves of the same dimension, reuse a
/// [`ComplexMinresSolver`] instance directly.
///
/// # Parameters
///
/// - `client`: CubeCL compute client used to allocate buffers and launch kernels.
/// - `op`: linear operator representing the `n × n` Hermitian matrix `A = Aᴴ`.
/// - `precond`: Hermitian positive-definite preconditioner `M⁻¹` (`M = Mᴴ ≻ 0`).
/// - `b`: right-hand side complex vector of length `n`.
/// - `x`: in/out solution vector of length `n`; holds the initial guess on entry and the
///   approximate solution on return.
/// - `config`: [`IterativeConfig`] specifying `rtol`, `atol`, `max_iters`, and
///   `check_interval`.
///
/// # Returns
///
/// A [`SolveReport`] with convergence status, iteration count, and residual norms.
///
/// # Errors
///
/// Returns the same errors as [`ComplexMinresSolver::solve`]:
/// [`LibreSparseError::InvalidConfig`], [`LibreSparseError::DimensionMismatch`],
/// [`LibreSparseError::NumericalBreakdown`], or [`LibreSparseError::DeviceError`].
///
/// # References
///
/// - C. C. Paige & M. A. Saunders (1975), *Solution of sparse indefinite systems of linear
///   equations*, SIAM J. Numer. Anal. 12(4), 617–629.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM,
///   Sections 6.6 and 9.2.
pub fn zminres_solve<F, Op, P>(
    client: &Client,
    op: &Op,
    precond: &P,
    b: &ComplexDeviceVec<F>,
    x: &mut ComplexDeviceVec<F>,
    config: &IterativeConfig,
) -> Result<SolveReport>
where
    F: Float + CubeElement + num_traits::Float,
    Op: ComplexLinearOperator<F> + ?Sized,
    P: ComplexPreconditioner<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "zminres_solve")?;
    let mut solver = ComplexMinresSolver::new(client, op.nrows());
    solver.solve(client, op, precond, b, x, config)
}

// ============================================================================
// 5. Complex-Symmetric COCG (A = A^T != A^H, zero-sync device-resident loop)
// ============================================================================

/// Workspace-reusable GPU-resident Conjugate Orthogonal Conjugate Gradient (`COCG`) solver for
/// **complex-symmetric** linear systems (`A = Aᵀ ≠ Aᴴ`) with a complex-symmetric
/// preconditioner (`M = Mᵀ`).
///
/// Complex-symmetric (non-Hermitian) systems arise ubiquitously in frequency-domain
/// computational electromagnetics (Maxwell's curl-curl equations), Helmholtz wave propagation
/// with absorbing boundary conditions or perfectly matched layers (PML), RF/microwave finite
/// elements, eddy-current modeling, and damped harmonic structural mechanics. In these
/// systems `A` is symmetric without conjugation (`A = Aᵀ`), so Hermitian solvers
/// ([`ComplexPcgSolver`], [`ComplexMinresSolver`]) do **not** apply.
///
/// Compared to general nonsymmetric solvers ([`ComplexGmresSolver`], [`ComplexBiCgStabSolver`]),
/// `COCG` exploits `A = Aᵀ` to achieve a short three-term recurrence requiring only **1**
/// matrix-vector product per iteration and `O(n)` storage. Pair only with a complex-symmetric
/// preconditioner (`M = Mᵀ`) such as [`ComplexIdentityPreconditioner`] or
/// [`ComplexJacobiPreconditioner`]. If quasi-orthogonal breakdown (`pᵀ A p = 0`) occurs on
/// strongly indefinite complex-symmetric systems, prefer [`ComplexCsymSolver`] or
/// [`ComplexGmresSolver`].
///
/// # Algorithm & GPU Execution
///
/// Implements the Petrov–Galerkin COCG method of van der Vorst & Melissen (1990) using the
/// **unconjugated** bilinear form `⟨u, v⟩_T = uᵀ v` (`zdotu`), complex step lengths
/// `α = (rᵀ z) / (pᵀ q)` and `β = (r_newᵀ z_new) / (rᵀ z)` computed via Smith-safe complex
/// division on the device, and fused zero-sync GPU kernels between `config.check_interval`
/// residual checks.
///
/// # References
///
/// - H. A. van der Vorst & J. B. M. Melissen (1990), *A Petrov-Galerkin type method for
///   solving Ax = b, where A is symmetric complex*, IEEE Trans. Magnetics 26(2), 706–708.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.
pub struct ComplexCocgSolver<F: Float> {
    r: ComplexDeviceVec<F>,
    z: ComplexDeviceVec<F>,
    p: ComplexDeviceVec<F>,
    q: ComplexDeviceVec<F>,
    scratch: ComplexDotScratch<F>,
    rho_re: DeviceScalar<F>,
    rho_im: DeviceScalar<F>,
    rho_new_re: DeviceScalar<F>,
    rho_new_im: DeviceScalar<F>,
    pq_re: DeviceScalar<F>,
    pq_im: DeviceScalar<F>,
    bb_sq: DeviceScalar<F>,
    rr_sq: DeviceScalar<F>,
    breakdown_flag: Handle,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexCocgSolver<F> {
    /// Pre-allocate GPU working vectors, reduction scratch, and device scalars for a
    /// complex-symmetric system of dimension `n`.
    ///
    /// If [`solve`](Self::solve) is later called with a different dimension, the workspace is
    /// automatically reallocated.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate device buffers.
    /// - `n`: dimension of the linear system `A x = b`.
    ///
    /// # Returns
    ///
    /// A reusable [`ComplexCocgSolver`] workspace.
    pub fn new(client: &Client, n: usize) -> Self {
        Self {
            r: ComplexDeviceVec::uninit(client, n),
            z: ComplexDeviceVec::uninit(client, n),
            p: ComplexDeviceVec::uninit(client, n),
            q: ComplexDeviceVec::uninit(client, n),
            scratch: ComplexDotScratch::new(client, n),
            rho_re: DeviceScalar::uninit(client),
            rho_im: DeviceScalar::uninit(client),
            rho_new_re: DeviceScalar::uninit(client),
            rho_new_im: DeviceScalar::uninit(client),
            pq_re: DeviceScalar::uninit(client),
            pq_im: DeviceScalar::uninit(client),
            bb_sq: DeviceScalar::uninit(client),
            rr_sq: DeviceScalar::uninit(client),
            breakdown_flag: client.create_from_slice(u32::as_bytes(&[0u32])),
        }
    }

    /// Solve a complex-symmetric linear system `A x = b` (`A = Aᵀ ≠ Aᴴ`) with a
    /// complex-symmetric preconditioner `M = Mᵀ`, updating the initial guess `x` in-place.
    ///
    /// # Algorithm
    ///
    /// 1. Computes initial residual `r₀ = b − A x₀`, `z₀ = M⁻¹ r₀`, `p₀ = z₀`, and initial
    ///    unconjugated bilinear form `ρ₀ = r₀ᵀ z₀` (failing if `ρ₀ == 0`).
    /// 2. At each iteration `k`, evaluates `q = A p` and `pᵀ q` (unconjugated), runs fused
    ///    device-resident updates `α = ρ / (pᵀ q)`, `x ← x + α p`, `r ← r − α q`, applies
    ///    `z = M⁻¹ r`, computes `ρ_new = rᵀ z`, `β = ρ_new / ρ`, and updates `p ← z + β p`.
    /// 3. Every `config.check_interval` iterations (and at `max_iters`), fetches `‖r‖₂²` and
    ///    the device breakdown flag in one readback to test `‖r‖₂ ≤ max(atol, rtol · ‖b‖₂)` or
    ///    report quasi-orthogonal breakdown (`pᵀ A p == 0` or `rᵀ z == 0`).
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU kernels.
    /// - `op`: linear operator representing the `n × n` complex-symmetric matrix `A = Aᵀ`.
    /// - `precond`: complex-symmetric preconditioner `M⁻¹` (`M = Mᵀ`, e.g.,
    ///   [`ComplexIdentityPreconditioner`] or [`ComplexJacobiPreconditioner`]).
    /// - `b`: right-hand side complex vector of length `n`.
    /// - `x`: in/out solution vector of length `n`; holds the initial guess on entry and the
    ///   approximate solution on return.
    /// - `config`: [`IterativeConfig`] specifying `rtol`, `atol`, `max_iters`, and
    ///   `check_interval`.
    ///
    /// # Returns
    ///
    /// A [`SolveReport`] with convergence status, iteration count, and residual norms.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `config.validate()` fails.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != op.nrows()` or
    ///   `x.len() != op.nrows()`, or if `op` / `precond` report a dimension mismatch.
    /// - [`LibreSparseError::NumericalBreakdown`] if `r₀ᵀ z₀ == 0`, quasi-orthogonal
    ///   breakdown `pᵀ A p == 0` or `rᵀ z == 0` occurs, or the residual norm becomes non-finite.
    /// - [`LibreSparseError::DeviceError`] if underlying GPU operations fail.
    ///
    /// # References
    ///
    /// - H. A. van der Vorst & J. B. M. Melissen (1990), *A Petrov-Galerkin type method for
    ///   solving Ax = b, where A is symmetric complex*, IEEE Trans. Magnetics 26(2), 706–708.
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.
    pub fn solve<Op, P>(
        &mut self,
        client: &Client,
        op: &Op,
        precond: &P,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
        config: &IterativeConfig,
    ) -> Result<SolveReport>
    where
        Op: ComplexLinearOperator<F> + ?Sized,
        P: ComplexPreconditioner<F> + ?Sized,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
        config.validate()?;
        let n = check_dims(op, b, x, "ComplexCocgSolver::solve")?;
        if n == 0 {
            return Ok(make_report(true, 0, 0.0, 0.0, 0.0));
        }
        if self.r.len() != n {
            *self = Self::new(client, n);
        }

        let (b_norm, r0_norm) = compute_initial_residual(
            client,
            op,
            b,
            x,
            &mut self.r,
            &mut self.bb_sq,
            &mut self.rr_sq,
            &mut self.scratch,
        )?;
        let tol = config.atol.max(config.rtol * b_norm);
        if r0_norm <= tol || config.max_iters == 0 {
            return Ok(make_report(r0_norm <= tol, 0, r0_norm, r0_norm, b_norm));
        }

        precond.apply(client, &self.r, &mut self.z)?;
        self.p.copy_from(client, &self.z)?;
        zdot_into_with_scratch(
            client,
            &self.r,
            &self.z,
            false,
            &mut self.rho_re,
            &mut self.rho_im,
            &mut self.scratch.dot_scratch,
        )?;
        let reads0 = client
            .read(vec![
                self.rho_re.handle().clone(),
                self.rho_im.handle().clone(),
            ])
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let rho0 = Complex::new(
            F::from_bytes(&reads0[0])
                .first()
                .and_then(|v| v.to_f64())
                .unwrap_or(0.0),
            F::from_bytes(&reads0[1])
                .first()
                .and_then(|v| v.to_f64())
                .unwrap_or(0.0),
        );
        if !rho0.is_finite() || rho0.norm() == 0.0 {
            return Err(LibreSparseError::NumericalBreakdown {
                iteration: 0,
                reason: "COCG initial bilinear form r^T z vanished".to_string(),
            });
        }

        unsafe {
            zero_u32_flag_kernel::launch_unchecked(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                BufferArg::from_raw_parts(self.breakdown_flag.clone(), 1),
            );
        }

        let (cc_n, cd_n) = launch_config_1d(n);
        let mut r_norm = r0_norm;
        for iter in 1..=config.max_iters {
            op.apply(client, &self.p, &mut self.q)?;
            zdot_into_with_scratch(
                client,
                &self.p,
                &self.q,
                false,
                &mut self.pq_re,
                &mut self.pq_im,
                &mut self.scratch.dot_scratch,
            )?;

            unsafe {
                zcocg_update_x_r_kernel::launch_unchecked::<F>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    self.rho_re.as_array_arg(),
                    self.rho_im.as_array_arg(),
                    self.pq_re.as_array_arg(),
                    self.pq_im.as_array_arg(),
                    BufferArg::from_raw_parts(self.breakdown_flag.clone(), 1),
                    self.p.re.as_array_arg(),
                    self.p.im.as_array_arg(),
                    self.q.re.as_array_arg(),
                    self.q.im.as_array_arg(),
                    x.re.as_array_arg(),
                    x.im.as_array_arg(),
                    self.r.re.as_array_arg(),
                    self.r.im.as_array_arg(),
                    n as u32,
                );
            }

            let should_check = iter % config.check_interval == 0 || iter == config.max_iters;
            if should_check {
                znrm2_sq_into_with_scratch(
                    client,
                    &self.r,
                    &mut self.rr_sq,
                    &mut self.scratch.dot_scratch,
                );
                let reads = client
                    .read(vec![
                        self.rr_sq.handle().clone(),
                        self.breakdown_flag.clone(),
                    ])
                    .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
                let rr_val = F::from_bytes(&reads[0])
                    .first()
                    .and_then(|v| v.to_f64())
                    .unwrap_or(f64::NAN);
                let flag = *u32::from_bytes(&reads[1]).first().unwrap_or(&0);
                if !rr_val.is_finite() || rr_val < 0.0 {
                    return Err(LibreSparseError::NumericalBreakdown {
                        iteration: iter,
                        reason: "COCG residual norm became non-finite".to_string(),
                    });
                }
                r_norm = rr_val.sqrt();
                if r_norm <= tol {
                    return Ok(make_report(true, iter, r_norm, r0_norm, b_norm));
                }
                if flag != 0 {
                    return Err(LibreSparseError::NumericalBreakdown {
                        iteration: iter,
                        reason: if flag == 1 {
                            "COCG quasi-orthogonal breakdown (p^T A p == 0)".to_string()
                        } else {
                            "COCG bilinear form r^T z vanished".to_string()
                        },
                    });
                }
                if iter == config.max_iters {
                    break;
                }
            }

            precond.apply(client, &self.r, &mut self.z)?;
            zdot_into_with_scratch(
                client,
                &self.r,
                &self.z,
                false,
                &mut self.rho_new_re,
                &mut self.rho_new_im,
                &mut self.scratch.dot_scratch,
            )?;

            unsafe {
                zcocg_update_p_kernel::launch_unchecked::<F>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    self.rho_new_re.as_array_arg(),
                    self.rho_new_im.as_array_arg(),
                    self.rho_re.as_array_arg(),
                    self.rho_im.as_array_arg(),
                    BufferArg::from_raw_parts(self.breakdown_flag.clone(), 1),
                    self.z.re.as_array_arg(),
                    self.z.im.as_array_arg(),
                    self.p.re.as_array_arg(),
                    self.p.im.as_array_arg(),
                    n as u32,
                );
            }
            core::mem::swap(&mut self.rho_re, &mut self.rho_new_re);
            core::mem::swap(&mut self.rho_im, &mut self.rho_new_im);
        }

        Ok(make_report(
            false,
            config.max_iters,
            r_norm,
            r0_norm,
            b_norm,
        ))
    }
}

/// One-shot Conjugate Orthogonal Conjugate Gradient (`COCG`) solve for a complex-symmetric
/// linear system `A x = b` (`A = Aᵀ ≠ Aᴴ`).
///
/// Convenience wrapper that allocates a temporary [`ComplexCocgSolver`] and invokes
/// [`ComplexCocgSolver::solve`]. For repeated solves of the same dimension, reuse a
/// [`ComplexCocgSolver`] instance directly.
///
/// # Parameters
///
/// - `client`: CubeCL compute client used to allocate buffers and launch kernels.
/// - `op`: linear operator representing the `n × n` complex-symmetric matrix `A = Aᵀ`.
/// - `precond`: complex-symmetric preconditioner `M⁻¹` (`M = Mᵀ`, e.g.,
///   [`ComplexIdentityPreconditioner`] or [`ComplexJacobiPreconditioner`]).
/// - `b`: right-hand side complex vector of length `n`.
/// - `x`: in/out solution vector of length `n`; holds the initial guess on entry and the
///   approximate solution on return.
/// - `config`: [`IterativeConfig`] specifying `rtol`, `atol`, `max_iters`, and
///   `check_interval`.
///
/// # Returns
///
/// A [`SolveReport`] with convergence status, iteration count, and residual norms.
///
/// # Errors
///
/// Returns the same errors as [`ComplexCocgSolver::solve`]:
/// [`LibreSparseError::InvalidConfig`], [`LibreSparseError::DimensionMismatch`],
/// [`LibreSparseError::NumericalBreakdown`], or [`LibreSparseError::DeviceError`].
///
/// # References
///
/// - H. A. van der Vorst & J. B. M. Melissen (1990), *A Petrov-Galerkin type method for
///   solving Ax = b, where A is symmetric complex*, IEEE Trans. Magnetics 26(2), 706–708.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.
pub fn zcocg_solve<F, Op, P>(
    client: &Client,
    op: &Op,
    precond: &P,
    b: &ComplexDeviceVec<F>,
    x: &mut ComplexDeviceVec<F>,
    config: &IterativeConfig,
) -> Result<SolveReport>
where
    F: Float + CubeElement + num_traits::Float,
    Op: ComplexLinearOperator<F> + ?Sized,
    P: ComplexPreconditioner<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "zcocg_solve")?;
    let mut solver = ComplexCocgSolver::new(client, op.nrows());
    solver.solve(client, op, precond, b, x, config)
}

// ============================================================================
// 6. Complex-Symmetric MINRES: CSYM (Bunse-Gerstner & Stöver 1999)
// ============================================================================

/// Workspace-reusable Complex-Symmetric Minimum Residual (`CSYM`) solver for indefinite
/// **complex-symmetric** linear systems (`A = Aᵀ ≠ Aᴴ`).
///
/// Like [`ComplexCocgSolver`], `CSYM` targets complex-symmetric (non-Hermitian) matrices from
/// frequency-domain Maxwell equations, Helmholtz / PML acoustics and photonics, RF/microwave
/// finite elements, and damped structural dynamics. Unlike `COCG`, `CSYM` uses a **unitary**
/// (Hermitian-orthonormal) tridiagonalization basis `Q_k` rather than unconjugated
/// quasi-orthogonality, which eliminates quasi-orthogonal breakdown (`pᵀ A p = 0`) and
/// guarantees **monotonically non-increasing Euclidean residual norm** `‖b − A xₖ‖₂` in `O(n)`
/// memory and only **1** matrix-vector product per iteration.
///
/// Note: `CSYM` is an unpreconditioned short-recurrence minimum-residual method for `A = Aᵀ`.
/// If heavy preconditioning (e.g., [`ComplexIlu0Preconditioner`]) is needed, use
/// [`ComplexGmresSolver`] or [`ComplexBiCgStabSolver`].
///
/// # Algorithm & GPU Execution
///
/// Implements the Takagi/conjugate-orthogonal Lanczos reduction
/// `A conj(Q_k) = Q_{k+1} T̄_k` of Bunse-Gerstner & Stöver (1999), where `Q_k` has unitary
/// columns (`Q_kᴴ Q_k = I`), diagonal entries `α_k = q_kᴴ A conj(q_k)` are complex, and
/// subdiagonal entries `β_k = ‖v_k‖₂` are real and non-negative. The complex tridiagonal
/// least-squares problem is solved incrementally via unitary complex Givens QR rotations,
/// with a fused GPU kernel updating the three-term direction recurrence `d_curr` and solution
/// `x ← x + φ d_curr`.
///
/// # References
///
/// - A. Bunse-Gerstner & R. Stöver (1999), *On a conjugate gradient-type method for solving
///   complex symmetric linear systems*, Linear Algebra Appl. 287(1–3), 105–123.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.
pub struct ComplexCsymSolver<F: Float> {
    q_prev: ComplexDeviceVec<F>,
    q_curr: ComplexDeviceVec<F>,
    q_conj: ComplexDeviceVec<F>,
    v: ComplexDeviceVec<F>,
    d_prev2: ComplexDeviceVec<F>,
    d_prev: ComplexDeviceVec<F>,
    d_curr: ComplexDeviceVec<F>,
    r_chk: ComplexDeviceVec<F>,
    scratch: ComplexDotScratch<F>,
    bb_sq: DeviceScalar<F>,
    rr_sq: DeviceScalar<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexCsymSolver<F> {
    /// Allocate GPU Lanczos basis and direction vectors for a complex-symmetric system of
    /// dimension `n`.
    ///
    /// If [`solve`](Self::solve) is later called with a different dimension, the workspace is
    /// automatically reallocated.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate device buffers.
    /// - `n`: dimension of the linear system `A x = b`.
    ///
    /// # Returns
    ///
    /// A reusable [`ComplexCsymSolver`] workspace.
    pub fn new(client: &Client, n: usize) -> Self {
        Self {
            q_prev: ComplexDeviceVec::uninit(client, n),
            q_curr: ComplexDeviceVec::uninit(client, n),
            q_conj: ComplexDeviceVec::uninit(client, n),
            v: ComplexDeviceVec::uninit(client, n),
            d_prev2: ComplexDeviceVec::uninit(client, n),
            d_prev: ComplexDeviceVec::uninit(client, n),
            d_curr: ComplexDeviceVec::uninit(client, n),
            r_chk: ComplexDeviceVec::uninit(client, n),
            scratch: ComplexDotScratch::new(client, n),
            bb_sq: DeviceScalar::uninit(client),
            rr_sq: DeviceScalar::uninit(client),
        }
    }

    /// Solve a complex-symmetric linear system `A x = b` (`A = Aᵀ ≠ Aᴴ`), updating the initial
    /// guess `x` in-place.
    ///
    /// # Algorithm
    ///
    /// 1. Computes initial residual `r₀ = b − A x₀`, sets `q₁ = r₀ / ‖r₀‖₂` and
    ///    `φ̄ = ‖r₀‖₂`, and computes threshold `tol = max(config.atol, config.rtol · ‖b‖₂)`.
    /// 2. At each iteration `k`:
    ///    - Forms `q̄ = conj(q_curr)`, `v = A q̄ − β_k q_prev`, complex diagonal
    ///      `α_k = q_currᴴ v`, `v ← v − α_k q_curr`, and real `β_{k+1} = ‖v‖₂`.
    ///    - Applies the previous two unitary complex Givens rotations and computes the new
    ///      complex Givens rotation annihilating `β_{k+1}`.
    ///    - Runs a fused GPU kernel to update
    ///      `d_curr = (conj(q_curr) − δ₂ d_prev − ε d_prev2) / γ₂` and `x ← x + φ d_curr`.
    /// 3. Verifies the true residual `‖b − A x‖₂` whenever `|φ̄| ≤ tol`, `β_{k+1} == 0`, or
    ///    `iter % config.check_interval == 0`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU kernels.
    /// - `op`: linear operator representing the `n × n` complex-symmetric matrix `A = Aᵀ`.
    /// - `b`: right-hand side complex vector of length `n`.
    /// - `x`: in/out solution vector of length `n`; holds the initial guess on entry and the
    ///   approximate solution on return.
    /// - `config`: [`IterativeConfig`] specifying `rtol`, `atol`, `max_iters`, and
    ///   `check_interval`.
    ///
    /// # Returns
    ///
    /// A [`SolveReport`] with convergence status, iteration count, initial residual norm,
    /// final verified true residual norm, and relative residual `‖r‖₂ / ‖b‖₂`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `config.validate()` fails.
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != op.nrows()` or
    ///   `x.len() != op.nrows()`, or if `op` reports a dimension mismatch.
    /// - [`LibreSparseError::NumericalBreakdown`] if the projected complex tridiagonal system
    ///   is singular (`|γ₂| == 0`) or the residual norm becomes non-finite.
    /// - [`LibreSparseError::DeviceError`] if underlying GPU operations fail.
    ///
    /// # References
    ///
    /// - A. Bunse-Gerstner & R. Stöver (1999), *On a conjugate gradient-type method for solving
    ///   complex symmetric linear systems*, Linear Algebra Appl. 287(1–3), 105–123.
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.
    pub fn solve<Op>(
        &mut self,
        client: &Client,
        op: &Op,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
        config: &IterativeConfig,
    ) -> Result<SolveReport>
    where
        Op: ComplexLinearOperator<F> + ?Sized,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
        config.validate()?;
        let n = check_dims(op, b, x, "ComplexCsymSolver::solve")?;
        if n == 0 {
            return Ok(make_report(true, 0, 0.0, 0.0, 0.0));
        }
        if self.q_curr.len() != n {
            *self = Self::new(client, n);
        }

        let (b_norm, r0_norm) = compute_initial_residual(
            client,
            op,
            b,
            x,
            &mut self.q_curr,
            &mut self.bb_sq,
            &mut self.rr_sq,
            &mut self.scratch,
        )?;
        let tol = config.atol.max(config.rtol * b_norm);
        if r0_norm <= tol || config.max_iters == 0 {
            return Ok(make_report(r0_norm <= tol, 0, r0_norm, r0_norm, b_norm));
        }

        zdscal(client, f64_to_scalar::<F>(1.0 / r0_norm), &mut self.q_curr);
        self.q_prev.fill_zero(client);
        self.d_prev2.fill_zero(client);
        self.d_prev.fill_zero(client);

        let (cc_n, cd_n) = launch_config_1d(n);
        let mut c_old = 1.0f64;
        let mut s_old = Complex::<f64>::zero();
        let mut c_curr = 1.0f64;
        let mut s_curr = Complex::<f64>::zero();
        let mut phi_bar = Complex::<f64>::from_real(r0_norm);
        let mut beta_k = 0.0f64;
        let mut true_r_norm = r0_norm;

        for iter in 1..=config.max_iters {
            // q_conj = conj(q_curr)
            self.q_conj.copy_from(client, &self.q_curr)?;
            zconj(client, &mut self.q_conj);

            // v = A * conj(q_curr) - beta_k * q_prev
            op.apply(client, &self.q_conj, &mut self.v)?;
            if iter > 1 {
                zaxpy(
                    client,
                    Complex::from_real(f64_to_scalar::<F>(-beta_k)),
                    &self.q_prev,
                    &mut self.v,
                )?;
            }

            // alpha_k = q_curr^H * v (complex!)
            let alpha_k =
                zdot_with_scratch(client, &self.q_curr, &self.v, true, &mut self.scratch)?.to_c64();
            zaxpy(
                client,
                Complex::from_c64(-alpha_k),
                &self.q_curr,
                &mut self.v,
            )?;
            let beta_next = znrm2_with_scratch(client, &self.v, &mut self.scratch)?
                .to_f64()
                .unwrap_or(0.0);

            // Apply previous two complex Givens rotations to column [0, beta_k, alpha_k, beta_next]:
            let eps = s_old * beta_k;
            let delta1 = Complex::from_real(c_old * beta_k);
            let delta2 = delta1 * c_curr + s_curr * alpha_k;
            let gamma1 = -s_curr.conj() * delta1 + alpha_k * c_curr;

            // Compute new complex Givens rotation for (gamma1, beta_next).
            let (c_new, s_new, gamma2) = complex_givens(gamma1, Complex::from_real(beta_next));
            if gamma2.norm() == 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: "CSYM singular tridiagonal system (gamma2 == 0)".to_string(),
                });
            }
            let phi = phi_bar * c_new;
            phi_bar = -s_new.conj() * phi_bar;

            // Fused d_curr = (conj(q_curr) - delta2 * d_prev - eps * d_prev2) / gamma2 AND x += phi * d_curr.
            let d2_f = if iter > 1 {
                Complex::<F>::from_c64(delta2)
            } else {
                Complex::zero()
            };
            let eps_f = if iter > 2 {
                Complex::<F>::from_c64(eps)
            } else {
                Complex::zero()
            };
            let ig_f = Complex::<F>::from_c64(gamma2.inv());
            let phi_f = Complex::<F>::from_c64(phi);
            unsafe {
                zcsym_update_d_x_kernel::launch_unchecked::<F>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    self.q_conj.re.as_array_arg(),
                    self.q_conj.im.as_array_arg(),
                    self.d_prev.re.as_array_arg(),
                    self.d_prev.im.as_array_arg(),
                    self.d_prev2.re.as_array_arg(),
                    self.d_prev2.im.as_array_arg(),
                    self.d_curr.re.as_array_arg(),
                    self.d_curr.im.as_array_arg(),
                    x.re.as_array_arg(),
                    x.im.as_array_arg(),
                    InputScalar::new(d2_f.re, F::elem_type_native()),
                    InputScalar::new(d2_f.im, F::elem_type_native()),
                    InputScalar::new(eps_f.re, F::elem_type_native()),
                    InputScalar::new(eps_f.im, F::elem_type_native()),
                    InputScalar::new(ig_f.re, F::elem_type_native()),
                    InputScalar::new(ig_f.im, F::elem_type_native()),
                    InputScalar::new(phi_f.re, F::elem_type_native()),
                    InputScalar::new(phi_f.im, F::elem_type_native()),
                    n as u32,
                );
            }

            let est_norm = phi_bar.norm();
            if est_norm <= tol || beta_next == 0.0 || iter % config.check_interval == 0 {
                op.apply(client, x, &mut self.r_chk)?;
                zaxpby(
                    client,
                    Complex::one(),
                    b,
                    Complex::from_real(-F::one()),
                    &mut self.r_chk,
                )?;
                true_r_norm = znrm2_with_scratch(client, &self.r_chk, &mut self.scratch)?
                    .to_f64()
                    .unwrap_or(f64::NAN);
                if !true_r_norm.is_finite() {
                    return Err(LibreSparseError::NumericalBreakdown {
                        iteration: iter,
                        reason: "CSYM residual norm became non-finite".to_string(),
                    });
                }
                if true_r_norm <= tol {
                    return Ok(make_report(true, iter, true_r_norm, r0_norm, b_norm));
                }
            }

            if beta_next == 0.0 {
                break;
            }

            zdscal(client, f64_to_scalar::<F>(1.0 / beta_next), &mut self.v);
            core::mem::swap(&mut self.q_prev, &mut self.q_curr);
            core::mem::swap(&mut self.q_curr, &mut self.v);
            core::mem::swap(&mut self.d_prev2, &mut self.d_prev);
            core::mem::swap(&mut self.d_prev, &mut self.d_curr);

            c_old = c_curr;
            s_old = s_curr;
            c_curr = c_new;
            s_curr = s_new;
            beta_k = beta_next;
        }

        Ok(make_report(
            false,
            config.max_iters,
            true_r_norm,
            r0_norm,
            b_norm,
        ))
    }
}

/// One-shot Complex-Symmetric Minimum Residual (`CSYM`) solve for a complex-symmetric linear
/// system `A x = b` (`A = Aᵀ ≠ Aᴴ`).
///
/// Convenience wrapper that allocates a temporary [`ComplexCsymSolver`] and calls
/// [`ComplexCsymSolver::solve`]. For repeated solves of the same dimension, reuse a
/// [`ComplexCsymSolver`] instance directly.
///
/// # Parameters
///
/// - `client`: CubeCL compute client used to allocate buffers and launch kernels.
/// - `op`: linear operator representing the `n × n` complex-symmetric matrix `A = Aᵀ`.
/// - `b`: right-hand side complex vector of length `n`.
/// - `x`: in/out solution vector of length `n`; holds the initial guess on entry and the
///   approximate solution on return.
/// - `config`: [`IterativeConfig`] specifying `rtol`, `atol`, `max_iters`, and
///   `check_interval`.
///
/// # Returns
///
/// A [`SolveReport`] with convergence status, iteration count, and residual norms.
///
/// # Errors
///
/// Returns the same errors as [`ComplexCsymSolver::solve`]:
/// [`LibreSparseError::InvalidConfig`], [`LibreSparseError::DimensionMismatch`],
/// [`LibreSparseError::NumericalBreakdown`], or [`LibreSparseError::DeviceError`].
///
/// # References
///
/// - A. Bunse-Gerstner & R. Stöver (1999), *On a conjugate gradient-type method for solving
///   complex symmetric linear systems*, Linear Algebra Appl. 287(1–3), 105–123.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM.
pub fn zcsym_solve<F, Op>(
    client: &Client,
    op: &Op,
    b: &ComplexDeviceVec<F>,
    x: &mut ComplexDeviceVec<F>,
    config: &IterativeConfig,
) -> Result<SolveReport>
where
    F: Float + CubeElement + num_traits::Float,
    Op: ComplexLinearOperator<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "zcsym_solve")?;
    let mut solver = ComplexCsymSolver::new(client, op.nrows());
    solver.solve(client, op, b, x, config)
}
