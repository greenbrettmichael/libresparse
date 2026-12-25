//! GPU-native iterative smoothers, parallel graph multi-coloring, and spectral radius estimation.
//!
//! Designed for both standalone lightweight Krylov preconditioning (implementing [`Preconditioner`])
//! and multi-level Algebraic Multigrid ([`AmgPreconditioner`](crate::AmgPreconditioner)) smoothing
//! with zero floating-point atomics and full portability across CUDA, Vulkan SPIR-V, and
//! WebGPU/WGSL:
//!
//! - [`L1JacobiSmoother`]: Unconditionally convergent ℓ₁-Jacobi smoother / preconditioner
//!   (`D_{ℓ₁, i} = ∑_j |A[i, j]|`, Baker et al. 2011; pure SpMV-only, zero spectral estimation
//!   or triangular solve bottlenecks).
//! - [`ChebyshevSmoother`]: Symmetric 1st-kind polynomial Chebyshev smoother / preconditioner
//!   (Adams et al. 2003; Saad 2003; pure SpMV + fused 3-term recurrence, strictly SPD on SPD
//!   matrices when `upper_safety * λ̂_max ≥ λ_max(D⁻¹ A)`).
//! - [`MulticolorGsSmoother`]: Parallel multicolored Gauss–Seidel / SOR / symmetric SSOR smoother
//!   built on deterministic GPU Jones–Plassmann + First-Fit graph coloring ([`gpu_graph_coloring`],
//!   Jones & Plassmann 1993).
//! - [`estimate_spectral_radius`]: Deterministic GPU symmetric Lanczos + Gershgorin-bracketed
//!   Sturm-sequence bisection estimating `λ_max(D⁻¹ A)` for Chebyshev polynomial bounds and SA-AMG
//!   prolongator damping.
//!
//! # References
//! - M. Adams, M. Brezina, J. Hu, and R. Tuminaro, *Parallel Multigrid Smoothing: Polynomial
//!   versus Gauss–Seidel*, J. Comput. Phys., 188(2):593–610, 2003.
//! - A. H. Baker, R. D. Falgout, T. V. Kolev, and U. M. Yang, *Multigrid Smoothers for Ultrascale
//!   Computing*, SIAM J. Sci. Comput., 33(5):2864–2887, 2011.
//! - M. T. Jones and P. E. Plassmann, *A Parallel Graph Coloring Heuristic*, SIAM J. Sci. Comput.,
//!   14(3):654–669, 1993.
//! - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.

use core::marker::PhantomData;
use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::{axpy, dot, nrm2, scal};
use crate::error::{LibreSparseError, Result};
use crate::spgemm::csr_geam;
use crate::spmm::csr_transpose;
use crate::spmv::csr_spmv;
use crate::traits::Preconditioner;
use crate::types::{CsrMatrix, DeviceVec, launch_config_1d};

// ============================================================================
// Smoother Trait
// ============================================================================

/// Sweep ordering direction for iterative smoothers implementing [`Smoother`].
///
/// Essential for non-symmetric smoothers such as [`MulticolorGsSmoother`] (Gauss–Seidel / SOR):
/// pairing [`SweepDirection::Forward`] pre-smoothing with [`SweepDirection::Backward`]
/// post-smoothing inside [`AmgPreconditioner`](crate::AmgPreconditioner) yields a symmetric
/// V/W-cycle preconditioner suitable for [`pcg_solve`](crate::pcg_solve), while
/// [`SweepDirection::Symmetric`] applies a full SSOR sweep. Symmetric polynomial/diagonal
/// smoothers ([`ChebyshevSmoother`], [`L1JacobiSmoother`]) ignore the direction argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweepDirection {
    /// Forward sweep traversing independent color classes `0..K` in ascending order.
    Forward,
    /// Backward sweep traversing independent color classes `(0..K).rev()` in descending order.
    Backward,
    /// Symmetric sweep applying a forward sweep immediately followed by a backward sweep (SSOR).
    Symmetric,
}

/// Trait for GPU-native iterative smoothers usable standalone or inside
/// [`AmgPreconditioner`](crate::AmgPreconditioner).
///
/// Unlike [`Preconditioner::apply`] (which always maps residual `r ↦ z ≈ A⁻¹ r` from a zero
/// initial guess), [`Smoother::smooth`] updates an existing iterate `x` in place toward solving
/// `A x = b`, supporting both zero-initial pre-smoothing and non-zero-initial post-smoothing.
pub trait Smoother<F: Float> {
    /// Perform `sweeps` smoothing iterations on the linear system `A x = b`, updating `x` in place.
    ///
    /// When `zero_initial` is `true`, `x` is treated as identically zero on entry so smoothers can
    /// skip the initial `A x` SpMV (or zero-initialize `x` directly) without reading prior values.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to launch GPU smoothing kernels.
    /// - `a`: Square system matrix `A` in CSR format (matching the smoother's analyzed dimension).
    /// - `b`: Right-hand-side vector of length `n`.
    /// - `x`: Initial guess on entry (ignored when `zero_initial == true`), updated in place with
    ///   the smoothed iterate on return.
    /// - `sweeps`: Number of smoothing sweeps to execute (`0` is a no-op).
    /// - `zero_initial`: If `true`, treat `x` as zero on entry to avoid an unnecessary initial SpMV.
    /// - `direction`: Sweep direction ([`SweepDirection::Forward`], [`SweepDirection::Backward`],
    ///   or [`SweepDirection::Symmetric`]); used by directional smoothers such as
    ///   [`MulticolorGsSmoother`].
    ///
    /// # Returns
    /// `Ok(())` once `sweeps` iterations have been applied to `x`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a`, `b`, or `x` dimensions do not match the
    ///   smoother's dimension `n`.
    #[allow(clippy::too_many_arguments)]
    fn smooth(
        &self,
        client: &Client,
        a: &CsrMatrix<F>,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        sweeps: usize,
        zero_initial: bool,
        direction: SweepDirection,
    ) -> Result<()>;
}

// ============================================================================
// GPU Kernels: Diagonal / L1-Diagonal / Chebyshev / Lanczos / Coloring / MC-GS
// ============================================================================

#[cube(launch_unchecked)]
fn extract_l1_inv_diag_kernel<F: Float>(
    row_ptr: &[i32],
    values: &[F],
    inv_l1: &mut [F],
    nrows_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    while row < nrows {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let mut sum = zero;
        let mut idx = start;
        while idx < end {
            sum += F::abs(values[idx]);
            idx += 1;
        }
        if sum > zero {
            inv_l1[row] = one / sum;
        } else {
            inv_l1[row] = zero;
        }
        row += stride;
    }
}

#[cube(launch_unchecked)]
fn extract_safe_inv_diag_kernel<F: Float>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    inv_diag: &mut [F],
    zero_flag: &mut [u32],
    nrows_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    while row < nrows {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let target = row as i32;
        let mut diag = zero;
        let mut idx = start;
        while idx < end {
            if col_ind[idx] == target {
                diag += values[idx];
            }
            idx += 1;
        }
        if diag == zero {
            zero_flag[0] = 1u32;
            inv_diag[row] = zero;
        } else {
            inv_diag[row] = one / diag;
        }
        row += stride;
    }
}

#[cube(launch_unchecked)]
fn sqrt_abs_vec_kernel<F: Float>(src: &[F], dst: &mut [F], n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        dst[i] = F::sqrt(F::abs(src[i]));
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn init_deterministic_vec_kernel<F: Float>(out: &mut [F], n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        // Deterministic Murmur3-style integer hash mapped to [-1, 1] without zero bias.
        let mut h = (i as u32) ^ 0x9e37_79b9u32;
        h ^= h >> 16u32;
        h *= 0x85eb_ca6bu32;
        h ^= h >> 13u32;
        h *= 0xc2b2_ae35u32;
        h ^= h >> 16u32;
        let frac = ((h & 0x00FF_FFFFu32) as f32) * (1.0f32 / 8_388_608.0f32) - 1.0f32;
        out[i] = F::cast_from(frac);
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn vec_mul_kernel<F: Float>(a: &[F], b: &[F], out: &mut [F], n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        out[i] = a[i] * b[i];
        i += stride;
    }
}

#[cube(launch_unchecked)]
pub(crate) fn zero_vec_in_place_kernel<F: Float>(x: &mut [F], n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let zero = F::new(0.0_f32);
    while i < n {
        x[i] = zero;
        i += stride;
    }
}

pub(crate) fn zero_vec_in_place<F: Float + CubeElement>(client: &Client, x: &mut DeviceVec<F>) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        zero_vec_in_place_kernel::launch_unchecked::<F>(client, cc, cd, x.as_array_arg(), n as u32);
    }
}

#[inline]
pub(crate) fn f64_to_f<F: num_traits::Float>(v: f64) -> F {
    F::from(v).unwrap()
}

#[cube(launch_unchecked)]
fn scaled_hadamard_kernel<F: Float + CubeElement>(
    inv_d: &[F],
    b: &[F],
    x: &mut [F],
    scale: InputScalar,
    n_u32: u32,
) {
    let scale = scale.get::<F>();
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        x[i] = scale * inv_d[i] * b[i];
        i += stride;
    }
}

/// Fused Jacobi update: `x[i] += scale * inv_d[i] * (b[i] - ax[i])`.
#[cube(launch_unchecked)]
fn jacobi_update_kernel<F: Float + CubeElement>(
    b: &[F],
    ax: &[F],
    inv_d: &[F],
    x: &mut [F],
    scale: InputScalar,
    n_u32: u32,
) {
    let scale = scale.get::<F>();
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        x[i] += scale * inv_d[i] * (b[i] - ax[i]);
        i += stride;
    }
}

/// Fused Chebyshev step 0 (zero initial guess): `d[i] = c2 * inv_d[i] * b[i]; x[i] = d[i]`.
#[cube(launch_unchecked)]
fn chebyshev_step0_zero_kernel<F: Float + CubeElement>(
    b: &[F],
    inv_d: &[F],
    d: &mut [F],
    x: &mut [F],
    c2: InputScalar,
    n_u32: u32,
) {
    let c2 = c2.get::<F>();
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        let di = c2 * inv_d[i] * b[i];
        d[i] = di;
        x[i] = di;
        i += stride;
    }
}

/// Fused Chebyshev step 0 (non-zero initial guess):
/// `d[i] = c2 * inv_d[i] * (b[i] - ax[i]); x[i] += d[i]`.
#[cube(launch_unchecked)]
fn chebyshev_step0_kernel<F: Float + CubeElement>(
    b: &[F],
    ax: &[F],
    inv_d: &[F],
    d: &mut [F],
    x: &mut [F],
    c2: InputScalar,
    n_u32: u32,
) {
    let c2 = c2.get::<F>();
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        let di = c2 * inv_d[i] * (b[i] - ax[i]);
        d[i] = di;
        x[i] += di;
        i += stride;
    }
}

/// Fused Chebyshev step `k >= 1`:
/// `d[i] = c1 * d[i] + c2 * inv_d[i] * (b[i] - ax[i]); x[i] += d[i]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn chebyshev_step_k_kernel<F: Float + CubeElement>(
    b: &[F],
    ax: &[F],
    inv_d: &[F],
    d: &mut [F],
    x: &mut [F],
    c1: InputScalar,
    c2: InputScalar,
    n_u32: u32,
) {
    let c1 = c1.get::<F>();
    let c2 = c2.get::<F>();
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        let di = c1 * d[i] + c2 * inv_d[i] * (b[i] - ax[i]);
        d[i] = di;
        x[i] += di;
        i += stride;
    }
}

/// Deterministic GPU Jones–Plassmann + First-Fit graph multi-coloring step (zero float atomics,
/// double-buffered `colors_in` -> `colors_out` for strictly race-free execution).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn jp_first_fit_color_kernel(
    row_ptr: &[i32],
    col_ind: &[i32],
    colors_in: &[u32],
    colors_out: &mut [u32],
    remaining: &mut [Atomic<u32>],
    n_u32: u32,
    fallback_color: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;

    while row < n {
        let cur = colors_in[row];
        if cur != 0u32 {
            colors_out[row] = cur;
        } else {
            // Deterministic Murmur3 hash priority for row.
            let mut h_i = (row as u32) ^ 0x9e37_79b9u32;
            h_i ^= h_i >> 16u32;
            h_i *= 0x85eb_ca6bu32;
            h_i ^= h_i >> 13u32;
            h_i *= 0xc2b2_ae35u32;
            h_i ^= h_i >> 16u32;

            let start = row_ptr[row] as usize;
            let end = row_ptr[row + 1] as usize;

            let mut is_local_max = true;
            let mut mask_lo = 0u32;
            let mut mask_hi = 0u32;

            let mut p = start;
            while p < end {
                let col = col_ind[p] as usize;
                if col != row {
                    let c_nb = colors_in[col];
                    if c_nb == 0u32 {
                        let mut h_j = (col as u32) ^ 0x9e37_79b9u32;
                        h_j ^= h_j >> 16u32;
                        h_j *= 0x85eb_ca6bu32;
                        h_j ^= h_j >> 13u32;
                        h_j *= 0xc2b2_ae35u32;
                        h_j ^= h_j >> 16u32;
                        if h_j > h_i || (h_j == h_i && col > row) {
                            is_local_max = false;
                        }
                    } else if c_nb <= 32u32 {
                        mask_lo |= 1u32 << (c_nb - 1u32);
                    } else if c_nb <= 64u32 {
                        mask_hi |= 1u32 << (c_nb - 33u32);
                    }
                }
                p += 1;
            }

            if is_local_max {
                // First-fit: pick smallest unused color in 1..=64, else unique fallback_color.
                let mut chosen = fallback_color;
                if mask_lo != 0xFFFF_FFFFu32 {
                    let mut bit = 0u32;
                    let mut found = false;
                    while bit < 32u32 && !found {
                        if (mask_lo & (1u32 << bit)) == 0u32 {
                            chosen = bit + 1u32;
                            found = true;
                        }
                        bit += 1u32;
                    }
                } else if mask_hi != 0xFFFF_FFFFu32 {
                    let mut bit = 0u32;
                    let mut found = false;
                    while bit < 32u32 && !found {
                        if (mask_hi & (1u32 << bit)) == 0u32 {
                            chosen = bit + 33u32;
                            found = true;
                        }
                        bit += 1u32;
                    }
                }
                colors_out[row] = chosen;
            } else {
                colors_out[row] = 0u32;
                remaining[0].fetch_add(1u32);
            }
        }
        row += stride;
    }
}

/// Check if CSR matrix has a symmetric sparsity pattern (`A[i,j] != 0 => A[j,i] != 0`).
#[cube(launch_unchecked)]
fn check_pattern_symmetric_kernel(
    row_ptr: &[i32],
    col_ind: &[i32],
    nonsym_flag: &mut [u32],
    n_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;

    while row < n {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let target = row as i32;
        let mut p = start;
        while p < end {
            let col = col_ind[p] as usize;
            if col != row {
                let cs = row_ptr[col] as usize;
                let ce = row_ptr[col + 1] as usize;
                // Linear/binary scan in row `col` for `row`.
                let mut found = false;
                let mut q = cs;
                while q < ce {
                    if col_ind[q] == target {
                        found = true;
                        q = ce;
                    } else {
                        q += 1;
                    }
                }
                if !found {
                    nonsym_flag[0] = 1u32;
                }
            }
            p += 1;
        }
        row += stride;
    }
}

/// Parallel multicolored Gauss-Seidel / SOR update for a single independent color class.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn multicolor_sor_color_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    inv_diag: &[F],
    b: &[F],
    x: &mut [F],
    color_rows: &[i32],
    omega: InputScalar,
    start_u32: u32,
    count_u32: u32,
) {
    let omega = omega.get::<F>();
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let start_off = start_u32 as usize;
    let count = count_u32 as usize;
    let one = F::new(1.0_f32);

    while idx < count {
        let row = color_rows[start_off + idx] as usize;
        let rs = row_ptr[row] as usize;
        let re = row_ptr[row + 1] as usize;
        let row_i32 = row as i32;
        let mut off_sum = F::new(0.0_f32);
        let mut p = rs;
        while p < re {
            let col = col_ind[p];
            if col != row_i32 {
                off_sum += values[p] * x[col as usize];
            }
            p += 1;
        }
        let x_gs = (b[row] - off_sum) * inv_diag[row];
        x[row] = (one - omega) * x[row] + omega * x_gs;
        idx += stride;
    }
}

// ============================================================================
// Spectral Radius Estimation via Symmetric GPU Lanczos
// ============================================================================

/// Compute the largest eigenvalue of a tiny symmetric tridiagonal matrix `(alpha, beta)` using
/// Sturm-sequence bisection (100% deterministic, zero external dependencies).
fn tridiag_max_eigenvalue(alpha: &[f64], beta: &[f64]) -> f64 {
    let m = alpha.len();
    if m == 0 {
        return 0.0;
    }
    if m == 1 {
        return alpha[0];
    }

    // Gershgorin bounds.
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for i in 0..m {
        let r_left = if i > 0 { beta[i - 1].abs() } else { 0.0 };
        let r_right = if i + 1 < m { beta[i].abs() } else { 0.0 };
        lo = lo.min(alpha[i] - r_left - r_right);
        hi = hi.max(alpha[i] + r_left + r_right);
    }
    let span = (hi - lo).abs().max(1.0);
    lo -= 1e-6 * span;
    hi += 1e-6 * span;

    // Count eigenvalues strictly less than `x` via Sturm sequence.
    let count_less = |x: f64| -> usize {
        let mut count = 0usize;
        let mut d = alpha[0] - x;
        if d < 0.0 {
            count += 1;
        }
        for i in 1..m {
            let b2 = beta[i - 1] * beta[i - 1];
            let denom = if d.abs() < 1e-30 {
                if d < 0.0 { -1e-30 } else { 1e-30 }
            } else {
                d
            };
            d = (alpha[i] - x) - b2 / denom;
            if d < 0.0 {
                count += 1;
            }
        }
        count
    };

    // Bisect for the largest eigenvalue (index `m - 1`, i.e., smallest x with count_less(x) == m).
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if count_less(mid) < m {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Estimate the largest eigenvalue `λ̂_max(D⁻¹ A)` on GPU via deterministic symmetric Lanczos
/// and Gershgorin-bracketed Sturm-sequence bisection.
///
/// Forms the symmetric operator `M = D⁻¹/² A D⁻¹/²` (using `s_i = sqrt(|inv_diag[i]|)`), which
/// shares the same eigenvalues as `D⁻¹ A`, and runs `steps = num_steps.clamp(1, min(n, 32))`
/// iterations of the symmetric Lanczos process starting from a deterministic Murmur3-hashed
/// unit vector. The largest Ritz value of the resulting small tridiagonal matrix `T_k` is
/// computed deterministically via Gershgorin bounds + 64 steps of Sturm-sequence bisection.
///
/// Used internally by [`ChebyshevSmoother`] to determine polynomial spectral bounds and by
/// [`AmgPreconditioner`](crate::AmgPreconditioner) to compute the optimal Jacobi prolongator
/// damping weight `ω = 4 / (3 λ̂_max)`.
///
/// # Parameters
/// - `client`: Active CubeCL compute client used to run GPU SpMV and BLAS-1 kernels.
/// - `a`: Square sparse matrix `A` in CSR format (expected symmetric positive definite for exact
///   Lanczos spectral bounds).
/// - `inv_diag`: Device vector of length `n` holding the inverse diagonal scaling `D⁻¹` (e.g.,
///   `1 / diag(A)` or `1 / D_{ℓ₁}`).
/// - `num_steps`: Number of Lanczos iterations to execute (clamped to `1..=min(n, 32)`; typically
///   `10`–`15` suffices to approximate `λ_max` within a few percent).
///
/// # Returns
/// Positive estimate `λ̂_max(D⁻¹ A)` (returns `0.0` if `n == 0`, or `1.0` as a safe fallback if
/// the estimate is non-positive or non-finite).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.ncols() != a.nrows()`) or
///   if `inv_diag.len() != a.nrows()`.
/// - [`LibreSparseError::DeviceError`] if GPU dot-product or norm reduction readout fails.
///
/// # References
/// - M. Adams, M. Brezina, J. Hu, and R. Tuminaro, *Parallel Multigrid Smoothing: Polynomial
///   versus Gauss–Seidel*, J. Comput. Phys., 188(2):593–610, 2003.
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003.
pub fn estimate_spectral_radius<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &CsrMatrix<F>,
    inv_diag: &DeviceVec<F>,
    num_steps: usize,
) -> Result<f64> {
    crate::context::require_float_support::<F>(client, "estimate_spectral_radius")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "estimate_spectral_radius (A must be square)",
            expected: n,
            actual: a.ncols(),
        });
    }
    if inv_diag.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "estimate_spectral_radius (inv_diag vs A.nrows)",
            expected: n,
            actual: inv_diag.len(),
        });
    }
    if n == 0 {
        return Ok(0.0);
    }

    let steps = num_steps.clamp(1, n.min(32));
    let (cc, cd) = launch_config_1d(n);

    // s = sqrt(|inv_diag|)
    let s = DeviceVec::<F>::uninit(client, n);
    unsafe {
        sqrt_abs_vec_kernel::launch_unchecked::<F>(
            client,
            cc.clone(),
            cd,
            inv_diag.as_array_arg(),
            s.as_array_arg(),
            n as u32,
        );
    }

    let mut q_cur = DeviceVec::<F>::uninit(client, n);
    let mut q_prev = DeviceVec::<F>::zeros(client, n);
    let mut w = DeviceVec::<F>::uninit(client, n);
    let tmp = DeviceVec::<F>::uninit(client, n);
    let mut aq = DeviceVec::<F>::uninit(client, n);

    unsafe {
        init_deterministic_vec_kernel::launch_unchecked::<F>(
            client,
            cc.clone(),
            cd,
            q_cur.as_array_arg(),
            n as u32,
        );
    }
    let init_norm = nrm2(client, &q_cur)?.to_f64().unwrap_or(0.0);
    if init_norm <= 0.0 || !init_norm.is_finite() {
        return Ok(1.0);
    }
    scal(client, f64_to_f::<F>(1.0 / init_norm), &mut q_cur)?;

    let mut alphas = Vec::with_capacity(steps);
    let mut betas = Vec::with_capacity(steps);
    let mut beta_prev = 0.0_f64;

    for k in 0..steps {
        // w = D^{-1/2} A D^{-1/2} q_cur
        unsafe {
            vec_mul_kernel::launch_unchecked::<F>(
                client,
                cc.clone(),
                cd,
                s.as_array_arg(),
                q_cur.as_array_arg(),
                tmp.as_array_arg(),
                n as u32,
            );
        }
        csr_spmv(client, F::new(1.0), a, &tmp, F::new(0.0), &mut aq)?;
        unsafe {
            vec_mul_kernel::launch_unchecked::<F>(
                client,
                cc.clone(),
                cd,
                s.as_array_arg(),
                aq.as_array_arg(),
                w.as_array_arg(),
                n as u32,
            );
        }

        if k > 0 {
            axpy(client, f64_to_f::<F>(-beta_prev), &q_prev, &mut w)?;
        }
        let alpha_k = dot(client, &q_cur, &w)?
            .to_host(client)?
            .to_f64()
            .unwrap_or(0.0);
        alphas.push(alpha_k);

        if k + 1 == steps {
            break;
        }
        axpy(client, f64_to_f::<F>(-alpha_k), &q_cur, &mut w)?;
        let beta_k = nrm2(client, &w)?.to_f64().unwrap_or(0.0);
        if beta_k <= 1e-12 || !beta_k.is_finite() {
            break;
        }
        betas.push(beta_k);
        beta_prev = beta_k;

        q_prev.copy_from(client, &q_cur)?;
        q_cur.copy_from(client, &w)?;
        scal(client, f64_to_f::<F>(1.0 / beta_k), &mut q_cur)?;
    }

    let lam = tridiag_max_eigenvalue(&alphas, &betas);
    if lam.is_finite() && lam > 0.0 {
        Ok(lam)
    } else {
        Ok(1.0)
    }
}

// ============================================================================
// GPU Parallel Graph Multi-Coloring
// ============================================================================

/// Result of deterministic GPU parallel graph multi-coloring produced by [`gpu_graph_coloring`].
///
/// Partitions the vertices (rows) `0..n` of a sparse matrix adjacency graph into `num_colors`
/// independent sets such that no two vertices sharing an edge (`A[i, j] != 0` or `A[j, i] != 0`)
/// receive the same color. All rows belonging to a given color class can therefore be updated
/// simultaneously on the GPU without write conflicts or atomic operations, as used by
/// [`MulticolorGsSmoother`].
pub struct GraphColoring {
    n: usize,
    num_colors: usize,
    /// Host vector of 0-based color IDs (`0..num_colors`) per vertex.
    colors: Vec<u32>,
    /// Host prefix offsets into `color_rows` (`len == num_colors + 1`).
    color_offsets: Vec<usize>,
    /// Device buffer of row indices grouped by color (`len == n`).
    color_rows: Handle,
    _marker: PhantomData<()>,
}

impl GraphColoring {
    /// Returns the number of vertices (rows) in the colored graph.
    ///
    /// # Returns
    ///
    /// Matrix dimension `n`.
    #[inline]
    pub fn len(&self) -> usize {
        self.n
    }

    /// Returns `true` if the colored graph contains zero vertices (`self.len() == 0`).
    ///
    /// # Returns
    ///
    /// `true` when `n == 0`, otherwise `false`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Returns the number of distinct independent color classes produced.
    ///
    /// # Returns
    ///
    /// Total color count `C` (`0` for an empty graph).
    #[inline]
    pub fn num_colors(&self) -> usize {
        self.num_colors
    }

    /// Returns the per-vertex 0-based color assignments in `0..self.num_colors()`.
    ///
    /// # Returns
    ///
    /// Slice of length `n` where `colors[i]` is the color class of row `i`.
    #[inline]
    pub fn colors(&self) -> &[u32] {
        &self.colors
    }

    /// Builds a color-grouped vertex permutation `perm` where `perm[new_idx] = orig_idx`.
    ///
    /// Vertices are ordered by ascending color class `0..self.num_colors()`, and by ascending
    /// original vertex index within each color class. The slice of vertices belonging to color `c`
    /// occupies `perm[color_offsets[c]..color_offsets[c + 1]]`.
    ///
    /// # Returns
    ///
    /// Permutation vector of length `n`.
    pub fn ordering(&self) -> Vec<usize> {
        let mut perm = vec![0usize; self.n];
        let mut cursor = self.color_offsets[..self.num_colors].to_vec();
        for (v, &c) in self.colors.iter().enumerate() {
            let ci = c as usize;
            let pos = cursor[ci];
            perm[pos] = v;
            cursor[ci] += 1;
        }
        perm
    }

    /// Returns prefix offsets into the packed color-grouped vertex array.
    ///
    /// # Returns
    ///
    /// Slice of length `self.num_colors() + 1` where `offsets[c]..offsets[c + 1]` gives the
    /// contiguous range of vertices assigned to color `c` in [`GraphColoring::ordering`].
    #[inline]
    pub fn color_offsets(&self) -> &[usize] {
        &self.color_offsets
    }

    #[inline]
    pub(crate) fn color_rows_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.color_rows.clone(), self.n.max(1)) }
    }
}

/// Computes a deterministic GPU parallel graph multi-coloring of a sparse matrix adjacency graph.
///
/// Uses a GPU Jones–Plassmann independent-set algorithm with deterministic vertex priority hashes
/// and greedy First-Fit color assignment (tracking the lowest 64 colors in a bitmask and falling
/// back to a per-pass color for vertices with more than 64 distinct neighbor colors). Because
/// adjacent vertices are never assigned the same color (`A[i, j] != 0` or `A[j, i] != 0` implies
/// `color[i] != color[j]`), each color class forms a conflict-free independent set for parallel
/// sweeps such as [`MulticolorGsSmoother`].
///
/// If the sparsity pattern of `a` is nonsymmetric, the symmetric adjacency graph `A + Aᵀ` is
/// constructed automatically on the GPU before coloring.
///
/// # Parameters
///
/// - `client`: CubeCL compute client used to launch GPU kernels and manage device buffers.
/// - `a`: Square `n × n` sparse matrix in CSR format whose adjacency graph is to be colored.
///
/// # Returns
///
/// A [`GraphColoring`] containing the compact 0-based color assignments, color offsets, and a
/// GPU-resident color-grouped row index array.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::DeviceError`] if reading synchronization flags or color buffers back
///   from the GPU fails.
///
/// # References
///
/// - M. T. Jones and P. E. Plassmann, "A Parallel Graph Coloring Heuristic," *SIAM Journal on
///   Scientific Computing*, 14(3):654–669, 1993.
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003, §12.4.
pub fn gpu_graph_coloring<F: Float + CubeElement>(
    client: &Client,
    a: &CsrMatrix<F>,
) -> Result<GraphColoring> {
    crate::context::require_float_support::<F>(client, "gpu_graph_coloring")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gpu_graph_coloring (matrix must be square)",
            expected: n,
            actual: a.ncols(),
        });
    }
    if n == 0 {
        let color_rows = client.empty(size_of::<i32>());
        return Ok(GraphColoring {
            n: 0,
            num_colors: 0,
            colors: Vec::new(),
            color_offsets: vec![0],
            color_rows,
            _marker: PhantomData,
        });
    }

    // Check if A's sparsity pattern is already symmetric; if not, symmetrize A + A^T on GPU.
    let nonsym_flag = client.create_from_slice(u32::as_bytes(&[0u32]));
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        check_pattern_symmetric_kernel::launch_unchecked(
            client,
            cc.clone(),
            cd,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            BufferArg::from_raw_parts(nonsym_flag.clone(), 1),
            n as u32,
        );
    }
    let nonsym_bytes = client
        .read_one(nonsym_flag)
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let is_nonsym = *u32::from_bytes(&nonsym_bytes).first().unwrap_or(&0) != 0;

    let sym_owned;
    let adj = if is_nonsym {
        let at = csr_transpose(client, a)?;
        sym_owned = csr_geam(client, F::new(1.0), a, F::new(1.0), &at)?;
        &sym_owned
    } else {
        a
    };

    let mut colors_a = client.create_from_slice(u32::as_bytes(&vec![0u32; n]));
    let mut colors_b = client.empty(n * size_of::<u32>());
    let rem_buf = client.create_from_slice(u32::as_bytes(&[0u32]));

    let mut pass = 0u32;
    loop {
        pass += 1;
        // Reset remaining counter to 0.
        let zero_rem = client.create_from_slice(u32::as_bytes(&[0u32]));
        let fallback_color = 64u32 + pass;
        unsafe {
            jp_first_fit_color_kernel::launch_unchecked(
                client,
                cc.clone(),
                cd,
                adj.row_ptr_arg(),
                adj.col_ind_arg(),
                BufferArg::from_raw_parts(colors_a.clone(), n),
                BufferArg::from_raw_parts(colors_b.clone(), n),
                BufferArg::from_raw_parts(zero_rem.clone(), 1),
                n as u32,
                fallback_color,
            );
        }
        core::mem::swap(&mut colors_a, &mut colors_b);

        let rem_bytes = client
            .read_one(zero_rem)
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let rem = *u32::from_bytes(&rem_bytes).first().unwrap_or(&0);
        if rem == 0 || pass as usize >= n {
            break;
        }
    }
    let _ = rem_buf;

    let col_bytes = client
        .read_one(colors_a)
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let raw_colors = &u32::from_bytes(&col_bytes)[..n];

    // Remap used 1-based colors into compact 0..num_colors IDs.
    let mut used_max = 0u32;
    for &c in raw_colors {
        if c > used_max {
            used_max = c;
        }
    }
    let mut remap = vec![u32::MAX; (used_max as usize) + 1];
    let mut num_colors = 0usize;
    for &c in raw_colors {
        let cu = c as usize;
        if remap[cu] == u32::MAX {
            remap[cu] = num_colors as u32;
            num_colors += 1;
        }
    }
    let mut colors = Vec::with_capacity(n);
    let mut counts = vec![0usize; num_colors];
    for &c in raw_colors {
        let compact = remap[c as usize];
        colors.push(compact);
        counts[compact as usize] += 1;
    }

    let mut color_offsets = Vec::with_capacity(num_colors + 1);
    color_offsets.push(0usize);
    for &cnt in &counts {
        color_offsets.push(color_offsets.last().copied().unwrap() + cnt);
    }

    let mut cursor = color_offsets[..num_colors].to_vec();
    let mut color_rows_host = vec![0i32; n];
    for (row, &c) in colors.iter().enumerate() {
        let pos = cursor[c as usize];
        color_rows_host[pos] = row as i32;
        cursor[c as usize] += 1;
    }
    let color_rows = client.create_from_slice(i32::as_bytes(&color_rows_host));

    Ok(GraphColoring {
        n,
        num_colors,
        colors,
        color_offsets,
        color_rows,
        _marker: PhantomData,
    })
}

// ============================================================================
// L1-Jacobi Smoother & Preconditioner
// ============================================================================

/// GPU ℓ₁-Jacobi smoother and diagonal preconditioner.
///
/// Uses the row-wise ℓ₁ diagonal `D_{ℓ₁, i} = ∑_j |A[i, j]|` to form the damped Jacobi iteration
/// `x_{k+1} = x_k + ω D_{ℓ₁}⁻¹ (b - A x_k)`. By Gershgorin's circle theorem, `D_{ℓ₁} ⪰ A` for
/// every symmetric positive-definite matrix `A`, guaranteeing unconditional convergence
/// `ρ(I - D_{ℓ₁}⁻¹ A) < 1` at `ω = 1.0` without spectral-radius estimation or tuning parameters.
///
/// Implements both [`Smoother`] (for multi-sweep smoothing inside
/// [`AmgPreconditioner`](crate::AmgPreconditioner)) and [`Preconditioner`] (as a lightweight SPD
/// diagonal preconditioner `z = ω D_{ℓ₁}⁻¹ r` compatible with [`pcg_solve`](crate::pcg_solve),
/// [`gmres_solve`](crate::gmres_solve), and [`bicgstab_solve`](crate::bicgstab_solve)).
///
/// # References
///
/// - A. H. Baker, R. D. Falgout, T. V. Kolev, and U. M. Yang, "Multigrid Smoothers for
///   Ultrascale Computing," *SIAM Journal on Scientific Computing*, 33(5):2864–2887, 2011.
pub struct L1JacobiSmoother<F: Float> {
    n: usize,
    damping: f64,
    inv_l1_diag: DeviceVec<F>,
    scratch_ax: Handle,
}

impl<F: Float + CubeElement + num_traits::Float> L1JacobiSmoother<F> {
    /// Constructs an ℓ₁-Jacobi smoother and preconditioner from a square [`CsrMatrix`] with
    /// default damping `ω = 1.0`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate buffers and extract `D_{ℓ₁}⁻¹` on GPU.
    /// - `a`: Square `n × n` sparse matrix in CSR format.
    ///
    /// # Returns
    ///
    /// An initialized [`L1JacobiSmoother`] with `damping == 1.0`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    pub fn from_csr(client: &Client, a: &CsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        Self::from_csr_with_damping(client, a, 1.0)
    }

    /// Constructs an ℓ₁-Jacobi smoother and preconditioner with a custom positive damping factor.
    ///
    /// Extracts the reciprocal ℓ₁ row norms `D_{ℓ₁, i}⁻¹ = 1 / ∑_j |A[i, j]|` (using `1.0` for
    /// empty/zero rows) and pre-allocates internal SpMV scratch storage so subsequent calls to
    /// [`Smoother::smooth`] and [`Preconditioner::apply`] perform zero allocations.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU kernels and manage device buffers.
    /// - `a`: Square `n × n` sparse matrix in CSR format.
    /// - `damping`: Relaxation / damping factor `ω > 0` (typically `1.0` for SPD matrices).
    ///
    /// # Returns
    ///
    /// An initialized [`L1JacobiSmoother`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::InvalidConfig`] if `damping` is not finite or `damping <= 0.0`.
    pub fn from_csr_with_damping(client: &Client, a: &CsrMatrix<F>, damping: f64) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr_with_damping")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "L1JacobiSmoother::from_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        if !damping.is_finite() || damping <= 0.0 {
            return Err(LibreSparseError::InvalidConfig(format!(
                "L1JacobiSmoother damping must be finite and > 0, got {damping}"
            )));
        }
        let n = a.nrows();
        let inv_l1_diag = DeviceVec::<F>::uninit(client, n);
        let scratch_ax = client.empty(n.max(1) * size_of::<F>());
        let mut s = Self {
            n,
            damping,
            inv_l1_diag,
            scratch_ax,
        };
        s.update_values(client, a)?;
        Ok(s)
    }

    /// Recomputes `D_{ℓ₁}⁻¹` in place on the GPU with zero allocations after the numerical values
    /// of `a` change.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch the extraction kernel.
    /// - `a`: Updated `n × n` sparse matrix in CSR format matching the smoother's dimension.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() != n` or `a.ncols() != n`.
    pub fn update_values(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_values")?;
        if a.nrows() != self.n || a.ncols() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "L1JacobiSmoother::update_values",
                expected: self.n,
                actual: a.nrows(),
            });
        }
        if self.n == 0 {
            return Ok(());
        }
        let (cc, cd) = launch_config_1d(self.n);
        unsafe {
            extract_l1_inv_diag_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a.row_ptr_arg(),
                a.values_arg(),
                self.inv_l1_diag.as_array_arg(),
                self.n as u32,
            );
        }
        Ok(())
    }

    /// Borrows the GPU-resident inverse ℓ₁ diagonal vector `D_{ℓ₁}⁻¹`.
    ///
    /// # Returns
    ///
    /// Reference to the [`DeviceVec`] of length `n` storing `1 / ∑_j |A[i, j]|`.
    #[inline]
    pub fn inv_l1_diagonal(&self) -> &DeviceVec<F> {
        &self.inv_l1_diag
    }

    /// Returns the configured damping factor `ω`.
    ///
    /// # Returns
    ///
    /// Positive scalar damping factor `ω`.
    #[inline]
    pub fn damping(&self) -> f64 {
        self.damping
    }
}

impl<F: Float + CubeElement + num_traits::Float> Smoother<F> for L1JacobiSmoother<F> {
    /// Applies `sweeps` damped ℓ₁-Jacobi smoothing iterations `x <- x + ω D_{ℓ₁}⁻¹ (b - A x)`.
    ///
    /// When `zero_initial` is `true`, the first sweep skips the SpMV and sets `x = ω D_{ℓ₁}⁻¹ b`
    /// directly. Because Jacobi updates are symmetric, `_direction` is ignored.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a`, `b`, or `x` do not match the smoother
    ///   dimension `n`.
    fn smooth(
        &self,
        client: &Client,
        a: &CsrMatrix<F>,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        sweeps: usize,
        zero_initial: bool,
        _direction: SweepDirection,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "smooth")?;
        if a.nrows() != self.n || b.len() != self.n || x.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "L1JacobiSmoother::smooth",
                expected: self.n,
                actual: x.len(),
            });
        }
        if self.n == 0 || sweeps == 0 {
            return Ok(());
        }
        let (cc, cd) = launch_config_1d(self.n);
        let omega = f64_to_f::<F>(self.damping);
        let mut ax = DeviceVec::<F>::from_handle(self.scratch_ax.clone(), self.n);

        for s in 0..sweeps {
            if s == 0 && zero_initial {
                unsafe {
                    scaled_hadamard_kernel::launch_unchecked::<F>(
                        client,
                        cc.clone(),
                        cd,
                        self.inv_l1_diag.as_array_arg(),
                        b.as_array_arg(),
                        x.as_array_arg(),
                        InputScalar::new(omega, F::elem_type_native()),
                        self.n as u32,
                    );
                }
            } else {
                csr_spmv(client, F::new(1.0), a, x, F::new(0.0), &mut ax)?;
                unsafe {
                    jacobi_update_kernel::launch_unchecked::<F>(
                        client,
                        cc.clone(),
                        cd,
                        b.as_array_arg(),
                        ax.as_array_arg(),
                        self.inv_l1_diag.as_array_arg(),
                        x.as_array_arg(),
                        InputScalar::new(omega, F::elem_type_native()),
                        self.n as u32,
                    );
                }
            }
        }
        Ok(())
    }
}

impl<F: Float + CubeElement + num_traits::Float> Preconditioner<F> for L1JacobiSmoother<F> {
    /// Applies one zero-initial ℓ₁-Jacobi step `z = ω D_{ℓ₁}⁻¹ r` as a diagonal SPD preconditioner.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `r.len() != n` or `z.len() != n`.
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        if r.len() != self.n || z.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "L1JacobiSmoother::apply",
                expected: self.n,
                actual: z.len(),
            });
        }
        if self.n == 0 {
            return Ok(());
        }
        let (cc, cd) = launch_config_1d(self.n);
        unsafe {
            scaled_hadamard_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                self.inv_l1_diag.as_array_arg(),
                r.as_array_arg(),
                z.as_array_arg(),
                InputScalar::new(f64_to_f::<F>(self.damping), F::elem_type_native()),
                self.n as u32,
            );
        }
        Ok(())
    }
}

// ============================================================================
// Polynomial Chebyshev Smoother & Preconditioner
// ============================================================================

/// Configuration parameters for [`ChebyshevSmoother`].
///
/// Controls the degree of the 1st-kind Chebyshev polynomial, the spectral interval
/// `[lower_ratio × λ̂_max, upper_safety × λ̂_max]` on which high-frequency error is damped, the
/// Lanczos iteration budget for estimating `λ_max(D⁻¹ A)`, and whether to use the point diagonal
/// or row-wise ℓ₁ diagonal scaling `D`.
#[derive(Debug, Clone, Copy)]
pub struct ChebyshevConfig {
    /// Polynomial degree `m >= 1` (number of Chebyshev steps per sweep; typical: `2`–`4`).
    pub degree: usize,
    /// Lower spectral interval ratio in `(0, 1)`, defining `λ_lo = lower_ratio × λ̂_max`
    /// (typical: `0.06`–`0.30`; default `0.08`).
    pub lower_ratio: f64,
    /// Upper spectral safety factor (`> lower_ratio`), defining `λ_hi = upper_safety × λ̂_max`
    /// (typical: `1.1`). Keeping `λ_hi > λ_max(D⁻¹ A)` guarantees stability and SPD preservation.
    pub upper_safety: f64,
    /// Number of GPU Lanczos iterations (`>= 1`, default `12`) used by
    /// [`estimate_spectral_radius`] to estimate `λ_max(D⁻¹ A)`.
    pub lanczos_steps: usize,
    /// If `true`, uses the row-wise ℓ₁ diagonal `D_{ℓ₁, i} = ∑_j |A[i, j]|` instead of the point
    /// diagonal `diag(A)`. Even when `false`, [`ChebyshevSmoother`] automatically falls back to
    /// the ℓ₁ diagonal if any zero diagonal entry is encountered.
    pub use_l1_diag: bool,
}

impl Default for ChebyshevConfig {
    fn default() -> Self {
        Self {
            degree: 3,
            lower_ratio: 0.08,
            upper_safety: 1.1,
            lanczos_steps: 12,
            use_l1_diag: false,
        }
    }
}

impl ChebyshevConfig {
    fn validate(&self) -> Result<()> {
        if self.degree == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "ChebyshevConfig::degree must be >= 1".to_string(),
            ));
        }
        if !self.lower_ratio.is_finite() || self.lower_ratio <= 0.0 || self.lower_ratio >= 1.0 {
            return Err(LibreSparseError::InvalidConfig(format!(
                "ChebyshevConfig::lower_ratio must be in (0, 1), got {}",
                self.lower_ratio
            )));
        }
        if !self.upper_safety.is_finite() || self.upper_safety <= self.lower_ratio {
            return Err(LibreSparseError::InvalidConfig(format!(
                "ChebyshevConfig::upper_safety ({}) must be > lower_ratio ({})",
                self.upper_safety, self.lower_ratio
            )));
        }
        if self.lanczos_steps == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "ChebyshevConfig::lanczos_steps must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// GPU-native 1st-kind polynomial Chebyshev smoother and preconditioner.
///
/// Applies a degree-`m` 1st-kind Chebyshev polynomial recurrence over the high-frequency spectral
/// interval `[λ_lo, λ_hi] = [lower_ratio × λ̂_max, upper_safety × λ̂_max]` of `D⁻¹ A`, executing
/// purely via `csr_spmv` and fused 1D vector updates with **zero triangular solves**, **zero host
/// synchronization**, and **zero GPU allocations** during smoothing or preconditioning.
///
/// # Solver Pairing
///
/// When `A` is SPD and `upper_safety × λ̂_max >= λ_max(D⁻¹ A)`, the resulting polynomial operator
/// is **strictly symmetric positive-definite**, making [`ChebyshevSmoother`] safe to use both as
/// a standalone preconditioner inside [`pcg_solve`](crate::pcg_solve) (and
/// [`gmres_solve`](crate::gmres_solve)) and as an AMG level smoother inside
/// [`AmgPreconditioner`](crate::AmgPreconditioner).
///
/// # References
///
/// - M. Adams, M. Brezina, J. Hu, and R. Tuminaro, "Parallel Multigrid Smoothing: Polynomial
///   versus Gauss–Seidel," *Journal of Computational Physics*, 188(2):593–610, 2003.
/// - A. H. Baker, R. D. Falgout, T. V. Kolev, and U. M. Yang, "Multigrid Smoothers for
///   Ultrascale Computing," *SIAM Journal on Scientific Computing*, 33(5):2864–2887, 2011.
pub struct ChebyshevSmoother<F: Float> {
    n: usize,
    config: ChebyshevConfig,
    lambda_max: f64,
    a_clone: Option<CsrMatrix<F>>,
    inv_diag: DeviceVec<F>,
    scratch_d: Handle,
    scratch_ax: Handle,
}

impl<F: Float + CubeElement + num_traits::Float> ChebyshevSmoother<F> {
    /// Constructs a Chebyshev smoother and preconditioner using the default [`ChebyshevConfig`].
    ///
    /// Retains a shallow device-buffer handle clone of `a` so the returned smoother can be used
    /// both via [`Smoother::smooth`] and directly as a [`Preconditioner`].
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to extract `D⁻¹` and estimate `λ_max(D⁻¹ A)`.
    /// - `a`: Square `n × n` sparse matrix in CSR format.
    ///
    /// # Returns
    ///
    /// An initialized [`ChebyshevSmoother`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::DeviceError`] if GPU readback during diagonal checking or Lanczos
    ///   spectral-radius estimation fails.
    pub fn from_csr(client: &Client, a: &CsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        Self::from_csr_with_config(client, a, ChebyshevConfig::default())
    }

    /// Constructs a Chebyshev smoother and preconditioner with a custom [`ChebyshevConfig`].
    ///
    /// Extracts `D⁻¹` on the GPU (falling back to the ℓ₁ diagonal if `use_l1_diag == false` and a
    /// zero diagonal entry is found), estimates `λ_max(D⁻¹ A)` using [`estimate_spectral_radius`],
    /// and pre-allocates scratch buffers for zero-allocation smoothing and preconditioning.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU kernels and manage device buffers.
    /// - `a`: Square `n × n` sparse matrix in CSR format.
    /// - `config`: Polynomial degree, spectral interval ratios, Lanczos budget, and diagonal mode.
    ///
    /// # Returns
    ///
    /// An initialized [`ChebyshevSmoother`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `config.degree == 0`, `config.lower_ratio` is not
    ///   in `(0, 1)`, `config.upper_safety <= config.lower_ratio`, or `config.lanczos_steps == 0`.
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::DeviceError`] if GPU readback fails during setup.
    pub fn from_csr_with_config(
        client: &Client,
        a: &CsrMatrix<F>,
        config: ChebyshevConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr_with_config")?;
        Self::build_internal(client, a, config, true)
    }

    /// Build a lightweight Chebyshev smoother that does not retain a handle clone of `a`
    /// (for AMG levels that already own `a`).
    pub(crate) fn from_csr_for_amg(
        client: &Client,
        a: &CsrMatrix<F>,
        config: ChebyshevConfig,
    ) -> Result<Self> {
        Self::build_internal(client, a, config, false)
    }

    fn build_internal(
        client: &Client,
        a: &CsrMatrix<F>,
        config: ChebyshevConfig,
        retain_a: bool,
    ) -> Result<Self> {
        config.validate()?;
        let n = a.nrows();
        if a.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ChebyshevSmoother::from_csr (matrix must be square)",
                expected: n,
                actual: a.ncols(),
            });
        }

        let inv_diag = DeviceVec::<F>::uninit(client, n);
        let scratch_d = client.empty(n.max(1) * size_of::<F>());
        let scratch_ax = client.empty(n.max(1) * size_of::<F>());
        let a_clone = if retain_a {
            Some(CsrMatrix::from_raw_parts_unchecked(
                a.nrows(),
                a.ncols(),
                a.nnz(),
                a.row_ptr_handle().clone(),
                a.col_ind_handle().clone(),
                a.values_handle().clone(),
            ))
        } else {
            None
        };

        let mut s = Self {
            n,
            config,
            lambda_max: 1.0,
            a_clone,
            inv_diag,
            scratch_d,
            scratch_ax,
        };
        s.update_values(client, a)?;
        Ok(s)
    }

    /// Recomputes `D⁻¹` and re-estimates `λ_max(D⁻¹ A)` on the GPU when the matrix values change.
    ///
    /// Updates the internal shallow handle clone of `a` (if retained) and reuses existing scratch
    /// buffers without reallocating them.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to extract `D⁻¹` and run Lanczos estimation.
    /// - `a`: Updated `n × n` sparse matrix in CSR format matching the smoother's dimension.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() != n` or `a.ncols() != n`.
    /// - [`LibreSparseError::DeviceError`] if GPU readback fails during diagonal verification or
    ///   spectral-radius estimation.
    pub fn update_values(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_values")?;
        if a.nrows() != self.n || a.ncols() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ChebyshevSmoother::update_values",
                expected: self.n,
                actual: a.nrows(),
            });
        }
        if self.n == 0 {
            self.lambda_max = 1.0;
            return Ok(());
        }
        let (cc, cd) = launch_config_1d(self.n);
        if self.config.use_l1_diag {
            unsafe {
                extract_l1_inv_diag_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    a.row_ptr_arg(),
                    a.values_arg(),
                    self.inv_diag.as_array_arg(),
                    self.n as u32,
                );
            }
        } else {
            let zero_flag = client.create_from_slice(u32::as_bytes(&[0u32]));
            unsafe {
                extract_safe_inv_diag_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    a.row_ptr_arg(),
                    a.col_ind_arg(),
                    a.values_arg(),
                    self.inv_diag.as_array_arg(),
                    BufferArg::from_raw_parts(zero_flag.clone(), 1),
                    self.n as u32,
                );
            }
            let zbytes = client
                .read_one(zero_flag)
                .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
            if *u32::from_bytes(&zbytes).first().unwrap_or(&0) != 0 {
                // Fall back to l1 diagonal if any zero diagonal entry is present.
                unsafe {
                    extract_l1_inv_diag_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        a.row_ptr_arg(),
                        a.values_arg(),
                        self.inv_diag.as_array_arg(),
                        self.n as u32,
                    );
                }
            }
        }

        if self.a_clone.is_some() {
            self.a_clone = Some(CsrMatrix::from_raw_parts_unchecked(
                a.nrows(),
                a.ncols(),
                a.nnz(),
                a.row_ptr_handle().clone(),
                a.col_ind_handle().clone(),
                a.values_handle().clone(),
            ));
        }

        self.lambda_max =
            estimate_spectral_radius(client, a, &self.inv_diag, self.config.lanczos_steps)?;
        Ok(())
    }

    /// Returns the estimated largest eigenvalue `λ̂_max(D⁻¹ A)`.
    ///
    /// # Returns
    ///
    /// Non-negative spectral-radius estimate produced by [`estimate_spectral_radius`].
    #[inline]
    pub fn lambda_max(&self) -> f64 {
        self.lambda_max
    }

    /// Returns the active [`ChebyshevConfig`].
    ///
    /// # Returns
    ///
    /// Copy of the configuration used to build this smoother.
    #[inline]
    pub fn config(&self) -> ChebyshevConfig {
        self.config
    }

    /// Execute one degree-`m` Chebyshev polynomial application on `A x = b`.
    fn apply_chebyshev_cycle(
        &self,
        client: &Client,
        a: &CsrMatrix<F>,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        zero_initial: bool,
    ) -> Result<()> {
        let lam_hi = (self.config.upper_safety * self.lambda_max).max(1e-12);
        let lam_lo = (self.config.lower_ratio * self.lambda_max).clamp(1e-14, 0.99 * lam_hi);

        let theta = 0.5 * (lam_hi + lam_lo);
        let delta = 0.5 * (lam_hi - lam_lo);
        let sigma1 = theta / delta;
        let mut rho_prev = 1.0 / sigma1;

        let (cc, cd) = launch_config_1d(self.n);
        let d = DeviceVec::<F>::from_handle(self.scratch_d.clone(), self.n);
        let mut ax = DeviceVec::<F>::from_handle(self.scratch_ax.clone(), self.n);

        // k = 0: d_0 = (1 / theta) * D^{-1} * (b - A x_0), x_1 = x_0 + d_0
        let inv_theta = f64_to_f::<F>(1.0 / theta);
        if zero_initial {
            unsafe {
                chebyshev_step0_zero_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    b.as_array_arg(),
                    self.inv_diag.as_array_arg(),
                    d.as_array_arg(),
                    x.as_array_arg(),
                    InputScalar::new(inv_theta, F::elem_type_native()),
                    self.n as u32,
                );
            }
        } else {
            csr_spmv(client, F::new(1.0), a, x, F::new(0.0), &mut ax)?;
            unsafe {
                chebyshev_step0_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    b.as_array_arg(),
                    ax.as_array_arg(),
                    self.inv_diag.as_array_arg(),
                    d.as_array_arg(),
                    x.as_array_arg(),
                    InputScalar::new(inv_theta, F::elem_type_native()),
                    self.n as u32,
                );
            }
        }

        // k = 1 .. degree - 1
        for _ in 1..self.config.degree {
            let rho_k = 1.0 / (2.0 * sigma1 - rho_prev);
            let c1 = f64_to_f::<F>(rho_k * rho_prev);
            let c2 = f64_to_f::<F>(2.0 * rho_k / delta);

            csr_spmv(client, F::new(1.0), a, x, F::new(0.0), &mut ax)?;
            unsafe {
                chebyshev_step_k_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    b.as_array_arg(),
                    ax.as_array_arg(),
                    self.inv_diag.as_array_arg(),
                    d.as_array_arg(),
                    x.as_array_arg(),
                    InputScalar::new(c1, F::elem_type_native()),
                    InputScalar::new(c2, F::elem_type_native()),
                    self.n as u32,
                );
            }
            rho_prev = rho_k;
        }
        Ok(())
    }
}

impl<F: Float + CubeElement + num_traits::Float> Smoother<F> for ChebyshevSmoother<F> {
    /// Applies `sweeps` degree-`m` 1st-kind Chebyshev polynomial smoothing cycles on `A x = b`.
    ///
    /// When `zero_initial` is `true`, the first step of the first sweep skips the initial SpMV.
    /// Because polynomial smoothers are symmetric, `_direction` is ignored.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a`, `b`, or `x` do not match the smoother
    ///   dimension `n`.
    fn smooth(
        &self,
        client: &Client,
        a: &CsrMatrix<F>,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        sweeps: usize,
        zero_initial: bool,
        _direction: SweepDirection,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "smooth")?;
        if a.nrows() != self.n || b.len() != self.n || x.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ChebyshevSmoother::smooth",
                expected: self.n,
                actual: x.len(),
            });
        }
        if self.n == 0 || sweeps == 0 {
            return Ok(());
        }
        for s in 0..sweeps {
            self.apply_chebyshev_cycle(client, a, b, x, s == 0 && zero_initial)?;
        }
        Ok(())
    }
}

impl<F: Float + CubeElement + num_traits::Float> Preconditioner<F> for ChebyshevSmoother<F> {
    /// Applies one zero-initial degree-`m` Chebyshev polynomial cycle `z = p_m(D⁻¹ A) D⁻¹ r`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if the smoother was created internally without a
    ///   retained handle to `A`.
    /// - [`LibreSparseError::DimensionMismatch`] if `r.len() != n` or `z.len() != n`.
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        let a = self.a_clone.as_ref().ok_or_else(|| {
            LibreSparseError::InvalidConfig(
                "ChebyshevSmoother constructed without matrix reference cannot be used directly as Preconditioner".to_string(),
            )
        })?;
        self.smooth(client, a, r, z, 1, true, SweepDirection::Symmetric)
    }
}

// ============================================================================
// Parallel Multicolored Gauss-Seidel / SOR / SSOR Smoother & Preconditioner
// ============================================================================

/// Configuration parameters for [`MulticolorGsSmoother`].
///
/// Controls the relaxation factor `ω` in `(0, 2)` and the sweep count and symmetry mode used when
/// invoking the smoother as a standalone [`Preconditioner`].
#[derive(Debug, Clone, Copy)]
pub struct MulticolorGsConfig {
    /// Relaxation parameter `ω` in `(0, 2)` (`1.0` = Gauss-Seidel, `< 1.0` = under-relaxation,
    /// `> 1.0` = SOR).
    pub omega: f64,
    /// Number of sweeps (`>= 1`, default `1`) performed by [`Preconditioner::apply`].
    ///
    /// When `symmetric_apply` is `true`, each sweep consists of one forward pass over colors
    /// `0..C` followed by one backward pass over colors `C-1..=0` (SSOR), guaranteeing an SPD
    /// preconditioner for [`pcg_solve`](crate::pcg_solve).
    pub apply_sweeps: usize,
    /// If `true` (default), [`Preconditioner::apply`] runs forward + backward color passes
    /// (symmetric SSOR) so the resulting operator is SPD for SPD matrices. If `false`, runs
    /// forward-only SOR sweeps (non-symmetric; pair with [`gmres_solve`](crate::gmres_solve) or
    /// [`bicgstab_solve`](crate::bicgstab_solve)).
    pub symmetric_apply: bool,
}

impl Default for MulticolorGsConfig {
    fn default() -> Self {
        Self {
            omega: 1.0,
            apply_sweeps: 1,
            symmetric_apply: true,
        }
    }
}

impl MulticolorGsConfig {
    fn validate(&self) -> Result<()> {
        if !self.omega.is_finite() || self.omega <= 0.0 || self.omega >= 2.0 {
            return Err(LibreSparseError::InvalidConfig(format!(
                "MulticolorGsConfig::omega must be in (0, 2), got {}",
                self.omega
            )));
        }
        if self.apply_sweeps == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "MulticolorGsConfig::apply_sweeps must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// GPU parallel multicolored Gauss-Seidel / SOR / SSOR smoother and preconditioner.
///
/// Uses [`gpu_graph_coloring`] to partition the rows of `A` into independent color classes so that
/// all rows within a color class update simultaneously on the GPU with zero data races and zero
/// atomic operations.
///
/// # Solver Pairing
///
/// - As a standalone [`Preconditioner`] with `symmetric_apply: true` (SSOR, the default), the
///   operator is SPD whenever `A` is SPD and `0 < ω < 2` — directly compatible with
///   [`pcg_solve`](crate::pcg_solve).
/// - With `symmetric_apply: false`, the operator is non-symmetric — pair with
///   [`gmres_solve`](crate::gmres_solve) or [`bicgstab_solve`](crate::bicgstab_solve).
/// - As an AMG level [`Smoother`] inside [`AmgPreconditioner`](crate::AmgPreconditioner), pairs
///   [`SweepDirection::Forward`] pre-smoothing with [`SweepDirection::Backward`] post-smoothing to
///   preserve V/W-cycle symmetry for [`pcg_solve`](crate::pcg_solve).
///
/// # References
///
/// - M. T. Jones and P. E. Plassmann, "A Parallel Graph Coloring Heuristic," *SIAM Journal on
///   Scientific Computing*, 14(3):654–669, 1993.
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003, §§4.1, 12.4.
pub struct MulticolorGsSmoother<F: Float> {
    n: usize,
    config: MulticolorGsConfig,
    coloring: GraphColoring,
    inv_diag: DeviceVec<F>,
    a_clone: Option<CsrMatrix<F>>,
}

impl<F: Float + CubeElement + num_traits::Float> MulticolorGsSmoother<F> {
    /// Colors the adjacency graph of `a` on the GPU and constructs a Gauss-Seidel (`ω = 1.0`)
    /// smoother and symmetric SSOR preconditioner.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to compute the graph coloring and extract `D⁻¹`.
    /// - `a`: Square `n × n` sparse matrix in CSR format with nonzero diagonal entries.
    ///
    /// # Returns
    ///
    /// An initialized [`MulticolorGsSmoother`] using [`MulticolorGsConfig::default`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::NumericalBreakdown`] if `a` contains any zero or missing diagonal
    ///   entry.
    /// - [`LibreSparseError::DeviceError`] if GPU readback fails during graph coloring or diagonal
    ///   extraction.
    pub fn from_csr(client: &Client, a: &CsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        Self::from_csr_with_config(client, a, MulticolorGsConfig::default())
    }

    /// Colors the adjacency graph of `a` on the GPU and constructs a multicolored SOR/SSOR
    /// smoother and preconditioner with a custom [`MulticolorGsConfig`].
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to compute the graph coloring and extract `D⁻¹`.
    /// - `a`: Square `n × n` sparse matrix in CSR format with nonzero diagonal entries.
    /// - `config`: Relaxation factor `ω`, sweep count, and symmetry settings.
    ///
    /// # Returns
    ///
    /// An initialized [`MulticolorGsSmoother`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `config.omega` is not in `(0, 2)` or
    ///   `config.apply_sweeps == 0`.
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::NumericalBreakdown`] if `a` contains any zero or missing diagonal
    ///   entry.
    /// - [`LibreSparseError::DeviceError`] if GPU readback fails during graph coloring or diagonal
    ///   extraction.
    pub fn from_csr_with_config(
        client: &Client,
        a: &CsrMatrix<F>,
        config: MulticolorGsConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr_with_config")?;
        Self::build_internal(client, a, config, true)
    }

    pub(crate) fn from_csr_for_amg(
        client: &Client,
        a: &CsrMatrix<F>,
        config: MulticolorGsConfig,
    ) -> Result<Self> {
        Self::build_internal(client, a, config, false)
    }

    fn build_internal(
        client: &Client,
        a: &CsrMatrix<F>,
        config: MulticolorGsConfig,
        retain_a: bool,
    ) -> Result<Self> {
        config.validate()?;
        let n = a.nrows();
        if a.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "MulticolorGsSmoother::from_csr (matrix must be square)",
                expected: n,
                actual: a.ncols(),
            });
        }
        let coloring = gpu_graph_coloring(client, a)?;
        let inv_diag = DeviceVec::<F>::uninit(client, n);
        let a_clone = if retain_a {
            Some(CsrMatrix::from_raw_parts_unchecked(
                a.nrows(),
                a.ncols(),
                a.nnz(),
                a.row_ptr_handle().clone(),
                a.col_ind_handle().clone(),
                a.values_handle().clone(),
            ))
        } else {
            None
        };
        let mut s = Self {
            n,
            config,
            coloring,
            inv_diag,
            a_clone,
        };
        s.update_values(client, a)?;
        Ok(s)
    }

    /// Recomputes `D⁻¹` on the GPU without re-coloring when matrix values change while the
    /// sparsity pattern stays fixed.
    ///
    /// Updates the internal shallow handle clone of `a` (if retained) and verifies that all
    /// diagonal entries remain nonzero.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch the diagonal extraction kernel.
    /// - `a`: Updated `n × n` sparse matrix in CSR format sharing the same sparsity pattern.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() != n` or `a.ncols() != n`.
    /// - [`LibreSparseError::NumericalBreakdown`] if any diagonal entry of `a` is zero or missing.
    /// - [`LibreSparseError::DeviceError`] if reading back the zero-diagonal flag fails.
    pub fn update_values(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_values")?;
        if a.nrows() != self.n || a.ncols() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "MulticolorGsSmoother::update_values",
                expected: self.n,
                actual: a.nrows(),
            });
        }
        if self.n == 0 {
            return Ok(());
        }
        let zero_flag = client.create_from_slice(u32::as_bytes(&[0u32]));
        let (cc, cd) = launch_config_1d(self.n);
        unsafe {
            extract_safe_inv_diag_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                self.inv_diag.as_array_arg(),
                BufferArg::from_raw_parts(zero_flag.clone(), 1),
                self.n as u32,
            );
        }
        let zbytes = client
            .read_one(zero_flag)
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        if *u32::from_bytes(&zbytes).first().unwrap_or(&0) != 0 {
            return Err(LibreSparseError::NumericalBreakdown {
                iteration: 0,
                reason: "MulticolorGsSmoother encountered a zero diagonal entry".to_string(),
            });
        }
        if self.a_clone.is_some() {
            self.a_clone = Some(CsrMatrix::from_raw_parts_unchecked(
                a.nrows(),
                a.ncols(),
                a.nnz(),
                a.row_ptr_handle().clone(),
                a.col_ind_handle().clone(),
                a.values_handle().clone(),
            ));
        }
        Ok(())
    }

    /// Borrows the underlying [`GraphColoring`] computed for `A`.
    ///
    /// # Returns
    ///
    /// Reference to the [`GraphColoring`] partitioning the rows into independent sets.
    #[inline]
    pub fn coloring(&self) -> &GraphColoring {
        &self.coloring
    }

    /// Returns the number of independent color classes in the graph coloring.
    ///
    /// # Returns
    ///
    /// Color count `C` (number of sequential kernel launches per forward or backward sweep).
    #[inline]
    pub fn num_colors(&self) -> usize {
        self.coloring.num_colors()
    }

    fn run_color_sweep(
        &self,
        client: &Client,
        a: &CsrMatrix<F>,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        reverse: bool,
    ) {
        let nc = self.coloring.num_colors();
        let omega = f64_to_f::<F>(self.config.omega);
        let offsets = self.coloring.color_offsets();
        for step in 0..nc {
            let c = if reverse { nc - 1 - step } else { step };
            let start = offsets[c];
            let count = offsets[c + 1] - start;
            if count == 0 {
                continue;
            }
            let (cc, cd) = launch_config_1d(count);
            unsafe {
                multicolor_sor_color_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    a.row_ptr_arg(),
                    a.col_ind_arg(),
                    a.values_arg(),
                    self.inv_diag.as_array_arg(),
                    b.as_array_arg(),
                    x.as_array_arg(),
                    self.coloring.color_rows_arg(),
                    InputScalar::new(omega, F::elem_type_native()),
                    start as u32,
                    count as u32,
                );
            }
        }
    }
}

impl<F: Float + CubeElement + num_traits::Float> Smoother<F> for MulticolorGsSmoother<F> {
    /// Applies `sweeps` multicolored Gauss-Seidel / SOR / SSOR sweeps on `A x = b`.
    ///
    /// Traverses color classes in forward order (`0..C`), reverse order (`C-1..=0`), or symmetric
    /// forward-then-backward order according to `direction`. All rows within a single color class
    /// update concurrently on the GPU.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a`, `b`, or `x` do not match the smoother
    ///   dimension `n`.
    fn smooth(
        &self,
        client: &Client,
        a: &CsrMatrix<F>,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        sweeps: usize,
        zero_initial: bool,
        direction: SweepDirection,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "smooth")?;
        if a.nrows() != self.n || b.len() != self.n || x.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "MulticolorGsSmoother::smooth",
                expected: self.n,
                actual: x.len(),
            });
        }
        if self.n == 0 || sweeps == 0 {
            return Ok(());
        }
        if zero_initial {
            zero_vec_in_place(client, x);
        }
        for _ in 0..sweeps {
            match direction {
                SweepDirection::Forward => self.run_color_sweep(client, a, b, x, false),
                SweepDirection::Backward => self.run_color_sweep(client, a, b, x, true),
                SweepDirection::Symmetric => {
                    self.run_color_sweep(client, a, b, x, false);
                    self.run_color_sweep(client, a, b, x, true);
                }
            }
        }
        Ok(())
    }
}

impl<F: Float + CubeElement + num_traits::Float> Preconditioner<F> for MulticolorGsSmoother<F> {
    /// Applies `config.apply_sweeps` zero-initial multicolored SSOR (when `symmetric_apply` is
    /// `true`) or forward SOR (when `symmetric_apply` is `false`) sweeps to compute `z ≈ A⁻¹ r`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if the smoother was created internally without a
    ///   retained handle to `A`.
    /// - [`LibreSparseError::DimensionMismatch`] if `r.len() != n` or `z.len() != n`.
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        let a = self.a_clone.as_ref().ok_or_else(|| {
            LibreSparseError::InvalidConfig(
                "MulticolorGsSmoother constructed without matrix reference cannot be used directly as Preconditioner".to_string(),
            )
        })?;
        let dir = if self.config.symmetric_apply {
            SweepDirection::Symmetric
        } else {
            SweepDirection::Forward
        };
        self.smooth(client, a, r, z, self.config.apply_sweeps, true, dir)
    }
}
