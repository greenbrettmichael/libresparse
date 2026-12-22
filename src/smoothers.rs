//! GPU-native smoothers, parallel graph multi-coloring, and spectral radius estimation.
//!
//! Designed for both standalone preconditioning (implementing [`Preconditioner`]) and
//! multi-level Algebraic Multigrid ([`AmgPreconditioner`](crate::AmgPreconditioner)) smoothing
//! with zero float atomics and full portability across CUDA, Vulkan SPIR-V, and WebGPU/WGSL:
//!
//! - [`L1JacobiSmoother`]: Unconditionally convergent $\ell_1$-Jacobi smoother / preconditioner
//!   ($D_{\ell_1, i} = \sum_j |A_{ij}|$, SpMV-only, zero triangular solve bottlenecks).
//! - [`ChebyshevSmoother`]: Symmetric 1st-kind polynomial Chebyshev smoother / preconditioner
//!   (pure SpMV + fused 3-term recurrence, SPD on SPD matrices, ideal for CUDA and WebGPU).
//! - [`MulticolorGsSmoother`]: Parallel multicolored Gauss-Seidel / SOR / symmetric SSOR smoother
//!   built on deterministic GPU Jones–Plassmann + First-Fit graph coloring ([`gpu_graph_coloring`]).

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

/// Direction of a smoother sweep (relevant for non-symmetric smoothers such as Gauss-Seidel / SOR
/// so that forward pre-smoothing paired with backward post-smoothing yields a symmetric AMG cycle).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweepDirection {
    /// Forward sweep (e.g., color classes `0..K`).
    Forward,
    /// Backward sweep (e.g., color classes `K-1..=0`).
    Backward,
    /// Symmetric sweep (forward followed by backward).
    Symmetric,
}

/// Trait for GPU-native iterative smoothers usable standalone or inside
/// [`AmgPreconditioner`](crate::AmgPreconditioner).
pub trait Smoother<R: Runtime, F: Float> {
    /// Perform `sweeps` smoothing iterations on $A x = b$.
    ///
    /// When `zero_initial` is `true`, `x` is treated as identically zero on entry (allowing
    /// smoothers to skip the initial SpMV and overwrite `x` directly without reading it).
    #[allow(clippy::too_many_arguments)]
    fn smooth(
        &self,
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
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
    row_ptr: &Array<i32>,
    values: &Array<F>,
    inv_l1: &mut Array<F>,
    nrows_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    let zero = F::new(0.0);
    let one = F::new(1.0);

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
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    inv_diag: &mut Array<F>,
    zero_flag: &mut Array<u32>,
    nrows_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    let zero = F::new(0.0);
    let one = F::new(1.0);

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
fn sqrt_abs_vec_kernel<F: Float>(src: &Array<F>, dst: &mut Array<F>, n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        dst[i] = F::sqrt(F::abs(src[i]));
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn init_deterministic_vec_kernel<F: Float>(out: &mut Array<F>, n_u32: u32) {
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
fn vec_mul_kernel<F: Float>(a: &Array<F>, b: &Array<F>, out: &mut Array<F>, n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        out[i] = a[i] * b[i];
        i += stride;
    }
}

#[cube(launch_unchecked)]
pub(crate) fn zero_vec_in_place_kernel<F: Float>(x: &mut Array<F>, n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let zero = F::new(0.0);
    while i < n {
        x[i] = zero;
        i += stride;
    }
}

pub(crate) fn zero_vec_in_place<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    x: &mut DeviceVec<R, F>,
) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        zero_vec_in_place_kernel::launch_unchecked::<F, R>(client, cc, cd, x.as_array_arg(), n as u32);
    }
}

#[inline]
pub(crate) fn f64_to_f<F: num_traits::Float>(v: f64) -> F {
    F::from(v).unwrap()
}

#[cube(launch_unchecked)]
fn scaled_hadamard_kernel<F: Float + CubeElement>(
    inv_d: &Array<F>,
    b: &Array<F>,
    x: &mut Array<F>,
    scale: F,
    n_u32: u32,
) {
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
    b: &Array<F>,
    ax: &Array<F>,
    inv_d: &Array<F>,
    x: &mut Array<F>,
    scale: F,
    n_u32: u32,
) {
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
    b: &Array<F>,
    inv_d: &Array<F>,
    d: &mut Array<F>,
    x: &mut Array<F>,
    c2: F,
    n_u32: u32,
) {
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
    b: &Array<F>,
    ax: &Array<F>,
    inv_d: &Array<F>,
    d: &mut Array<F>,
    x: &mut Array<F>,
    c2: F,
    n_u32: u32,
) {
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
    b: &Array<F>,
    ax: &Array<F>,
    inv_d: &Array<F>,
    d: &mut Array<F>,
    x: &mut Array<F>,
    c1: F,
    c2: F,
    n_u32: u32,
) {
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
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    colors_in: &Array<u32>,
    colors_out: &mut Array<u32>,
    remaining: &mut Array<Atomic<u32>>,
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
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    nonsym_flag: &mut Array<u32>,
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
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    inv_diag: &Array<F>,
    b: &Array<F>,
    x: &mut Array<F>,
    color_rows: &Array<i32>,
    omega: F,
    start_u32: u32,
    count_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let start_off = start_u32 as usize;
    let count = count_u32 as usize;
    let one = F::new(1.0);

    while idx < count {
        let row = color_rows[start_off + idx] as usize;
        let rs = row_ptr[row] as usize;
        let re = row_ptr[row + 1] as usize;
        let row_i32 = row as i32;
        let mut off_sum = F::new(0.0);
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

/// Estimate the largest eigenvalue $\hat{\lambda}_{\max}(D^{-1} A)$ on GPU via `num_steps`
/// iterations of deterministic symmetric Lanczos on the similar operator
/// $M = D^{-1/2} A D^{-1/2}$ (where `inv_diag` holds $D^{-1}$).
pub fn estimate_spectral_radius<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    inv_diag: &DeviceVec<R, F>,
    num_steps: usize,
) -> Result<f64> {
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
    let s = DeviceVec::<R, F>::uninit(client, n);
    unsafe {
        sqrt_abs_vec_kernel::launch_unchecked::<F, R>(
            client,
            cc.clone(),
            cd,
            inv_diag.as_array_arg(),
            s.as_array_arg(),
            n as u32,
        );
    }

    let mut q_cur = DeviceVec::<R, F>::uninit(client, n);
    let mut q_prev = DeviceVec::<R, F>::zeros(client, n);
    let mut w = DeviceVec::<R, F>::uninit(client, n);
    let tmp = DeviceVec::<R, F>::uninit(client, n);
    let mut aq = DeviceVec::<R, F>::uninit(client, n);

    unsafe {
        init_deterministic_vec_kernel::launch_unchecked::<F, R>(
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
            vec_mul_kernel::launch_unchecked::<F, R>(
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
            vec_mul_kernel::launch_unchecked::<F, R>(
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
        let alpha_k = dot(client, &q_cur, &w)?.to_host(client)?.to_f64().unwrap_or(0.0);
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

/// Result of deterministic GPU parallel graph multi-coloring ([`gpu_graph_coloring`]).
pub struct GraphColoring<R: Runtime> {
    n: usize,
    num_colors: usize,
    /// Host vector of 0-based color IDs (`0..num_colors`) per vertex.
    colors: Vec<u32>,
    /// Host prefix offsets into `color_rows` (`len == num_colors + 1`).
    color_offsets: Vec<usize>,
    /// Device buffer of row indices grouped by color (`len == n`).
    color_rows: Handle,
    _marker: PhantomData<R>,
}

impl<R: Runtime> GraphColoring<R> {
    /// Number of vertices colored.
    #[inline]
    pub fn len(&self) -> usize {
        self.n
    }

    /// Returns `true` if the colored graph has zero vertices.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Number of distinct independent color classes produced.
    #[inline]
    pub fn num_colors(&self) -> usize {
        self.num_colors
    }

    /// Per-vertex 0-based color assignments (`0..num_colors`).
    #[inline]
    pub fn colors(&self) -> &[u32] {
        &self.colors
    }

    /// Return a permutation `perm` (`perm[new_idx] = orig_idx`) grouping vertices by independent
    /// color class `0..num_colors` (ascending vertex index within each color).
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

    /// Prefix offsets into the packed color row array (`len == num_colors + 1`).
    #[inline]
    pub fn color_offsets(&self) -> &[usize] {
        &self.color_offsets
    }

    #[inline]
    pub(crate) fn color_rows_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.color_rows.clone(), self.n.max(1)) }
    }
}

/// Deterministic GPU parallel graph multi-coloring (Jones–Plassmann independent sets with
/// greedy First-Fit color assignment).
///
/// Guarantees that no two rows `i != j` connected by an edge (`A[i,j] != 0` or `A[j,i] != 0`)
/// share the same color. If `a` has a non-symmetric sparsity pattern, the adjacency graph
/// $A + A^T$ is formed automatically on GPU before coloring.
pub fn gpu_graph_coloring<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
) -> Result<GraphColoring<R>> {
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
        check_pattern_symmetric_kernel::launch_unchecked::<R>(
            client,
            cc.clone(),
            cd,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            ArrayArg::from_raw_parts(nonsym_flag.clone(), 1),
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
            jp_first_fit_color_kernel::launch_unchecked::<R>(
                client,
                cc.clone(),
                cd,
                adj.row_ptr_arg(),
                adj.col_ind_arg(),
                ArrayArg::from_raw_parts(colors_a.clone(), n),
                ArrayArg::from_raw_parts(colors_b.clone(), n),
                ArrayArg::from_raw_parts(zero_rem.clone(), 1),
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

/// GPU $\ell_1$-Jacobi smoother and preconditioner.
///
/// Uses row-wise $\ell_1$ diagonal $D_{\ell_1, i} = \sum_j |A_{ij}|$. For any SPD matrix $A$,
/// $D_{\ell_1} \succeq A$, guaranteeing unconditional convergence $\rho(I - D_{\ell_1}^{-1} A) < 1$
/// without spectral-radius estimation or tuning parameters.
///
/// Implements both [`Smoother`] (for multi-sweep AMG smoothing) and [`Preconditioner`] (for
/// standalone use in Krylov solvers such as [`pcg_solve`](crate::pcg_solve)).
pub struct L1JacobiSmoother<R: Runtime, F: Float> {
    n: usize,
    damping: f64,
    inv_l1_diag: DeviceVec<R, F>,
    scratch_ax: Handle,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> L1JacobiSmoother<R, F> {
    /// Construct an $\ell_1$-Jacobi smoother/preconditioner from a square [`CsrMatrix`] with
    /// default damping `1.0`.
    pub fn from_csr(client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<Self> {
        Self::from_csr_with_damping(client, a, 1.0)
    }

    /// Construct an $\ell_1$-Jacobi smoother/preconditioner with custom damping factor `damping > 0`.
    pub fn from_csr_with_damping(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        damping: f64,
    ) -> Result<Self> {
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
        let inv_l1_diag = DeviceVec::<R, F>::uninit(client, n);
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

    /// Recompute $D_{\ell_1}^{-1}$ on GPU with zero allocations after `a`'s values change.
    pub fn update_values(&mut self, client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<()> {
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
            extract_l1_inv_diag_kernel::launch_unchecked::<F, R>(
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

    /// Borrow the underlying device vector $D_{\ell_1}^{-1}$.
    #[inline]
    pub fn inv_l1_diagonal(&self) -> &DeviceVec<R, F> {
        &self.inv_l1_diag
    }

    /// Damping factor $\omega$.
    #[inline]
    pub fn damping(&self) -> f64 {
        self.damping
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> Smoother<R, F>
    for L1JacobiSmoother<R, F>
{
    fn smooth(
        &self,
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
        sweeps: usize,
        zero_initial: bool,
        _direction: SweepDirection,
    ) -> Result<()> {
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
        let mut ax = DeviceVec::<R, F>::from_handle(self.scratch_ax.clone(), self.n);

        for s in 0..sweeps {
            if s == 0 && zero_initial {
                unsafe {
                    scaled_hadamard_kernel::launch_unchecked::<F, R>(
                        client,
                        cc.clone(),
                        cd,
                        self.inv_l1_diag.as_array_arg(),
                        b.as_array_arg(),
                        x.as_array_arg(),
                        omega,
                        self.n as u32,
                    );
                }
            } else {
                csr_spmv(client, F::new(1.0), a, x, F::new(0.0), &mut ax)?;
                unsafe {
                    jacobi_update_kernel::launch_unchecked::<F, R>(
                        client,
                        cc.clone(),
                        cd,
                        b.as_array_arg(),
                        ax.as_array_arg(),
                        self.inv_l1_diag.as_array_arg(),
                        x.as_array_arg(),
                        omega,
                        self.n as u32,
                    );
                }
            }
        }
        Ok(())
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> Preconditioner<R, F>
    for L1JacobiSmoother<R, F>
{
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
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
            scaled_hadamard_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                self.inv_l1_diag.as_array_arg(),
                r.as_array_arg(),
                z.as_array_arg(),
                f64_to_f::<F>(self.damping),
                self.n as u32,
            );
        }
        Ok(())
    }
}

// ============================================================================
// Polynomial Chebyshev Smoother & Preconditioner
// ============================================================================

/// Configuration for [`ChebyshevSmoother`].
#[derive(Debug, Clone, Copy)]
pub struct ChebyshevConfig {
    /// Polynomial degree `m >= 1` (number of Chebyshev steps per sweep; typical: `2`–`4`).
    pub degree: usize,
    /// Lower spectral interval ratio `lower_ratio * lambda_max` (typical: `0.06`–`0.30`).
    pub lower_ratio: f64,
    /// Upper spectral safety factor `upper_safety * lambda_max` (typical: `1.1`).
    pub upper_safety: f64,
    /// Number of GPU Lanczos iterations used to estimate $\lambda_{\max}(D^{-1} A)$.
    pub lanczos_steps: usize,
    /// If `true`, use $\ell_1$-diagonal scaling instead of point diagonal $\operatorname{diag}(A)$.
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
/// Executes purely via `csr_spmv` and fused 1D vector updates with **zero triangular solves**,
/// **zero host synchronization**, and **zero allocations** during smoothing or preconditioning.
/// When $A$ is SPD and the upper bound exceeds $\lambda_{\max}(D^{-1} A)$, the resulting
/// operator is **strictly SPD** and safe to use inside [`pcg_solve`](crate::pcg_solve).
pub struct ChebyshevSmoother<R: Runtime, F: Float> {
    n: usize,
    config: ChebyshevConfig,
    lambda_max: f64,
    a_clone: Option<CsrMatrix<R, F>>,
    inv_diag: DeviceVec<R, F>,
    scratch_d: Handle,
    scratch_ax: Handle,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ChebyshevSmoother<R, F> {
    /// Build a Chebyshev smoother (for use with [`Smoother::smooth`] on a caller-owned `a`)
    /// using default [`ChebyshevConfig`].
    pub fn from_csr(client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<Self> {
        Self::from_csr_with_config(client, a, ChebyshevConfig::default())
    }

    /// Build a Chebyshev smoother with custom [`ChebyshevConfig`].
    pub fn from_csr_with_config(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        config: ChebyshevConfig,
    ) -> Result<Self> {
        Self::build_internal(client, a, config, true)
    }

    /// Build a lightweight Chebyshev smoother that does not retain a handle clone of `a`
    /// (for AMG levels that already own `a`).
    pub(crate) fn from_csr_for_amg(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        config: ChebyshevConfig,
    ) -> Result<Self> {
        Self::build_internal(client, a, config, false)
    }

    fn build_internal(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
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

        let inv_diag = DeviceVec::<R, F>::uninit(client, n);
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

    /// Recompute $D^{-1}$ and re-estimate $\lambda_{\max}(D^{-1} A)$ on GPU when matrix values
    /// change.
    pub fn update_values(&mut self, client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<()> {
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
                extract_l1_inv_diag_kernel::launch_unchecked::<F, R>(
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
                extract_safe_inv_diag_kernel::launch_unchecked::<F, R>(
                    client,
                    cc.clone(),
                    cd,
                    a.row_ptr_arg(),
                    a.col_ind_arg(),
                    a.values_arg(),
                    self.inv_diag.as_array_arg(),
                    ArrayArg::from_raw_parts(zero_flag.clone(), 1),
                    self.n as u32,
                );
            }
            let zbytes = client
                .read_one(zero_flag)
                .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
            if *u32::from_bytes(&zbytes).first().unwrap_or(&0) != 0 {
                // Fall back to l1 diagonal if any zero diagonal entry is present.
                unsafe {
                    extract_l1_inv_diag_kernel::launch_unchecked::<F, R>(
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

    /// Estimated largest eigenvalue $\hat{\lambda}_{\max}(D^{-1} A)$.
    #[inline]
    pub fn lambda_max(&self) -> f64 {
        self.lambda_max
    }

    /// Active Chebyshev configuration.
    #[inline]
    pub fn config(&self) -> ChebyshevConfig {
        self.config
    }

    /// Execute one degree-`m` Chebyshev polynomial application on $A x = b$.
    fn apply_chebyshev_cycle(
        &self,
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
        zero_initial: bool,
    ) -> Result<()> {
        let lam_hi = (self.config.upper_safety * self.lambda_max).max(1e-12);
        let lam_lo = (self.config.lower_ratio * self.lambda_max).clamp(1e-14, 0.99 * lam_hi);

        let theta = 0.5 * (lam_hi + lam_lo);
        let delta = 0.5 * (lam_hi - lam_lo);
        let sigma1 = theta / delta;
        let mut rho_prev = 1.0 / sigma1;

        let (cc, cd) = launch_config_1d(self.n);
        let d = DeviceVec::<R, F>::from_handle(self.scratch_d.clone(), self.n);
        let mut ax = DeviceVec::<R, F>::from_handle(self.scratch_ax.clone(), self.n);

        // k = 0: d_0 = (1 / theta) * D^{-1} * (b - A x_0), x_1 = x_0 + d_0
        let inv_theta = f64_to_f::<F>(1.0 / theta);
        if zero_initial {
            unsafe {
                chebyshev_step0_zero_kernel::launch_unchecked::<F, R>(
                    client,
                    cc.clone(),
                    cd,
                    b.as_array_arg(),
                    self.inv_diag.as_array_arg(),
                    d.as_array_arg(),
                    x.as_array_arg(),
                    inv_theta,
                    self.n as u32,
                );
            }
        } else {
            csr_spmv(client, F::new(1.0), a, x, F::new(0.0), &mut ax)?;
            unsafe {
                chebyshev_step0_kernel::launch_unchecked::<F, R>(
                    client,
                    cc.clone(),
                    cd,
                    b.as_array_arg(),
                    ax.as_array_arg(),
                    self.inv_diag.as_array_arg(),
                    d.as_array_arg(),
                    x.as_array_arg(),
                    inv_theta,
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
                chebyshev_step_k_kernel::launch_unchecked::<F, R>(
                    client,
                    cc.clone(),
                    cd,
                    b.as_array_arg(),
                    ax.as_array_arg(),
                    self.inv_diag.as_array_arg(),
                    d.as_array_arg(),
                    x.as_array_arg(),
                    c1,
                    c2,
                    self.n as u32,
                );
            }
            rho_prev = rho_k;
        }
        Ok(())
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> Smoother<R, F>
    for ChebyshevSmoother<R, F>
{
    fn smooth(
        &self,
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
        sweeps: usize,
        zero_initial: bool,
        _direction: SweepDirection,
    ) -> Result<()> {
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

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> Preconditioner<R, F>
    for ChebyshevSmoother<R, F>
{
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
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

/// Configuration for [`MulticolorGsSmoother`].
#[derive(Debug, Clone, Copy)]
pub struct MulticolorGsConfig {
    /// Relaxation parameter $\omega \in (0, 2)$ (`1.0` = Gauss-Seidel, `> 1.0` = SOR).
    pub omega: f64,
    /// Number of sweeps performed by [`Preconditioner::apply`] (each sweep is symmetric SSOR
    /// when `symmetric_apply` is `true`, guaranteeing an SPD preconditioner for PCG).
    pub apply_sweeps: usize,
    /// If `true`, [`Preconditioner::apply`] runs forward + backward (symmetric SSOR) so the
    /// resulting operator is SPD for SPD matrices.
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
/// Uses [`gpu_graph_coloring`] to partition rows into independent color classes so all rows
/// within a color class update simultaneously on GPU with zero races and zero atomics.
pub struct MulticolorGsSmoother<R: Runtime, F: Float> {
    n: usize,
    config: MulticolorGsConfig,
    coloring: GraphColoring<R>,
    inv_diag: DeviceVec<R, F>,
    a_clone: Option<CsrMatrix<R, F>>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> MulticolorGsSmoother<R, F> {
    /// Analyze the graph coloring of `a` on GPU and construct a Gauss-Seidel (`omega = 1.0`)
    /// smoother / SSOR preconditioner.
    pub fn from_csr(client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<Self> {
        Self::from_csr_with_config(client, a, MulticolorGsConfig::default())
    }

    /// Analyze the graph coloring of `a` on GPU and construct a SOR/SSOR smoother with custom
    /// [`MulticolorGsConfig`].
    pub fn from_csr_with_config(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        config: MulticolorGsConfig,
    ) -> Result<Self> {
        Self::build_internal(client, a, config, true)
    }

    pub(crate) fn from_csr_for_amg(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        config: MulticolorGsConfig,
    ) -> Result<Self> {
        Self::build_internal(client, a, config, false)
    }

    fn build_internal(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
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
        let inv_diag = DeviceVec::<R, F>::uninit(client, n);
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

    /// Recompute $D^{-1}$ on GPU with zero re-coloring when matrix values change with fixed
    /// sparsity pattern.
    pub fn update_values(&mut self, client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<()> {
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
            extract_safe_inv_diag_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                self.inv_diag.as_array_arg(),
                ArrayArg::from_raw_parts(zero_flag.clone(), 1),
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

    /// Borrow the underlying [`GraphColoring`].
    #[inline]
    pub fn coloring(&self) -> &GraphColoring<R> {
        &self.coloring
    }

    /// Number of independent color classes.
    #[inline]
    pub fn num_colors(&self) -> usize {
        self.coloring.num_colors()
    }

    fn run_color_sweep(
        &self,
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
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
                multicolor_sor_color_kernel::launch_unchecked::<F, R>(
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
                    omega,
                    start as u32,
                    count as u32,
                );
            }
        }
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> Smoother<R, F>
    for MulticolorGsSmoother<R, F>
{
    fn smooth(
        &self,
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
        sweeps: usize,
        zero_initial: bool,
        direction: SweepDirection,
    ) -> Result<()> {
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

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> Preconditioner<R, F>
    for MulticolorGsSmoother<R, F>
{
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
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
