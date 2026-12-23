//! Variance-reduced GPU stochastic trace and diagonal estimation (`Hutch++`, `XTrace`, `XDiag`).
//!
//! Works across CUDA, Vulkan (`wgpu-spirv`), and WebGPU/WGSL (`wgpu`) for any sparse, dense, or
//! matrix-free [`LinearOperator`] (and non-symmetric [`RectangularOperator`] for `XDiag`).
//!
//! # Algorithms
//! - **[`hutchpp_trace`]**: Variance-reduced `Hutch++` estimator (Meyer, Musco, Musco, Woodruff
//!   2021) for $\operatorname{tr}(A)$ of any square symmetric or non-symmetric operator $A$.
//!   Splits a matvec budget into a randomized range-finder sketch $Q = \operatorname{orth}(A S)$
//!   (exact trace $\operatorname{tr}(Q^T A Q)$) plus deflated Rademacher/Gaussian/Spherical
//!   Hutchinson probes on $(I - Q Q^T) A (I - Q Q^T)$, achieving $O(1/\varepsilon)$ matvec
//!   complexity instead of $O(1/\varepsilon^2)$ for plain Hutchinson.
//! - **[`hutchpp_trace_fun`] / [`hutchpp_trace_fun_with`]**: Variance-reduced `Hutch++` +
//!   GPU-batched Stochastic Lanczos Quadrature (SLQ) for implicit symmetric matrix-function
//!   traces $\operatorname{tr}(f(A))$ — including $\log\det(A) = \operatorname{tr}(\ln A)$,
//!   $\operatorname{tr}(\exp(t A))$, $\operatorname{tr}(A^{-1})$, $\operatorname{tr}(A^{1/2})$,
//!   Schatten $p$-norms $\operatorname{tr}(A^p)$, von Neumann entropy $-\operatorname{tr}(A \ln A)$,
//!   and arbitrary scalar functions $f : \mathbb{R} \to \mathbb{R}$. Runs zero-host-sync batched
//!   3-term Lanczos over all $(k + g)$ basis and probe vectors simultaneously via BLAS-3
//!   `apply_mat`.
//! - **[`hutchpp_trace_expmv`]**: Variance-reduced `Hutch++` for general (possibly non-symmetric)
//!   matrix exponential traces $\operatorname{tr}(\exp(t A))$ using Expokit adaptive Krylov
//!   [`expmv`] / [`expmv_symmetric`].
//! - **[`xtrace`]**: Exchangeable leave-one-out `XTrace` estimator (Epperly, Tropp, Webber 2024,
//!   Alg. 2.1) using rank-1 QR downdating $S = \operatorname{cnorm}(R^{-T})$ to reuse all $s$
//!   sketch vectors simultaneously for both subspace deflation and probe estimation ($2s$ matvecs
//!   total). Works for symmetric and non-symmetric square operators, with exact zero variance on
//!   $c I$ (under `Sphere` / `Gaussian` probes) and exact recovery whenever $\operatorname{rank}(A) < s$.
//! - **[`xtrace_diag`] / [`xtrace_diag_nonsym`]**: Joint exchangeable `XTrace` + `XDiag`
//!   (Epperly, Tropp, Webber 2024, Alg. 3.1) computing both $\widehat{\operatorname{tr}}(A)$ and
//!   $\widehat{\operatorname{diag}}(A)$ (with per-entry empirical standard errors on GPU) from a
//!   single $2s$-matvec pass.
//!
//! All GPU kernels are strictly portable across CUDA, Vulkan (`wgpu-spirv`), and WebGPU/WGSL
//! (`wgpu`): pure-`u32` PRNG and indexing (no `u64`), zero float atomics, `<= 6` storage buffers
//! per kernel, and workgroup reductions via [`crate::blas1::block_reduce_sum`].

use core::mem::size_of;
use std::sync::atomic::{AtomicUsize, Ordering};

use cubecl::prelude::*;

use crate::blas1::{block_reduce_sum, plane_reduce_params};
use crate::blas3::gemm;
use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::matfun::{ExpmvConfig, expmv, expmv_symmetric};
use crate::spectral_common::{
    cpu_small_svd, cpu_sym_eigen, dense_to_f64_col_major, f64_col_major_to_dense, f64_to_scalar,
    random_gaussian_matrix, scalar_eps, thin_qr_orthonormalize, thin_qr_orthonormalize_host_r,
};
use crate::traits::{LinearOperator, RectangularOperator};
use crate::types::{DeviceVec, MAX_GRID_BLOCKS, launch_config_1d};

const REDUCE_BLOCK_SIZE: u32 = 256;

// ============================================================================
// Public Configuration & Result Types
// ============================================================================

/// Isotropic random probe distribution for stochastic trace and diagonal estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProbeDistribution {
    /// i.i.d. Rademacher `{-1, +1}` entries. Optimal variance on diagonal matrices and
    /// recommended for `Hutch++` and `XDiag`.
    Rademacher,
    /// i.i.d. standard normal `N(0, 1)` entries. Orthogonally invariant.
    Gaussian,
    /// Uniformly random vectors on the sphere of radius $\sqrt{n}$:
    /// $\omega = \sqrt{n}\, g / \|g\|_2$. Orthogonally invariant with exact $\|\omega\|_2^2 = n$;
    /// recommended for `XTrace` (gives exact zero variance on $c I$).
    Sphere,
}

/// Built-in scalar matrix functions $f(\lambda)$ for symmetric implicit trace estimation
/// $\operatorname{tr}(f(A))$ via [`hutchpp_trace_fun`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MatrixFunction {
    /// Natural logarithm $\ln(\lambda)$ (for SPD $A$: $\operatorname{tr}(\ln A) = \log\det(A)$).
    Log,
    /// Scaled matrix exponential $\exp(t \lambda)$ (e.g., Estrada index at $t = 1$, heat kernel
    /// trace at $t < 0$).
    Exp(f64),
    /// Matrix inverse $\lambda^{-1}$ ($\operatorname{tr}(A^{-1})$).
    Inv,
    /// Matrix square root $\sqrt{\lambda}$ (for SPSD $A$).
    Sqrt,
    /// Real power $\lambda^p$ (e.g., Schatten $p$-norm $\operatorname{tr}(A^p)$).
    Pow(f64),
    /// Von Neumann entropy density $-\lambda \ln(\lambda)$ for $\lambda > 0$ (`0` for $\lambda \le 0$).
    Entropy,
}

impl MatrixFunction {
    /// Evaluate $f(x)$ at a real eigenvalue $x$.
    #[inline]
    pub fn eval(self, x: f64) -> f64 {
        match self {
            MatrixFunction::Log => x.ln(),
            MatrixFunction::Exp(t) => (t * x).exp(),
            MatrixFunction::Inv => 1.0 / x,
            MatrixFunction::Sqrt => x.sqrt(),
            MatrixFunction::Pow(p) => x.powf(p),
            MatrixFunction::Entropy => {
                if x > 0.0 {
                    -x * x.ln()
                } else {
                    0.0
                }
            }
        }
    }

    /// Whether sketching $f(A) S$ is preferred over cheaper $A S$ range finding.
    ///
    /// Returns `true` when small eigenvalues of $A$ dominate $|f(\lambda)|$ (e.g. `Log`, `Inv`,
    /// `Exp(t < 0)`, `Pow(p < 0)`).
    #[inline]
    pub fn prefers_function_sketch(self) -> bool {
        match self {
            MatrixFunction::Log | MatrixFunction::Inv => true,
            MatrixFunction::Exp(t) => t < 0.0,
            MatrixFunction::Pow(p) => p < 0.0,
            MatrixFunction::Sqrt | MatrixFunction::Entropy => false,
        }
    }
}

/// Configuration for [`hutchpp_trace`] and [`hutchpp_trace_expmv`].
#[derive(Debug, Clone, Copy)]
pub struct HutchppConfig {
    /// Randomized range-finder subspace dimension $k$.
    ///
    /// Uses `(2 + power_iters) * sketch_dim` operator matvecs for the exact low-rank trace
    /// $\operatorname{tr}(Q^T A Q)$. Setting `sketch_dim = 0` reduces to plain Hutchinson.
    pub sketch_dim: usize,
    /// Number of deflated Hutchinson probe vectors $g$ (uses `num_probes` matvecs).
    pub num_probes: usize,
    /// Optional subspace power iterations $q$ applied during range finding (default `0`).
    pub power_iters: usize,
    /// Random probe distribution (default [`ProbeDistribution::Rademacher`]).
    pub distribution: ProbeDistribution,
    /// Deterministic PRNG seed for GPU probe generation.
    pub seed: u64,
}

impl HutchppConfig {
    /// Default deterministic PRNG seed for `Hutch++`.
    pub const DEFAULT_SEED: u64 = 0x4855_5443_4850_5031;

    /// Create a `Hutch++` configuration with explicit `sketch_dim` ($k$) and `num_probes` ($g$).
    pub fn new(sketch_dim: usize, num_probes: usize) -> Self {
        Self {
            sketch_dim,
            num_probes,
            power_iters: 0,
            distribution: ProbeDistribution::Rademacher,
            seed: Self::DEFAULT_SEED,
        }
    }

    /// Create a textbook Meyer–Musco–Musco–Woodruff (2021) 1/3 split `Hutch++` configuration
    /// from a total matvec budget $m$: $k = \lfloor m / 3 \rfloor$, $g = m - 2k$.
    pub fn from_budget(total_matvecs: usize) -> Self {
        let (k, g) = if total_matvecs < 3 {
            (0, total_matvecs.max(1))
        } else {
            let k = total_matvecs / 3;
            let g = total_matvecs - 2 * k;
            (k, g)
        };
        Self::new(k, g)
    }

    /// Set the number of range-finder power iterations $q$ (`0` = single sketch pass).
    pub fn with_power_iters(mut self, power_iters: usize) -> Self {
        self.power_iters = power_iters;
        self
    }

    /// Set the probe distribution (`Rademacher`, `Gaussian`, or `Sphere`).
    pub fn with_distribution(mut self, distribution: ProbeDistribution) -> Self {
        self.distribution = distribution;
        self
    }

    /// Set the deterministic PRNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    fn validate(&self, n: usize, ctx: &'static str) -> Result<()> {
        if n == 0 {
            return Err(LibreSparseError::EmptyInput(ctx));
        }
        if self.sketch_dim == 0 && self.num_probes == 0 {
            return Err(LibreSparseError::InvalidConfig(format!(
                "{ctx}: sketch_dim and num_probes cannot both be 0"
            )));
        }
        Ok(())
    }
}

impl Default for HutchppConfig {
    fn default() -> Self {
        Self::from_budget(90)
    }
}

/// Configuration for symmetric implicit matrix-function trace estimation via
/// [`hutchpp_trace_fun`] and [`hutchpp_trace_fun_with`].
#[derive(Debug, Clone, Copy)]
pub struct MatrixFunTraceConfig {
    /// Underlying `Hutch++` configuration (`sketch_dim`, `num_probes`, `distribution`, `seed`).
    pub hutchpp: HutchppConfig,
    /// Number of Lanczos Gauss quadrature steps $m$ per vector (default `30`; exact for
    /// polynomials of degree $\le 2m - 1$).
    pub lanczos_steps: usize,
    /// Whether to build the deflation subspace $Q$ by sketching $f(A) S$ via 2-pass batched
    /// Lanczos (`Some(true)`) or cheaper $A S$ (`Some(false)`). `None` (default) auto-selects
    /// based on [`MatrixFunction::prefers_function_sketch`] (and `true` for arbitrary closures).
    pub sketch_function: Option<bool>,
}

impl MatrixFunTraceConfig {
    /// Create a matrix-function trace configuration from an existing [`HutchppConfig`].
    pub fn new(hutchpp: HutchppConfig) -> Self {
        Self {
            hutchpp,
            lanczos_steps: 30,
            sketch_function: None,
        }
    }

    /// Create a configuration with `sketch_dim`, `num_probes`, and `lanczos_steps`.
    pub fn with_dims(sketch_dim: usize, num_probes: usize, lanczos_steps: usize) -> Self {
        Self {
            hutchpp: HutchppConfig::new(sketch_dim, num_probes),
            lanczos_steps,
            sketch_function: None,
        }
    }

    /// Set the number of Lanczos quadrature steps $m$.
    pub fn with_lanczos_steps(mut self, lanczos_steps: usize) -> Self {
        self.lanczos_steps = lanczos_steps;
        self
    }

    /// Override whether the range-finder sketches $f(A) S$ (`Some(true)`) or $A S$ (`Some(false)`).
    pub fn with_sketch_function(mut self, sketch_function: Option<bool>) -> Self {
        self.sketch_function = sketch_function;
        self
    }

    /// Set the underlying probe distribution.
    pub fn with_distribution(mut self, distribution: ProbeDistribution) -> Self {
        self.hutchpp.distribution = distribution;
        self
    }

    /// Set the deterministic PRNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.hutchpp.seed = seed;
        self
    }

    fn validate(&self, n: usize, ctx: &'static str) -> Result<()> {
        self.hutchpp.validate(n, ctx)?;
        if self.lanczos_steps == 0 {
            return Err(LibreSparseError::InvalidConfig(format!(
                "{ctx}: lanczos_steps must be >= 1"
            )));
        }
        Ok(())
    }
}

impl Default for MatrixFunTraceConfig {
    fn default() -> Self {
        Self::new(HutchppConfig::new(20, 20))
    }
}

/// Configuration for [`xtrace`], [`xtrace_diag`], and [`xtrace_diag_nonsym`].
#[derive(Debug, Clone, Copy)]
pub struct XTraceConfig {
    /// Number of exchangeable test vectors $s$ (uses at most $2 s$ matvecs: $s$ for $A \Omega$
    /// and $r \le s$ for $A Q$ / $A^T Q$).
    pub num_samples: usize,
    /// Random test vector distribution.
    ///
    /// [`XTraceConfig::new`] defaults to [`ProbeDistribution::Sphere`] (orthogonally invariant,
    /// exact zero variance on $c I$ for `XTrace`). [`XTraceConfig::for_diag`] defaults to
    /// [`ProbeDistribution::Rademacher`].
    pub distribution: ProbeDistribution,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl XTraceConfig {
    /// Default deterministic PRNG seed for `XTrace` / `XDiag`.
    pub const DEFAULT_SEED: u64 = 0x5854_5241_4345_3234;

    /// Create an `XTrace` configuration with `num_samples` ($s$) spherical test vectors
    /// (total budget $\le 2 s$ matvecs).
    pub fn new(num_samples: usize) -> Self {
        Self {
            num_samples,
            distribution: ProbeDistribution::Sphere,
            seed: Self::DEFAULT_SEED,
        }
    }

    /// Create an `XDiag` / `XTrace+XDiag` configuration with `num_samples` ($s$) Rademacher test
    /// vectors (total budget $\le 2 s$ matvecs).
    pub fn for_diag(num_samples: usize) -> Self {
        Self {
            num_samples,
            distribution: ProbeDistribution::Rademacher,
            seed: Self::DEFAULT_SEED,
        }
    }

    /// Create an `XTrace` configuration from a total matvec budget $m$ ($s = \max(1, \lfloor m/2 \rfloor)$).
    pub fn from_budget(total_matvecs: usize) -> Self {
        Self::new((total_matvecs / 2).max(1))
    }

    /// Set the test vector distribution (`Rademacher`, `Gaussian`, or `Sphere`).
    pub fn with_distribution(mut self, distribution: ProbeDistribution) -> Self {
        self.distribution = distribution;
        self
    }

    /// Set the deterministic PRNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    fn validate(&self, n: usize, ctx: &'static str) -> Result<()> {
        if n == 0 {
            return Err(LibreSparseError::EmptyInput(ctx));
        }
        if self.num_samples == 0 {
            return Err(LibreSparseError::InvalidConfig(format!(
                "{ctx}: num_samples must be >= 1"
            )));
        }
        Ok(())
    }
}

impl Default for XTraceConfig {
    fn default() -> Self {
        Self::new(45)
    }
}

/// Output of stochastic trace estimators ([`hutchpp_trace`], [`hutchpp_trace_fun`],
/// [`hutchpp_trace_expmv`], [`xtrace`]).
#[derive(Debug, Clone)]
pub struct TraceResult {
    /// Estimated trace $\widehat{\operatorname{tr}}(A)$ (or $\widehat{\operatorname{tr}}(f(A))$).
    pub trace: f64,
    /// Empirical standard error of the estimate.
    pub std_error: f64,
    /// Exact low-rank trace component (mean $\operatorname{tr}(P_{-i} A)$ for `XTrace`,
    /// $\operatorname{tr}(Q^T A Q)$ for `Hutch++`).
    pub low_rank_trace: f64,
    /// Stochastic residual trace component.
    pub residual_trace: f64,
    /// Total number of operator matvecs (`A * v`) performed.
    pub matvecs: usize,
    /// Effective subspace rank used for variance reduction.
    pub sketch_rank: usize,
}

/// Output of joint exchangeable trace and diagonal estimation ([`xtrace_diag`],
/// [`xtrace_diag_nonsym`]).
pub struct XTraceDiagResult<R: Runtime, F: Float> {
    /// Exchangeable `XTrace` estimate of $\operatorname{tr}(A)$.
    pub trace: f64,
    /// Empirical standard error of `trace`.
    pub trace_std_error: f64,
    /// GPU-resident `XDiag` estimate of $\operatorname{diag}(A)$ (length $n$).
    pub diag: DeviceVec<R, F>,
    /// GPU-resident per-entry empirical standard error of `diag` (length $n$).
    pub diag_std_error: DeviceVec<R, F>,
    /// Total number of operator matvecs performed ($\le 2 s$).
    pub matvecs: usize,
    /// Effective numerical rank of the sketch $Y = A \Omega$.
    pub sketch_rank: usize,
}

// ============================================================================
// Portable GPU Kernels (CUDA + Vulkan SPIR-V + WebGPU WGSL)
// ============================================================================

#[cube]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16u32;
    x *= 0x7feb_352du32;
    x ^= x >> 15u32;
    x *= 0x846c_a68bu32;
    x ^= x >> 16u32;
    x
}

/// Deterministic GPU Rademacher `{-1, +1}` fill for a column-major matrix (`nrows x ncols`, `ld`).
#[cube(launch_unchecked)]
fn fill_rademacher_mat_kernel<F: Float>(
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
    let pos_one = F::new(1.0);
    let neg_one = F::new(-1.0);

    while idx < total {
        let col = idx / m;
        let row = idx - col * m;
        let i = idx as u32;
        let h = hash_u32(i ^ seed_lo ^ hash_u32(seed_hi + i * 0x9e37_79b9u32));
        let bit = h & 1u32;
        let val = if bit == 0u32 { pos_one } else { neg_one };
        out[row + col * ld] = val;
        idx += stride;
    }
}

/// Normalize every column `c` of `mat` (`n x k`, `ld`) in-place to Euclidean norm `radius`.
/// 1 CTA per column (`CubeCount::Static(k, 1, 1)`).
#[cube(launch_unchecked)]
fn normalize_cols_radius_kernel<F: Float + CubeElement>(
    mat: &mut Array<F>,
    n_u32: u32,
    ld_u32: u32,
    radius: F,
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

    let sum_sq = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    let mut shared_scale = SharedMemory::<F>::new(1usize);
    if tid == 0 {
        let nrm = F::sqrt(sum_sq);
        shared_scale[0] = if nrm > F::new(0.0) {
            radius / nrm
        } else {
            F::new(0.0)
        };
    }
    sync_cube();
    let scale = shared_scale[0];

    let mut row2 = tid;
    while row2 < n {
        mat[base + row2] *= scale;
        row2 += block_size;
    }
}

/// Fill an `n x n` column-major identity matrix on GPU.
#[cube(launch_unchecked)]
fn fill_identity_mat_kernel<F: Float>(out: &mut Array<F>, n_u32: u32, ld_u32: u32) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;
    let total = n * n;
    let zero = F::new(0.0);
    let one = F::new(1.0);

    while idx < total {
        let col = idx / n;
        let row = idx - col * n;
        out[row + col * ld] = if row == col { one } else { zero };
        idx += stride;
    }
}

/// Extract diagonal entries `out[i] = mat[i + i * ld]` from a square `n x n` matrix.
#[cube(launch_unchecked)]
fn extract_diag_kernel<F: Float>(
    mat: &Array<F>,
    out: &mut Array<F>,
    n_u32: u32,
    ld_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;

    while i < n {
        out[i] = mat[i + i * ld];
        i += stride;
    }
}

/// Compute per-column dot products `out[c] = sum_{i=0..n-1} a[i, c] * b[i, c]`.
/// 1 CTA per column (`CubeCount::Static(k, 1, 1)`).
#[cube(launch_unchecked)]
fn col_dots_kernel<F: Float>(
    a: &Array<F>,
    b: &Array<F>,
    out: &mut Array<F>,
    n_u32: u32,
    ld_a_u32: u32,
    ld_b_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let col = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let n = n_u32 as usize;
    let base_a = col * (ld_a_u32 as usize);
    let base_b = col * (ld_b_u32 as usize);

    let mut acc = F::new(0.0);
    let mut row = tid;
    while row < n {
        acc += a[base_a + row] * b[base_b + row];
        row += block_size;
    }

    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if tid == 0 {
        out[col] = total;
    }
}

/// Compute per-column squared norms `out[c] = sum_{i=0..n-1} a[i, c]^2`.
#[cube(launch_unchecked)]
fn col_norm_sq_kernel<F: Float>(
    a: &Array<F>,
    out: &mut Array<F>,
    n_u32: u32,
    ld_a_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let col = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let n = n_u32 as usize;
    let base_a = col * (ld_a_u32 as usize);

    let mut acc = F::new(0.0);
    let mut row = tid;
    while row < n {
        let v = a[base_a + row];
        acc += v * v;
        row += block_size;
    }

    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if tid == 0 {
        out[col] = total;
    }
}

/// Compute row-wise inner product `out[row] = sum_{j=0..r-1} q[row, j] * z[row, j]`.
#[cube(launch_unchecked)]
fn rowwise_dot_kernel<F: Float>(
    q: &Array<F>,
    z: &Array<F>,
    out: &mut Array<F>,
    n_u32: u32,
    r_u32: u32,
    ld_q_u32: u32,
    ld_z_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let r = r_u32 as usize;
    let ld_q = ld_q_u32 as usize;
    let ld_z = ld_z_u32 as usize;

    while row < n {
        let mut acc = F::new(0.0);
        let mut j = 0usize;
        while j < r {
            acc += q[row + j * ld_q] * z[row + j * ld_z];
            j += 1usize;
        }
        out[row] = acc;
        row += stride;
    }
}

/// Finalize `XDiag` diagonal estimate and per-entry empirical standard error on GPU.
///
/// Expects `diag_out` pre-initialized to `base[k] = sum_j Q[k, j] * Z[k, j]`.
/// For each row `k` and sample `i in 0..s`:
///   `delta_{k, i} = c[i] * omega[k, i] * u[k, i] - u[k, i] * v[k, i]`
/// Adds `mean_i(delta_{k, i})` to `diag_out[k]` and writes
/// `se_out[k] = sqrt(sum_i (delta_{k, i} - mean)^2 / (s * (s - 1)))`.
///
/// Uses 6 storage buffers (strictly WebGPU/WGSL-safe).
#[cube(launch_unchecked)]
fn xdiag_stats_kernel<F: Float>(
    u: &Array<F>,
    v: &Array<F>,
    omega: &Array<F>,
    c_vec: &Array<F>,
    diag_out: &mut Array<F>,
    se_out: &mut Array<F>,
    n_u32: u32,
    s_u32: u32,
    ld_u_u32: u32,
    ld_v_u32: u32,
    ld_o_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let s = s_u32 as usize;
    let ld_u = ld_u_u32 as usize;
    let ld_v = ld_v_u32 as usize;
    let ld_o = ld_o_u32 as usize;
    let inv_s = F::new(1.0) / F::cast_from(s_u32);
    let denom = if s > 1usize {
        F::cast_from(s_u32) * F::cast_from(s_u32 - 1u32)
    } else {
        F::new(1.0)
    };

    while row < n {
        let mut sum = F::new(0.0);
        let mut i = 0usize;
        while i < s {
            let uki = u[row + i * ld_u];
            let vki = v[row + i * ld_v];
            let oki = omega[row + i * ld_o];
            let ci = c_vec[i];
            sum += uki * (ci * oki - vki);
            i += 1usize;
        }
        let mean = sum * inv_s;
        diag_out[row] += mean;

        if s > 1usize {
            let mut sum_sq = F::new(0.0);
            let mut j = 0usize;
            while j < s {
                let ukj = u[row + j * ld_u];
                let vkj = v[row + j * ld_v];
                let okj = omega[row + j * ld_o];
                let cj = c_vec[j];
                let d = ukj * (cj * okj - vkj) - mean;
                sum_sq += d * d;
                j += 1usize;
            }
            se_out[row] = F::sqrt(sum_sq / denom);
        } else {
            se_out[row] = F::new(0.0);
        }
        row += stride;
    }
}

/// Concatenate `[a, b]` column-wise into `out` (`n x (ka + kb)`).
#[cube(launch_unchecked)]
fn concat_cols_kernel<F: Float>(
    a: &Array<F>,
    b: &Array<F>,
    out: &mut Array<F>,
    n_u32: u32,
    ka_u32: u32,
    kb_u32: u32,
    ld_a_u32: u32,
    ld_b_u32: u32,
    ld_out_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let ka = ka_u32 as usize;
    let k_tot = ka + (kb_u32 as usize);
    let total = n * k_tot;
    let ld_a = ld_a_u32 as usize;
    let ld_b = ld_b_u32 as usize;
    let ld_out = ld_out_u32 as usize;

    while idx < total {
        let col = idx / n;
        let row = idx - col * n;
        let val = if col < ka {
            a[row + col * ld_a]
        } else {
            b[row + (col - ka) * ld_b]
        };
        out[row + col * ld_out] = val;
        idx += stride;
    }
}

/// Batched Lanczos initialization: compute column norms `init_norms[c] = ||b_in[:, c]||_2`
/// and normalize `v_cur[:, c] = b_in[:, c] / init_norms[c]` (0 if norm is 0).
/// 1 CTA per column (`CubeCount::Static(b, 1, 1)`).
#[cube(launch_unchecked)]
fn lanczos_init_normalize_kernel<F: Float>(
    b_in: &Array<F>,
    v_cur: &mut Array<F>,
    init_norms: &mut Array<F>,
    n_u32: u32,
    ld_b_u32: u32,
    ld_v_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let col = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let n = n_u32 as usize;
    let base_b = col * (ld_b_u32 as usize);
    let base_v = col * (ld_v_u32 as usize);

    let mut acc = F::new(0.0);
    let mut row = tid;
    while row < n {
        let val = b_in[base_b + row];
        acc += val * val;
        row += block_size;
    }
    let sum_sq = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    let mut shared_inv = SharedMemory::<F>::new(1usize);
    if tid == 0 {
        let nrm = F::sqrt(sum_sq);
        init_norms[col] = nrm;
        shared_inv[0] = if nrm > F::new(0.0) {
            F::new(1.0) / nrm
        } else {
            F::new(0.0)
        };
    }
    sync_cube();
    let inv = shared_inv[0];

    let mut row2 = tid;
    while row2 < n {
        v_cur[base_v + row2] = b_in[base_b + row2] * inv;
        row2 += block_size;
    }
}

/// Batched Lanczos step: compute `alphas[step * b + col] = <v_cur[:, col], w[:, col]>`.
#[cube(launch_unchecked)]
fn lanczos_alpha_store_kernel<F: Float>(
    v_cur: &Array<F>,
    w: &Array<F>,
    alphas: &mut Array<F>,
    step_u32: u32,
    b_u32: u32,
    n_u32: u32,
    ld_v_u32: u32,
    ld_w_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let col = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let n = n_u32 as usize;
    let b = b_u32 as usize;
    let step = step_u32 as usize;
    let base_v = col * (ld_v_u32 as usize);
    let base_w = col * (ld_w_u32 as usize);

    let mut acc = F::new(0.0);
    let mut row = tid;
    while row < n {
        acc += v_cur[base_v + row] * w[base_w + row];
        row += block_size;
    }
    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if tid == 0 {
        alphas[step * b + col] = total;
    }
}

/// Batched Lanczos 3-term orthogonalization + norm:
/// `w[:, c] -= alpha[step, c] * v_cur[:, c] + beta_prev * v_prev[:, c]`
/// `betas[step * b + c] = ||w[:, c]||_2`.
/// Uses 5 storage buffers (strictly WebGPU/WGSL-safe).
#[cube(launch_unchecked)]
fn lanczos_orth_norm_kernel<F: Float>(
    w: &mut Array<F>,
    v_cur: &Array<F>,
    v_prev: &Array<F>,
    alphas: &Array<F>,
    betas: &mut Array<F>,
    step_u32: u32,
    b_u32: u32,
    n_u32: u32,
    ld_w_u32: u32,
    ld_v_u32: u32,
    ld_vp_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let col = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let n = n_u32 as usize;
    let b = b_u32 as usize;
    let step = step_u32 as usize;
    let base_w = col * (ld_w_u32 as usize);
    let base_v = col * (ld_v_u32 as usize);
    let base_vp = col * (ld_vp_u32 as usize);

    let alpha = alphas[step * b + col];
    let beta_prev = if step > 0usize {
        betas[(step - 1usize) * b + col]
    } else {
        F::new(0.0)
    };

    let mut acc = F::new(0.0);
    let mut row = tid;
    while row < n {
        let val = w[base_w + row] - alpha * v_cur[base_v + row] - beta_prev * v_prev[base_vp + row];
        w[base_w + row] = val;
        acc += val * val;
        row += block_size;
    }
    let sum_sq = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if tid == 0 {
        betas[step * b + col] = F::sqrt(sum_sq);
    }
}

/// Batched Lanczos normalize next basis vector `v_next[:, c] = w[:, c] / betas[step, c]`
/// (zeroing columns with `beta <= floor`).
#[cube(launch_unchecked)]
fn lanczos_normalize_next_kernel<F: Float + CubeElement>(
    w: &Array<F>,
    v_next: &mut Array<F>,
    betas: &Array<F>,
    step_u32: u32,
    b_u32: u32,
    n_u32: u32,
    ld_w_u32: u32,
    ld_vn_u32: u32,
    floor: F,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let b = b_u32 as usize;
    let step = step_u32 as usize;
    let total = n * b;
    let ld_w = ld_w_u32 as usize;
    let ld_vn = ld_vn_u32 as usize;

    while idx < total {
        let col = idx / n;
        let row = idx - col * n;
        let beta = betas[step * b + col];
        let val = if beta > floor {
            w[row + col * ld_w] / beta
        } else {
            F::new(0.0)
        };
        v_next[row + col * ld_vn] = val;
        idx += stride;
    }
}

/// Batched Lanczos Pass-2 accumulation: `y[:, c] += coeffs[step * b + c] * v_cur[:, c]`.
#[cube(launch_unchecked)]
fn lanczos_accum_col_scaled_kernel<F: Float>(
    y: &mut Array<F>,
    v_cur: &Array<F>,
    coeffs: &Array<F>,
    step_u32: u32,
    b_u32: u32,
    n_u32: u32,
    ld_y_u32: u32,
    ld_v_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let b = b_u32 as usize;
    let step = step_u32 as usize;
    let total = n * b;
    let ld_y = ld_y_u32 as usize;
    let ld_v = ld_v_u32 as usize;

    while idx < total {
        let col = idx / n;
        let row = idx - col * n;
        let coeff = coeffs[step * b + col];
        y[row + col * ld_y] += coeff * v_cur[row + col * ld_v];
        idx += stride;
    }
}

// ============================================================================
// GPU Helper Wrappers
// ============================================================================

fn generate_probe_matrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    nrows: usize,
    ncols: usize,
    dist: ProbeDistribution,
    seed: u64,
) -> Result<DenseMatrix<R, F>> {
    if nrows == 0 || ncols == 0 {
        return Ok(DenseMatrix::<R, F>::zeros(client, nrows, ncols));
    }
    match dist {
        ProbeDistribution::Gaussian => Ok(random_gaussian_matrix(client, nrows, ncols, seed)),
        ProbeDistribution::Rademacher => {
            let out = DenseMatrix::<R, F>::uninit(client, nrows, ncols);
            let total = nrows * ncols;
            let (cc, cd) = launch_config_1d(total);
            unsafe {
                fill_rademacher_mat_kernel::launch_unchecked::<F, R>(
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
            Ok(out)
        }
        ProbeDistribution::Sphere => {
            let out = random_gaussian_matrix::<R, F>(client, nrows, ncols, seed);
            let radius = f64_to_scalar::<F>((nrows as f64).sqrt());
            if ncols <= MAX_GRID_BLOCKS as usize {
                let (use_plane, num_warps) = plane_reduce_params(client);
                unsafe {
                    normalize_cols_radius_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(ncols as u32, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        out.as_array_arg(),
                        nrows as u32,
                        out.ld() as u32,
                        radius,
                        REDUCE_BLOCK_SIZE as usize,
                        use_plane,
                        num_warps,
                    );
                }
            } else {
                // Chunked fallback for > 65535 columns (not expected in practice).
                let mut host = dense_to_f64_col_major(client, &out)?;
                let r = (nrows as f64).sqrt();
                for c in 0..ncols {
                    let col = &mut host[(c * nrows)..((c + 1) * nrows)];
                    let nrm: f64 = col.iter().map(|&v| v * v).sum::<f64>().sqrt();
                    if nrm > 0.0 {
                        let s = r / nrm;
                        for v in col.iter_mut() {
                            *v *= s;
                        }
                    }
                }
                return f64_col_major_to_dense(client, nrows, ncols, &host);
            }
            Ok(out)
        }
    }
}

fn col_dots_host<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    b: &DenseMatrix<R, F>,
) -> Result<Vec<f64>> {
    let n = a.nrows();
    let k = a.ncols();
    debug_assert_eq!(n, b.nrows());
    debug_assert_eq!(k, b.ncols());
    if k == 0 {
        return Ok(Vec::new());
    }
    if n == 0 {
        return Ok(vec![0.0; k]);
    }
    if k <= MAX_GRID_BLOCKS as usize {
        let out = DeviceVec::<R, F>::uninit(client, k);
        let (use_plane, num_warps) = plane_reduce_params(client);
        unsafe {
            col_dots_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(k as u32, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                a.as_array_arg(),
                b.as_array_arg(),
                out.as_array_arg(),
                n as u32,
                a.ld() as u32,
                b.ld() as u32,
                REDUCE_BLOCK_SIZE as usize,
                use_plane,
                num_warps,
            );
        }
        let host = out.to_vec(client)?;
        Ok(host
            .into_iter()
            .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
            .collect())
    } else {
        let mut res = Vec::with_capacity(k);
        let mut ca = DeviceVec::<R, F>::uninit(client, n);
        let mut cb = DeviceVec::<R, F>::uninit(client, n);
        for j in 0..k {
            a.copy_col_to_vec(client, j, &mut ca)?;
            b.copy_col_to_vec(client, j, &mut cb)?;
            let d = crate::blas1::dot(client, &ca, &cb)?.to_host(client)?;
            res.push(num_traits::ToPrimitive::to_f64(&d).unwrap_or(0.0));
        }
        Ok(res)
    }
}

fn col_norm_sq_host<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
) -> Result<Vec<f64>> {
    let n = a.nrows();
    let k = a.ncols();
    if k == 0 {
        return Ok(Vec::new());
    }
    if n == 0 {
        return Ok(vec![0.0; k]);
    }
    if k <= MAX_GRID_BLOCKS as usize {
        let out = DeviceVec::<R, F>::uninit(client, k);
        let (use_plane, num_warps) = plane_reduce_params(client);
        unsafe {
            col_norm_sq_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(k as u32, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                a.as_array_arg(),
                out.as_array_arg(),
                n as u32,
                a.ld() as u32,
                REDUCE_BLOCK_SIZE as usize,
                use_plane,
                num_warps,
            );
        }
        let host = out.to_vec(client)?;
        Ok(host
            .into_iter()
            .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
            .collect())
    } else {
        col_dots_host(client, a, a)
    }
}

fn exact_trace_and_diag<R, F, Op>(
    client: &ComputeClient<R>,
    op: &Op,
) -> Result<(f64, DeviceVec<R, F>)>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    Op: LinearOperator<R, F> + ?Sized,
{
    let n = op.nrows();
    let eye = DenseMatrix::<R, F>::uninit(client, n, n);
    let (cc, cd) = launch_config_1d(n * n);
    unsafe {
        fill_identity_mat_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            eye.as_array_arg(),
            n as u32,
            eye.ld() as u32,
        );
    }
    let mut a_dense = DenseMatrix::<R, F>::uninit(client, n, n);
    op.apply_mat(client, &eye, &mut a_dense)?;

    let diag = DeviceVec::<R, F>::uninit(client, n);
    let (cc_d, cd_d) = launch_config_1d(n);
    unsafe {
        extract_diag_kernel::launch_unchecked::<F, R>(
            client,
            cc_d,
            cd_d,
            a_dense.as_array_arg(),
            diag.as_array_arg(),
            n as u32,
            a_dense.ld() as u32,
        );
    }
    let diag_host = diag.to_vec(client)?;
    let trace: f64 = diag_host
        .iter()
        .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0))
        .sum();
    Ok((trace, diag))
}

fn exact_trace_and_diag_rect<R, F, Op>(
    client: &ComputeClient<R>,
    op: &Op,
) -> Result<(f64, DeviceVec<R, F>)>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    Op: RectangularOperator<R, F> + ?Sized,
{
    let n = op.nrows();
    let eye = DenseMatrix::<R, F>::uninit(client, n, n);
    let (cc, cd) = launch_config_1d(n * n);
    unsafe {
        fill_identity_mat_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            eye.as_array_arg(),
            n as u32,
            eye.ld() as u32,
        );
    }
    let mut a_dense = DenseMatrix::<R, F>::uninit(client, n, n);
    op.apply_mat(client, &eye, &mut a_dense)?;

    let diag = DeviceVec::<R, F>::uninit(client, n);
    let (cc_d, cd_d) = launch_config_1d(n);
    unsafe {
        extract_diag_kernel::launch_unchecked::<F, R>(
            client,
            cc_d,
            cd_d,
            a_dense.as_array_arg(),
            diag.as_array_arg(),
            n as u32,
            a_dense.ld() as u32,
        );
    }
    let diag_host = diag.to_vec(client)?;
    let trace: f64 = diag_host
        .iter()
        .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0))
        .sum();
    Ok((trace, diag))
}

fn sample_mean_and_se(samples: &[f64]) -> (f64, f64) {
    let g = samples.len();
    if g == 0 {
        return (0.0, 0.0);
    }
    let mean = samples.iter().sum::<f64>() / (g as f64);
    if g < 2 {
        return (mean, 0.0);
    }
    let var_sum: f64 = samples.iter().map(|&x| (x - mean) * (x - mean)).sum();
    let se = (var_sum / ((g * (g - 1)) as f64)).sqrt();
    (mean, se)
}

// ============================================================================
// Batched GPU Lanczos Quadrature (Zero Host Sync During Loop)
// ============================================================================

struct BatchedLanczosHost {
    init_norms: Vec<f64>,
    /// `step * b + col` layout (`steps x b`).
    alphas: Vec<f64>,
    /// `step * b + col` layout (`steps x b`).
    betas: Vec<f64>,
    steps: usize,
    b: usize,
}

/// Run `steps` iterations of batched 3-term Lanczos simultaneously across all `b` columns of `b_in`
/// using BLAS-3 `op.apply_mat`, with zero host synchronization inside the iteration loop.
fn run_batched_lanczos_tridiag<R, F, Op>(
    client: &ComputeClient<R>,
    op: &Op,
    b_in: &DenseMatrix<R, F>,
    steps: usize,
) -> Result<BatchedLanczosHost>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    Op: LinearOperator<R, F> + ?Sized,
{
    let n = b_in.nrows();
    let b = b_in.ncols();
    if n == 0 || b == 0 || steps == 0 {
        return Ok(BatchedLanczosHost {
            init_norms: vec![0.0; b],
            alphas: Vec::new(),
            betas: Vec::new(),
            steps: 0,
            b,
        });
    }
    if b > MAX_GRID_BLOCKS as usize {
        return Err(LibreSparseError::InvalidConfig(format!(
            "batched Lanczos column count ({b}) exceeds MAX_GRID_BLOCKS ({MAX_GRID_BLOCKS})"
        )));
    }

    let (use_plane, num_warps) = plane_reduce_params(client);
    let init_norms_dev = DeviceVec::<R, F>::uninit(client, b);
    let mut v_prev = DenseMatrix::<R, F>::zeros(client, n, b);
    let mut v_cur = DenseMatrix::<R, F>::uninit(client, n, b);
    let mut v_next = DenseMatrix::<R, F>::uninit(client, n, b);
    let mut w = DenseMatrix::<R, F>::uninit(client, n, b);

    let alphas_dev = DeviceVec::<R, F>::zeros(client, steps * b);
    let betas_dev = DeviceVec::<R, F>::zeros(client, steps * b);

    // Step 0: normalize starting columns on GPU.
    unsafe {
        lanczos_init_normalize_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(b as u32, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            b_in.as_array_arg(),
            v_cur.as_array_arg(),
            init_norms_dev.as_array_arg(),
            n as u32,
            b_in.ld() as u32,
            v_cur.ld() as u32,
            REDUCE_BLOCK_SIZE as usize,
            use_plane,
            num_warps,
        );
    }

    let norm_floor = f64_to_scalar::<F>(if size_of::<F>() <= 4 { 1.0e-30 } else { 1.0e-200 });
    let (cc_1d, cd_1d) = launch_config_1d(n * b);

    for step in 0..steps {
        op.apply_mat(client, &v_cur, &mut w)?;

        unsafe {
            lanczos_alpha_store_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(b as u32, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                v_cur.as_array_arg(),
                w.as_array_arg(),
                alphas_dev.as_array_arg(),
                step as u32,
                b as u32,
                n as u32,
                v_cur.ld() as u32,
                w.ld() as u32,
                REDUCE_BLOCK_SIZE as usize,
                use_plane,
                num_warps,
            );

            lanczos_orth_norm_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(b as u32, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                w.as_array_arg(),
                v_cur.as_array_arg(),
                v_prev.as_array_arg(),
                alphas_dev.as_array_arg(),
                betas_dev.as_array_arg(),
                step as u32,
                b as u32,
                n as u32,
                w.ld() as u32,
                v_cur.ld() as u32,
                v_prev.ld() as u32,
                REDUCE_BLOCK_SIZE as usize,
                use_plane,
                num_warps,
            );
        }

        if step + 1 < steps {
            unsafe {
                lanczos_normalize_next_kernel::launch_unchecked::<F, R>(
                    client,
                    cc_1d.clone(),
                    cd_1d,
                    w.as_array_arg(),
                    v_next.as_array_arg(),
                    betas_dev.as_array_arg(),
                    step as u32,
                    b as u32,
                    n as u32,
                    w.ld() as u32,
                    v_next.ld() as u32,
                    norm_floor,
                );
            }
            core::mem::swap(&mut v_prev, &mut v_cur);
            core::mem::swap(&mut v_cur, &mut v_next);
        }
    }

    let init_norms = init_norms_dev
        .to_vec(client)?
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .collect();
    let alphas = alphas_dev
        .to_vec(client)?
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .collect();
    let betas = betas_dev
        .to_vec(client)?
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .collect();

    Ok(BatchedLanczosHost {
        init_norms,
        alphas,
        betas,
        steps,
        b,
    })
}

/// Evaluate the Lanczos tridiagonal Gauss quadrature $u_c^T f(A) u_c$ and optionally the Krylov
/// coefficients $c^{(c)} = \|u_c\|_2 \, f(T_{m_c}^{(c)}) e_1$ for each column $c \in [0, b)$.
fn eval_lanczos_quadrature<FnF>(
    tri: &BatchedLanczosHost,
    func: &FnF,
    rel_breakdown_tol: f64,
    need_coeffs: bool,
) -> Result<(Vec<f64>, Option<Vec<f64>>)>
where
    FnF: Fn(f64) -> f64,
{
    let b = tri.b;
    let m = tri.steps;
    let mut quad = vec![0.0_f64; b];
    let mut coeffs = if need_coeffs {
        Some(vec![0.0_f64; m * b])
    } else {
        None
    };

    for c in 0..b {
        let gamma = tri.init_norms[c];
        if gamma == 0.0 || !gamma.is_finite() || m == 0 {
            continue;
        }

        // Determine invariant-subspace breakdown length m_c <= m relative to local matrix scale.
        let mut scale = 0.0_f64;
        let mut m_c = m;
        for step in 0..m {
            let a = tri.alphas[step * b + c].abs();
            let bt = tri.betas[step * b + c].abs();
            scale = scale.max(a + bt);
            if step + 1 < m && bt <= rel_breakdown_tol * scale.max(1.0e-30) {
                m_c = step + 1;
                break;
            }
        }

        // Build small symmetric tridiagonal matrix T_{m_c} (col-major).
        let mut t_mat = vec![0.0_f64; m_c * m_c];
        for j in 0..m_c {
            t_mat[j + j * m_c] = tri.alphas[j * b + c];
            if j + 1 < m_c {
                let bt = tri.betas[j * b + c];
                t_mat[(j + 1) + j * m_c] = bt;
                t_mat[j + (j + 1) * m_c] = bt;
            }
        }

        let (eigvals, eigvecs) = cpu_sym_eigen(m_c, &t_mat);
        let mut q_val = 0.0_f64;
        let mut f_vals = Vec::with_capacity(m_c);
        for (i, &theta) in eigvals.iter().enumerate() {
            let fv = func(theta);
            if !fv.is_finite() {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: i,
                    reason: "hutchpp_trace_fun: non-finite f(theta) at Lanczos Ritz value"
                        .to_string(),
                });
            }
            f_vals.push(fv);
            let w0 = eigvecs[i * m_c]; // row 0, col i
            q_val += (w0 * w0) * fv;
        }
        quad[c] = (gamma * gamma) * q_val;

        if let Some(ref mut c_mat) = coeffs {
            // c_j = gamma * sum_i U[j, i] * f(theta_i) * U[0, i]
            for j in 0..m_c {
                let mut acc = 0.0_f64;
                for (i, &fv) in f_vals.iter().enumerate() {
                    let u0i = eigvecs[i * m_c];
                    let uji = eigvecs[j + i * m_c];
                    acc += uji * fv * u0i;
                }
                c_mat[j * b + c] = gamma * acc;
            }
        }
    }

    Ok((quad, coeffs))
}

/// 2-pass batched GPU Lanczos action `Y = f(A) * S` using only $O(n k)$ device memory
/// (replays the deterministic 3-term recurrence while accumulating $Y[:, c] += c_{j, c} V_j[:, c]$).
fn apply_func_sketch_lanczos<R, F, Op, FnF>(
    client: &ComputeClient<R>,
    op: &Op,
    s_mat: &DenseMatrix<R, F>,
    func: &FnF,
    steps: usize,
) -> Result<(DenseMatrix<R, F>, usize)>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    Op: LinearOperator<R, F> + ?Sized,
    FnF: Fn(f64) -> f64,
{
    let n = s_mat.nrows();
    let b = s_mat.ncols();
    if n == 0 || b == 0 || steps == 0 {
        return Ok((DenseMatrix::<R, F>::zeros(client, n, b), 0));
    }
    let rel_tol = if size_of::<F>() <= 4 { 1.0e-6 } else { 1.0e-12 };

    // Pass 1: tridiagonal coefficients on GPU -> single download -> host f(T_m) e_1.
    let tri = run_batched_lanczos_tridiag(client, op, s_mat, steps)?;
    let (_, coeffs_opt) = eval_lanczos_quadrature(&tri, func, rel_tol, true)?;
    let coeffs_host = coeffs_opt.expect("need_coeffs = true");
    let coeffs_f: Vec<F> = coeffs_host.iter().map(|&v| f64_to_scalar::<F>(v)).collect();
    let coeffs_dev = DeviceVec::<R, F>::from_slice(client, &coeffs_f);

    // Pass 2: replay deterministic 3-term Lanczos and accumulate Y[:, c] += c_{step, c} * V_cur[:, c].
    let (use_plane, num_warps) = plane_reduce_params(client);
    let init_norms_dev = DeviceVec::<R, F>::uninit(client, b);
    let mut v_prev = DenseMatrix::<R, F>::zeros(client, n, b);
    let mut v_cur = DenseMatrix::<R, F>::uninit(client, n, b);
    let mut v_next = DenseMatrix::<R, F>::uninit(client, n, b);
    let mut w = DenseMatrix::<R, F>::uninit(client, n, b);
    let y = DenseMatrix::<R, F>::zeros(client, n, b);
    let alphas_dev = DeviceVec::<R, F>::zeros(client, steps * b);
    let betas_dev = DeviceVec::<R, F>::zeros(client, steps * b);

    unsafe {
        lanczos_init_normalize_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(b as u32, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            s_mat.as_array_arg(),
            v_cur.as_array_arg(),
            init_norms_dev.as_array_arg(),
            n as u32,
            s_mat.ld() as u32,
            v_cur.ld() as u32,
            REDUCE_BLOCK_SIZE as usize,
            use_plane,
            num_warps,
        );
    }

    let norm_floor = f64_to_scalar::<F>(if size_of::<F>() <= 4 { 1.0e-30 } else { 1.0e-200 });
    let (cc_1d, cd_1d) = launch_config_1d(n * b);

    for step in 0..steps {
        unsafe {
            lanczos_accum_col_scaled_kernel::launch_unchecked::<F, R>(
                client,
                cc_1d.clone(),
                cd_1d,
                y.as_array_arg(),
                v_cur.as_array_arg(),
                coeffs_dev.as_array_arg(),
                step as u32,
                b as u32,
                n as u32,
                y.ld() as u32,
                v_cur.ld() as u32,
            );
        }

        if step + 1 < steps {
            op.apply_mat(client, &v_cur, &mut w)?;
            unsafe {
                lanczos_alpha_store_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(b as u32, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    v_cur.as_array_arg(),
                    w.as_array_arg(),
                    alphas_dev.as_array_arg(),
                    step as u32,
                    b as u32,
                    n as u32,
                    v_cur.ld() as u32,
                    w.ld() as u32,
                    REDUCE_BLOCK_SIZE as usize,
                    use_plane,
                    num_warps,
                );
                lanczos_orth_norm_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(b as u32, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    w.as_array_arg(),
                    v_cur.as_array_arg(),
                    v_prev.as_array_arg(),
                    alphas_dev.as_array_arg(),
                    betas_dev.as_array_arg(),
                    step as u32,
                    b as u32,
                    n as u32,
                    w.ld() as u32,
                    v_cur.ld() as u32,
                    v_prev.ld() as u32,
                    REDUCE_BLOCK_SIZE as usize,
                    use_plane,
                    num_warps,
                );
                lanczos_normalize_next_kernel::launch_unchecked::<F, R>(
                    client,
                    cc_1d.clone(),
                    cd_1d,
                    w.as_array_arg(),
                    v_next.as_array_arg(),
                    betas_dev.as_array_arg(),
                    step as u32,
                    b as u32,
                    n as u32,
                    w.ld() as u32,
                    v_next.ld() as u32,
                    norm_floor,
                );
            }
            core::mem::swap(&mut v_prev, &mut v_cur);
            core::mem::swap(&mut v_cur, &mut v_next);
        }
    }

    // Pass 1 used `steps * b` matvecs; Pass 2 used `(steps - 1) * b` matvecs.
    let matvecs = (2 * steps - 1) * b;
    Ok((y, matvecs))
}

// ============================================================================
// Hutch++ Public Entry Points
// ============================================================================

/// Estimate $\operatorname{tr}(A)$ for any square (symmetric or non-symmetric) [`LinearOperator`]
/// using the variance-reduced `Hutch++` algorithm (Meyer, Musco, Musco, Woodruff 2021).
///
/// Splits the computation into:
/// 1. Randomized range finding $Q = \operatorname{orth}(A S) \in \mathbb{R}^{n \times k}$
///    (optionally refined with `config.power_iters` subspace iterations).
/// 2. Exact low-rank trace $t_{\text{low}} = \operatorname{tr}(Q^T A Q) = \langle Q, A Q \rangle_F$.
/// 3. Deflated Hutchinson probes $\Delta = (I - Q Q^T) G \in \mathbb{R}^{n \times g}$ yielding
///    $t_{\text{rem}} = \frac{1}{g} \sum_{j=0}^{g-1} \delta_j^T A \delta_j$.
///
/// When `config.sketch_dim >= n`, evaluates the exact trace in $n$ matvecs with `std_error = 0.0`.
/// When `config.sketch_dim == 0`, reduces to plain Hutchinson with `config.num_probes` probes.
pub fn hutchpp_trace<R, F, Op>(
    client: &ComputeClient<R>,
    op: &Op,
    config: &HutchppConfig,
) -> Result<TraceResult>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    Op: LinearOperator<R, F> + ?Sized,
{
    let n = op.nrows();
    config.validate(n, "hutchpp_trace")?;

    // Exact shortcut if sketch dimension covers the full operator dimension.
    if config.sketch_dim >= n {
        let (trace, _) = exact_trace_and_diag(client, op)?;
        return Ok(TraceResult {
            trace,
            std_error: 0.0,
            low_rank_trace: trace,
            residual_trace: 0.0,
            matvecs: n,
            sketch_rank: n,
        });
    }

    let k = config.sketch_dim;
    let g = config.num_probes;
    let mut matvecs = 0usize;

    // 1. Randomized range finder Q = orth(A * S) and exact low-rank trace tr(Q^T A Q).
    let (q_opt, low_rank_trace) = if k > 0 {
        let s_mat = generate_probe_matrix::<R, F>(client, n, k, config.distribution, config.seed)?;
        let mut y = DenseMatrix::<R, F>::uninit(client, n, k);
        op.apply_mat(client, &s_mat, &mut y)?;
        matvecs += k;

        let mut q = thin_qr_orthonormalize(client, &mut y, false)?.0;
        for _ in 0..config.power_iters {
            op.apply_mat(client, &q, &mut y)?;
            matvecs += k;
            q = thin_qr_orthonormalize(client, &mut y, false)?.0;
        }

        let mut aq = DenseMatrix::<R, F>::uninit(client, n, k);
        op.apply_mat(client, &q, &mut aq)?;
        matvecs += k;

        let q_dots = col_dots_host(client, &q, &aq)?;
        let t_low: f64 = q_dots.iter().sum();
        (Some(q), t_low)
    } else {
        (None, 0.0)
    };

    // 2. Deflated Hutchinson residual probes: Delta = (I - Q Q^T) G, Z = A * Delta.
    let (residual_trace, std_error) = if g > 0 {
        let probe_seed = config.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut delta =
            generate_probe_matrix::<R, F>(client, n, g, config.distribution, probe_seed)?;

        if let Some(ref q) = q_opt {
            // QtG = Q^T * G (k x g), Delta <- G - Q * QtG
            let mut qtg = DenseMatrix::<R, F>::uninit(client, k, g);
            gemm(
                client,
                Transpose::Trans,
                Transpose::NoTrans,
                F::new(1.0),
                q,
                &delta,
                F::new(0.0),
                &mut qtg,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(-1.0),
                q,
                &qtg,
                F::new(1.0),
                &mut delta,
            )?;
        }

        let mut z = DenseMatrix::<R, F>::uninit(client, n, g);
        op.apply_mat(client, &delta, &mut z)?;
        matvecs += g;

        let samples = col_dots_host(client, &delta, &z)?;
        sample_mean_and_se(&samples)
    } else {
        (0.0, 0.0)
    };

    Ok(TraceResult {
        trace: low_rank_trace + residual_trace,
        std_error,
        low_rank_trace,
        residual_trace,
        matvecs,
        sketch_rank: k,
    })
}

/// Estimate the implicit matrix-function trace $\operatorname{tr}(f(A))$ for a **symmetric**
/// [`LinearOperator`] using variance-reduced `Hutch++` combined with GPU-batched Stochastic
/// Lanczos Quadrature (SLQ).
///
/// Works for any built-in [`MatrixFunction`] (`Log` for $\log\det(A)$, `Exp(t)`, `Inv`, `Sqrt`,
/// `Pow(p)`, `Entropy`). For arbitrary scalar functions, see [`hutchpp_trace_fun_with`].
pub fn hutchpp_trace_fun<R, F, Op>(
    client: &ComputeClient<R>,
    op: &Op,
    func: MatrixFunction,
    config: &MatrixFunTraceConfig,
) -> Result<TraceResult>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    Op: LinearOperator<R, F> + ?Sized,
{
    let mut cfg = *config;
    if cfg.sketch_function.is_none() {
        cfg.sketch_function = Some(func.prefers_function_sketch());
    }
    hutchpp_trace_fun_with(client, op, |x| func.eval(x), &cfg)
}

/// Estimate the implicit matrix-function trace $\operatorname{tr}(f(A))$ for a **symmetric**
/// [`LinearOperator`] and an arbitrary scalar function $f : \mathbb{R} \to \mathbb{R}$ using
/// variance-reduced `Hutch++` + GPU-batched Stochastic Lanczos Quadrature (SLQ).
///
/// Runs all $(k + g)$ Lanczos quadratic forms ($q_j^T f(A) q_j$ for the low-rank subspace and
/// $\delta_j^T f(A) \delta_j$ for the deflated probes) simultaneously in a single zero-host-sync
/// batched GPU Lanczos pass via BLAS-3 `op.apply_mat`.
pub fn hutchpp_trace_fun_with<R, F, Op, FnF>(
    client: &ComputeClient<R>,
    op: &Op,
    func: FnF,
    config: &MatrixFunTraceConfig,
) -> Result<TraceResult>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    Op: LinearOperator<R, F> + ?Sized,
    FnF: Fn(f64) -> f64,
{
    let n = op.nrows();
    config.validate(n, "hutchpp_trace_fun")?;

    let m_steps = config.lanczos_steps.min(n);
    let k = config.hutchpp.sketch_dim.min(n);
    let g = if k >= n { 0 } else { config.hutchpp.num_probes };
    let sketch_func = config.sketch_function.unwrap_or(true);
    let rel_tol = if size_of::<F>() <= 4 { 1.0e-6 } else { 1.0e-12 };
    let mut matvecs = 0usize;

    // 1. Build orthonormal deflation basis Q (n x k).
    let q_opt = if k >= n {
        let eye = DenseMatrix::<R, F>::uninit(client, n, n);
        let (cc, cd) = launch_config_1d(n * n);
        unsafe {
            fill_identity_mat_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                eye.as_array_arg(),
                n as u32,
                eye.ld() as u32,
            );
        }
        Some(eye)
    } else if k > 0 {
        let s_mat = generate_probe_matrix::<R, F>(
            client,
            n,
            k,
            config.hutchpp.distribution,
            config.hutchpp.seed,
        )?;
        let mut y = if sketch_func {
            let (yf, mv) = apply_func_sketch_lanczos(client, op, &s_mat, &func, m_steps)?;
            matvecs += mv;
            yf
        } else {
            let mut ya = DenseMatrix::<R, F>::uninit(client, n, k);
            op.apply_mat(client, &s_mat, &mut ya)?;
            matvecs += k;
            ya
        };
        let mut q = thin_qr_orthonormalize(client, &mut y, false)?.0;
        for _ in 0..config.hutchpp.power_iters {
            let mut yp = DenseMatrix::<R, F>::uninit(client, n, k);
            op.apply_mat(client, &q, &mut yp)?;
            matvecs += k;
            q = thin_qr_orthonormalize(client, &mut yp, false)?.0;
        }
        Some(q)
    } else {
        None
    };

    // 2. Build deflated probes Delta = (I - Q Q^T) G (n x g).
    let delta_opt = if g > 0 {
        let probe_seed = config.hutchpp.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut delta =
            generate_probe_matrix::<R, F>(client, n, g, config.hutchpp.distribution, probe_seed)?;
        if let Some(ref q) = q_opt {
            let mut qtg = DenseMatrix::<R, F>::uninit(client, k, g);
            gemm(
                client,
                Transpose::Trans,
                Transpose::NoTrans,
                F::new(1.0),
                q,
                &delta,
                F::new(0.0),
                &mut qtg,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(-1.0),
                q,
                &qtg,
                F::new(1.0),
                &mut delta,
            )?;
        }
        Some(delta)
    } else {
        None
    };

    // 3. Concatenate [Q, Delta] and evaluate all (k + g) quadratic forms in ONE batched Lanczos pass!
    let batch = match (&q_opt, &delta_opt) {
        (Some(q), Some(d)) => {
            let out = DenseMatrix::<R, F>::uninit(client, n, k + g);
            let (cc, cd) = launch_config_1d(n * (k + g));
            unsafe {
                concat_cols_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    q.as_array_arg(),
                    d.as_array_arg(),
                    out.as_array_arg(),
                    n as u32,
                    k as u32,
                    g as u32,
                    q.ld() as u32,
                    d.ld() as u32,
                    out.ld() as u32,
                );
            }
            out
        }
        (Some(q), None) => q.clone_device(client),
        (None, Some(d)) => d.clone_device(client),
        (None, None) => unreachable!("validated k + g > 0"),
    };

    let b_total = k + g;
    let tri = run_batched_lanczos_tridiag(client, op, &batch, m_steps)?;
    matvecs += m_steps * b_total;

    let (quad, _) = eval_lanczos_quadrature(&tri, &func, rel_tol, false)?;
    let low_rank_trace: f64 = quad[..k].iter().sum();
    let (residual_trace, std_error) = sample_mean_and_se(&quad[k..]);

    Ok(TraceResult {
        trace: low_rank_trace + residual_trace,
        std_error,
        low_rank_trace,
        residual_trace,
        matvecs,
        sketch_rank: k,
    })
}

/// Internal `LinearOperator` adapter mapping `v -> exp(t * A) * v` via Expokit `expmv` /
/// `expmv_symmetric`, while counting exact underlying matvecs of `A`.
struct ExpmvTraceOperator<'a, Op: ?Sized> {
    op: &'a Op,
    t: f64,
    symmetric: bool,
    config: ExpmvConfig,
    inner_matvecs: AtomicUsize,
}

impl<R, F, Op> LinearOperator<R, F> for ExpmvTraceOperator<'_, Op>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    Op: LinearOperator<R, F> + ?Sized,
{
    fn nrows(&self) -> usize {
        self.op.nrows()
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let res = if self.symmetric {
            expmv_symmetric(client, self.op, self.t, x, &self.config)?
        } else {
            expmv(client, self.op, self.t, x, &self.config)?
        };
        self.inner_matvecs.fetch_add(res.matvecs, Ordering::Relaxed);
        y.copy_from(client, &res.w)
    }
}

/// Estimate the matrix exponential trace $\operatorname{tr}(\exp(t A))$ for any **general**
/// (symmetric or non-symmetric) [`LinearOperator`] using `Hutch++` over Expokit adaptive Krylov
/// [`expmv`] (or [`expmv_symmetric`] when `symmetric = true`).
///
/// Unlike [`hutchpp_trace_fun`], this entry point does not require $A$ to be symmetric.
/// [`TraceResult::matvecs`] reports the total underlying matvecs of $A$ performed across all
/// Expokit calls.
pub fn hutchpp_trace_expmv<R, F, Op>(
    client: &ComputeClient<R>,
    op: &Op,
    t: f64,
    symmetric: bool,
    expmv_config: &ExpmvConfig,
    hutchpp_config: &HutchppConfig,
) -> Result<TraceResult>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    Op: LinearOperator<R, F> + ?Sized,
{
    let n = op.nrows();
    hutchpp_config.validate(n, "hutchpp_trace_expmv")?;
    if !t.is_finite() {
        return Err(LibreSparseError::InvalidConfig(format!(
            "hutchpp_trace_expmv: t ({t}) must be finite"
        )));
    }
    let exp_op = ExpmvTraceOperator {
        op,
        t,
        symmetric,
        config: *expmv_config,
        inner_matvecs: AtomicUsize::new(0),
    };
    let mut res = hutchpp_trace(client, &exp_op, hutchpp_config)?;
    res.matvecs = exp_op.inner_matvecs.load(Ordering::Relaxed);
    Ok(res)
}

// ============================================================================
// XTrace & XDiag Core Helpers (Epperly, Tropp, Webber 2024)
// ============================================================================

struct LeaveOneOutBasis<R: Runtime, F: Float> {
    /// Orthonormal range basis `Q_r` (`n x r`).
    q: DenseMatrix<R, F>,
    /// Effective numerical rank `r <= s`.
    r: usize,
    /// `r x s` column-major `R_red = Q_r^T * Y`.
    r_red: Vec<f64>,
    /// `r x s` column-major downdate unit vectors `S` (`s_i` in col `i`; zero column if
    /// `range(Y_{-i}) == range(Y)`).
    s_mat: Vec<f64>,
    /// Length `s`: `c_i = s_i^T r_i` (`0.0` if `s_i = 0`).
    c_vec: Vec<f64>,
    /// Length `s`: whether `s_i` is non-zero (so `rank(P_{-i}) = r - 1` vs `r`).
    dropped: Vec<bool>,
}

/// Build orthonormal range basis `Q_r` and leave-one-out downdate vectors `S` from `Y = A * Omega`
/// (`n x s`), handling both full-rank and rank-deficient sketches smoothly.
fn build_leave_one_out_basis<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    y: &mut DenseMatrix<R, F>,
) -> Result<LeaveOneOutBasis<R, F>> {
    let n = y.nrows();
    let s = y.ncols();
    let (q_full, r_opt) = thin_qr_orthonormalize_host_r(client, y, true, true)?;
    let r_host = r_opt.expect("want_r = true");

    let (sigma, u_r, vt_r) = cpu_small_svd(s, &r_host);
    let sigma0 = sigma.first().copied().unwrap_or(0.0);
    if sigma0 == 0.0 || !sigma0.is_finite() {
        return Ok(LeaveOneOutBasis {
            q: DenseMatrix::<R, F>::zeros(client, n, 0),
            r: 0,
            r_red: Vec::new(),
            s_mat: Vec::new(),
            c_vec: vec![0.0; s],
            dropped: vec![false; s],
        });
    }

    let eps = scalar_eps::<F>();
    let rank_tol = (s as f64).sqrt() * 4.0 * eps * sigma0;
    let r = sigma.iter().take_while(|&&sv| sv > rank_tol).count();
    let well_cond_full = r == s && sigma[s - 1] > 1.0e-12 * sigma0;

    if well_cond_full {
        // Fast path: R is well-conditioned and full rank -> direct forward solve R^T * X = I_s
        // without rotating Q_full!
        let mut s_mat = vec![0.0_f64; s * s];
        let mut c_vec = vec![0.0_f64; s];
        let mut dropped = vec![true; s];

        for i in 0..s {
            // Solve lower-triangular R^T * x = e_i (entries j < i are 0).
            let mut x = vec![0.0_f64; s];
            let r_ii = r_host[i + i * s];
            if r_ii.abs() <= 1.0e-300 {
                dropped[i] = false;
                continue;
            }
            x[i] = 1.0 / r_ii;
            for j in (i + 1)..s {
                let mut sum = 0.0_f64;
                for (l, &xl) in x.iter().enumerate().take(j).skip(i) {
                    sum += r_host[l + j * s] * xl;
                }
                let r_jj = r_host[j + j * s];
                if r_jj.abs() > 1.0e-300 {
                    x[j] = -sum / r_jj;
                }
            }
            let nrm: f64 = x.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if nrm > 0.0 && nrm.is_finite() {
                let inv_nrm = 1.0 / nrm;
                for j in 0..s {
                    s_mat[j + i * s] = x[j] * inv_nrm;
                }
                c_vec[i] = inv_nrm;
            } else {
                dropped[i] = false;
            }
        }

        return Ok(LeaveOneOutBasis {
            q: q_full,
            r: s,
            r_red: r_host,
            s_mat,
            c_vec,
            dropped,
        });
    }

    // Rank-deficient (or nearly rank-deficient) path: compress Q_r = Q_full * U_R[:, 0..r].
    let mut u_trunc = vec![0.0_f64; s * r];
    for col in 0..r {
        for row in 0..s {
            u_trunc[row + col * s] = u_r[row + col * s];
        }
    }
    let u_trunc_dev = f64_col_major_to_dense::<R, F>(client, s, r, &u_trunc)?;
    let mut q_r = DenseMatrix::<R, F>::uninit(client, n, r);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        &q_full,
        &u_trunc_dev,
        F::new(0.0),
        &mut q_r,
    )?;

    // R_red = Sigma_r * V_r^T (r x s, col-major): R_red[j, i] = sigma[j] * vt_r[j + i * s].
    let mut r_red = vec![0.0_f64; r * s];
    let mut s_mat = vec![0.0_f64; r * s];
    let mut c_vec = vec![0.0_f64; s];
    let mut dropped = vec![false; s];

    let drop_tol = 1.0 - (1.0e-8_f64.max(100.0 * eps));
    for i in 0..s {
        let mut vi_norm_sq = 0.0_f64;
        for j in 0..r {
            let v_ij = vt_r[j + i * s];
            r_red[j + i * r] = sigma[j] * v_ij;
            vi_norm_sq += v_ij * v_ij;
        }
        if vi_norm_sq >= drop_tol {
            let mut x = vec![0.0_f64; r];
            let mut nrm_sq = 0.0_f64;
            for j in 0..r {
                let val = vt_r[j + i * s] / sigma[j];
                x[j] = val;
                nrm_sq += val * val;
            }
            let nrm = nrm_sq.sqrt();
            if nrm > 0.0 && nrm.is_finite() {
                let inv_nrm = 1.0 / nrm;
                for j in 0..r {
                    s_mat[j + i * r] = x[j] * inv_nrm;
                }
                c_vec[i] = inv_nrm;
                dropped[i] = true;
            }
        }
    }

    Ok(LeaveOneOutBasis {
        q: q_r,
        r,
        r_red,
        s_mat,
        c_vec,
        dropped,
    })
}

/// Evaluate exact two-sided Epperly–Tropp–Webber (2024) `XTrace` samples from
/// `(basis, H = Q^T Z, W = Q^T Omega, B = Z^T Omega, omega_dot_y, omega_norm_sq)`.
///
/// Works identically for symmetric and non-symmetric square operators.
#[allow(clippy::too_many_arguments)]
fn evaluate_xtrace_two_sided(
    n: usize,
    s: usize,
    dist: ProbeDistribution,
    basis: &LeaveOneOutBasis<impl Runtime, impl Float>,
    h_mat: &[f64],
    w_mat: &[f64],
    b_mat: &[f64],
    omega_dot_y: &[f64],
    omega_norm_sq: &[f64],
) -> (f64, f64, f64, f64) {
    let r = basis.r;
    if r == 0 {
        let (mean, se) = sample_mean_and_se(omega_dot_y);
        return (mean, se, 0.0, mean);
    }

    let tr_h: f64 = (0..r).map(|j| h_mat[j + j * r]).sum();
    let use_rescale = matches!(dist, ProbeDistribution::Gaussian | ProbeDistribution::Sphere);

    let mut samples = Vec::with_capacity(s);
    let mut low_sum = 0.0_f64;
    let mut rem_sum = 0.0_f64;
    let mut d = vec![0.0_f64; r];

    for i in 0..s {
        // s_i = basis.s_mat[0..r, i], w_i = w_mat[0..r, i]
        let s_col = &basis.s_mat[(i * r)..((i + 1) * r)];
        let w_col = &w_mat[(i * r)..((i + 1) * r)];
        let r_col = &basis.r_red[(i * r)..((i + 1) * r)];
        let b_col = &b_mat[(i * r)..((i + 1) * r)];

        // s_i^T H s_i
        let mut s_h_s = 0.0_f64;
        if basis.dropped[i] {
            for col in 0..r {
                let sc = s_col[col];
                if sc == 0.0 {
                    continue;
                }
                let mut acc = 0.0_f64;
                for row in 0..r {
                    acc += s_col[row] * h_mat[row + col * r];
                }
                s_h_s += acc * sc;
            }
        }
        let t_low_i = tr_h - s_h_s;

        // d_i = w_i - (s_i^T w_i) * s_i
        let sw: f64 = if basis.dropped[i] {
            (0..r).map(|j| s_col[j] * w_col[j]).sum()
        } else {
            0.0
        };
        let mut d_norm_sq = 0.0_f64;
        for j in 0..r {
            let dj = w_col[j] - sw * s_col[j];
            d[j] = dj;
            d_norm_sq += dj * dj;
        }

        // (omega_i - Q d_i)^T (y_i - Z d_i) = omega_i^T y_i - d_i^T r_i - b_i^T d_i + d_i^T H d_i
        let dr: f64 = (0..r).map(|j| d[j] * r_col[j]).sum();
        let bd: f64 = (0..r).map(|j| b_col[j] * d[j]).sum();
        let mut d_h_d = 0.0_f64;
        for col in 0..r {
            let dc = d[col];
            if dc == 0.0 {
                continue;
            }
            let mut acc = 0.0_f64;
            for row in 0..r {
                acc += d[row] * h_mat[row + col * r];
            }
            d_h_d += acc * dc;
        }
        let quad_raw = omega_dot_y[i] - dr - bd + d_h_d;

        let k_i = if basis.dropped[i] { r - 1 } else { r };
        let scale = if use_rescale && n > k_i {
            let denom = omega_norm_sq[i] - d_norm_sq;
            if denom > 1.0e-12 * omega_norm_sq[i].max(1.0) {
                ((n - k_i) as f64) / denom
            } else {
                0.0
            }
        } else {
            1.0
        };

        let t_rem_i = scale * quad_raw;
        low_sum += t_low_i;
        rem_sum += t_rem_i;
        samples.push(t_low_i + t_rem_i);
    }

    let (mean, se) = sample_mean_and_se(&samples);
    (mean, se, low_sum / (s as f64), rem_sum / (s as f64))
}

/// Compute `XDiag` diagonal vector and per-entry standard error on GPU from `(Q_r, Z, Omega, S, c)`.
fn compute_xdiag_gpu<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    q: &DenseMatrix<R, F>,
    z: &DenseMatrix<R, F>,
    omega: &DenseMatrix<R, F>,
    s_host: &[f64],
    c_host: &[f64],
) -> Result<(DeviceVec<R, F>, DeviceVec<R, F>)> {
    let n = omega.nrows();
    let s = omega.ncols();
    let r = q.ncols();

    let diag = DeviceVec::<R, F>::zeros(client, n);
    let diag_se = DeviceVec::<R, F>::zeros(client, n);
    if n == 0 || r == 0 {
        return Ok((diag, diag_se));
    }

    // 1. diag[k] = sum_{j=0..r-1} Q[k, j] * Z[k, j]
    let (cc_n, cd_n) = launch_config_1d(n);
    unsafe {
        rowwise_dot_kernel::launch_unchecked::<F, R>(
            client,
            cc_n.clone(),
            cd_n,
            q.as_array_arg(),
            z.as_array_arg(),
            diag.as_array_arg(),
            n as u32,
            r as u32,
            q.ld() as u32,
            z.ld() as u32,
        );
    }

    // 2. U = Q * S (n x s), V = Z * S (n x s).
    let s_dev = f64_col_major_to_dense::<R, F>(client, r, s, s_host)?;
    let mut u = DenseMatrix::<R, F>::uninit(client, n, s);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        q,
        &s_dev,
        F::new(0.0),
        &mut u,
    )?;
    let mut v = DenseMatrix::<R, F>::uninit(client, n, s);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        z,
        &s_dev,
        F::new(0.0),
        &mut v,
    )?;

    let c_f: Vec<F> = c_host.iter().map(|&val| f64_to_scalar::<F>(val)).collect();
    let c_dev = DeviceVec::<R, F>::from_slice(client, &c_f);

    // 3. Fused mean + empirical standard error per entry on GPU.
    unsafe {
        xdiag_stats_kernel::launch_unchecked::<F, R>(
            client,
            cc_n,
            cd_n,
            u.as_array_arg(),
            v.as_array_arg(),
            omega.as_array_arg(),
            c_dev.as_array_arg(),
            diag.as_array_arg(),
            diag_se.as_array_arg(),
            n as u32,
            s as u32,
            u.ld() as u32,
            v.ld() as u32,
            omega.ld() as u32,
        );
    }

    Ok((diag, diag_se))
}

// ============================================================================
// XTrace & XDiag Public Entry Points
// ============================================================================

/// Estimate $\operatorname{tr}(A)$ for any square (symmetric or non-symmetric) [`LinearOperator`]
/// using the exchangeable leave-one-out `XTrace` estimator (Epperly, Tropp, Webber 2024, Alg. 2.1).
///
/// Uses at most $2 s$ matvecs ($s = \text{config.num\_samples}$): $s$ matvecs for $Y = A \Omega$
/// and $r \le s$ matvecs for $Z = A Q_r$. Achieves strictly unbiased two-sided deflation with
/// exact zero variance on $c I$ (under `Sphere` or `Gaussian` test vectors) and exact recovery
/// whenever $\operatorname{rank}(A) < s$.
///
/// When `config.num_samples >= n`, computes the exact trace in $n$ matvecs with `std_error = 0.0`.
pub fn xtrace<R, F, Op>(
    client: &ComputeClient<R>,
    op: &Op,
    config: &XTraceConfig,
) -> Result<TraceResult>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    Op: LinearOperator<R, F> + ?Sized,
{
    let n = op.nrows();
    config.validate(n, "xtrace")?;

    if config.num_samples >= n {
        let (trace, _) = exact_trace_and_diag(client, op)?;
        return Ok(TraceResult {
            trace,
            std_error: 0.0,
            low_rank_trace: trace,
            residual_trace: 0.0,
            matvecs: n,
            sketch_rank: n,
        });
    }

    let s = config.num_samples;
    let omega = generate_probe_matrix::<R, F>(client, n, s, config.distribution, config.seed)?;
    let mut y = DenseMatrix::<R, F>::uninit(client, n, s);
    op.apply_mat(client, &omega, &mut y)?;
    let mut matvecs = s;

    let omega_dot_y = col_dots_host(client, &omega, &y)?;
    let omega_norm_sq = col_norm_sq_host(client, &omega)?;

    let basis = build_leave_one_out_basis(client, &mut y)?;
    let r = basis.r;

    if r == 0 {
        let (trace, std_error) = sample_mean_and_se(&omega_dot_y);
        return Ok(TraceResult {
            trace,
            std_error,
            low_rank_trace: 0.0,
            residual_trace: trace,
            matvecs,
            sketch_rank: 0,
        });
    }

    let mut z = DenseMatrix::<R, F>::uninit(client, n, r);
    op.apply_mat(client, &basis.q, &mut z)?;
    matvecs += r;

    // Small r x r and r x s projections on GPU: H = Q^T Z, W = Q^T Omega, B = Z^T Omega.
    let mut h_dev = DenseMatrix::<R, F>::uninit(client, r, r);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        &basis.q,
        &z,
        F::new(0.0),
        &mut h_dev,
    )?;
    let mut w_dev = DenseMatrix::<R, F>::uninit(client, r, s);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        &basis.q,
        &omega,
        F::new(0.0),
        &mut w_dev,
    )?;
    let mut b_dev = DenseMatrix::<R, F>::uninit(client, r, s);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        &z,
        &omega,
        F::new(0.0),
        &mut b_dev,
    )?;

    let h_host = dense_to_f64_col_major(client, &h_dev)?;
    let w_host = dense_to_f64_col_major(client, &w_dev)?;
    let b_host = dense_to_f64_col_major(client, &b_dev)?;

    let (trace, std_error, low_rank_trace, residual_trace) = evaluate_xtrace_two_sided(
        n,
        s,
        config.distribution,
        &basis,
        &h_host,
        &w_host,
        &b_host,
        &omega_dot_y,
        &omega_norm_sq,
    );

    Ok(TraceResult {
        trace,
        std_error,
        low_rank_trace,
        residual_trace,
        matvecs,
        sketch_rank: r,
    })
}

/// Jointly estimate $\operatorname{tr}(A)$ and $\operatorname{diag}(A)$ (plus per-entry empirical
/// standard errors) for a **symmetric** [`LinearOperator`] using Epperly–Tropp–Webber (2024)
/// `XTrace` + `XDiag` from a single $2 s$-matvec pass ($Y = A \Omega$, $Z = A Q_r$).
///
/// For non-symmetric square operators where $A^T \ne A$, use [`xtrace_diag_nonsym`].
/// When `config.num_samples >= n`, computes the exact trace and exact diagonal in $n$ matvecs
/// with zero standard error.
pub fn xtrace_diag<R, F, Op>(
    client: &ComputeClient<R>,
    op: &Op,
    config: &XTraceConfig,
) -> Result<XTraceDiagResult<R, F>>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    Op: LinearOperator<R, F> + ?Sized,
{
    let n = op.nrows();
    config.validate(n, "xtrace_diag")?;

    if config.num_samples >= n {
        let (trace, diag) = exact_trace_and_diag(client, op)?;
        let diag_std_error = DeviceVec::<R, F>::zeros(client, n);
        return Ok(XTraceDiagResult {
            trace,
            trace_std_error: 0.0,
            diag,
            diag_std_error,
            matvecs: n,
            sketch_rank: n,
        });
    }

    let s = config.num_samples;
    let omega = generate_probe_matrix::<R, F>(client, n, s, config.distribution, config.seed)?;
    let mut y = DenseMatrix::<R, F>::uninit(client, n, s);
    op.apply_mat(client, &omega, &mut y)?;
    let mut matvecs = s;

    let omega_dot_y = col_dots_host(client, &omega, &y)?;
    let omega_norm_sq = col_norm_sq_host(client, &omega)?;

    let basis = build_leave_one_out_basis(client, &mut y)?;
    let r = basis.r;

    if r == 0 {
        let (trace, trace_std_error) = sample_mean_and_se(&omega_dot_y);
        return Ok(XTraceDiagResult {
            trace,
            trace_std_error,
            diag: DeviceVec::<R, F>::zeros(client, n),
            diag_std_error: DeviceVec::<R, F>::zeros(client, n),
            matvecs,
            sketch_rank: 0,
        });
    }

    let mut z = DenseMatrix::<R, F>::uninit(client, n, r);
    op.apply_mat(client, &basis.q, &mut z)?;
    matvecs += r;

    // 1. Two-sided XTrace estimate from (Q, Z, Omega, R).
    let mut h_dev = DenseMatrix::<R, F>::uninit(client, r, r);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        &basis.q,
        &z,
        F::new(0.0),
        &mut h_dev,
    )?;
    let mut w_dev = DenseMatrix::<R, F>::uninit(client, r, s);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        &basis.q,
        &omega,
        F::new(0.0),
        &mut w_dev,
    )?;
    let h_host = dense_to_f64_col_major(client, &h_dev)?;
    let w_host = dense_to_f64_col_major(client, &w_dev)?;

    // For symmetric A, Z^T Omega = Q^T A Omega = Q^T Y = R_red.
    let (trace, trace_std_error, _, _) = evaluate_xtrace_two_sided(
        n,
        s,
        config.distribution,
        &basis,
        &h_host,
        &w_host,
        &basis.r_red,
        &omega_dot_y,
        &omega_norm_sq,
    );

    // 2. XDiag estimate + per-entry SE on GPU (reusing Q, Z, Omega, S, c with zero extra matvecs!).
    let (diag, diag_std_error) =
        compute_xdiag_gpu(client, &basis.q, &z, &omega, &basis.s_mat, &basis.c_vec)?;

    Ok(XTraceDiagResult {
        trace,
        trace_std_error,
        diag,
        diag_std_error,
        matvecs,
        sketch_rank: r,
    })
}

/// Jointly estimate $\operatorname{tr}(A)$ and $\operatorname{diag}(A)$ for a **general
/// (possibly non-symmetric)** square [`RectangularOperator`] ($m = n$) using Epperly–Tropp–Webber
/// (2024) Alg. 3.1 (`XDiag`).
///
/// Computes $Y = A \Omega$ via `apply_mat` and $Z = A^T Q_r$ via `apply_transpose_mat`
/// ($\le 2 s$ matvecs total), yielding an exact-unbiased diagonal estimate and consistent
/// trace estimate $\operatorname{tr}(P_{-i} A) + \omega_i^T (I - P_{-i}) A \omega_i$.
pub fn xtrace_diag_nonsym<R, F, Op>(
    client: &ComputeClient<R>,
    op: &Op,
    config: &XTraceConfig,
) -> Result<XTraceDiagResult<R, F>>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    Op: RectangularOperator<R, F> + ?Sized,
{
    let n = op.nrows();
    if op.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "xtrace_diag_nonsym (operator must be square)",
            expected: n,
            actual: op.ncols(),
        });
    }
    config.validate(n, "xtrace_diag_nonsym")?;

    if config.num_samples >= n {
        let (trace, diag) = exact_trace_and_diag_rect(client, op)?;
        let diag_std_error = DeviceVec::<R, F>::zeros(client, n);
        return Ok(XTraceDiagResult {
            trace,
            trace_std_error: 0.0,
            diag,
            diag_std_error,
            matvecs: n,
            sketch_rank: n,
        });
    }

    let s = config.num_samples;
    let omega = generate_probe_matrix::<R, F>(client, n, s, config.distribution, config.seed)?;
    let mut y = DenseMatrix::<R, F>::uninit(client, n, s);
    op.apply_mat(client, &omega, &mut y)?;
    let mut matvecs = s;

    let omega_dot_y = col_dots_host(client, &omega, &y)?;
    let basis = build_leave_one_out_basis(client, &mut y)?;
    let r = basis.r;

    if r == 0 {
        let (trace, trace_std_error) = sample_mean_and_se(&omega_dot_y);
        return Ok(XTraceDiagResult {
            trace,
            trace_std_error,
            diag: DeviceVec::<R, F>::zeros(client, n),
            diag_std_error: DeviceVec::<R, F>::zeros(client, n),
            matvecs,
            sketch_rank: 0,
        });
    }

    // Z = A^T * Q_r (n x r)
    let mut z = DenseMatrix::<R, F>::uninit(client, n, r);
    op.apply_transpose_mat(client, &basis.q, &mut z)?;
    matvecs += r;

    // Exact non-symmetric XDiag on GPU.
    let (diag, diag_std_error) =
        compute_xdiag_gpu(client, &basis.q, &z, &omega, &basis.s_mat, &basis.c_vec)?;

    // Consistent one-sided exchangeable trace samples from Z = A^T Q:
    //   t_i = tr(Z^T Q) - s_i^T (Z^T Q) s_i + c_i * (s_i^T Q^T omega_i)
    //       = tr(P_{-i} A) + omega_i^T (I - P_{-i}) A omega_i = sum_k (d_i)_k.
    let mut h_dev = DenseMatrix::<R, F>::uninit(client, r, r);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        &z,
        &basis.q,
        F::new(0.0),
        &mut h_dev,
    )?;
    let mut w_dev = DenseMatrix::<R, F>::uninit(client, r, s);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        &basis.q,
        &omega,
        F::new(0.0),
        &mut w_dev,
    )?;
    let h_host = dense_to_f64_col_major(client, &h_dev)?;
    let w_host = dense_to_f64_col_major(client, &w_dev)?;
    let tr_h: f64 = (0..r).map(|j| h_host[j + j * r]).sum();

    let mut t_samples = Vec::with_capacity(s);
    for i in 0..s {
        let s_col = &basis.s_mat[(i * r)..((i + 1) * r)];
        let w_col = &w_host[(i * r)..((i + 1) * r)];
        let mut s_h_s = 0.0_f64;
        let mut sw = 0.0_f64;
        if basis.dropped[i] {
            for col in 0..r {
                let sc = s_col[col];
                sw += sc * w_col[col];
                if sc == 0.0 {
                    continue;
                }
                let mut acc = 0.0_f64;
                for row in 0..r {
                    acc += s_col[row] * h_host[row + col * r];
                }
                s_h_s += acc * sc;
            }
        }
        t_samples.push(tr_h - s_h_s + basis.c_vec[i] * sw);
    }
    let (trace, trace_std_error) = sample_mean_and_se(&t_samples);

    Ok(XTraceDiagResult {
        trace,
        trace_std_error,
        diag,
        diag_std_error,
        matvecs,
        sketch_rank: r,
    })
}
