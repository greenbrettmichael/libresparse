//! Randomized Nyström Low-Rank Approximation and Frangella–Tropp–Udell Randomized Nyström
//! Preconditioning (Nyström-PCG) for large symmetric positive-semidefinite (SPSD) and symmetric
//! positive-definite (SPD) sparse, dense, and matrix-free [`LinearOperator`]s.
//!
//! # Algorithms & Components
//! - **[`nystrom_approx`] / [`nystrom_approx_csr`] / [`nystrom_approx_dense`]**:
//!   Shifted and truncated randomized Nyström SPSD approximation
//!   `Â_nys = (A Ω)(Ωᵀ A Ω)†(A Ω)ᵀ = U diag(λ̂) Uᵀ` (`Uᵀ U = Iₖ`, `λ̂₀ ≥ … ≥ λ̂ₖ₋₁ ≥ 0`) following
//!   Tropp, Yurtsever, Udell & Cevher (2017) and Frangella, Tropp & Udell (2023, Alg. 2.1). Uses
//!   GPU-resident Gaussian or Subsampled Randomized Hadamard Transform (SRHT) sketching, adaptive
//!   shift stabilization `Y_ν = A Ω + ν Ω`, Cholesky or pseudoinverse square-root compression
//!   `Z = Y_ν (Ωᵀ Y_ν)⁻¹/²`, and tall-skinny Cholesky-QR2/QR3 thin SVD (avoiding expensive
//!   `n × ℓ` bidiagonalization).
//! - **[`NystromPreconditioner`]**:
//!   GPU-resident Frangella–Tropp–Udell (2023, Alg. 2.2) randomized Nyström preconditioner
//!   implementing [`Preconditioner`] for regularized SPD systems `(A + μ I) x = b` (kernel ridge
//!   regression, Gaussian Processes, Tikhonov-regularized inverse problems, and ridge-regularized
//!   normal equations) as well as unshifted SPD systems (`μ = 0`):
//!   `P⁻¹ r = (λ̂_tail + μ) U (Λ̂ + μ I)⁻¹ Uᵀ r + (I - U Uᵀ) r = r + U diag(d) (Uᵀ r)`, where
//!   `dᵢ = (λ̂_tail + μ) / (λ̂ᵢ + μ) - 1 ∈ (-1, 0]`.
//!   Each [`Preconditioner::apply`] runs on GPU in 2 kernel launches with zero allocations and
//!   zero host synchronization. Supports instant `O(k)` regularization updates via
//!   [`NystromPreconditioner::update_regularization`] without re-sketching `A`.
//! - **[`ShiftedOperator`] & [`nystrom_pcg_solve`]**:
//!   Zero-copy matrix-free `(A + μ I)` wrapper and one-call Nyström-PCG solver.
//!
//! # Portability
//! All GPU kernels are strictly portable across CUDA, Vulkan (`wgpu-spirv`), and WebGPU/WGSL
//! (`wgpu`): pure-`u32` PRNG and bit-parity SRHT (no `u64`), zero float atomics, `<= 5` storage
//! buffers, and `<= 512 B` shared memory.
//!
//! # References
//! - Halko, N., Martinsson, P. G., & Tropp, J. A. (2011). Finding structure with randomness:
//!   Probabilistic algorithms for constructing approximate matrix decompositions. *SIAM Review*,
//!   53(2), 217–288.
//! - Tropp, J. A., Yurtsever, A., Udell, M., & Cevher, V. (2017). Fixed-rank approximation of a
//!   positive-semidefinite matrix from streaming data. *Advances in Neural Information Processing
//!   Systems (NeurIPS)*, 30.
//! - Frangella, Z., Tropp, J. A., & Udell, M. (2023). Randomized Nyström preconditioning.
//!   *SIAM Journal on Matrix Analysis and Applications*, 44(2), 718–752.

use core::mem::size_of;
use std::collections::HashMap;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::axpy;
use crate::blas2::gemv;
use crate::blas3::{gemm, trsm};
use crate::cholesky::potrf;
use crate::dense::DenseMatrix;
use crate::descriptors::{Diag, Side, Transpose, Uplo};
use crate::eigen::{EigJob, syevd};
use crate::error::{LibreSparseError, Result};
use crate::pcg::{IterativeConfig, SolveReport, pcg_solve};
use crate::spectral_common::{
    cpu_small_svd, cpu_sym_eigen, dense_col_norms, dense_to_f64_col_major, f64_col_major_to_dense,
    f64_to_scalar, random_gaussian_matrix, scalar_eps, thin_qr_orthonormalize_host_r,
};
use crate::svd::{SvdJob, gesvd};
use crate::traits::{LinearOperator, Preconditioner};
use crate::types::{CsrMatrix, DeviceVec, MAX_GRID_BLOCKS, WORKGROUP_SIZE, launch_config_1d};

// ============================================================================
// Public Configuration & Result Types
// ============================================================================

/// Random test matrix distribution used by [`nystrom_approx`] and [`NystromPreconditioner`].
///
/// Determines how the `n × ℓ` orthonormalized sketch matrix `Ω` (`Ωᵀ Ω = Iₗ`) is generated on GPU
/// before forming `Y = A Ω`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NystromSketch {
    /// Orthonormalized standard-normal Gaussian sketch `Ω = orth(G)` (default). Offers the
    /// sharpest theoretical spectral error bounds and works well for arbitrary matrix structures.
    Gaussian,
    /// Subsampled Randomized Hadamard Transform (SRHT) sketch `Ω = D H Rᵀ`.
    ///
    /// Materialized directly on GPU via pure-`u32` Walsh–Hadamard bit-parity and Rademacher
    /// diagonal hashing. Already exactly orthonormal when `n` is a power of 2 (skipping QR), and
    /// Cholesky-QR2 orthonormalized otherwise.
    Srht,
}

/// Configuration for randomized Nyström low-rank approximation ([`nystrom_approx`]) and
/// [`NystromPreconditioner`].
///
/// Use [`NystromConfig::new`] and its builder methods (`with_oversampling`, `with_shift`,
/// `with_power_iters`, `with_sketch`, `with_seed`) to tune the rank–accuracy–cost tradeoff.
#[derive(Debug, Clone, Copy)]
pub struct NystromConfig {
    /// Target approximation rank `k` (`1 <= rank <= n`).
    pub rank: usize,
    /// Extra sketch columns `p` beyond `rank`, giving sketch width
    /// `ℓ = min(n, rank + oversampling)`.
    ///
    /// Default: `0` (exact Frangella–Tropp–Udell Alg. 2.1/2.2 rank-`ℓ` sketch where every sketch
    /// column contributes to the preconditioner). Set `oversampling > 0` (e.g., `10`) for tighter
    /// truncated rank-`k` low-rank approximation.
    pub oversampling: usize,
    /// Optional explicit non-negative stabilization shift `ν ≥ 0` for `Y_ν = A Ω + ν Ω`.
    ///
    /// When `None` (default), uses the adaptive machine-precision shift
    /// `ν = c · ε_F · ‖Y‖_F` (`c = 1` for `f64`, `c = 2` for `f32`) to keep `Ωᵀ Y_ν` safely
    /// positive definite even when `A` is numerically rank-deficient.
    pub shift: Option<f64>,
    /// Number of optional subspace power iterations `q` before the final Nyström sketch
    /// (default: `0`, single-pass). Increasing `power_iters` sharpens spectral accuracy when
    /// eigenvalues decay slowly, at the cost of `q` extra block operator applications `A Ω` and
    /// orthonormalizations.
    pub power_iters: usize,
    /// Sketching distribution ([`NystromSketch::Gaussian`] or [`NystromSketch::Srht`]; default:
    /// `Gaussian`).
    pub sketch: NystromSketch,
    /// Deterministic PRNG seed for GPU test matrix generation.
    pub seed: u64,
}

impl NystromConfig {
    /// Default deterministic seed for Nyström sketching (`0x5EED_C0DE_4E59_5354`).
    pub const DEFAULT_SEED: u64 = 0x5EED_C0DE_4E59_5354;

    /// Create a single-pass Gaussian Nyström configuration for target rank `rank`.
    ///
    /// Defaults: `oversampling = 0`, `shift = None` (adaptive), `power_iters = 0`,
    /// `sketch = NystromSketch::Gaussian`, `seed = Self::DEFAULT_SEED`.
    ///
    /// # Parameters
    /// - `rank`: Target approximation rank `k` (`1 <= rank <= n`).
    ///
    /// # Returns
    /// A [`NystromConfig`] ready for [`nystrom_approx`] or [`NystromPreconditioner`].
    pub fn new(rank: usize) -> Self {
        Self {
            rank,
            oversampling: 0,
            shift: None,
            power_iters: 0,
            sketch: NystromSketch::Gaussian,
            seed: Self::DEFAULT_SEED,
        }
    }

    /// Set extra oversampling columns `p` beyond `rank`.
    ///
    /// # Parameters
    /// - `oversampling`: Number of extra sketch columns `p` (`ℓ = min(n, rank + p)`).
    ///
    /// # Returns
    /// Updated [`NystromConfig`].
    pub fn with_oversampling(mut self, oversampling: usize) -> Self {
        self.oversampling = oversampling;
        self
    }

    /// Set an explicit numerical stabilization shift `ν ≥ 0` (`None` selects the adaptive shift).
    ///
    /// # Parameters
    /// - `shift`: `Some(nu)` with `nu ≥ 0.0` for an explicit shift, or `None` for adaptive
    ///   `c · ε · ‖Y‖_F`.
    ///
    /// # Returns
    /// Updated [`NystromConfig`].
    pub fn with_shift(mut self, shift: Option<f64>) -> Self {
        self.shift = shift;
        self
    }

    /// Set the number of subspace power iterations `q` (`0` = single-pass).
    ///
    /// # Parameters
    /// - `power_iters`: Number of `Ω ← orth(A Ω)` subspace power iterations prior to sketching.
    ///
    /// # Returns
    /// Updated [`NystromConfig`].
    pub fn with_power_iters(mut self, power_iters: usize) -> Self {
        self.power_iters = power_iters;
        self
    }

    /// Select the sketching distribution ([`NystromSketch::Gaussian`] or [`NystromSketch::Srht`]).
    ///
    /// # Parameters
    /// - `sketch`: Test-matrix distribution.
    ///
    /// # Returns
    /// Updated [`NystromConfig`].
    pub fn with_sketch(mut self, sketch: NystromSketch) -> Self {
        self.sketch = sketch;
        self
    }

    /// Set the deterministic PRNG seed used to generate the GPU test matrix `Ω`.
    ///
    /// # Parameters
    /// - `seed`: 64-bit deterministic seed.
    ///
    /// # Returns
    /// Updated [`NystromConfig`].
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    fn validate(&self, n: usize) -> Result<usize> {
        if n == 0 {
            return Err(LibreSparseError::EmptyInput("nystrom_approx"));
        }
        if self.rank == 0 || self.rank > n {
            return Err(LibreSparseError::InvalidConfig(format!(
                "NystromConfig::rank ({}) must satisfy 1 <= rank <= n ({n})",
                self.rank
            )));
        }
        if let Some(s) = self.shift
            && (!s.is_finite() || s < 0.0)
        {
            return Err(LibreSparseError::InvalidConfig(format!(
                "NystromConfig::shift ({s}) must be finite and >= 0"
            )));
        }
        Ok(self.rank.saturating_add(self.oversampling).min(n))
    }
}

/// Output of a shifted and truncated randomized Nyström SPSD approximation:
/// `A ≈ Â_nys = (A Ω)(Ωᵀ A Ω)†(A Ω)ᵀ = U diag(λ̂) Uᵀ`.
///
/// Stores the top-`k` approximate eigenpairs of a symmetric positive-semidefinite (SPSD) operator
/// on GPU. Used for low-rank kernel/covariance surrogates, spectral decay and effective-dimension
/// diagnostics (`d_eff(μ)`), fast matrix-vector surrogate evaluation ([`Self::apply`]), dense
/// reconstruction ([`Self::reconstruct_dense`]), and zero-cost construction of a
/// [`NystromPreconditioner`] via [`Self::into_preconditioner`].
pub struct NystromApprox<F: Float> {
    /// Top `k` approximate eigenvalues on device in descending non-negative order
    /// (`λ̂₀ ≥ λ̂₁ ≥ … ≥ λ̂ₖ₋₁ ≥ 0`).
    pub eigenvalues: DeviceVec<F>,
    /// Host `f64` copy of the top `k` approximate eigenvalues (`λ̂₀ ≥ … ≥ λ̂ₖ₋₁ ≥ 0`).
    pub eigenvalues_host: Vec<f64>,
    /// Orthonormal approximate eigenvectors `U` (`n × k`, column-major, `Uᵀ U = Iₖ`) on device.
    pub eigenvectors: DenseMatrix<F>,
    /// Tail eigenvalue `λ̂_tail` used by [`NystromPreconditioner`] to bound the uncaptured
    /// spectrum (`λ̂ₖ` when oversampled with `k < ℓ`, or `λ̂ₖ₋₁` otherwise).
    pub tail_eigenvalue: f64,
    /// Actual numerical stabilization shift `ν ≥ 0` applied during sketch factorization.
    pub shift_used: f64,
}

impl<F: Float + CubeElement + num_traits::Float> NystromApprox<F> {
    /// Return the ambient operator dimension `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.eigenvectors.nrows()
    }

    /// Return the Nyström approximation rank `k`.
    #[inline]
    pub fn rank(&self) -> usize {
        self.eigenvectors.ncols()
    }

    /// Estimate the effective dimension `d_eff(μ) ≈ Σᵢ λ̂ᵢ / (λ̂ᵢ + μ)` for regularization `μ > 0`.
    ///
    /// When `rank >= d_eff(μ)` (up to small constant oversampling), [`NystromPreconditioner`]
    /// achieves an `O(1)` preconditioned condition number for `(A + μ I) x = b`
    /// (Frangella, Tropp & Udell 2023). For non-positive or non-finite `mu`, returns the count
    /// of strictly positive approximate eigenvalues.
    ///
    /// # Parameters
    /// - `mu`: Regularization parameter `μ` in `(A + μ I)`.
    ///
    /// # Returns
    /// Estimated effective dimension `d_eff(μ) ∈ [0, k]`.
    pub fn effective_dimension(&self, mu: f64) -> f64 {
        if !mu.is_finite() || mu <= 0.0 {
            return self.eigenvalues_host.iter().filter(|&&l| l > 0.0).count() as f64;
        }
        self.eigenvalues_host
            .iter()
            .map(|&l| {
                let lp = l.max(0.0);
                lp / (lp + mu)
            })
            .sum()
    }

    /// Apply the low-rank Nyström surrogate on GPU: overwrite `y` with
    /// `Â x = U (diag(λ̂) (Uᵀ x))`.
    ///
    /// Executes in two GPU steps: `w = Uᵀ x` (`gemv`) followed by a fused tiled update
    /// `y = U (λ̂ ⊙ w)`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to launch GPU kernels.
    /// - `x`: Input vector on device of length `n = self.nrows()`.
    /// - `y`: Output vector on device of length `n`, overwritten with `Â x`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `x.len() != self.nrows()` or
    ///   `y.len() != self.nrows()`.
    pub fn apply(&self, client: &Client, x: &DeviceVec<F>, y: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        let n = self.nrows();
        let k = self.rank();
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "NystromApprox::apply (x)",
                expected: n,
                actual: x.len(),
            });
        }
        if y.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "NystromApprox::apply (y)",
                expected: n,
                actual: y.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        if k == 0 {
            y.fill_zero(client);
            return Ok(());
        }
        let mut w = DeviceVec::<F>::uninit(client, k);
        gemv(
            client,
            Transpose::Trans,
            F::new(1.0),
            &self.eigenvectors,
            x,
            F::new(0.0),
            &mut w,
        )?;
        launch_nystrom_apply_update::<F>(
            client,
            x,
            &self.eigenvectors,
            &w,
            &self.eigenvalues,
            y,
            false,
        );
        Ok(())
    }

    /// Materialize the dense `n × n` Nyström approximation `Â = U diag(λ̂) Uᵀ` on GPU via
    /// column scaling and BLAS-3 `gemm`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to allocate the output matrix and launch GPU kernels.
    ///
    /// # Returns
    /// Dense `n × n` column-major [`DenseMatrix`] holding `U diag(λ̂) Uᵀ`.
    ///
    /// # Errors
    /// Propagates GPU BLAS errors if `gemm` dispatch fails.
    pub fn reconstruct_dense(&self, client: &Client) -> Result<DenseMatrix<F>> {
        crate::context::require_float_support::<F>(client, "reconstruct_dense")?;
        let n = self.nrows();
        let k = self.rank();
        let mut out = DenseMatrix::<F>::zeros(client, n, n);
        if n == 0 || k == 0 {
            return Ok(out);
        }
        let u_scaled = DenseMatrix::<F>::uninit(client, n, k);
        launch_mat_scale_cols(client, &self.eigenvectors, &self.eigenvalues, &u_scaled);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::Trans,
            F::new(1.0),
            &u_scaled,
            &self.eigenvectors,
            F::new(0.0),
            &mut out,
        )?;
        Ok(out)
    }

    /// Consume this Nyström approximation to build a [`NystromPreconditioner`] for
    /// `(A + μ I) x = b` (or unshifted `A x = b` when `mu == 0.0`) with zero additional operator
    /// applications.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to upload the `k`-element Woodbury scaling vector.
    /// - `mu`: Non-negative regularization parameter `μ ≥ 0.0` (must satisfy
    ///   `self.tail_eigenvalue + mu > 0.0`).
    ///
    /// # Returns
    /// A GPU-resident [`NystromPreconditioner`] ready for [`pcg_solve`] or other Krylov solvers.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `mu` is negative or non-finite, or if
    ///   `self.tail_eigenvalue.max(0.0) + mu <= 0.0`.
    pub fn into_preconditioner(self, client: &Client, mu: f64) -> Result<NystromPreconditioner<F>> {
        crate::context::require_float_support::<F>(client, "into_preconditioner")?;
        NystromPreconditioner::from_approx(client, self, mu)
    }
}

// ============================================================================
// Portable GPU Kernels (Pure-u32 SRHT, Matrix Scaling, Fused Precond Apply)
// ============================================================================

/// Pure-`u32` MurmurHash3 fmix32 finalizer (100% WebGPU/WGSL portable, no `u64`).
#[cube]
fn hash_u32_nystrom(x_in: u32) -> u32 {
    let mut x = x_in;
    x = x ^ (x >> 16u32);
    x = x * 0x7feb_352du32;
    x = x ^ (x >> 15u32);
    x = x * 0x846c_a68bu32;
    x = x ^ (x >> 16u32);
    x
}

/// Materialize an `nrows x ncols` SRHT sketch matrix $\Omega = D H_N R^T$ directly on GPU:
/// $\Omega_{i, j} = \text{scale} \cdot d_i \cdot (-1)^{\operatorname{popcount}(i \mathbin{\&} c_j)}$.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn fill_srht_mat_kernel<F: Float + CubeElement>(
    out: &mut [F],
    sampled_cols: &[u32],
    nrows_u32: u32,
    ncols_u32: u32,
    ld_u32: u32,
    scale: InputScalar,
    seed_lo: u32,
    seed_hi: u32,
) {
    let scale = scale.get::<F>();
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = nrows_u32 as usize;
    let total = m * (ncols_u32 as usize);
    let ld = ld_u32 as usize;
    let neg_scale = F::new(0.0_f32) - scale;

    while idx < total {
        let col = idx / m;
        let row = idx - col * m;
        let r_u32 = row as u32;
        let c_idx = sampled_cols[col];

        // Parity of popcount(r_u32 & c_idx) using pure u32 bit folding.
        let mut v = r_u32 & c_idx;
        v = v ^ (v >> 16u32);
        v = v ^ (v >> 8u32);
        v = v ^ (v >> 4u32);
        v = v ^ (v >> 2u32);
        v = v ^ (v >> 1u32);
        let hadamard_parity = v & 1u32;

        // Random Rademacher diagonal sign d[row] in {+1, -1}.
        let rad_bit =
            hash_u32_nystrom(r_u32 ^ seed_lo ^ hash_u32_nystrom(seed_hi ^ 0x9e37_79b9u32)) & 1u32;

        let sign_bit = hadamard_parity ^ rad_bit;
        out[row + col * ld] = if sign_bit == 0u32 { scale } else { neg_scale };
        idx += stride;
    }
}

/// In-place matrix AXPY: `y[r, c] += alpha * x[r, c]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn mat_axpy_kernel<F: Float + CubeElement>(
    y: &mut [F],
    x: &[F],
    alpha: InputScalar,
    nrows_u32: u32,
    ncols_u32: u32,
    ld_y_u32: u32,
    ld_x_u32: u32,
) {
    let alpha = alpha.get::<F>();
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = nrows_u32 as usize;
    let total = m * (ncols_u32 as usize);
    let ld_y = ld_y_u32 as usize;
    let ld_x = ld_x_u32 as usize;
    while idx < total {
        let col = idx / m;
        let row = idx - col * m;
        y[row + col * ld_y] += alpha * x[row + col * ld_x];
        idx += stride;
    }
}

/// Out-of-place matrix copy: `dst[r, c] = src[r, c]`.
#[cube(launch_unchecked)]
fn mat_copy_kernel<F: Float>(
    src: &[F],
    dst: &mut [F],
    nrows_u32: u32,
    ncols_u32: u32,
    ld_src_u32: u32,
    ld_dst_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = nrows_u32 as usize;
    let total = m * (ncols_u32 as usize);
    let ld_src = ld_src_u32 as usize;
    let ld_dst = ld_dst_u32 as usize;
    while idx < total {
        let col = idx / m;
        let row = idx - col * m;
        dst[row + col * ld_dst] = src[row + col * ld_src];
        idx += stride;
    }
}

/// In-place row scaling: `w[r, c] *= d[r]` for `0 <= r < nrows`, `0 <= c < ncols`.
#[cube(launch_unchecked)]
fn mat_scale_rows_kernel<F: Float>(
    w: &mut [F],
    d: &[F],
    nrows_u32: u32,
    ncols_u32: u32,
    ld_w_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = nrows_u32 as usize;
    let total = m * (ncols_u32 as usize);
    let ld_w = ld_w_u32 as usize;
    while idx < total {
        let col = idx / m;
        let row = idx - col * m;
        w[row + col * ld_w] *= d[row];
        idx += stride;
    }
}

/// Out-of-place column scaling: `dst[r, c] = src[r, c] * d[c]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn mat_scale_cols_kernel<F: Float>(
    src: &[F],
    d: &[F],
    dst: &mut [F],
    nrows_u32: u32,
    ncols_u32: u32,
    ld_src_u32: u32,
    ld_dst_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = nrows_u32 as usize;
    let total = m * (ncols_u32 as usize);
    let ld_src = ld_src_u32 as usize;
    let ld_dst = ld_dst_u32 as usize;
    while idx < total {
        let col = idx / m;
        let row = idx - col * m;
        dst[row + col * ld_dst] = src[row + col * ld_src] * d[col];
        idx += stride;
    }
}

/// In-place symmetrization of a square matrix: `A <- 0.5 * (A + A^T)`.
#[cube(launch_unchecked)]
fn symmetrize_square_kernel<F: Float>(a: &mut [F], n_u32: u32, ld_u32: u32) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let total = n * n;
    let ld = ld_u32 as usize;
    let half = F::new(0.5_f32);
    while idx < total {
        let col = idx / n;
        let row = idx - col * n;
        if row < col {
            let p1 = row + col * ld;
            let p2 = col + row * ld;
            let avg = half * (a[p1] + a[p2]);
            a[p1] = avg;
            a[p2] = avg;
        }
        idx += stride;
    }
}

/// Fused shared-memory-tiled low-rank update:
/// - `add_r = true`:  `z[row] = r[row] + sum_{j=0..k-1} U[row, j] * (w[j] * d[j])`
/// - `add_r = false`: `z[row] =          sum_{j=0..k-1} U[row, j] * (w[j] * d[j])`
///
/// Uses 64-element shared memory tiles (`<= 512 B` in `f64`), coalesced column-major reads of `U`,
/// 5 storage buffers, zero float atomics, and uniform workgroup barriers across all lanes.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn nystrom_apply_update_kernel<F: Float>(
    r: &[F],
    u: &[F],
    w: &[F],
    d: &[F],
    z: &mut [F],
    n_u32: u32,
    k_u32: u32,
    ld_u32: u32,
    #[comptime] add_r: bool,
) {
    let tid = UNIT_POS_X as usize;
    let block_dim = CUBE_DIM_X as usize;
    let grid_stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let ld = ld_u32 as usize;

    let mut sw = Shared::<[F]>::new_slice(64usize);

    let mut base_row = (CUBE_POS_X as usize) * block_dim;
    while base_row < n {
        let row = base_row + tid;
        let in_bounds = row < n;
        let mut acc = F::new(0.0_f32);

        let mut j0 = 0usize;
        while j0 < k {
            let rem = k - j0;
            let mut tile_len = 64usize;
            if rem < 64usize {
                tile_len = rem;
            }
            if tid < tile_len {
                let j = j0 + tid;
                sw[tid] = w[j] * d[j];
            }
            sync_cube();

            if in_bounds {
                let mut t = 0usize;
                while t < tile_len {
                    acc += u[row + (j0 + t) * ld] * sw[t];
                    t += 1;
                }
            }
            sync_cube();
            j0 += 64usize;
        }

        if in_bounds {
            if comptime!(add_r) {
                z[row] = r[row] + acc;
            } else {
                z[row] = acc;
            }
        }
        base_row += grid_stride;
    }
}

// ============================================================================
// GPU Kernel Launch Wrappers & Host Helpers
// ============================================================================

fn launch_mat_axpy<F: Float + CubeElement>(
    client: &Client,
    y: &mut DenseMatrix<F>,
    x: &DenseMatrix<F>,
    alpha: F,
) {
    let total = y.nrows() * y.ncols();
    if total == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        mat_axpy_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            y.as_array_arg(),
            x.as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            y.nrows() as u32,
            y.ncols() as u32,
            y.ld() as u32,
            x.ld() as u32,
        );
    }
}

fn launch_mat_copy<F: Float + CubeElement>(
    client: &Client,
    src: &DenseMatrix<F>,
    dst: &mut DenseMatrix<F>,
) {
    let total = src.nrows() * src.ncols();
    if total == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        mat_copy_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            src.as_array_arg(),
            dst.as_array_arg(),
            src.nrows() as u32,
            src.ncols() as u32,
            src.ld() as u32,
            dst.ld() as u32,
        );
    }
}

fn launch_mat_scale_rows<F: Float + CubeElement>(
    client: &Client,
    w: &mut DenseMatrix<F>,
    d: &DeviceVec<F>,
) {
    let total = w.nrows() * w.ncols();
    if total == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        mat_scale_rows_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            w.as_array_arg(),
            d.as_array_arg(),
            w.nrows() as u32,
            w.ncols() as u32,
            w.ld() as u32,
        );
    }
}

fn launch_mat_scale_cols<F: Float + CubeElement>(
    client: &Client,
    src: &DenseMatrix<F>,
    d: &DeviceVec<F>,
    dst: &DenseMatrix<F>,
) {
    let total = src.nrows() * src.ncols();
    if total == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        mat_scale_cols_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            src.as_array_arg(),
            d.as_array_arg(),
            dst.as_array_arg(),
            src.nrows() as u32,
            src.ncols() as u32,
            src.ld() as u32,
            dst.ld() as u32,
        );
    }
}

fn launch_symmetrize_square<F: Float + CubeElement>(client: &Client, a: &mut DenseMatrix<F>) {
    let n = a.nrows();
    let total = n * n;
    if total == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        symmetrize_square_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            n as u32,
            a.ld() as u32,
        );
    }
}

fn launch_nystrom_apply_update<F: Float + CubeElement>(
    client: &Client,
    r: &DeviceVec<F>,
    u: &DenseMatrix<F>,
    w: &DeviceVec<F>,
    d: &DeviceVec<F>,
    z: &mut DeviceVec<F>,
    add_r: bool,
) {
    let n = u.nrows();
    let k = u.ncols();
    if n == 0 {
        return;
    }
    let block_dim = WORKGROUP_SIZE as usize;
    let blocks = n.div_ceil(block_dim).clamp(1, MAX_GRID_BLOCKS as usize);
    unsafe {
        nystrom_apply_update_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(blocks as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            r.as_array_arg(),
            u.as_array_arg(),
            w.as_array_arg(),
            d.as_array_arg(),
            z.as_array_arg(),
            n as u32,
            k as u32,
            u.ld() as u32,
            add_r,
        );
    }
}

/// Deterministic $O(\ell)$ sampling of $\ell$ distinct indices from `0..n_pad` without replacement
/// using sparse Fisher–Yates and SplitMix64.
fn sample_distinct_u32(n_pad: usize, l: usize, seed: u64) -> Vec<u32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut swapped = HashMap::<usize, usize>::with_capacity(l.saturating_mul(2));
    let mut out = Vec::with_capacity(l);
    for i in 0..l {
        let remaining = n_pad - i;
        let j = i + ((next_u64() as usize) % remaining);
        let val_j = *swapped.get(&j).unwrap_or(&j);
        let val_i = *swapped.get(&i).unwrap_or(&i);
        swapped.insert(j, val_i);
        out.push(val_j as u32);
    }
    out
}

/// Generate an orthonormalized GPU test matrix $\Omega \in \mathbb{R}^{n \times \ell}$ using the
/// configured [`NystromSketch`] strategy.
fn generate_sketch_matrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    n: usize,
    l: usize,
    sketch: NystromSketch,
    seed: u64,
) -> Result<DenseMatrix<F>> {
    match sketch {
        NystromSketch::Gaussian => {
            let mut omega = random_gaussian_matrix::<F>(client, n, l, seed);
            let (q, _) = thin_qr_orthonormalize_host_r(client, &mut omega, false, true)?;
            Ok(q)
        }
        NystromSketch::Srht => {
            let n_pad = n.next_power_of_two().max(1);
            let cols = sample_distinct_u32(n_pad, l, seed);
            let cols_dev = DeviceVec::<u32>::from_slice(client, &cols);
            let mut omega = DenseMatrix::<F>::uninit(client, n, l);
            let scale = f64_to_scalar::<F>(1.0 / (n_pad as f64).sqrt());
            let total = n * l;
            if total > 0 {
                let (cc, cd) = launch_config_1d(total);
                unsafe {
                    fill_srht_mat_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        omega.as_array_arg(),
                        cols_dev.as_array_arg(),
                        n as u32,
                        l as u32,
                        omega.ld() as u32,
                        InputScalar::new(scale, F::elem_type_native()),
                        (seed & 0xFFFF_FFFF) as u32,
                        (seed >> 32) as u32,
                    );
                }
            }
            // When n is a power of 2, D * H_n * R^T already has strictly orthonormal columns
            // (Omega^T * Omega = I_l to machine precision). For non-power-of-2 n, orthonormalize
            // via fast Cholesky-QR2 so Omega^T * Omega = I_l holds identically.
            if n.is_power_of_two() {
                Ok(omega)
            } else {
                let (q, _) = thin_qr_orthonormalize_host_r(client, &mut omega, false, true)?;
                Ok(q)
            }
        }
    }
}

/// Small host `f64` lower Cholesky factorization `A = L Lᵀ`, returning `(L, min_diag, max_diag)`
/// or `None` if a non-positive pivot is encountered.
fn cpu_cholesky_lower(n: usize, a: &[f64]) -> Option<(Vec<f64>, f64, f64)> {
    let mut l = vec![0.0f64; n * n];
    let mut min_diag = f64::INFINITY;
    let mut max_diag = 0.0f64;
    for j in 0..n {
        let mut sum = 0.0f64;
        for k in 0..j {
            let v = l[j + k * n];
            sum += v * v;
        }
        let diag = a[j + j * n] - sum;
        if !diag.is_finite() || diag <= 0.0 {
            return None;
        }
        let ljj = diag.sqrt();
        l[j + j * n] = ljj;
        if ljj < min_diag {
            min_diag = ljj;
        }
        if ljj > max_diag {
            max_diag = ljj;
        }
        let inv_ljj = 1.0 / ljj;
        for i in (j + 1)..n {
            let mut s = 0.0f64;
            for k in 0..j {
                s += l[i + k * n] * l[j + k * n];
            }
            let val = (a[i + j * n] - s) * inv_ljj;
            if !val.is_finite() {
                return None;
            }
            l[i + j * n] = val;
        }
    }
    Some((l, min_diag, max_diag))
}

// ============================================================================
// Core Randomized Nyström Approximation
// ============================================================================

/// Compute a shifted and truncated randomized Nyström low-rank spectral approximation
/// `A ≈ U diag(λ̂) Uᵀ` for any symmetric positive-semidefinite (SPSD) or symmetric
/// positive-definite (SPD) [`LinearOperator`].
///
/// Works seamlessly with [`CsrMatrix`], [`DenseMatrix`], [`BsrMatrix`](crate::BsrMatrix), or any
/// custom matrix-free GPU [`LinearOperator`].
///
/// # Algorithm
/// Implements the shift-stabilized randomized Nyström approximation of Tropp et al. (2017) and
/// Frangella, Tropp & Udell (2023, Algorithm 2.1):
/// 1. Generate an orthonormalized `n × ℓ` random test matrix `Ω` (`ℓ = min(n, rank + oversampling)`)
///    using [`NystromConfig::sketch`] and [`NystromConfig::seed`].
/// 2. Optionally run `config.power_iters` subspace power iterations `Ω ← orth(A Ω)` to sharpen
///    spectral separation when eigenvalues decay slowly.
/// 3. Form the sketch `Y = A Ω` in a single batched [`LinearOperator::apply_mat`] call.
/// 4. Compute `‖Y‖_F` on device and apply stabilization shift `Y_ν = Y + ν Ω`, where `ν` is
///    `config.shift` or an adaptive machine-precision multiple of `‖Y‖_F`.
/// 5. Form the `ℓ × ℓ` symmetrized Gram matrix `B = Ωᵀ Y_ν` and compute `Z = Y_ν B⁻¹/²` via
///    Cholesky factorization ([`potrf`] + [`trsm`], or host `f64` Cholesky for `ℓ <= 256`),
///    automatically falling back to a truncated symmetric eigendecomposition pseudoinverse
///    ([`syevd`] or host Jacobi) if `B` is nearly rank-deficient.
/// 6. Compute the tall-skinny thin QR factorization `Z = Q R_Z`, take the thin SVD of the small
///    `ℓ × ℓ` factor `R_Z = U_hat Σ V_hatᵀ` (host `f64` for `ℓ <= 128`, device [`gesvd`]
///    otherwise), recover eigenvalues `λ̂ᵢ = max(σᵢ² - ν, 0)`, and lift the top `k = config.rank`
///    eigenvectors `U = Q U_hat[:, 0..k]`.
///
/// # Parameters
/// - `client`: Active CubeCL [`Client`] used to allocate buffers and dispatch GPU kernels.
/// - `op`: Square SPSD/SPD [`LinearOperator`] `A` of dimension `n × n`.
/// - `config`: Sketching, rank, oversampling, power iteration, and shift parameters
///   ([`NystromConfig`]).
///
/// # Returns
/// A [`NystromApprox`] containing the top `k` approximate eigenvalues (`λ̂₀ >= … >= λ̂ₖ₋₁ >= 0`),
/// orthonormal eigenvector matrix `U` (`n × k`), tail eigenvalue `λ̂_tail` (`λ̂ₖ` when `k < ℓ`,
/// else `λ̂ₖ₋₁`), and stabilization shift `ν` used.
///
/// # Errors
/// - [`LibreSparseError::EmptyInput`] if `op.nrows() == 0`.
/// - [`LibreSparseError::InvalidConfig`] if `config.rank == 0`, `config.rank > op.nrows()`, or
///   `config.shift` is negative or non-finite.
/// - [`LibreSparseError::DeviceError`] if `A Ω` contains non-finite entries.
/// - Propagates any error returned by `op.apply_mat` or underlying BLAS/LAPACK routines.
///
/// # References
/// - Tropp, J. A., Yurtsever, A., Udell, M., & Cevher, V. (2017). Fixed-rank approximation of a
///   positive-semidefinite matrix from streaming data. *Advances in Neural Information Processing
///   Systems (NeurIPS)*, 30.
/// - Frangella, Z., Tropp, J. A., & Udell, M. (2023). Randomized Nyström preconditioning.
///   *SIAM Journal on Matrix Analysis and Applications*, 44(2), 718–752.
pub fn nystrom_approx<F: Float + CubeElement + num_traits::Float, O: LinearOperator<F> + ?Sized>(
    client: &Client,
    op: &O,
    config: NystromConfig,
) -> Result<NystromApprox<F>> {
    crate::context::require_float_support::<F>(client, "nystrom_approx")?;
    let n = op.nrows();
    let l = config.validate(n)?;
    let k = config.rank;
    let is_f32 = size_of::<F>() <= 4;

    // 1. Generate orthonormalized test matrix Omega (n x l).
    let mut omega = generate_sketch_matrix::<F>(client, n, l, config.sketch, config.seed)?;
    let mut y = DenseMatrix::<F>::uninit(client, n, l);

    // 2. Optional subspace power iterations: Omega <- qr(A * Omega).
    for _ in 0..config.power_iters {
        op.apply_mat(client, &omega, &mut y)?;
        let (q, _) = thin_qr_orthonormalize_host_r(client, &mut y, false, true)?;
        omega = q;
    }

    // 3. Single-pass Nyström sketch: Y = A * Omega (n x l).
    op.apply_mat(client, &omega, &mut y)?;

    // 4. Compute ||Y||_F on GPU and determine stabilization shift nu.
    let col_norms = dense_col_norms(client, &y)?;
    let y_frob = col_norms.iter().map(|c| c * c).sum::<f64>().sqrt();
    if !y_frob.is_finite() {
        return Err(LibreSparseError::DeviceError(
            "nystrom_approx encountered non-finite entries in A * Omega".into(),
        ));
    }
    if y_frob == 0.0 {
        let u = omega.submatrix(0, 0, n, k)?.to_owned_matrix(client)?;
        let eigenvalues = DeviceVec::<F>::zeros(client, k);
        return Ok(NystromApprox {
            eigenvalues,
            eigenvalues_host: vec![0.0; k],
            eigenvectors: u,
            tail_eigenvalue: 0.0,
            shift_used: config.shift.unwrap_or(0.0),
        });
    }

    let nu = match config.shift {
        Some(s) => s,
        None => {
            let mult = if is_f32 { 2.0 } else { 1.0 };
            mult * scalar_eps::<F>() * y_frob
        }
    };

    // Shift Y_nu = Y + nu * Omega in place.
    if nu > 0.0 {
        launch_mat_axpy(client, &mut y, &omega, f64_to_scalar::<F>(nu));
    }

    // 5. Form Gram matrix B = Omega^T * Y_nu (l x l).
    let mut b = DenseMatrix::<F>::uninit(client, l, l);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        &omega,
        &y,
        F::new(0.0),
        &mut b,
    )?;

    // 6. Compute Z = Y_nu * B^{-1/2} (n x l) via Cholesky + TRSM (fast path) or
    //    symmetric pseudoinverse square-root fallback for rank-deficient/indefinite B.
    let mut z = if l <= 256 {
        let b_raw = dense_to_f64_col_major(client, &b)?;
        let mut b_sym = vec![0.0f64; l * l];
        for col in 0..l {
            for row in 0..=col {
                let v = 0.5 * (b_raw[row + col * l] + b_raw[col + row * l]);
                b_sym[row + col * l] = v;
                b_sym[col + row * l] = v;
            }
        }
        let cond_guard = if is_f32 { 1.0e-5 } else { 1.0e-12 };
        if let Some((l_host, d_min, d_max)) = cpu_cholesky_lower(l, &b_sym)
            && d_max > 0.0
            && d_min > cond_guard * d_max
        {
            let l_dev = f64_col_major_to_dense::<F>(client, l, l, &l_host)?;
            trsm(
                client,
                Side::Right,
                Uplo::Lower,
                Transpose::Trans,
                Diag::NonUnit,
                F::new(1.0),
                &l_dev,
                &mut y,
            )?;
            y
        } else {
            let (evals, evecs) = cpu_sym_eigen(l, &b_sym);
            let max_eval = evals.last().copied().unwrap_or(0.0).max(0.0);
            if max_eval == 0.0 {
                let u = omega.submatrix(0, 0, n, k)?.to_owned_matrix(client)?;
                let eigenvalues = DeviceVec::<F>::zeros(client, k);
                return Ok(NystromApprox {
                    eigenvalues,
                    eigenvalues_host: vec![0.0; k],
                    eigenvectors: u,
                    tail_eigenvalue: 0.0,
                    shift_used: nu,
                });
            }
            let tol = (l as f64) * scalar_eps::<F>() * max_eval;
            let mut b_inv_sqrt = vec![0.0f64; l * l];
            for col in 0..l {
                let s = if evals[col] > tol {
                    1.0 / evals[col].sqrt()
                } else {
                    0.0
                };
                for row in 0..l {
                    b_inv_sqrt[row + col * l] = evecs[row + col * l] * s;
                }
            }
            let b_inv_sqrt_dev = f64_col_major_to_dense::<F>(client, l, l, &b_inv_sqrt)?;
            let mut z_out = DenseMatrix::<F>::uninit(client, n, l);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                &y,
                &b_inv_sqrt_dev,
                F::new(0.0),
                &mut z_out,
            )?;
            z_out
        }
    } else {
        launch_symmetrize_square(client, &mut b);
        let mut b_chol = b.clone_device(client);
        if potrf(client, &mut b_chol).is_ok() {
            trsm(
                client,
                Side::Right,
                Uplo::Lower,
                Transpose::Trans,
                Diag::NonUnit,
                F::new(1.0),
                &b_chol,
                &mut y,
            )?;
            y
        } else {
            let eig = syevd(client, EigJob::ValuesAndVectors, Uplo::Lower, &b)?;
            let evals_raw = eig.eigenvalues.to_vec(client)?;
            let evals_f64: Vec<f64> = evals_raw
                .iter()
                .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0))
                .collect();
            let max_eval = evals_f64.iter().copied().fold(0.0f64, f64::max);
            if max_eval == 0.0 {
                let u = omega.submatrix(0, 0, n, k)?.to_owned_matrix(client)?;
                let eigenvalues = DeviceVec::<F>::zeros(client, k);
                return Ok(NystromApprox {
                    eigenvalues,
                    eigenvalues_host: vec![0.0; k],
                    eigenvectors: u,
                    tail_eigenvalue: 0.0,
                    shift_used: nu,
                });
            }
            let tol = (l as f64) * scalar_eps::<F>() * max_eval;
            let inv_sqrt_vals: Vec<F> = evals_f64
                .iter()
                .map(|&ev| {
                    if ev > tol {
                        f64_to_scalar::<F>(1.0 / ev.sqrt())
                    } else {
                        F::new(0.0)
                    }
                })
                .collect();
            let inv_sqrt_dev = DeviceVec::from_slice(client, &inv_sqrt_vals);
            let evecs_dev = eig.eigenvectors.expect("EigJob::ValuesAndVectors");
            let b_inv_sqrt_dev = DenseMatrix::<F>::uninit(client, l, l);
            launch_mat_scale_cols(client, &evecs_dev, &inv_sqrt_dev, &b_inv_sqrt_dev);
            let mut z_out = DenseMatrix::<F>::uninit(client, n, l);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                &y,
                &b_inv_sqrt_dev,
                F::new(0.0),
                &mut z_out,
            )?;
            z_out
        }
    };

    // 7. Thin SVD of Z (n x l) via Cholesky-QR2/QR3 (with Householder fallback) + tiny l x l SVD.
    let (q, r_z_opt) = thin_qr_orthonormalize_host_r(client, &mut z, true, true)?;
    let r_z_host = r_z_opt.expect("want_r = true");

    let (lambda_all, u_hat_k) = if l <= 128 {
        let (sigma_host, u_hat_host, _vt_hat) = cpu_small_svd(l, &r_z_host);
        let lambda_all: Vec<f64> = sigma_host.iter().map(|&s| (s * s - nu).max(0.0)).collect();
        let u_hat_k = f64_col_major_to_dense::<F>(client, l, k, &u_hat_host[..(l * k)])?;
        (lambda_all, u_hat_k)
    } else {
        let r_z_dev = f64_col_major_to_dense::<F>(client, l, l, &r_z_host)?;
        let small_svd = gesvd(client, SvdJob::Thin, &r_z_dev)?;
        let sigma_raw = small_svd.singular_values.to_vec(client)?;
        let lambda_all: Vec<f64> = sigma_raw
            .iter()
            .map(|v| {
                let s = num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0);
                (s * s - nu).max(0.0)
            })
            .collect();
        let u_hat = small_svd.u.expect("SvdJob::Thin produces U");
        let u_hat_k = u_hat.submatrix(0, 0, l, k)?.to_owned_matrix(client)?;
        (lambda_all, u_hat_k)
    };

    // 8. Lift truncated eigenvectors back to ambient space: U = Q * U_hat[:, 0..k] (n x k).
    let mut eigenvectors = DenseMatrix::<F>::uninit(client, n, k);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        &q,
        &u_hat_k,
        F::new(0.0),
        &mut eigenvectors,
    )?;

    let eigenvalues_host = lambda_all[..k].to_vec();
    let tail_eigenvalue = if k < l {
        lambda_all[k]
    } else {
        lambda_all[k - 1]
    };
    let ev_f: Vec<F> = eigenvalues_host
        .iter()
        .map(|&v| f64_to_scalar::<F>(v))
        .collect();
    let eigenvalues = DeviceVec::from_slice(client, &ev_f);

    Ok(NystromApprox {
        eigenvalues,
        eigenvalues_host,
        eigenvectors,
        tail_eigenvalue,
        shift_used: nu,
    })
}

/// Compute a shifted and truncated randomized Nyström approximation of a square SPSD/SPD sparse
/// [`CsrMatrix`].
///
/// Convenience wrapper around [`nystrom_approx`] that validates `a` is square before sketching.
///
/// # Parameters
/// - `client`: Active CubeCL [`Client`] used for GPU buffer allocation and kernel dispatch.
/// - `a`: Square SPSD/SPD sparse matrix in CSR format (`n × n`).
/// - `config`: Randomized Nyström approximation configuration ([`NystromConfig`]).
///
/// # Returns
/// A [`NystromApprox`] representing the rank-`config.rank` approximation `A ≈ U diag(λ̂) Uᵀ`.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() != a.ncols()`.
/// - Propagates all errors from [`nystrom_approx`] ([`LibreSparseError::EmptyInput`],
///   [`LibreSparseError::InvalidConfig`], [`LibreSparseError::DeviceError`], and SpMM/BLAS errors).
///
/// # References
/// - Tropp, J. A., Yurtsever, A., Udell, M., & Cevher, V. (2017). Fixed-rank approximation of a
///   positive-semidefinite matrix from streaming data. *NeurIPS*, 30.
/// - Frangella, Z., Tropp, J. A., & Udell, M. (2023). Randomized Nyström preconditioning.
///   *SIAM J. Matrix Anal. Appl.*, 44(2), 718–752.
pub fn nystrom_approx_csr<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &CsrMatrix<F>,
    config: NystromConfig,
) -> Result<NystromApprox<F>> {
    crate::context::require_float_support::<F>(client, "nystrom_approx_csr")?;
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "nystrom_approx_csr (matrix must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    nystrom_approx(client, a, config)
}

/// Compute a shifted and truncated randomized Nyström approximation of a square SPSD/SPD
/// [`DenseMatrix`].
///
/// Convenience wrapper around [`nystrom_approx`] that validates `a` is square before sketching.
///
/// # Parameters
/// - `client`: Active CubeCL [`Client`] used for GPU buffer allocation and kernel dispatch.
/// - `a`: Square SPSD/SPD dense matrix (`n × n`), such as a kernel/Gram matrix.
/// - `config`: Randomized Nyström approximation configuration ([`NystromConfig`]).
///
/// # Returns
/// A [`NystromApprox`] representing the rank-`config.rank` approximation `A ≈ U diag(λ̂) Uᵀ`.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() != a.ncols()`.
/// - Propagates all errors from [`nystrom_approx`] ([`LibreSparseError::EmptyInput`],
///   [`LibreSparseError::InvalidConfig`], [`LibreSparseError::DeviceError`], and GEMM/BLAS errors).
///
/// # References
/// - Tropp, J. A., Yurtsever, A., Udell, M., & Cevher, V. (2017). Fixed-rank approximation of a
///   positive-semidefinite matrix from streaming data. *NeurIPS*, 30.
/// - Frangella, Z., Tropp, J. A., & Udell, M. (2023). Randomized Nyström preconditioning.
///   *SIAM J. Matrix Anal. Appl.*, 44(2), 718–752.
pub fn nystrom_approx_dense<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    config: NystromConfig,
) -> Result<NystromApprox<F>> {
    crate::context::require_float_support::<F>(client, "nystrom_approx_dense")?;
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "nystrom_approx_dense (matrix must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    nystrom_approx(client, a, config)
}

// ============================================================================
// Frangella–Tropp–Udell Randomized Nyström Preconditioner
// ============================================================================

/// Compute the Woodbury update diagonal `dᵢ = (λ̂_tail + μ) / (λ̂ᵢ + μ) - 1 ∈ (-1, 0]`.
fn compute_precond_diag(eigenvalues: &[f64], tail: f64, mu: f64) -> Result<Vec<f64>> {
    if !mu.is_finite() || mu < 0.0 {
        return Err(LibreSparseError::InvalidConfig(format!(
            "NystromPreconditioner regularization mu ({mu}) must be finite and >= 0"
        )));
    }
    let tail_clamped = tail.max(0.0);
    let tau = tail_clamped + mu;
    if !tau.is_finite() || tau <= 0.0 {
        return Err(LibreSparseError::InvalidConfig(format!(
            "NystromPreconditioner requires tail_eigenvalue ({tail_clamped}) + mu ({mu}) > 0; \
             supply a strictly positive regularization mu > 0 for rank-deficient/SPSD operators"
        )));
    }
    let mut diag = Vec::with_capacity(eigenvalues.len());
    for &lam in eigenvalues {
        // Ensure monotonicity (lam_eff >= tail_clamped) so every eigenvalue of P^{-1} lies in (0, 1].
        let lam_eff = lam.max(tail_clamped);
        let denom = lam_eff + mu;
        diag.push((tau / denom) - 1.0);
    }
    Ok(diag)
}

/// GPU-resident Frangella–Tropp–Udell (2023) Randomized Nyström Preconditioner implementing
/// [`Preconditioner`]`<R, F>`.
///
/// Designed for accelerating [`pcg_solve`] (and symmetric Krylov solvers such as MINRES) on
/// regularized SPD systems `(A + μ I) x = b` (`A ⪰ 0`, `μ > 0`) — including kernel ridge
/// regression, Gaussian process regression, Tikhonov-regularized inverse problems, and
/// ridge-regularized normal equations — as well as unshifted SPD systems `A x = b` (`μ = 0` when
/// `λ̂_tail > 0`).
///
/// # Mathematical Form
/// Given a rank-`k` Nyström approximation `A ≈ U diag(λ̂) Uᵀ` with tail eigenvalue `λ̂_tail`, the
/// preconditioner applies:
///
/// `P⁻¹ r = (λ̂_tail + μ) U (Λ̂ + μ I)⁻¹ Uᵀ r + (I - U Uᵀ) r = r + U diag(d) (Uᵀ r)`,
///
/// where `dᵢ = (λ̂_tail + μ) / (λ̂ᵢ + μ) - 1 ∈ (-1, 0]`. Every eigenvalue of `P⁻¹` lies in `(0, 1]`,
/// guaranteeing strict symmetry and positive definiteness even when `μ ≪ 1`.
///
/// Each [`Preconditioner::apply`] executes on GPU in two kernel launches (`Uᵀ r` GEMV into a
/// preallocated scratch buffer followed by a fused Woodbury update) with zero allocations and zero
/// host synchronization. Block applications via [`Preconditioner::apply_mat`] use BLAS-3 GEMM.
///
/// # References
/// - Frangella, Z., Tropp, J. A., & Udell, M. (2023). Randomized Nyström preconditioning.
///   *SIAM Journal on Matrix Analysis and Applications*, 44(2), 718–752.
pub struct NystromPreconditioner<F: Float> {
    n: usize,
    rank: usize,
    u: DenseMatrix<F>,
    eigenvalues_host: Vec<f64>,
    tail_eigenvalue: f64,
    mu: f64,
    diag_d: DeviceVec<F>,
    scratch_w: Handle,
}

impl<F: Float + CubeElement + num_traits::Float> NystromPreconditioner<F> {
    /// Construct a [`NystromPreconditioner`] directly from an existing [`NystromApprox`] with
    /// zero additional operator applications.
    ///
    /// # Algorithm
    /// Computes the Woodbury diagonal `dᵢ = (λ̂_tail + μ) / (max(λ̂ᵢ, λ̂_tail) + μ) - 1` on host,
    /// uploads `d` to a device vector, takes ownership of `approx.eigenvectors`, and allocates a
    /// reusable length-`k` GPU scratch buffer for zero-allocation [`Preconditioner::apply`] calls.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL [`Client`] used to upload the diagonal weights and allocate
    ///   scratch storage.
    /// - `approx`: Precomputed [`NystromApprox`] of the operator `A`.
    /// - `mu`: Non-negative regularization parameter `μ >= 0` for `(A + μ I) x = b`.
    ///
    /// # Returns
    /// A GPU-resident [`NystromPreconditioner`] ready for [`Preconditioner::apply`] and
    /// [`Preconditioner::apply_mat`].
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `mu` is negative or non-finite, or if
    ///   `approx.tail_eigenvalue.max(0.0) + mu <= 0.0` (e.g., `mu == 0.0` on a rank-deficient SPSD
    ///   operator).
    ///
    /// # References
    /// - Frangella, Z., Tropp, J. A., & Udell, M. (2023). Randomized Nyström preconditioning.
    ///   *SIAM J. Matrix Anal. Appl.*, 44(2), 718–752, Algorithm 2.2.
    pub fn from_approx(client: &Client, approx: NystromApprox<F>, mu: f64) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_approx")?;
        let n = approx.nrows();
        let rank = approx.rank();
        let d_host = compute_precond_diag(&approx.eigenvalues_host, approx.tail_eigenvalue, mu)?;
        let d_f: Vec<F> = d_host.iter().map(|&v| f64_to_scalar::<F>(v)).collect();
        let diag_d = DeviceVec::from_slice(client, &d_f);
        let scratch_w = DeviceVec::<F>::uninit(client, rank.max(1)).into_handle();
        Ok(Self {
            n,
            rank,
            u: approx.eigenvectors,
            eigenvalues_host: approx.eigenvalues_host,
            tail_eigenvalue: approx.tail_eigenvalue,
            mu,
            diag_d,
            scratch_w,
        })
    }

    /// Sketch an arbitrary SPSD/SPD [`LinearOperator`] `op` and construct its randomized Nyström
    /// preconditioner for `(A + μ I) x = b` (or `A x = b` when `mu == 0.0`).
    ///
    /// # Algorithm
    /// Validates `mu`, computes a rank-`config.rank` approximation via [`nystrom_approx`], and
    /// builds the preconditioner via [`NystromPreconditioner::from_approx`].
    ///
    /// # Parameters
    /// - `client`: Active CubeCL [`Client`].
    /// - `op`: Square SPSD/SPD [`LinearOperator`] `A`.
    /// - `mu`: Non-negative regularization parameter `μ >= 0`.
    /// - `config`: Sketching and rank parameters ([`NystromConfig`]).
    ///
    /// # Returns
    /// A GPU-resident [`NystromPreconditioner`] tuned for `op + mu * I`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `mu` is negative or non-finite, if `config` is
    ///   invalid, or if `tail_eigenvalue + mu <= 0.0`.
    /// - [`LibreSparseError::EmptyInput`] if `op.nrows() == 0`.
    /// - [`LibreSparseError::DeviceError`] or propagated operator/BLAS errors from
    ///   [`nystrom_approx`].
    ///
    /// # References
    /// - Frangella, Z., Tropp, J. A., & Udell, M. (2023). Randomized Nyström preconditioning.
    ///   *SIAM J. Matrix Anal. Appl.*, 44(2), 718–752.
    pub fn from_operator<O: LinearOperator<F> + ?Sized>(
        client: &Client,
        op: &O,
        mu: f64,
        config: NystromConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_operator")?;
        if !mu.is_finite() || mu < 0.0 {
            return Err(LibreSparseError::InvalidConfig(format!(
                "NystromPreconditioner regularization mu ({mu}) must be finite and >= 0"
            )));
        }
        let approx = nystrom_approx(client, op, config)?;
        Self::from_approx(client, approx, mu)
    }

    /// Sketch a square SPSD/SPD sparse [`CsrMatrix`] and construct its randomized Nyström
    /// preconditioner for `(A + μ I) x = b`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL [`Client`].
    /// - `a`: Square SPSD/SPD sparse matrix in CSR format.
    /// - `mu`: Non-negative regularization parameter `μ >= 0`.
    /// - `config`: Sketching and rank parameters ([`NystromConfig`]).
    ///
    /// # Returns
    /// A GPU-resident [`NystromPreconditioner`] for `a + mu * I`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() != a.ncols()`.
    /// - Propagates all errors from [`NystromPreconditioner::from_operator`].
    ///
    /// # References
    /// - Frangella, Z., Tropp, J. A., & Udell, M. (2023). Randomized Nyström preconditioning.
    ///   *SIAM J. Matrix Anal. Appl.*, 44(2), 718–752.
    pub fn from_csr(
        client: &Client,
        a: &CsrMatrix<F>,
        mu: f64,
        config: NystromConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "NystromPreconditioner::from_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        Self::from_operator(client, a, mu, config)
    }

    /// Sketch a square SPSD/SPD [`DenseMatrix`] and construct its randomized Nyström
    /// preconditioner for `(A + μ I) x = b`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL [`Client`].
    /// - `a`: Square SPSD/SPD dense matrix (e.g., a kernel or Gram matrix).
    /// - `mu`: Non-negative regularization parameter `μ >= 0`.
    /// - `config`: Sketching and rank parameters ([`NystromConfig`]).
    ///
    /// # Returns
    /// A GPU-resident [`NystromPreconditioner`] for `a + mu * I`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() != a.ncols()`.
    /// - Propagates all errors from [`NystromPreconditioner::from_operator`].
    ///
    /// # References
    /// - Frangella, Z., Tropp, J. A., & Udell, M. (2023). Randomized Nyström preconditioning.
    ///   *SIAM J. Matrix Anal. Appl.*, 44(2), 718–752.
    pub fn from_dense(
        client: &Client,
        a: &DenseMatrix<F>,
        mu: f64,
        config: NystromConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_dense")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "NystromPreconditioner::from_dense (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        Self::from_operator(client, a, mu, config)
    }

    /// Retarget this preconditioner to a new regularization parameter `new_mu` in `O(k)` time
    /// without re-sketching `A`.
    ///
    /// # Algorithm
    /// Recomputes only the length-`k` Woodbury diagonal
    /// `dᵢ = (λ̂_tail + new_mu) / (max(λ̂ᵢ, λ̂_tail) + new_mu) - 1` from the stored host
    /// eigenvalues and overwrites the device diagonal buffer in place, leaving the eigenvector
    /// basis `U` untouched. Ideal for regularization or cross-validation sweeps over `μ`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL [`Client`] used to update the device diagonal buffer.
    /// - `new_mu`: New non-negative regularization parameter `μ >= 0`.
    ///
    /// # Returns
    /// `Ok(())` once the device diagonal weights and stored `mu` have been updated.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `new_mu` is negative or non-finite, or if
    ///   `self.tail_eigenvalue().max(0.0) + new_mu <= 0.0`.
    /// - Propagates any device write error when updating the diagonal buffer.
    ///
    /// # References
    /// - Frangella, Z., Tropp, J. A., & Udell, M. (2023). Randomized Nyström preconditioning.
    ///   *SIAM J. Matrix Anal. Appl.*, 44(2), 718–752.
    pub fn update_regularization(&mut self, client: &Client, new_mu: f64) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_regularization")?;
        let d_host = compute_precond_diag(&self.eigenvalues_host, self.tail_eigenvalue, new_mu)?;
        let d_f: Vec<F> = d_host.iter().map(|&v| f64_to_scalar::<F>(v)).collect();
        self.diag_d.write_slice(client, &d_f)?;
        self.mu = new_mu;
        Ok(())
    }

    /// Return the ambient system dimension `n`.
    ///
    /// # Returns
    /// Number of rows/columns of the preconditioned linear operator.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Return the Nyström approximation rank `k`.
    ///
    /// # Returns
    /// Number of eigenvector columns stored in the preconditioner basis `U`.
    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Return the active regularization parameter `μ`.
    ///
    /// # Returns
    /// Current shift `μ >= 0` configured on this preconditioner.
    #[inline]
    pub fn mu(&self) -> f64 {
        self.mu
    }

    /// Return the tail eigenvalue `λ̂_tail` used in the preconditioner scaling.
    ///
    /// # Returns
    /// Tail spectral estimate `λ̂_tail >= 0` separating the sketched leading subspace from the
    /// complement.
    #[inline]
    pub fn tail_eigenvalue(&self) -> f64 {
        self.tail_eigenvalue
    }

    /// Return the host slice of the top `k` Nyström approximate eigenvalues
    /// (`λ̂₀ >= … >= λ̂ₖ₋₁ >= 0`).
    ///
    /// # Returns
    /// Slice of length [`NystromPreconditioner::rank`] in descending order.
    #[inline]
    pub fn eigenvalues_host(&self) -> &[f64] {
        &self.eigenvalues_host
    }

    /// Estimate the statistical effective dimension
    /// `d_eff(μ) ≈ ∑ᵢ λ̂ᵢ / (λ̂ᵢ + μ)` at the preconditioner's active regularization [`Self::mu`].
    ///
    /// # Algorithm
    /// Evaluates the truncated leverage-score sum `∑_{i=0}^{k-1} max(λ̂ᵢ, 0) / (max(λ̂ᵢ, 0) + μ)`
    /// on host. When `μ <= 0` or non-finite, returns the count of strictly positive approximate
    /// eigenvalues. According to Frangella, Tropp & Udell (2023), a sketch rank `k` modestly
    /// larger than `d_eff(μ)` yields a near-constant preconditioned condition number.
    ///
    /// # Returns
    /// Estimated effective dimension `d_eff(μ) >= 0.0`.
    ///
    /// # References
    /// - Frangella, Z., Tropp, J. A., & Udell, M. (2023). Randomized Nyström preconditioning.
    ///   *SIAM J. Matrix Anal. Appl.*, 44(2), 718–752.
    pub fn effective_dimension(&self) -> f64 {
        if !self.mu.is_finite() || self.mu <= 0.0 {
            return self.eigenvalues_host.iter().filter(|&&l| l > 0.0).count() as f64;
        }
        self.eigenvalues_host
            .iter()
            .map(|&l| {
                let lp = l.max(0.0);
                lp / (lp + self.mu)
            })
            .sum()
    }
}

impl<F: Float + CubeElement + num_traits::Float> Preconditioner<F> for NystromPreconditioner<F> {
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        if r.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "NystromPreconditioner::apply (r)",
                expected: self.n,
                actual: r.len(),
            });
        }
        if z.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "NystromPreconditioner::apply (z)",
                expected: self.n,
                actual: z.len(),
            });
        }
        if self.n == 0 {
            return Ok(());
        }
        if self.rank == 0 {
            return z.copy_from(client, r);
        }

        // 1. Project w = U^T * r (length k) into preallocated scratch buffer (zero allocations).
        let mut w = DeviceVec::<F>::from_handle(self.scratch_w.clone(), self.rank);
        gemv(
            client,
            Transpose::Trans,
            F::new(1.0),
            &self.u,
            r,
            F::new(0.0),
            &mut w,
        )?;

        // 2. Fused GPU update: z = r + U * (diag(d) * w).
        launch_nystrom_apply_update::<F>(client, r, &self.u, &w, &self.diag_d, z, true);
        Ok(())
    }

    fn apply_mat(&self, client: &Client, r: &DenseMatrix<F>, z: &mut DenseMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply_mat")?;
        if r.nrows() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "NystromPreconditioner::apply_mat (r.nrows)",
                expected: self.n,
                actual: r.nrows(),
            });
        }
        if z.nrows() != self.n || z.ncols() != r.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "NystromPreconditioner::apply_mat (z shape)",
                expected: self.n * r.ncols(),
                actual: z.nrows() * z.ncols(),
            });
        }
        let nrhs = r.ncols();
        if self.n == 0 || nrhs == 0 {
            return Ok(());
        }
        launch_mat_copy(client, r, z);
        if self.rank == 0 {
            return Ok(());
        }
        // BLAS-3 Woodbury application: W = U^T * R, W <- diag(d) * W, Z <- Z + U * W.
        let mut w = DenseMatrix::<F>::uninit(client, self.rank, nrhs);
        gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            F::new(1.0),
            &self.u,
            r,
            F::new(0.0),
            &mut w,
        )?;
        launch_mat_scale_rows(client, &mut w, &self.diag_d);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(1.0),
            &self.u,
            &w,
            F::new(1.0),
            z,
        )?;
        Ok(())
    }
}

// ============================================================================
// ShiftedOperator Wrapper & One-Call Nyström-PCG Convenience Solver
// ============================================================================

/// Zero-copy [`LinearOperator`] wrapper representing `A + μ I` without copying or mutating `A`.
///
/// Designed for solving regularized SPD systems `(A + μ I) x = b` — such as kernel ridge
/// regression, Gaussian process regression, and Tikhonov-regularized inverse problems — with
/// [`pcg_solve`] and [`NystromPreconditioner`]. Both [`LinearOperator::apply`] and
/// [`LinearOperator::apply_mat`] evaluate `inner` and add `μ x` in place (skipping the AXPY
/// kernel when `mu == 0.0`).
pub struct ShiftedOperator<'a, O: ?Sized> {
    inner: &'a O,
    mu: f64,
}

impl<'a, O: ?Sized> ShiftedOperator<'a, O> {
    /// Wrap `inner` to represent the shifted operator `inner + mu * I`.
    ///
    /// # Parameters
    /// - `inner`: Borrowed underlying [`LinearOperator`] `A`.
    /// - `mu`: Scalar diagonal shift `μ`.
    ///
    /// # Returns
    /// A zero-copy [`ShiftedOperator`] borrowing `inner`.
    #[inline]
    pub fn new(inner: &'a O, mu: f64) -> Self {
        Self { inner, mu }
    }

    /// Borrow the underlying unshifted operator `A`.
    ///
    /// # Returns
    /// Reference to the wrapped operator `inner`.
    #[inline]
    pub fn inner(&self) -> &'a O {
        self.inner
    }

    /// Return the scalar diagonal shift `μ`.
    ///
    /// # Returns
    /// Diagonal regularization parameter `mu`.
    #[inline]
    pub fn mu(&self) -> f64 {
        self.mu
    }
}

impl<F: Float + CubeElement + num_traits::Float, O: LinearOperator<F> + ?Sized> LinearOperator<F>
    for ShiftedOperator<'_, O>
{
    fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    fn apply(&self, client: &Client, x: &DeviceVec<F>, y: &mut DeviceVec<F>) -> Result<()> {
        self.inner.apply(client, x, y)?;
        if self.mu != 0.0 {
            axpy(client, f64_to_scalar::<F>(self.mu), x, y)?;
        }
        Ok(())
    }

    fn apply_mat(&self, client: &Client, x: &DenseMatrix<F>, y: &mut DenseMatrix<F>) -> Result<()> {
        self.inner.apply_mat(client, x, y)?;
        if self.mu != 0.0 {
            launch_mat_axpy(client, y, x, f64_to_scalar::<F>(self.mu));
        }
        Ok(())
    }
}

/// Solve a regularized SPD linear system `(A + μ I) x = b` (or unshifted `A x = b` when `μ = 0`)
/// using Frangella–Tropp–Udell Nyström-PCG in a single call.
///
/// For solving multiple right-hand sides or sweeping across regularization values `μ`, construct
/// [`NystromPreconditioner`] once and reuse it across solves with
/// [`NystromPreconditioner::update_regularization`] instead of re-sketching `op`.
///
/// # Algorithm
/// 1. Construct a [`NystromPreconditioner`] from `op` using `mu` and `nystrom_config` via
///    [`NystromPreconditioner::from_operator`].
/// 2. Wrap `op` in a zero-copy [`ShiftedOperator`] when `mu > 0.0` (or pass `op` directly when
///    `mu == 0.0`).
/// 3. Run preconditioned conjugate gradients ([`pcg_solve`]) with `pcg_config`, writing the
///    approximate solution into `x`.
///
/// # Parameters
/// - `client`: Active CubeCL [`Client`] used for GPU buffer allocation and kernel dispatch.
/// - `op`: Square SPSD/SPD [`LinearOperator`] `A` of dimension `n × n`.
/// - `mu`: Non-negative regularization parameter `μ >= 0`.
/// - `b`: Right-hand-side vector of length `n` on device.
/// - `x`: Initial guess on entry (length `n` on device), overwritten with the computed solution on
///   return.
/// - `nystrom_config`: Randomized Nyström sketch configuration ([`NystromConfig`]).
/// - `pcg_config`: Stopping tolerance, iteration limit, and reporting options
///   ([`IterativeConfig`]).
///
/// # Returns
/// A [`SolveReport`] detailing convergence status, iteration count, and final residual norm.
///
/// # Errors
/// - Propagates all errors from [`NystromPreconditioner::from_operator`]
///   ([`LibreSparseError::EmptyInput`], [`LibreSparseError::InvalidConfig`],
///   [`LibreSparseError::DeviceError`], and operator/BLAS errors).
/// - Propagates all errors from [`pcg_solve`] (such as [`LibreSparseError::DimensionMismatch`] on
///   mismatched `b`/`x` lengths or numerical breakdown errors).
///
/// # References
/// - Frangella, Z., Tropp, J. A., & Udell, M. (2023). Randomized Nyström preconditioning.
///   *SIAM Journal on Matrix Analysis and Applications*, 44(2), 718–752.
pub fn nystrom_pcg_solve<
    F: Float + CubeElement + num_traits::Float,
    O: LinearOperator<F> + ?Sized,
>(
    client: &Client,
    op: &O,
    mu: f64,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    nystrom_config: NystromConfig,
    pcg_config: &IterativeConfig,
) -> Result<SolveReport> {
    crate::context::require_float_support::<F>(client, "nystrom_pcg_solve")?;
    let precond = NystromPreconditioner::from_operator(client, op, mu, nystrom_config)?;
    if mu > 0.0 {
        let shifted = ShiftedOperator::new(op, mu);
        pcg_solve(client, &shifted, &precond, b, x, pcg_config)
    } else {
        pcg_solve(client, op, &precond, b, x, pcg_config)
    }
}
