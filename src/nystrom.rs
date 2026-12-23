//! Randomized Nyström Low-Rank Approximation and Frangella–Tropp–Udell Nyström-PCG Preconditioner
//! for large symmetric positive-semidefinite (SPSD) and symmetric positive-definite (SPD) sparse,
//! dense, and matrix-free [`LinearOperator`]s.
//!
//! # Algorithms
//! - **[`nystrom_approx`] / [`nystrom_approx_csr`] / [`nystrom_approx_dense`]**:
//!   Shifted and truncated randomized Nyström approximation (Tropp, Yurtsever, Udell, Cevher 2017;
//!   Frangella, Tropp, Udell 2023, Alg. 2.1):
//!   $$A \approx \hat{A} = U \operatorname{diag}(\hat{\lambda}) U^T, \quad U^T U = I_k, \quad \hat{\lambda}_0 \ge \dots \ge \hat{\lambda}_{k-1} \ge 0.$$
//!   Uses GPU-resident Gaussian or Subsampled Randomized Hadamard Transform (SRHT) sketching,
//!   adaptive shift stabilization $Y_\nu = A \Omega + \nu \Omega$, Cholesky/pseudoinverse square-root
//!   compression $Z = Y_\nu (\Omega^T Y_\nu)^{-1/2}$, and Cholesky-QR2/QR3 thin SVD (avoiding
//!   expensive $n \times \ell$ bidiagonalization).
//! - **[`NystromPreconditioner`]**:
//!   GPU-resident Frangella–Tropp–Udell (2023, Alg. 2.2) Nyström preconditioner implementing
//!   [`Preconditioner<R, F>`] for regularized SPD systems $(A + \mu I) x = b$ (kernel ridge
//!   regression, Gaussian Processes, Tikhonov-regularized inverse problems) and unshifted SPD
//!   systems ($\mu = 0$):
//!   $$P^{-1} r = (\hat{\lambda}_{\text{tail}} + \mu)\, U (\hat{\Lambda} + \mu I)^{-1} U^T r + (I - U U^T) r
//!   = r + U \operatorname{diag}(d) (U^T r), \quad d_i = \frac{\hat{\lambda}_{\text{tail}} + \mu}{\hat{\lambda}_i + \mu} - 1.$$
//!   Each [`Preconditioner::apply`] executes on GPU in 2 kernel launches with zero allocations and
//!   zero host synchronization. Supports instant $O(k)$ regularization updates via
//!   [`NystromPreconditioner::update_regularization`] without re-sketching $A$.
//! - **[`ShiftedOperator`] & [`nystrom_pcg_solve`]**:
//!   Zero-copy matrix-free $(A + \mu I)$ wrapper and one-call Nyström-PCG solver.
//!
//! All GPU kernels are strictly portable across CUDA, Vulkan (`wgpu-spirv`), and WebGPU/WGSL
//! (`wgpu`): pure-`u32` PRNG and bit-parity SRHT (no `u64`), zero float atomics, `<= 5` storage
//! buffers, and `<= 512 B` shared memory.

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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NystromSketch {
    /// Orthonormalized standard-normal Gaussian sketch $\Omega = \operatorname{qr}(G)$ (default).
    Gaussian,
    /// Subsampled Randomized Hadamard Transform (SRHT) sketch $\Omega = D H R^T$.
    ///
    /// Materialized directly on GPU via pure-`u32` Walsh–Hadamard bit-parity and Rademacher
    /// diagonal hashing. Already exactly orthonormal when $n$ is a power of 2 (skipping QR), and
    /// Cholesky-QR2 orthonormalized otherwise.
    Srht,
}

/// Configuration for randomized Nyström low-rank approximation and [`NystromPreconditioner`].
#[derive(Debug, Clone, Copy)]
pub struct NystromConfig {
    /// Target approximation rank $k$ (`1 <= rank <= n`).
    pub rank: usize,
    /// Extra sketch columns $p$ beyond `rank` (`l = min(n, rank + oversampling)`).
    ///
    /// Default: `0` (exact Frangella–Tropp–Udell Alg. 2.1/2.2 rank-$\ell$ sketch where every
    /// sketch column contributes to the preconditioner). Set `oversampling > 0` (e.g., `10`) for
    /// tighter truncated rank-$k$ low-rank approximation.
    pub oversampling: usize,
    /// Optional explicit non-negative shift $\nu \ge 0$ for $Y_\nu = A \Omega + \nu \Omega$.
    ///
    /// When `None` (default), uses the adaptive machine-precision shift
    /// $\nu = c \cdot \epsilon_F \|Y\|_F$ ($c = 1$ for `f64`, $c = 2$ for `f32`).
    pub shift: Option<f64>,
    /// Number of optional subspace power iterations $q$ before the final Nyström sketch
    /// (default: `0`, single-pass). Increasing `power_iters` sharpens spectral accuracy when
    /// eigenvalues decay slowly, at the cost of $q$ extra block operator applications.
    pub power_iters: usize,
    /// Sketching distribution (`Gaussian` or `Srht`; default: `Gaussian`).
    pub sketch: NystromSketch,
    /// Deterministic PRNG seed for GPU test matrix generation.
    pub seed: u64,
}

impl NystromConfig {
    /// Default deterministic seed for Nyström sketching.
    pub const DEFAULT_SEED: u64 = 0x5EED_C0DE_4E59_5354;

    /// Create a single-pass Gaussian Nyström configuration for target rank `rank`.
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

    /// Set extra oversampling columns $p$ beyond `rank`.
    pub fn with_oversampling(mut self, oversampling: usize) -> Self {
        self.oversampling = oversampling;
        self
    }

    /// Set an explicit numerical stabilization shift $\nu \ge 0$ (`None` = adaptive shift).
    pub fn with_shift(mut self, shift: Option<f64>) -> Self {
        self.shift = shift;
        self
    }

    /// Set the number of subspace power iterations $q$ (`0` = single-pass).
    pub fn with_power_iters(mut self, power_iters: usize) -> Self {
        self.power_iters = power_iters;
        self
    }

    /// Select the sketching distribution ([`NystromSketch::Gaussian`] or [`NystromSketch::Srht`]).
    pub fn with_sketch(mut self, sketch: NystromSketch) -> Self {
        self.sketch = sketch;
        self
    }

    /// Set the deterministic PRNG seed.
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

/// Output of randomized Nyström approximation: $A \approx \hat{A} = U \operatorname{diag}(\hat{\lambda}) U^T$.
pub struct NystromApprox<R: Runtime, F: Float> {
    /// Top $k$ approximate eigenvalues in descending non-negative order
    /// ($\hat{\lambda}_0 \ge \dots \ge \hat{\lambda}_{k-1} \ge 0$), GPU-resident.
    pub eigenvalues: DeviceVec<R, F>,
    /// Host copy of the top $k$ approximate eigenvalues in `f64`.
    pub eigenvalues_host: Vec<f64>,
    /// Orthonormal approximate eigenvectors `U` (`n x k`, column-major, $U^T U = I_k$), GPU-resident.
    pub eigenvectors: DenseMatrix<R, F>,
    /// Tail eigenvalue $\hat{\lambda}_{\text{tail}}$ used by [`NystromPreconditioner`]
    /// ($\hat{\lambda}_k$ when oversampled, $\hat{\lambda}_{k-1}$ otherwise).
    pub tail_eigenvalue: f64,
    /// Actual numerical stabilization shift $\nu$ applied during sketch factorization.
    pub shift_used: f64,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> NystromApprox<R, F> {
    /// Ambient operator dimension $n$.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.eigenvectors.nrows()
    }

    /// Approximation rank $k$.
    #[inline]
    pub fn rank(&self) -> usize {
        self.eigenvectors.ncols()
    }

    /// Estimate the effective dimension $d_{\text{eff}}(\mu) \approx \sum_{i=0}^{k-1} \frac{\hat{\lambda}_i}{\hat{\lambda}_i + \mu}$
    /// for regularization $\mu > 0$.
    ///
    /// When `rank >= d_eff(mu)`, [`NystromPreconditioner`] achieves $O(1)$ preconditioned
    /// condition number for $(A + \mu I) x = b$ (Frangella–Tropp–Udell 2023).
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

    /// Apply the low-rank Nyström surrogate on GPU: overwrite `y` with $\hat{A} x = U (\hat{\Lambda} (U^T x))$.
    pub fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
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
        let mut w = DeviceVec::<R, F>::uninit(client, k);
        gemv(
            client,
            Transpose::Trans,
            F::new(1.0),
            &self.eigenvectors,
            x,
            F::new(0.0),
            &mut w,
        )?;
        launch_nystrom_apply_update::<R, F>(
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

    /// Materialize the dense $n \times n$ Nyström approximation $\hat{A} = U \operatorname{diag}(\hat{\lambda}) U^T$
    /// on GPU via BLAS-3 `gemm`.
    pub fn reconstruct_dense(&self, client: &ComputeClient<R>) -> Result<DenseMatrix<R, F>> {
        let n = self.nrows();
        let k = self.rank();
        let mut out = DenseMatrix::<R, F>::zeros(client, n, n);
        if n == 0 || k == 0 {
            return Ok(out);
        }
        let u_scaled = DenseMatrix::<R, F>::uninit(client, n, k);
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

    /// Consume this Nyström approximation to build a [`NystromPreconditioner`] for $(A + \mu I) x = b$
    /// (or $A x = b$ when $\mu = 0$) with zero additional operator applications.
    pub fn into_preconditioner(
        self,
        client: &ComputeClient<R>,
        mu: f64,
    ) -> Result<NystromPreconditioner<R, F>> {
        NystromPreconditioner::from_approx(client, self, mu)
    }
}

// ============================================================================
// Portable GPU Kernels (Pure-u32 SRHT, Matrix Scaling, Fused Precond Apply)
// ============================================================================

/// Pure-`u32` MurmurHash3 fmix32 finalizer (100% WebGPU/WGSL portable, no `u64`).
#[cube]
#[allow(clippy::assign_op_pattern)]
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
#[allow(clippy::assign_op_pattern, clippy::too_many_arguments)]
fn fill_srht_mat_kernel<F: Float + CubeElement>(
    out: &mut Array<F>,
    sampled_cols: &Array<u32>,
    nrows_u32: u32,
    ncols_u32: u32,
    ld_u32: u32,
    scale: F,
    seed_lo: u32,
    seed_hi: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = nrows_u32 as usize;
    let total = m * (ncols_u32 as usize);
    let ld = ld_u32 as usize;
    let neg_scale = F::new(0.0) - scale;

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
    y: &mut Array<F>,
    x: &Array<F>,
    alpha: F,
    nrows_u32: u32,
    ncols_u32: u32,
    ld_y_u32: u32,
    ld_x_u32: u32,
) {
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
    src: &Array<F>,
    dst: &mut Array<F>,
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
    w: &mut Array<F>,
    d: &Array<F>,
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
    src: &Array<F>,
    d: &Array<F>,
    dst: &mut Array<F>,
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
fn symmetrize_square_kernel<F: Float>(a: &mut Array<F>, n_u32: u32, ld_u32: u32) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let total = n * n;
    let ld = ld_u32 as usize;
    let half = F::new(0.5);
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
    r: &Array<F>,
    u: &Array<F>,
    w: &Array<F>,
    d: &Array<F>,
    z: &mut Array<F>,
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

    let mut sw = SharedMemory::<F>::new(64usize);

    let mut base_row = (CUBE_POS_X as usize) * block_dim;
    while base_row < n {
        let row = base_row + tid;
        let in_bounds = row < n;
        let mut acc = F::new(0.0);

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

fn launch_mat_axpy<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    y: &mut DenseMatrix<R, F>,
    x: &DenseMatrix<R, F>,
    alpha: F,
) {
    let total = y.nrows() * y.ncols();
    if total == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        mat_axpy_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            y.as_array_arg(),
            x.as_array_arg(),
            alpha,
            y.nrows() as u32,
            y.ncols() as u32,
            y.ld() as u32,
            x.ld() as u32,
        );
    }
}

fn launch_mat_copy<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &DenseMatrix<R, F>,
    dst: &mut DenseMatrix<R, F>,
) {
    let total = src.nrows() * src.ncols();
    if total == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        mat_copy_kernel::launch_unchecked::<F, R>(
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

fn launch_mat_scale_rows<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    w: &mut DenseMatrix<R, F>,
    d: &DeviceVec<R, F>,
) {
    let total = w.nrows() * w.ncols();
    if total == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        mat_scale_rows_kernel::launch_unchecked::<F, R>(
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

fn launch_mat_scale_cols<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &DenseMatrix<R, F>,
    d: &DeviceVec<R, F>,
    dst: &DenseMatrix<R, F>,
) {
    let total = src.nrows() * src.ncols();
    if total == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        mat_scale_cols_kernel::launch_unchecked::<F, R>(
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

fn launch_symmetrize_square<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &mut DenseMatrix<R, F>,
) {
    let n = a.nrows();
    let total = n * n;
    if total == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        symmetrize_square_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            n as u32,
            a.ld() as u32,
        );
    }
}

fn launch_nystrom_apply_update<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    r: &DeviceVec<R, F>,
    u: &DenseMatrix<R, F>,
    w: &DeviceVec<R, F>,
    d: &DeviceVec<R, F>,
    z: &mut DeviceVec<R, F>,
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
        nystrom_apply_update_kernel::launch_unchecked::<F, R>(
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
fn generate_sketch_matrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    n: usize,
    l: usize,
    sketch: NystromSketch,
    seed: u64,
) -> Result<DenseMatrix<R, F>> {
    match sketch {
        NystromSketch::Gaussian => {
            let mut omega = random_gaussian_matrix::<R, F>(client, n, l, seed);
            let (q, _) = thin_qr_orthonormalize_host_r(client, &mut omega, false, true)?;
            Ok(q)
        }
        NystromSketch::Srht => {
            let n_pad = n.next_power_of_two().max(1);
            let cols = sample_distinct_u32(n_pad, l, seed);
            let cols_dev = DeviceVec::<R, u32>::from_slice(client, &cols);
            let mut omega = DenseMatrix::<R, F>::uninit(client, n, l);
            let scale = f64_to_scalar::<F>(1.0 / (n_pad as f64).sqrt());
            let total = n * l;
            if total > 0 {
                let (cc, cd) = launch_config_1d(total);
                unsafe {
                    fill_srht_mat_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        omega.as_array_arg(),
                        cols_dev.as_array_arg(),
                        n as u32,
                        l as u32,
                        omega.ld() as u32,
                        scale,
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

/// Small host `f64` lower Cholesky factorization $A = L L^T$, returning `(L, min_diag, max_diag)`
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

/// Compute a shifted and truncated randomized Nyström low-rank approximation
/// $A \approx U \operatorname{diag}(\hat{\lambda}) U^T$ for any SPSD/SPD [`LinearOperator`].
///
/// Works seamlessly with [`CsrMatrix`], [`DenseMatrix`], [`BsrMatrix`](crate::BsrMatrix), or any
/// custom matrix-free GPU [`LinearOperator`].
pub fn nystrom_approx<
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    O: LinearOperator<R, F> + ?Sized,
>(
    client: &ComputeClient<R>,
    op: &O,
    config: NystromConfig,
) -> Result<NystromApprox<R, F>> {
    let n = op.nrows();
    let l = config.validate(n)?;
    let k = config.rank;
    let is_f32 = size_of::<F>() <= 4;

    // 1. Generate orthonormalized test matrix Omega (n x l).
    let mut omega = generate_sketch_matrix::<R, F>(client, n, l, config.sketch, config.seed)?;
    let mut y = DenseMatrix::<R, F>::uninit(client, n, l);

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
        let eigenvalues = DeviceVec::<R, F>::zeros(client, k);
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
    let mut b = DenseMatrix::<R, F>::uninit(client, l, l);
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
            let l_dev = f64_col_major_to_dense::<R, F>(client, l, l, &l_host)?;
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
                let eigenvalues = DeviceVec::<R, F>::zeros(client, k);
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
            let b_inv_sqrt_dev = f64_col_major_to_dense::<R, F>(client, l, l, &b_inv_sqrt)?;
            let mut z_out = DenseMatrix::<R, F>::uninit(client, n, l);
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
                let eigenvalues = DeviceVec::<R, F>::zeros(client, k);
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
            let b_inv_sqrt_dev = DenseMatrix::<R, F>::uninit(client, l, l);
            launch_mat_scale_cols(client, &evecs_dev, &inv_sqrt_dev, &b_inv_sqrt_dev);
            let mut z_out = DenseMatrix::<R, F>::uninit(client, n, l);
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
        let lambda_all: Vec<f64> = sigma_host
            .iter()
            .map(|&s| (s * s - nu).max(0.0))
            .collect();
        let u_hat_k = f64_col_major_to_dense::<R, F>(client, l, k, &u_hat_host[..(l * k)])?;
        (lambda_all, u_hat_k)
    } else {
        let r_z_dev = f64_col_major_to_dense::<R, F>(client, l, l, &r_z_host)?;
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
    let mut eigenvectors = DenseMatrix::<R, F>::uninit(client, n, k);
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

/// Convenience wrapper for [`nystrom_approx`] on a sparse [`CsrMatrix`].
pub fn nystrom_approx_csr<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    config: NystromConfig,
) -> Result<NystromApprox<R, F>> {
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "nystrom_approx_csr (matrix must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    nystrom_approx(client, a, config)
}

/// Convenience wrapper for [`nystrom_approx`] on a [`DenseMatrix`].
pub fn nystrom_approx_dense<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    config: NystromConfig,
) -> Result<NystromApprox<R, F>> {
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

/// Compute the Woodbury update diagonal $d_i = \frac{\hat{\lambda}_{\text{tail}} + \mu}{\hat{\lambda}_i + \mu} - 1 \in (-1, 0]$.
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
/// [`Preconditioner<R, F>`].
///
/// For regularized SPD systems $(A + \mu I) x = b$ (with $A \succeq 0$, $\mu > 0$) or unshifted
/// SPD systems $A x = b$ ($\mu = 0$ with $\hat{\lambda}_{\text{tail}} > 0$), applies:
/// $$P^{-1} r = (\hat{\lambda}_{\text{tail}} + \mu)\, U (\hat{\Lambda} + \mu I)^{-1} U^T r + (I - U U^T) r
///            = r + U \operatorname{diag}(d) (U^T r), \quad d_i = \frac{\hat{\lambda}_{\text{tail}} + \mu}{\hat{\lambda}_i + \mu} - 1.$$
///
/// Every eigenvalue of $P^{-1}$ lies in $(0, 1]$, guaranteeing strict symmetry and positive
/// definiteness for PCG/MINRES even when $\mu \ll 1$. Applications execute on GPU in 2 kernel
/// launches with zero allocations and zero host synchronization.
pub struct NystromPreconditioner<R: Runtime, F: Float> {
    n: usize,
    rank: usize,
    u: DenseMatrix<R, F>,
    eigenvalues_host: Vec<f64>,
    tail_eigenvalue: f64,
    mu: f64,
    diag_d: DeviceVec<R, F>,
    scratch_w: Handle,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> NystromPreconditioner<R, F> {
    /// Construct a [`NystromPreconditioner`] directly from an existing [`NystromApprox`] with
    /// zero additional operator applications.
    pub fn from_approx(
        client: &ComputeClient<R>,
        approx: NystromApprox<R, F>,
        mu: f64,
    ) -> Result<Self> {
        let n = approx.nrows();
        let rank = approx.rank();
        let d_host = compute_precond_diag(&approx.eigenvalues_host, approx.tail_eigenvalue, mu)?;
        let d_f: Vec<F> = d_host.iter().map(|&v| f64_to_scalar::<F>(v)).collect();
        let diag_d = DeviceVec::from_slice(client, &d_f);
        let scratch_w = DeviceVec::<R, F>::uninit(client, rank.max(1)).into_handle();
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

    /// Sketch an arbitrary SPSD/SPD [`LinearOperator`] `op` and construct its Nyström
    /// preconditioner for $(A + \mu I) x = b$ (or $A x = b$ when `mu == 0.0`).
    pub fn from_operator<O: LinearOperator<R, F> + ?Sized>(
        client: &ComputeClient<R>,
        op: &O,
        mu: f64,
        config: NystromConfig,
    ) -> Result<Self> {
        if !mu.is_finite() || mu < 0.0 {
            return Err(LibreSparseError::InvalidConfig(format!(
                "NystromPreconditioner regularization mu ({mu}) must be finite and >= 0"
            )));
        }
        let approx = nystrom_approx(client, op, config)?;
        Self::from_approx(client, approx, mu)
    }

    /// Sketch a sparse [`CsrMatrix`] and construct its Nyström preconditioner.
    pub fn from_csr(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        mu: f64,
        config: NystromConfig,
    ) -> Result<Self> {
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "NystromPreconditioner::from_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        Self::from_operator(client, a, mu, config)
    }

    /// Sketch a [`DenseMatrix`] and construct its Nyström preconditioner.
    pub fn from_dense(
        client: &ComputeClient<R>,
        a: &DenseMatrix<R, F>,
        mu: f64,
        config: NystromConfig,
    ) -> Result<Self> {
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "NystromPreconditioner::from_dense (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        Self::from_operator(client, a, mu, config)
    }

    /// Instantaneously retarget this preconditioner to a new regularization parameter `new_mu`
    /// in $O(k)$ time without re-sketching $A$ (ideal for hyperparameter/regularization sweeps).
    pub fn update_regularization(&mut self, client: &ComputeClient<R>, new_mu: f64) -> Result<()> {
        let d_host = compute_precond_diag(&self.eigenvalues_host, self.tail_eigenvalue, new_mu)?;
        let d_f: Vec<F> = d_host.iter().map(|&v| f64_to_scalar::<F>(v)).collect();
        self.diag_d.write_slice(client, &d_f)?;
        self.mu = new_mu;
        Ok(())
    }

    /// Ambient system dimension $n$.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Nyström approximation rank $k$.
    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Active regularization parameter $\mu$.
    #[inline]
    pub fn mu(&self) -> f64 {
        self.mu
    }

    /// Tail eigenvalue $\hat{\lambda}_{\text{tail}}$ used in the preconditioner scaling.
    #[inline]
    pub fn tail_eigenvalue(&self) -> f64 {
        self.tail_eigenvalue
    }

    /// Host slice of the top $k$ Nyström approximate eigenvalues ($\hat{\lambda}_0 \ge \dots \ge \hat{\lambda}_{k-1} \ge 0$).
    #[inline]
    pub fn eigenvalues_host(&self) -> &[f64] {
        &self.eigenvalues_host
    }

    /// Estimated effective dimension $d_{\text{eff}}(\mu) \approx \sum_{i=0}^{k-1} \frac{\hat{\lambda}_i}{\hat{\lambda}_i + \mu}$.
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

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> Preconditioner<R, F>
    for NystromPreconditioner<R, F>
{
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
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
        let mut w = DeviceVec::<R, F>::from_handle(self.scratch_w.clone(), self.rank);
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
        launch_nystrom_apply_update::<R, F>(client, r, &self.u, &w, &self.diag_d, z, true);
        Ok(())
    }

    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        r: &DenseMatrix<R, F>,
        z: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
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
        let mut w = DenseMatrix::<R, F>::uninit(client, self.rank, nrhs);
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

/// Zero-copy [`LinearOperator`] wrapper representing $(A + \mu I)$ without mutating $A$.
///
/// Useful for solving regularized SPD systems $(A + \mu I) x = b$ (kernel ridge regression,
/// Gaussian Processes, Tikhonov regularization) with [`pcg_solve`] and [`NystromPreconditioner`].
pub struct ShiftedOperator<'a, O: ?Sized> {
    inner: &'a O,
    mu: f64,
}

impl<'a, O: ?Sized> ShiftedOperator<'a, O> {
    /// Wrap `inner` to represent `inner + mu * I`.
    #[inline]
    pub fn new(inner: &'a O, mu: f64) -> Self {
        Self { inner, mu }
    }

    /// Borrow the underlying operator.
    #[inline]
    pub fn inner(&self) -> &'a O {
        self.inner
    }

    /// Scalar diagonal shift $\mu$.
    #[inline]
    pub fn mu(&self) -> f64 {
        self.mu
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float, O: LinearOperator<R, F> + ?Sized>
    LinearOperator<R, F> for ShiftedOperator<'_, O>
{
    fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        self.inner.apply(client, x, y)?;
        if self.mu != 0.0 {
            axpy(client, f64_to_scalar::<F>(self.mu), x, y)?;
        }
        Ok(())
    }

    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        x: &DenseMatrix<R, F>,
        y: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        self.inner.apply_mat(client, x, y)?;
        if self.mu != 0.0 {
            launch_mat_axpy(client, y, x, f64_to_scalar::<F>(self.mu));
        }
        Ok(())
    }
}

/// Solve a regularized SPD system $(A + \mu I) x = b$ (or $A x = b$ when $\mu = 0$) using
/// Frangella–Tropp–Udell Nyström-PCG in a single call.
///
/// Builds a [`NystromPreconditioner`] from `op` using `nystrom_config`, wraps `op` in
/// [`ShiftedOperator`] when `mu > 0`, and runs [`pcg_solve`]. For solving multiple right-hand
/// sides or sweeping $\mu$, construct [`NystromPreconditioner`] directly and reuse it with
/// [`NystromPreconditioner::update_regularization`].
pub fn nystrom_pcg_solve<
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    O: LinearOperator<R, F> + ?Sized,
>(
    client: &ComputeClient<R>,
    op: &O,
    mu: f64,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    nystrom_config: NystromConfig,
    pcg_config: &IterativeConfig,
) -> Result<SolveReport> {
    let precond = NystromPreconditioner::from_operator(client, op, mu, nystrom_config)?;
    if mu > 0.0 {
        let shifted = ShiftedOperator::new(op, mu);
        pcg_solve(client, &shifted, &precond, b, x, pcg_config)
    } else {
        pcg_solve(client, op, &precond, b, x, pcg_config)
    }
}
