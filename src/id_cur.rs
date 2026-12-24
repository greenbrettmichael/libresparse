//! GPU-accelerated Interpolative Decomposition (ID) and CUR Matrix Factorizations.
//!
//! Produces structure-preserving low-rank factorizations whose factors consist of actual
//! columns and/or rows of the input matrix `A ∈ ℝ^(m × n)`, preserving sparsity,
//! non-negativity, and physical interpretability (e.g., representative genes in genomics,
//! anchor items in recommender systems, and skeleton points in kernel/BEM hierarchical
//! H-matrices):
//!
//! - **Column Interpolative Decomposition** ([`interpolative_decomp`] with [`IdSide::Column`]):
//!   `A ≈ C Z = A[:, J] Z`, where `C ∈ ℝ^(m × k)`, `Z ∈ ℝ^(k × n)`, and `Z[:, J] = I_k`.
//! - **Row Interpolative Decomposition** ([`interpolative_decomp`] with [`IdSide::Row`]):
//!   `A ≈ X R = X A[I, :]`, where `X ∈ ℝ^(m × k)`, `R ∈ ℝ^(k × n)`, and `X[I, :] = I_k`.
//! - **Two-Sided CUR Decomposition** ([`cur_decomp`]):
//!   `A ≈ C U R = A[:, J] U A[I, :]`, where `C ∈ ℝ^(m × k_c)`, `U ∈ ℝ^(k_c × k_r)`,
//!   and `R ∈ ℝ^(k_r × n)`.
//!
//! # Algorithms
//! - **Index & interpolation selection**: Built on GPU blocked BLAS-3 column-pivoted
//!   Householder QR ([`crate::geqp3()`]), either directly on `A` / `Aᵀ` ([`IdMethod::Direct`])
//!   or on a GPU-sketched randomized range-finder projection ([`IdMethod::Randomized`]) with
//!   optional oversampling and subspace power iterations.
//! - **CUR core construction**:
//!   - [`CurCoreMethod::LeastSquares`] (default): Computes the global Frobenius-norm minimizer
//!     `U = C⁺ A R⁺ = R_C⁺ (Q_Cᵀ A Q_R) (R_R⁺)ᵀ` via GPU thin-QR orthonormalization and
//!     BLAS-3 projections without materializing any `m × n` intermediate.
//!   - [`CurCoreMethod::Intersection`]: Computes the fast cross/skeleton core `U = A[I, J]⁺`
//!     from the `k_r × k_c` intersection submatrix via truncated SVD pseudoinverse.
//!
//! # References
//! - Cheng, H., Gimbutas, Z., Martinsson, P.-G., & Rokhlin, V. (2005).
//!   *On the Compression of Low Rank Matrices*. SIAM J. Sci. Comput., 26(4), 1389–1404.
//! - Martinsson, P.-G., Rokhlin, V., & Tygert, M. (2011).
//!   *A Randomized Algorithm for the Decomposition of Matrices*. Appl. Comput. Harmon. Anal.,
//!   30(1), 47–68.
//! - Voronin, S., & Martinsson, P.-G. (2017).
//!   *Efficient Algorithms for CUR and Interpolative Matrix Decompositions*. Adv. Comput. Math.,
//!   43(3), 495–516.
//! - Mahoney, M. W., & Drineas, P. (2009).
//!   *CUR Matrix Decompositions for Improved Data Analysis*. PNAS, 106(3), 697–702.
//! - Sorensen, D. C., & Embree, M. (2016).
//!   *A DEIM Induced CUR Factorization*. SIAM J. Sci. Comput., 38(3), A1454–A1482.
//!
//! All GPU kernels are strictly portable across CUDA, Vulkan (`wgpu-spirv`), and WebGPU/WGSL
//! (`wgpu`): pure-`u32` indexing (no `u64`), zero float atomics, `<= 3` storage buffers, and
//! zero shared memory.

use cubecl::prelude::*;

use crate::blas2::gemv;
use crate::blas3::{gemm, trsm_submatrix};
use crate::dense::DenseMatrix;
use crate::descriptors::{Diag, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::geqp3::geqp3_partial;
use crate::spectral_common::{
    cpu_small_svd, dense_to_f64_col_major, dense_transpose_gpu, f64_col_major_to_dense,
    f64_to_scalar, random_gaussian_matrix, scalar_eps, thin_qr_orthonormalize_host_r,
};
use crate::svd::{SvdJob, gesvd};
use crate::types::{DeviceVec, launch_config_1d};

/// Threshold below which small `k × k` SVDs and pseudoinverses run on CPU in `f64`
/// (sub-millisecond) rather than launching GPU `gesvd`.
const CPU_SMALL_PINV_MAX_K: usize = 128;

// ============================================================================
// Public Configuration & Result Types
// ============================================================================

/// Side of the Interpolative Decomposition computed by [`interpolative_decomp`].
///
/// Determines whether the skeleton basis consists of actual columns of `A` (column ID,
/// best for selecting representative features/variables) or actual rows of `A` (row ID,
/// best for selecting representative samples/observations).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IdSide {
    /// Column ID: `A ≈ C Z`, where `C = A[:, J]` (`m × k`) holds `k` selected columns of `A`
    /// and the interpolation matrix `Z` (`k × n`) satisfies `Z[:, J] = I_k`.
    Column,
    /// Row ID: `A ≈ X R`, where `R = A[I, :]` (`k × n`) holds `k` selected rows of `A`
    /// and the interpolation matrix `X` (`m × k`) satisfies `X[I, :] = I_k`.
    Row,
}

/// Sketching or factorization strategy used for column/row skeleton selection in
/// [`interpolative_decomp`] and [`cur_decomp`].
///
/// Choose [`IdMethod::Direct`] when exact deterministic column-pivoted QR is affordable
/// (small-to-medium matrices or near-full-rank targets), and [`IdMethod::Randomized`]
/// when `k ≪ min(m, n)` to reduce complexity from `O(m n k)` to `O(m n log k)` / `O(m n (k + p))`
/// BLAS-3 GEMM operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IdMethod {
    /// Deterministic GPU blocked column-pivoted QR ([`crate::geqp3()`]) run directly on `A`
    /// (for column selection) or `Aᵀ` (for row selection).
    Direct,
    /// Randomized Gaussian range-finder sketching (Martinsson–Rokhlin–Tygert /
    /// Halko–Martinsson–Tropp) with optional oversampling and subspace power iterations,
    /// followed by GPU [`crate::geqp3()`] on the compressed `ℓ × n` (or `ℓ × m`) sketch.
    /// Automatically falls back to [`IdMethod::Direct`] when the sketch dimension `ℓ` does
    /// not shrink the matrix.
    Randomized,
}

/// Core linking matrix construction method for two-sided CUR decompositions ([`cur_decomp`]).
///
/// Given selected column skeleton `C = A[:, J]` (`m × k_c`) and row skeleton `R = A[I, :]`
/// (`k_r × n`), controls how the `k_c × k_r` core matrix `U` in `A ≈ C U R` is formed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CurCoreMethod {
    /// Globally optimal Frobenius-norm minimizer `U = C⁺ A R⁺`, computed via GPU thin-QR
    /// orthonormalization `U = R_C⁺ (Q_Cᵀ A Q_R) (R_R⁺)ᵀ` without forming any `m × n`
    /// intermediate (default). Best accuracy for a given `(C, R)` skeleton pair.
    LeastSquares,
    /// Fast cross/skeleton approximation `U = A[I, J]⁺`, computed as the truncated
    /// Moore–Penrose pseudoinverse of the `k_r × k_c` intersection submatrix `W = A[I, J]`.
    /// Requires no full pass over `A` once `C` and `R` are selected, making it ideal for
    /// kernel/BEM skeletonization and streaming low-rank updates.
    Intersection,
}

/// Configuration for one-sided Interpolative Decomposition ([`interpolative_decomp`]).
///
/// Controls target rank (or adaptive truncation tolerance), whether columns or rows are
/// selected as the skeleton basis, and whether skeleton selection uses deterministic
/// column-pivoted QR or randomized Gaussian sketching.
///
/// Common use cases include feature/column subset selection (CSSP), interpretable matrix
/// compression that preserves sparsity and non-negativity, and off-diagonal block
/// skeletonization in hierarchical matrices (H-matrices / HSS / BEM).
#[derive(Debug, Clone, Copy)]
pub struct IdConfig {
    /// Target rank `k` (or maximum rank when `tol` is `Some`), satisfying
    /// `1 <= rank <= min(m, n)`.
    pub rank: usize,
    /// Column ID (`A ≈ C Z`) or Row ID (`A ≈ X R`). Default: [`IdSide::Column`].
    pub side: IdSide,
    /// Direct deterministic [`crate::geqp3()`] or randomized sketching followed by `geqp3`.
    /// Default: [`IdMethod::Randomized`].
    pub method: IdMethod,
    /// Extra sketch rows/columns `p` beyond `rank` for [`IdMethod::Randomized`] (default: `10`).
    /// Larger `p` improves the probability of capturing the dominant subspace.
    pub oversampling: usize,
    /// Subspace power iterations `q` for [`IdMethod::Randomized`] (default: `2`).
    /// Set to `0` for single-pass sketching (`B = Ωᵀ A` or `Y = A Ω`); increase `q` for
    /// matrices with slowly decaying singular values.
    pub power_iters: usize,
    /// Optional relative pivoting tolerance for adaptive rank truncation
    /// (`|R[i, i]| > tol * |R[0, 0]|`). When `None` (default), uses fixed rank `self.rank`.
    pub tol: Option<f64>,
    /// Deterministic PRNG seed for GPU Gaussian sketch generation.
    pub seed: u64,
}

impl IdConfig {
    /// Default deterministic seed for randomized ID sketching.
    pub const DEFAULT_SEED: u64 = 0x5EED_1D00_CAFE_BABE;

    /// Create a randomized Column ID configuration for target rank `rank`.
    ///
    /// Uses [`IdSide::Column`], [`IdMethod::Randomized`], `oversampling = 10`,
    /// `power_iters = 2`, `tol = None`, and [`IdConfig::DEFAULT_SEED`].
    ///
    /// # Parameters
    /// - `rank`: Target skeleton rank `k` (`1 <= rank <= min(m, n)`).
    ///
    /// # Returns
    /// A new [`IdConfig`] configured for randomized Column ID.
    pub fn new(rank: usize) -> Self {
        Self {
            rank,
            side: IdSide::Column,
            method: IdMethod::Randomized,
            oversampling: 10,
            power_iters: 2,
            tol: None,
            seed: Self::DEFAULT_SEED,
        }
    }

    /// Create a deterministic direct Column ID configuration for target rank `rank`.
    ///
    /// Uses [`IdMethod::Direct`] (GPU blocked [`crate::geqp3()`] directly on `A`).
    ///
    /// # Parameters
    /// - `rank`: Target skeleton rank `k` (`1 <= rank <= min(m, n)`).
    ///
    /// # Returns
    /// A new [`IdConfig`] configured for direct deterministic Column ID.
    pub fn direct(rank: usize) -> Self {
        Self {
            method: IdMethod::Direct,
            ..Self::new(rank)
        }
    }

    /// Select [`IdSide::Column`] or [`IdSide::Row`].
    ///
    /// # Parameters
    /// - `side`: Decomposition side (`Column` for `A ≈ C Z`, `Row` for `A ≈ X R`).
    ///
    /// # Returns
    /// Updated [`IdConfig`].
    pub fn with_side(mut self, side: IdSide) -> Self {
        self.side = side;
        self
    }

    /// Select [`IdMethod::Direct`] or [`IdMethod::Randomized`].
    ///
    /// # Parameters
    /// - `method`: Pivoting / sketching strategy.
    ///
    /// # Returns
    /// Updated [`IdConfig`].
    pub fn with_method(mut self, method: IdMethod) -> Self {
        self.method = method;
        self
    }

    /// Set oversampling `p` for randomized sketching.
    ///
    /// # Parameters
    /// - `oversampling`: Extra sketch dimension `p` added to `rank` (`ℓ = min(rank + p, min(m, n))`).
    ///
    /// # Returns
    /// Updated [`IdConfig`].
    pub fn with_oversampling(mut self, oversampling: usize) -> Self {
        self.oversampling = oversampling;
        self
    }

    /// Set subspace power iterations `q` for randomized sketching (`0` = single-pass).
    ///
    /// # Parameters
    /// - `power_iters`: Number of subspace power iterations `q`.
    ///
    /// # Returns
    /// Updated [`IdConfig`].
    pub fn with_power_iters(mut self, power_iters: usize) -> Self {
        self.power_iters = power_iters;
        self
    }

    /// Enable or disable relative pivoting tolerance for adaptive rank truncation.
    ///
    /// # Parameters
    /// - `tol`: Optional relative cutoff (`|R[i, i]| > tol * |R[0, 0]|`); `None` disables
    ///   adaptive truncation and keeps all `rank` skeleton indices.
    ///
    /// # Returns
    /// Updated [`IdConfig`].
    pub fn with_tol(mut self, tol: Option<f64>) -> Self {
        self.tol = tol;
        self
    }

    /// Set deterministic PRNG seed for randomized sketching.
    ///
    /// # Parameters
    /// - `seed`: 64-bit seed controlling GPU Gaussian sketch generation.
    ///
    /// # Returns
    /// Updated [`IdConfig`].
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    fn validate(&self, m: usize, n: usize) -> Result<()> {
        if m == 0 || n == 0 {
            return Err(LibreSparseError::EmptyInput("interpolative_decomp"));
        }
        let min_dim = m.min(n);
        if self.rank == 0 || self.rank > min_dim {
            return Err(LibreSparseError::InvalidConfig(format!(
                "IdConfig::rank ({}) must satisfy 1 <= rank <= min(m, n) ({min_dim})",
                self.rank
            )));
        }
        if let Some(t) = self.tol
            && (!t.is_finite() || t < 0.0)
        {
            return Err(LibreSparseError::InvalidConfig(format!(
                "IdConfig::tol ({t}) must be finite and >= 0"
            )));
        }
        Ok(())
    }
}

/// GPU-resident result of a one-sided Interpolative Decomposition ([`interpolative_decomp`]).
///
/// Unlike an SVD whose singular vectors are dense linear combinations of all columns/rows,
/// an Interpolative Decomposition expresses `A` in terms of a subset of its own actual
/// columns or rows, preserving sparsity, non-negativity, and physical meaning:
///
/// - For [`IdSide::Column`]: `A ≈ C Z`, where `skeleton` is `C = A[:, J]` (`m × k`),
///   `interp` is `Z` (`k × n`) satisfying `Z[:, J] = I_k`, and `indices` is `J` (length `k`).
/// - For [`IdSide::Row`]: `A ≈ X R`, where `skeleton` is `R = A[I, :]` (`k × n`),
///   `interp` is `X` (`m × k`) satisfying `X[I, :] = I_k`, and `indices` is `I` (length `k`).
///
/// Widely used for column/row subset selection in genomics and recommender systems,
/// skeletonization of kernel/integral-equation off-diagonal blocks (H-matrices / BEM / FMM),
/// and fast `O((m + n) k)` low-rank matrix-vector application via [`Self::apply`].
pub struct InterpolativeDecomp<R: Runtime, F: Float> {
    /// Whether this factorization is a Column ID (`A ≈ C Z`) or Row ID (`A ≈ X R`).
    pub side: IdSide,
    /// Selected 0-based skeleton indices (`J` for Column ID, `I` for Row ID), length `k`.
    pub indices: Vec<usize>,
    /// Skeleton submatrix copied verbatim from `A` (`m × k` for Column ID, `k × n` for Row ID).
    pub skeleton: DenseMatrix<R, F>,
    /// Interpolation matrix (`k × n` for Column ID, `m × k` for Row ID) containing an
    /// embedded `k × k` identity block at `indices`.
    pub interp: DenseMatrix<R, F>,
    /// Effective numerical rank used when solving `R₁₁ T = R₁₂` (`<= indices.len()`).
    pub numerical_rank: usize,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> InterpolativeDecomp<R, F> {
    /// Number of rows `m` of the approximated matrix `A`.
    ///
    /// # Returns
    /// Row dimension `m`.
    #[inline]
    pub fn nrows(&self) -> usize {
        match self.side {
            IdSide::Column => self.skeleton.nrows(),
            IdSide::Row => self.interp.nrows(),
        }
    }

    /// Number of columns `n` of the approximated matrix `A`.
    ///
    /// # Returns
    /// Column dimension `n`.
    #[inline]
    pub fn ncols(&self) -> usize {
        match self.side {
            IdSide::Column => self.interp.ncols(),
            IdSide::Row => self.skeleton.ncols(),
        }
    }

    /// Factorization rank `k` (equal to `self.indices.len()`).
    ///
    /// # Returns
    /// Number of selected skeleton columns or rows.
    #[inline]
    pub fn rank(&self) -> usize {
        self.indices.len()
    }

    /// Materialize the dense rank-`k` approximation `Â` (`m × n`) on GPU via BLAS-3 GEMM:
    /// `C Z` for [`IdSide::Column`] or `X R` for [`IdSide::Row`].
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    ///
    /// # Returns
    /// A newly allocated `m × n` [`DenseMatrix`] containing `Â`.
    ///
    /// # Errors
    /// Propagates any GPU BLAS-3 [`gemm`] error (such as [`LibreSparseError::DimensionMismatch`]).
    pub fn reconstruct(&self, client: &ComputeClient<R>) -> Result<DenseMatrix<R, F>> {
        let m = self.nrows();
        let n = self.ncols();
        let mut out = DenseMatrix::<R, F>::uninit(client, m, n);
        let (left, right) = match self.side {
            IdSide::Column => (&self.skeleton, &self.interp),
            IdSide::Row => (&self.interp, &self.skeleton),
        };
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(1.0),
            left,
            right,
            F::new(0.0),
            &mut out,
        )?;
        Ok(out)
    }

    /// Apply the low-rank ID approximation on GPU without forming the `m × n` matrix:
    /// overwrites `y` (length `m`) with `Â x` (`C (Z x)` or `X (R x)`) in `O((m + n) k)` time.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `x`: Input device vector of length `n`.
    /// - `y`: Output device vector of length `m`, overwritten with `Â x`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `x.len() != self.ncols()` or
    ///   `y.len() != self.nrows()`.
    pub fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let m = self.nrows();
        let n = self.ncols();
        let k = self.rank();
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "InterpolativeDecomp::apply (x)",
                expected: n,
                actual: x.len(),
            });
        }
        if y.len() != m {
            return Err(LibreSparseError::DimensionMismatch {
                context: "InterpolativeDecomp::apply (y)",
                expected: m,
                actual: y.len(),
            });
        }
        if k == 0 {
            y.fill_zero(client);
            return Ok(());
        }
        let (left, right) = match self.side {
            IdSide::Column => (&self.skeleton, &self.interp),
            IdSide::Row => (&self.interp, &self.skeleton),
        };
        let mut tmp = DeviceVec::<R, F>::uninit(client, k);
        gemv(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            right,
            x,
            F::new(0.0),
            &mut tmp,
        )?;
        gemv(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            left,
            &tmp,
            F::new(0.0),
            y,
        )
    }

    /// Apply the transposed low-rank ID approximation on GPU without forming `m × n`:
    /// overwrites `y` (length `n`) with `Âᵀ x` (`Zᵀ (Cᵀ x)` or `Rᵀ (Xᵀ x)`) in `O((m + n) k)` time.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `x`: Input device vector of length `m`.
    /// - `y`: Output device vector of length `n`, overwritten with `Âᵀ x`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `x.len() != self.nrows()` or
    ///   `y.len() != self.ncols()`.
    pub fn apply_transpose(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let m = self.nrows();
        let n = self.ncols();
        let k = self.rank();
        if x.len() != m {
            return Err(LibreSparseError::DimensionMismatch {
                context: "InterpolativeDecomp::apply_transpose (x)",
                expected: m,
                actual: x.len(),
            });
        }
        if y.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "InterpolativeDecomp::apply_transpose (y)",
                expected: n,
                actual: y.len(),
            });
        }
        if k == 0 {
            y.fill_zero(client);
            return Ok(());
        }
        let (left, right) = match self.side {
            IdSide::Column => (&self.skeleton, &self.interp),
            IdSide::Row => (&self.interp, &self.skeleton),
        };
        let mut tmp = DeviceVec::<R, F>::uninit(client, k);
        gemv(
            client,
            Transpose::Trans,
            F::new(1.0),
            left,
            x,
            F::new(0.0),
            &mut tmp,
        )?;
        gemv(
            client,
            Transpose::Trans,
            F::new(1.0),
            right,
            &tmp,
            F::new(0.0),
            y,
        )
    }
}

/// Configuration for two-sided CUR matrix decomposition ([`cur_decomp`]).
///
/// Controls column and row skeleton counts (`k_c`, `k_r`), skeleton selection strategy
/// ([`IdMethod::Direct`] vs [`IdMethod::Randomized`]), core matrix construction
/// ([`CurCoreMethod::LeastSquares`] vs [`CurCoreMethod::Intersection`]), adaptive pivoting
/// tolerance, and pseudoinverse singular-value conditioning (`rcond`).
///
/// Typical applications include interpretable dimensionality reduction in genomics and
/// bioinformatics (selecting actual genes and patient samples), recommender systems,
/// hyperspectral imaging, and low-rank kernel/BEM approximation.
#[derive(Debug, Clone, Copy)]
pub struct CurConfig {
    /// Target number of selected skeleton columns `k_c` (`1 <= col_rank <= min(m, n)`).
    pub col_rank: usize,
    /// Target number of selected skeleton rows `k_r` (`1 <= row_rank <= min(m, n)`).
    /// Defaults to `col_rank`. Oversampling rows (`k_r > k_c`) can improve stability and
    /// reconstruction accuracy when computing `U`.
    pub row_rank: usize,
    /// Direct [`crate::geqp3()`] or randomized range-finder sketching for index selection.
    /// Default: [`IdMethod::Randomized`].
    pub method: IdMethod,
    /// Core matrix construction method ([`CurCoreMethod::LeastSquares`] or
    /// [`CurCoreMethod::Intersection`]). Default: [`CurCoreMethod::LeastSquares`].
    pub core_method: CurCoreMethod,
    /// Extra sketch dimension `p` for [`IdMethod::Randomized`] (default: `10`).
    pub oversampling: usize,
    /// Subspace power iterations `q` for [`IdMethod::Randomized`] (default: `2`).
    pub power_iters: usize,
    /// Optional relative pivoting tolerance for adaptive rank selection
    /// (`|R[i, i]| > tol * |R[0, 0]|`).
    pub tol: Option<f64>,
    /// Optional relative singular-value cutoff `rcond` for truncated SVD pseudoinverse solves
    /// when constructing `U`. When `None` (default), uses `max(k_c, k_r) * eps`.
    pub rcond: Option<f64>,
    /// Deterministic PRNG seed for GPU Gaussian sketch generation.
    pub seed: u64,
}

impl CurConfig {
    /// Default deterministic seed for randomized CUR sketching.
    pub const DEFAULT_SEED: u64 = 0x5EED_C002_CAFE_BABE;

    /// Create a randomized least-squares CUR configuration with `k_c = k_r = rank`.
    ///
    /// Uses [`IdMethod::Randomized`], [`CurCoreMethod::LeastSquares`], `oversampling = 10`,
    /// `power_iters = 2`, `tol = None`, `rcond = None`, and [`CurConfig::DEFAULT_SEED`].
    ///
    /// # Parameters
    /// - `rank`: Target column and row skeleton rank (`1 <= rank <= min(m, n)`).
    ///
    /// # Returns
    /// A new [`CurConfig`].
    pub fn new(rank: usize) -> Self {
        Self {
            col_rank: rank,
            row_rank: rank,
            method: IdMethod::Randomized,
            core_method: CurCoreMethod::LeastSquares,
            oversampling: 10,
            power_iters: 2,
            tol: None,
            rcond: None,
            seed: Self::DEFAULT_SEED,
        }
    }

    /// Create a deterministic direct least-squares CUR configuration with `k_c = k_r = rank`.
    ///
    /// Uses [`IdMethod::Direct`] (GPU blocked [`crate::geqp3()`] directly on `A` and `Cᵀ`).
    ///
    /// # Parameters
    /// - `rank`: Target column and row skeleton rank (`1 <= rank <= min(m, n)`).
    ///
    /// # Returns
    /// A new [`CurConfig`] configured for direct deterministic CUR.
    pub fn direct(rank: usize) -> Self {
        Self {
            method: IdMethod::Direct,
            ..Self::new(rank)
        }
    }

    /// Set a distinct target row rank `k_r` (e.g., oversampled rows `k_r > k_c` or `k_r < k_c`).
    ///
    /// # Parameters
    /// - `row_rank`: Target number of skeleton rows `k_r` (`1 <= row_rank <= min(m, n)`).
    ///
    /// # Returns
    /// Updated [`CurConfig`].
    pub fn with_row_rank(mut self, row_rank: usize) -> Self {
        self.row_rank = row_rank;
        self
    }

    /// Select [`IdMethod::Direct`] or [`IdMethod::Randomized`].
    ///
    /// # Parameters
    /// - `method`: Pivoting / sketching strategy.
    ///
    /// # Returns
    /// Updated [`CurConfig`].
    pub fn with_method(mut self, method: IdMethod) -> Self {
        self.method = method;
        self
    }

    /// Select [`CurCoreMethod::LeastSquares`] (`U = C⁺ A R⁺`) or
    /// [`CurCoreMethod::Intersection`] (`U = A[I, J]⁺`).
    ///
    /// # Parameters
    /// - `core_method`: Strategy used to construct the `k_c × k_r` linking core `U`.
    ///
    /// # Returns
    /// Updated [`CurConfig`].
    pub fn with_core_method(mut self, core_method: CurCoreMethod) -> Self {
        self.core_method = core_method;
        self
    }

    /// Set oversampling `p` for randomized sketching.
    ///
    /// # Parameters
    /// - `oversampling`: Extra sketch dimension `p` added to target rank.
    ///
    /// # Returns
    /// Updated [`CurConfig`].
    pub fn with_oversampling(mut self, oversampling: usize) -> Self {
        self.oversampling = oversampling;
        self
    }

    /// Set subspace power iterations `q` for randomized sketching.
    ///
    /// # Parameters
    /// - `power_iters`: Number of subspace power iterations `q` (`0` = single-pass).
    ///
    /// # Returns
    /// Updated [`CurConfig`].
    pub fn with_power_iters(mut self, power_iters: usize) -> Self {
        self.power_iters = power_iters;
        self
    }

    /// Enable or disable relative pivoting tolerance for adaptive rank selection.
    ///
    /// # Parameters
    /// - `tol`: Optional relative cutoff (`|R[i, i]| > tol * |R[0, 0]|`).
    ///
    /// # Returns
    /// Updated [`CurConfig`].
    pub fn with_tol(mut self, tol: Option<f64>) -> Self {
        self.tol = tol;
        self
    }

    /// Set explicit relative singular-value cutoff `rcond` for core pseudoinverse solves.
    ///
    /// Singular values `σ_i <= rcond * σ_0` are treated as zero when computing `U`.
    ///
    /// # Parameters
    /// - `rcond`: Optional relative singular-value threshold (`>= 0.0`); `None` uses
    ///   `max(k_c, k_r) * eps`.
    ///
    /// # Returns
    /// Updated [`CurConfig`].
    pub fn with_rcond(mut self, rcond: Option<f64>) -> Self {
        self.rcond = rcond;
        self
    }

    /// Set deterministic PRNG seed for randomized sketching.
    ///
    /// # Parameters
    /// - `seed`: 64-bit seed controlling GPU Gaussian sketch generation.
    ///
    /// # Returns
    /// Updated [`CurConfig`].
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    fn validate(&self, m: usize, n: usize) -> Result<()> {
        if m == 0 || n == 0 {
            return Err(LibreSparseError::EmptyInput("cur_decomp"));
        }
        let min_dim = m.min(n);
        if self.col_rank == 0 || self.col_rank > min_dim {
            return Err(LibreSparseError::InvalidConfig(format!(
                "CurConfig::col_rank ({}) must satisfy 1 <= col_rank <= min(m, n) ({min_dim})",
                self.col_rank
            )));
        }
        if self.row_rank == 0 || self.row_rank > min_dim {
            return Err(LibreSparseError::InvalidConfig(format!(
                "CurConfig::row_rank ({}) must satisfy 1 <= row_rank <= min(m, n) ({min_dim})",
                self.row_rank
            )));
        }
        if let Some(t) = self.tol
            && (!t.is_finite() || t < 0.0)
        {
            return Err(LibreSparseError::InvalidConfig(format!(
                "CurConfig::tol ({t}) must be finite and >= 0"
            )));
        }
        if let Some(r) = self.rcond
            && (!r.is_finite() || r < 0.0)
        {
            return Err(LibreSparseError::InvalidConfig(format!(
                "CurConfig::rcond ({r}) must be finite and >= 0"
            )));
        }
        Ok(())
    }
}

/// GPU-resident output of a two-sided CUR matrix decomposition: `A ≈ C U R = A[:, J] U A[I, :]`.
///
/// Unlike an SVD whose singular vectors mix all rows and columns, a CUR factorization builds
/// its left factor `C` from actual columns of `A` and its right factor `R` from actual rows
/// of `A`, linked by a compact `k_c × k_r` core matrix `U`. This preserves sparsity,
/// non-negativity, and domain interpretability across applications such as genomics,
/// recommender systems, data summarization, and kernel/BEM H-matrix compression.
pub struct CurDecomposition<R: Runtime, F: Float> {
    /// Selected 0-based skeleton column indices `J` (length `k_c`).
    pub col_indices: Vec<usize>,
    /// Selected 0-based skeleton row indices `I` (length `k_r`).
    pub row_indices: Vec<usize>,
    /// Skeleton column matrix `C = A[:, J]` (`m × k_c`, GPU-resident).
    pub c: DenseMatrix<R, F>,
    /// Core linking matrix `U` (`k_c × k_r`, GPU-resident).
    pub u: DenseMatrix<R, F>,
    /// Skeleton row matrix `R = A[I, :]` (`k_r × n`, GPU-resident).
    pub r: DenseMatrix<R, F>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> CurDecomposition<R, F> {
    /// Number of rows `m` of the approximated matrix `A`.
    ///
    /// # Returns
    /// Row dimension `m`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.c.nrows()
    }

    /// Number of columns `n` of the approximated matrix `A`.
    ///
    /// # Returns
    /// Column dimension `n`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.r.ncols()
    }

    /// Number of selected skeleton columns `k_c`.
    ///
    /// # Returns
    /// Column skeleton rank `k_c`.
    #[inline]
    pub fn col_rank(&self) -> usize {
        self.col_indices.len()
    }

    /// Number of selected skeleton rows `k_r`.
    ///
    /// # Returns
    /// Row skeleton rank `k_r`.
    #[inline]
    pub fn row_rank(&self) -> usize {
        self.row_indices.len()
    }

    /// Materialize the dense CUR approximation `Â = C U R` (`m × n`) on GPU, automatically
    /// choosing the lower-FLOP contraction order `(C U) R` vs `C (U R)`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    ///
    /// # Returns
    /// A newly allocated `m × n` [`DenseMatrix`] containing `C U R`.
    ///
    /// # Errors
    /// Propagates any GPU BLAS-3 [`gemm`] error.
    pub fn reconstruct(&self, client: &ComputeClient<R>) -> Result<DenseMatrix<R, F>> {
        let m = self.nrows();
        let n = self.ncols();
        let kc = self.col_rank();
        let kr = self.row_rank();
        if kc == 0 || kr == 0 {
            return Ok(DenseMatrix::zeros(client, m, n));
        }
        let mut out = DenseMatrix::<R, F>::uninit(client, m, n);
        // Compare FLOPs of (C * U) * R vs C * (U * R).
        let cost_left = m
            .saturating_mul(kc)
            .saturating_mul(kr)
            .saturating_add(m.saturating_mul(kr).saturating_mul(n));
        let cost_right = kc
            .saturating_mul(kr)
            .saturating_mul(n)
            .saturating_add(m.saturating_mul(kc).saturating_mul(n));
        if cost_left <= cost_right {
            let mut cu = DenseMatrix::<R, F>::uninit(client, m, kr);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                &self.c,
                &self.u,
                F::new(0.0),
                &mut cu,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                &cu,
                &self.r,
                F::new(0.0),
                &mut out,
            )?;
        } else {
            let mut ur = DenseMatrix::<R, F>::uninit(client, kc, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                &self.u,
                &self.r,
                F::new(0.0),
                &mut ur,
            )?;
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                &self.c,
                &ur,
                F::new(0.0),
                &mut out,
            )?;
        }
        Ok(out)
    }

    /// Apply the low-rank CUR approximation on GPU without forming `m × n`:
    /// overwrites `y` (length `m`) with `C (U (R x))` in `O(n k_r + k_c k_r + m k_c)` time.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `x`: Input device vector of length `n`.
    /// - `y`: Output device vector of length `m`, overwritten with `C U R x`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `x.len() != self.ncols()` or
    ///   `y.len() != self.nrows()`.
    pub fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let m = self.nrows();
        let n = self.ncols();
        let kc = self.col_rank();
        let kr = self.row_rank();
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CurDecomposition::apply (x)",
                expected: n,
                actual: x.len(),
            });
        }
        if y.len() != m {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CurDecomposition::apply (y)",
                expected: m,
                actual: y.len(),
            });
        }
        if kc == 0 || kr == 0 {
            y.fill_zero(client);
            return Ok(());
        }
        let mut rx = DeviceVec::<R, F>::uninit(client, kr);
        let mut urx = DeviceVec::<R, F>::uninit(client, kc);
        gemv(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            &self.r,
            x,
            F::new(0.0),
            &mut rx,
        )?;
        gemv(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            &self.u,
            &rx,
            F::new(0.0),
            &mut urx,
        )?;
        gemv(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            &self.c,
            &urx,
            F::new(0.0),
            y,
        )
    }

    /// Apply the transposed CUR approximation on GPU without forming `m × n`:
    /// overwrites `y` (length `n`) with `Rᵀ (Uᵀ (Cᵀ x))` in `O(m k_c + k_c k_r + n k_r)` time.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `x`: Input device vector of length `m`.
    /// - `y`: Output device vector of length `n`, overwritten with `(C U R)ᵀ x`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `x.len() != self.nrows()` or
    ///   `y.len() != self.ncols()`.
    pub fn apply_transpose(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let m = self.nrows();
        let n = self.ncols();
        let kc = self.col_rank();
        let kr = self.row_rank();
        if x.len() != m {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CurDecomposition::apply_transpose (x)",
                expected: m,
                actual: x.len(),
            });
        }
        if y.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CurDecomposition::apply_transpose (y)",
                expected: n,
                actual: y.len(),
            });
        }
        if kc == 0 || kr == 0 {
            y.fill_zero(client);
            return Ok(());
        }
        let mut ctx_v = DeviceVec::<R, F>::uninit(client, kc);
        let mut utctx = DeviceVec::<R, F>::uninit(client, kr);
        gemv(
            client,
            Transpose::Trans,
            F::new(1.0),
            &self.c,
            x,
            F::new(0.0),
            &mut ctx_v,
        )?;
        gemv(
            client,
            Transpose::Trans,
            F::new(1.0),
            &self.u,
            &ctx_v,
            F::new(0.0),
            &mut utctx,
        )?;
        gemv(
            client,
            Transpose::Trans,
            F::new(1.0),
            &self.r,
            &utctx,
            F::new(0.0),
            y,
        )
    }
}

// ============================================================================
// Portable GPU Kernels (CUDA + Vulkan/SPIR-V + WebGPU/WGSL)
// ============================================================================

/// Gather `k` columns `out[:, j] = a[:, indices[j]]` (`m x k`, column-major).
#[cube(launch_unchecked)]
fn gather_cols_kernel<F: Float>(
    a: &Array<F>,
    indices: &Array<u32>,
    out: &mut Array<F>,
    m_u32: u32,
    k_u32: u32,
    lda_u32: u32,
    ldo_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = m_u32 as usize;
    let total = m * (k_u32 as usize);
    let lda = lda_u32 as usize;
    let ldo = ldo_u32 as usize;
    while idx < total {
        let row = idx % m;
        let col = idx / m;
        let src_col = indices[col] as usize;
        out[row + col * ldo] = a[row + src_col * lda];
        idx += stride;
    }
}

/// Gather `k` rows `out[i, :] = a[indices[i], :]` (`k x n`, column-major).
#[cube(launch_unchecked)]
fn gather_rows_kernel<F: Float>(
    a: &Array<F>,
    indices: &Array<u32>,
    out: &mut Array<F>,
    k_u32: u32,
    n_u32: u32,
    lda_u32: u32,
    ldo_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let k = k_u32 as usize;
    let total = k * (n_u32 as usize);
    let lda = lda_u32 as usize;
    let ldo = ldo_u32 as usize;
    while idx < total {
        let row = idx % k;
        let col = idx / k;
        let src_row = indices[row] as usize;
        out[row + col * ldo] = a[src_row + col * lda];
        idx += stride;
    }
}

/// Extract leading `k` diagonal entries of `qr`: `diag[i] = qr[i + i * ld]`.
#[cube(launch_unchecked)]
fn extract_r_diag_kernel<F: Float>(qr: &Array<F>, diag: &mut Array<F>, ld_u32: u32, k_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let ld = ld_u32 as usize;
    let k = k_u32 as usize;
    while i < k {
        diag[i] = qr[i + i * ld];
        i += stride;
    }
}

/// Assemble unpermuted Column-ID interpolation matrix `Z` (`k x n`, column-major):
/// - For `p_col < k`: `Z[row, jpvt[p_col]] = (row == p_col) ? 1 : 0` (so `Z[:, J] = I_k`).
/// - For `p_col >= k`: `Z[row, jpvt[p_col]] = (row < k_solve) ? T[row, p_col - k] : 0`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn assemble_col_id_interp_kernel<F: Float>(
    t_mat: &Array<F>,
    jpvt: &Array<u32>,
    z: &mut Array<F>,
    k_u32: u32,
    k_solve_u32: u32,
    n_u32: u32,
    ldt_u32: u32,
    ldz_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let k = k_u32 as usize;
    let k_solve = k_solve_u32 as usize;
    let total = k * (n_u32 as usize);
    let ldt = ldt_u32 as usize;
    let ldz = ldz_u32 as usize;
    while idx < total {
        let row = idx % k;
        let p_col = idx / k;
        let dst_col = jpvt[p_col] as usize;
        let val = if p_col < k {
            if row == p_col {
                F::new(1.0)
            } else {
                F::new(0.0)
            }
        } else if row < k_solve {
            t_mat[row + (p_col - k) * ldt]
        } else {
            F::new(0.0)
        };
        z[row + dst_col * ldz] = val;
        idx += stride;
    }
}

/// Assemble unpermuted Row-ID interpolation matrix `X` (`m x k`, column-major) directly
/// without transposing `Z`:
/// - For `p_row < k`: `X[jpvt[p_row], col] = (col == p_row) ? 1 : 0` (so `X[I, :] = I_k`).
/// - For `p_row >= k`: `X[jpvt[p_row], col] = (col < k_solve) ? T[col, p_row - k] : 0`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn assemble_row_id_interp_kernel<F: Float>(
    t_mat: &Array<F>,
    jpvt: &Array<u32>,
    x: &mut Array<F>,
    k_u32: u32,
    k_solve_u32: u32,
    m_u32: u32,
    ldt_u32: u32,
    ldx_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let k = k_u32 as usize;
    let k_solve = k_solve_u32 as usize;
    let total = k * (m_u32 as usize);
    let ldt = ldt_u32 as usize;
    let ldx = ldx_u32 as usize;
    while idx < total {
        let col = idx % k;
        let p_row = idx / k;
        let dst_row = jpvt[p_row] as usize;
        let val = if p_row < k {
            if col == p_row {
                F::new(1.0)
            } else {
                F::new(0.0)
            }
        } else if col < k_solve {
            t_mat[col + (p_row - k) * ldt]
        } else {
            F::new(0.0)
        };
        x[dst_row + col * ldx] = val;
        idx += stride;
    }
}

/// Scale each column `j` of `a` (`m x k`) by `scales[j]` into `out` (`m x k`).
#[cube(launch_unchecked)]
fn scale_cols_kernel<F: Float>(
    a: &Array<F>,
    scales: &Array<F>,
    out: &mut Array<F>,
    m_u32: u32,
    k_u32: u32,
    lda_u32: u32,
    ldo_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = m_u32 as usize;
    let total = m * (k_u32 as usize);
    let lda = lda_u32 as usize;
    let ldo = ldo_u32 as usize;
    while idx < total {
        let row = idx % m;
        let col = idx / m;
        out[row + col * ldo] = a[row + col * lda] * scales[col];
        idx += stride;
    }
}

// ============================================================================
// Internal GPU Helpers
// ============================================================================

fn gather_cols_gpu<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    indices: &[usize],
) -> DenseMatrix<R, F> {
    let m = a.nrows();
    let k = indices.len();
    let out = DenseMatrix::<R, F>::uninit(client, m, k);
    if m == 0 || k == 0 {
        return out;
    }
    let idx_u32: Vec<u32> = indices.iter().map(|&i| i as u32).collect();
    let idx_handle = client.create_from_slice(u32::as_bytes(&idx_u32));
    let (cc, cd) = launch_config_1d(m * k);
    unsafe {
        gather_cols_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            ArrayArg::from_raw_parts(idx_handle, k),
            out.as_array_arg(),
            m as u32,
            k as u32,
            a.ld() as u32,
            out.ld() as u32,
        );
    }
    out
}

fn gather_rows_gpu<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    indices: &[usize],
) -> DenseMatrix<R, F> {
    let k = indices.len();
    let n = a.ncols();
    let out = DenseMatrix::<R, F>::uninit(client, k, n);
    if k == 0 || n == 0 {
        return out;
    }
    let idx_u32: Vec<u32> = indices.iter().map(|&i| i as u32).collect();
    let idx_handle = client.create_from_slice(u32::as_bytes(&idx_u32));
    let (cc, cd) = launch_config_1d(k * n);
    unsafe {
        gather_rows_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            ArrayArg::from_raw_parts(idx_handle, k),
            out.as_array_arg(),
            k as u32,
            n as u32,
            a.ld() as u32,
            out.ld() as u32,
        );
    }
    out
}

fn extract_r_diag<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    qr: &DenseMatrix<R, F>,
    k: usize,
) -> Result<Vec<F>> {
    if k == 0 {
        return Ok(Vec::new());
    }
    let diag = DeviceVec::<R, F>::uninit(client, k);
    let (cc, cd) = launch_config_1d(k);
    unsafe {
        extract_r_diag_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            qr.as_array_arg(),
            diag.as_array_arg(),
            qr.ld() as u32,
            k as u32,
        );
    }
    diag.to_vec(client)
}

/// Determine `(k_eff, k_solve, numerical_rank)` from `geqp3` upper-triangular diagonal `r_diag`.
fn determine_id_ranks<F: Float + num_traits::Float>(
    r_diag: &[F],
    target_rank: usize,
    m: usize,
    n: usize,
    tol: Option<f64>,
) -> (usize, usize, usize) {
    let max_k = target_rank.min(r_diag.len());
    if max_k == 0 {
        return (0, 0, 0);
    }
    let r0 = r_diag[0].to_f64().unwrap_or(0.0).abs();
    if !r0.is_finite() || r0 <= 0.0 {
        let k_eff = if tol.is_some() { 1 } else { max_k };
        return (k_eff, 0, 0);
    }
    let rcond_mach = (m.max(n) as f64) * scalar_eps::<F>();
    let thresh_mach = rcond_mach * r0;
    let mut num_rank = 0usize;
    for &d in r_diag.iter().take(max_k) {
        if d.to_f64().unwrap_or(0.0).abs() > thresh_mach {
            num_rank += 1;
        } else {
            break;
        }
    }
    let k_eff = if let Some(t) = tol {
        let thresh_tol = t.max(rcond_mach) * r0;
        let mut r_tol = 0usize;
        for &d in r_diag.iter().take(max_k) {
            if d.to_f64().unwrap_or(0.0).abs() > thresh_tol {
                r_tol += 1;
            } else {
                break;
            }
        }
        r_tol.clamp(1, max_k)
    } else {
        max_k
    };
    let k_solve = k_eff.min(num_rank);
    (k_eff, k_solve, num_rank.min(k_eff))
}

/// Build the `l x n` compressed column sketch `B` for Column ID (or direct copy of `A` if
/// sketching does not shrink the row dimension).
fn build_column_sketch<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    rank: usize,
    method: IdMethod,
    oversampling: usize,
    power_iters: usize,
    seed: u64,
) -> Result<DenseMatrix<R, F>> {
    let m = a.nrows();
    let n = a.ncols();
    if method == IdMethod::Direct {
        return Ok(a.clone_device(client));
    }
    let l = rank.saturating_add(oversampling).min(m.min(n));
    if l >= m {
        return Ok(a.clone_device(client));
    }

    if power_iters == 0 {
        // Single-pass sketch: B = Omega^T * A (l x n).
        let omega = random_gaussian_matrix::<R, F>(client, m, l, seed);
        let mut b = DenseMatrix::<R, F>::uninit(client, l, n);
        gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            F::new(1.0),
            &omega,
            a,
            F::new(0.0),
            &mut b,
        )?;
        return Ok(b);
    }

    // Randomized range-finder with q power iterations: Q in R^{m x l}, B = Q^T * A (l x n).
    let omega = random_gaussian_matrix::<R, F>(client, n, l, seed);
    let mut y = DenseMatrix::<R, F>::uninit(client, m, l);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        a,
        &omega,
        F::new(0.0),
        &mut y,
    )?;
    let (mut q, _) = thin_qr_orthonormalize_host_r(client, &mut y, false, false)?;

    let mut z = DenseMatrix::<R, F>::uninit(client, n, l);
    for pi in 0..power_iters {
        let is_last = pi + 1 == power_iters;
        gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            F::new(1.0),
            a,
            &q,
            F::new(0.0),
            &mut z,
        )?;
        let (q_z, _) = thin_qr_orthonormalize_host_r(client, &mut z, false, false)?;
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(1.0),
            a,
            &q_z,
            F::new(0.0),
            &mut y,
        )?;
        let (q_y, _) = thin_qr_orthonormalize_host_r(client, &mut y, false, is_last)?;
        q = q_y;
    }

    let mut b = DenseMatrix::<R, F>::uninit(client, l, n);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        &q,
        a,
        F::new(0.0),
        &mut b,
    )?;
    Ok(b)
}

/// Build the `ℓ × m` compressed row sketch `B` for Row ID (representing columns of `Aᵀ`).
/// Avoids transposing the full `m × n` matrix `A` when randomized sketching shrinks `n`.
fn build_row_sketch<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    rank: usize,
    method: IdMethod,
    oversampling: usize,
    power_iters: usize,
    seed: u64,
) -> Result<DenseMatrix<R, F>> {
    let m = a.nrows();
    let n = a.ncols();
    if method == IdMethod::Direct {
        return Ok(dense_transpose_gpu(client, a));
    }
    let l = rank.saturating_add(oversampling).min(m.min(n));
    if l >= n {
        return Ok(dense_transpose_gpu(client, a));
    }

    if power_iters == 0 {
        // Single-pass sketch: Y = A * Omega (m x l), B = Y^T (l x m).
        let omega = random_gaussian_matrix::<R, F>(client, n, l, seed);
        let mut y = DenseMatrix::<R, F>::uninit(client, m, l);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(1.0),
            a,
            &omega,
            F::new(0.0),
            &mut y,
        )?;
        return Ok(dense_transpose_gpu(client, &y));
    }

    // Randomized row-space range-finder with q power iterations: Q in R^{n x l}, Y = A * Q, B = Y^T.
    let omega = random_gaussian_matrix::<R, F>(client, m, l, seed);
    let mut z = DenseMatrix::<R, F>::uninit(client, n, l);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        a,
        &omega,
        F::new(0.0),
        &mut z,
    )?;
    let (mut q, _) = thin_qr_orthonormalize_host_r(client, &mut z, false, false)?;

    let mut y = DenseMatrix::<R, F>::uninit(client, m, l);
    for pi in 0..power_iters {
        let is_last = pi + 1 == power_iters;
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(1.0),
            a,
            &q,
            F::new(0.0),
            &mut y,
        )?;
        let (q_y, _) = thin_qr_orthonormalize_host_r(client, &mut y, false, false)?;
        gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            F::new(1.0),
            a,
            &q_y,
            F::new(0.0),
            &mut z,
        )?;
        let (q_z, _) = thin_qr_orthonormalize_host_r(client, &mut z, false, is_last)?;
        q = q_z;
    }

    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        a,
        &q,
        F::new(0.0),
        &mut y,
    )?;
    Ok(dense_transpose_gpu(client, &y))
}

/// Compute CPU truncated Moore–Penrose pseudoinverse of an `m x n` column-major `f64` matrix,
/// returning an `n x m` column-major `f64` matrix.
fn cpu_pinv_f64(m: usize, n: usize, mat: &[f64], rcond: f64) -> Vec<f64> {
    if m == 0 || n == 0 {
        return vec![0.0; n * m];
    }
    let s = m.max(n);
    let mut padded = vec![0.0f64; s * s];
    for col in 0..n {
        for row in 0..m {
            padded[row + col * s] = mat[row + col * m];
        }
    }
    let (sigma, u, vt) = cpu_small_svd(s, &padded);
    let s0 = sigma.first().copied().unwrap_or(0.0);
    if !s0.is_finite() || s0 <= 0.0 {
        return vec![0.0; n * m];
    }
    let thresh = rcond * s0;
    // W^+ (n x m) = V[:, 0..s] * diag(sigma^+) * U^T[0..s, :]
    // where V[row, p] = Vt[p, row] = vt[p + row * s], U[col, p] = u[col + p * s].
    let mut out = vec![0.0f64; n * m];
    for p in 0..s {
        let sp = sigma[p];
        if !sp.is_finite() || sp <= thresh {
            continue;
        }
        let inv_s = 1.0 / sp;
        for col in 0..m {
            let u_cp = u[col + p * s] * inv_s;
            if u_cp == 0.0 {
                continue;
            }
            let out_col = col * n;
            for row in 0..n {
                out[out_col + row] += vt[p + row * s] * u_cp;
            }
        }
    }
    out
}

/// CPU `f64` column-major GEMM `C (m x n) = A (m x k) * B (k x n)`.
fn cpu_gemm_f64(m: usize, n: usize, k: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for j in 0..n {
        for p in 0..k {
            let b_pj = b[p + j * k];
            if b_pj == 0.0 {
                continue;
            }
            let a_off = p * m;
            let c_off = j * m;
            for i in 0..m {
                c[c_off + i] += a[a_off + i] * b_pj;
            }
        }
    }
    c
}

/// Compute GPU truncated Moore–Penrose pseudoinverse `W^+` (`n x m`) of `W` (`m x n`)
/// using GPU thin SVD [`gesvd`].
fn gpu_pinv<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    w: &DenseMatrix<R, F>,
    rcond: f64,
) -> Result<DenseMatrix<R, F>> {
    let m = w.nrows();
    let n = w.ncols();
    if m == 0 || n == 0 {
        return Ok(DenseMatrix::zeros(client, n, m));
    }
    let svd = gesvd(client, SvdJob::Thin, w)?;
    let u = svd.u.expect("SvdJob::Thin produces U");
    let vt = svd.vt.expect("SvdJob::Thin produces Vt");
    let sigma_host = svd.singular_values.to_vec(client)?;
    let s = sigma_host.len();
    let s0 = sigma_host
        .first()
        .and_then(|v| v.to_f64())
        .unwrap_or(0.0)
        .abs();
    if !s0.is_finite() || s0 <= 0.0 {
        return Ok(DenseMatrix::zeros(client, n, m));
    }
    let thresh = rcond * s0;
    let inv_vals: Vec<F> = sigma_host
        .iter()
        .map(|&sv| {
            let v = sv.to_f64().unwrap_or(0.0);
            if v.is_finite() && v > thresh {
                f64_to_scalar::<F>(1.0 / v)
            } else {
                F::new(0.0)
            }
        })
        .collect();
    let inv_dev = DeviceVec::from_slice(client, &inv_vals);

    // U_scaled = U * diag(sigma^+) (m x s)
    let u_scaled = DenseMatrix::<R, F>::uninit(client, m, s);
    let (cc, cd) = launch_config_1d(m * s);
    unsafe {
        scale_cols_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            u.as_array_arg(),
            inv_dev.as_array_arg(),
            u_scaled.as_array_arg(),
            m as u32,
            s as u32,
            u.ld() as u32,
            u_scaled.ld() as u32,
        );
    }

    // W^+ = V * U_scaled^T = Vt^T * U_scaled^T (n x m)
    let mut pinv = DenseMatrix::<R, F>::uninit(client, n, m);
    gemm(
        client,
        Transpose::Trans,
        Transpose::Trans,
        F::new(1.0),
        &vt,
        &u_scaled,
        F::new(0.0),
        &mut pinv,
    )?;
    Ok(pinv)
}

struct SketchPivots {
    indices: Vec<usize>,
    k_eff: usize,
    k_solve: usize,
    numerical_rank: usize,
    jpvt: Vec<usize>,
}

/// Select `k_eff` column indices from a mutable `sketch_rows x target_dim` matrix via GPU `geqp3`.
fn factor_sketch_pivots<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    sketch: &mut DenseMatrix<R, F>,
    target_rank: usize,
    orig_m: usize,
    orig_n: usize,
    tol: Option<f64>,
) -> Result<SketchPivots> {
    let qr_res = geqp3_partial(client, sketch, target_rank)?;
    let k_diag = sketch.nrows().min(sketch.ncols()).min(target_rank);
    let r_diag = extract_r_diag(client, sketch, k_diag)?;
    let (k_eff, k_solve, numerical_rank) =
        determine_id_ranks(&r_diag, target_rank, orig_m, orig_n, tol);
    let indices = qr_res.jpvt[..k_eff].to_vec();
    Ok(SketchPivots {
        indices,
        k_eff,
        k_solve,
        numerical_rank,
        jpvt: qr_res.jpvt,
    })
}

// ============================================================================
// Public Entry Points
// ============================================================================

/// Compute a GPU-accelerated Column or Row Interpolative Decomposition of a dense matrix `A`.
///
/// Expresses `A ∈ ℝ^(m × n)` as a low-rank product of a subset of its own actual columns or
/// rows (preserving sparsity, non-negativity, and interpretability) and a well-conditioned
/// interpolation matrix containing an embedded `k × k` identity block:
///
/// - **Column ID** (`config.side == IdSide::Column`):
///   `A ≈ C Z`, where `C = A[:, J]` (`m × k`) and `Z` (`k × n`) satisfies `Z[:, J] = I_k`.
/// - **Row ID** (`config.side == IdSide::Row`):
///   `A ≈ X R`, where `R = A[I, :]` (`k × n`) and `X` (`m × k`) satisfies `X[I, :] = I_k`.
///
/// # Algorithm
/// 1. **Sketch construction**:
///    - [`IdMethod::Direct`]: Factors `A` (Column ID) or `Aᵀ` (Row ID) directly.
///    - [`IdMethod::Randomized`]: Builds a compressed `ℓ × n` (or `ℓ × m`) Gaussian range-finder
///      sketch with `ℓ = min(rank + oversampling, min(m, n))` and `config.power_iters`
///      subspace iterations (automatically falling back to direct when `ℓ` does not shrink the
///      matrix).
/// 2. **Pivoted QR skeleton selection**: Runs partial GPU blocked column-pivoted QR
///    ([`crate::geqp3()`]) up to `config.rank` steps, yielding column/row pivot indices `J`/`I`
///    and upper-triangular blocks `R₁₁` (`k × k`) and `R₁₂`. When `config.tol` is `Some(t)`,
///    truncates `k` adaptively where `|R[i, i]| > max(t, max(m, n) * eps) * |R[0, 0]|`.
/// 3. **Interpolation solve**: Solves the upper-triangular system `R₁₁ T = R₁₂` on GPU via
///    BLAS-3 `trsm`, scatters `[I_k, T]` back to original column/row order using the inverse
///    pivot permutation, and gathers the skeleton submatrix verbatim from `A`.
///
/// # Parameters
/// - `client`: Active CubeCL GPU compute client.
/// - `a`: Input `m × n` GPU-resident [`DenseMatrix`].
/// - `config`: [`IdConfig`] specifying target rank `k`, decomposition side, direct vs
///   randomized sketching, oversampling, power iterations, adaptive tolerance, and PRNG seed.
///
/// # Returns
/// An [`InterpolativeDecomp`] containing the selected 0-based `indices`, GPU-resident
/// `skeleton` and `interp` matrices, and effective `numerical_rank`.
///
/// # Errors
/// - [`LibreSparseError::EmptyInput`] if `a` has zero rows or zero columns.
/// - [`LibreSparseError::InvalidConfig`] if `config.rank == 0`, `config.rank > min(m, n)`,
///   or `config.tol` is negative or non-finite.
/// - Propagates any GPU factorization or BLAS error from internal `geqp3`, `gemm`, or QR steps.
///
/// # References
/// - Cheng, H., Gimbutas, Z., Martinsson, P.-G., & Rokhlin, V. (2005).
///   *On the Compression of Low Rank Matrices*. SIAM J. Sci. Comput., 26(4), 1389–1404.
/// - Martinsson, P.-G., Rokhlin, V., & Tygert, M. (2011).
///   *A Randomized Algorithm for the Decomposition of Matrices*. Appl. Comput. Harmon. Anal.,
///   30(1), 47–68.
/// - Voronin, S., & Martinsson, P.-G. (2017).
///   *Efficient Algorithms for CUR and Interpolative Matrix Decompositions*. Adv. Comput. Math.,
///   43(3), 495–516.
pub fn interpolative_decomp<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    config: &IdConfig,
) -> Result<InterpolativeDecomp<R, F>> {
    let m = a.nrows();
    let n = a.ncols();
    config.validate(m, n)?;

    let mut sketch = match config.side {
        IdSide::Column => build_column_sketch(
            client,
            a,
            config.rank,
            config.method,
            config.oversampling,
            config.power_iters,
            config.seed,
        )?,
        IdSide::Row => build_row_sketch(
            client,
            a,
            config.rank,
            config.method,
            config.oversampling,
            config.power_iters,
            config.seed,
        )?,
    };

    let target_dim = sketch.ncols(); // n for Column ID, m for Row ID
    let SketchPivots {
        indices,
        k_eff,
        k_solve,
        numerical_rank,
        jpvt,
    } = factor_sketch_pivots(client, &mut sketch, config.rank, m, n, config.tol)?;

    // Solve R11[0..k_solve, 0..k_solve] * T = R12[0..k_solve, k_eff..target_dim]
    // using a disjoint copy of R12 for strict WebGPU/WGSL buffer-aliasing safety.
    let n_rest = target_dim.saturating_sub(k_eff);
    let t_mat = if k_solve > 0 && n_rest > 0 {
        let t = sketch
            .submatrix(0, k_eff, k_solve, n_rest)?
            .to_owned_matrix(client)?;
        trsm_submatrix(
            client,
            Side::Left,
            Uplo::Upper,
            Transpose::NoTrans,
            Diag::NonUnit,
            k_solve,
            n_rest,
            F::new(1.0),
            sketch.raw_buf(),
            0,
            sketch.ld(),
            t.raw_buf(),
            0,
            t.ld(),
        );
        t
    } else {
        DenseMatrix::<R, F>::zeros(client, 1, 1)
    };

    let jpvt_u32: Vec<u32> = jpvt.iter().map(|&p| p as u32).collect();
    let jpvt_handle = client.create_from_slice(u32::as_bytes(&jpvt_u32));

    let (skeleton, interp) = match config.side {
        IdSide::Column => {
            let z = DenseMatrix::<R, F>::uninit(client, k_eff, n);
            let (cc, cd) = launch_config_1d(k_eff * n);
            unsafe {
                assemble_col_id_interp_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    t_mat.as_array_arg(),
                    ArrayArg::from_raw_parts(jpvt_handle, n),
                    z.as_array_arg(),
                    k_eff as u32,
                    k_solve as u32,
                    n as u32,
                    t_mat.ld() as u32,
                    z.ld() as u32,
                );
            }
            let c = gather_cols_gpu(client, a, &indices);
            (c, z)
        }
        IdSide::Row => {
            let x = DenseMatrix::<R, F>::uninit(client, m, k_eff);
            let (cc, cd) = launch_config_1d(k_eff * m);
            unsafe {
                assemble_row_id_interp_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    t_mat.as_array_arg(),
                    ArrayArg::from_raw_parts(jpvt_handle, m),
                    x.as_array_arg(),
                    k_eff as u32,
                    k_solve as u32,
                    m as u32,
                    t_mat.ld() as u32,
                    x.ld() as u32,
                );
            }
            let r = gather_rows_gpu(client, a, &indices);
            (r, x)
        }
    };

    Ok(InterpolativeDecomp {
        side: config.side,
        indices,
        skeleton,
        interp,
        numerical_rank,
    })
}

/// Compute a GPU-accelerated two-sided CUR decomposition `A ≈ C U R = A[:, J] U A[I, :]`
/// of a dense matrix `A ∈ ℝ^(m × n)`.
///
/// Produces an interpretable low-rank factorization whose left and right factors are actual
/// columns `C = A[:, J]` (`m × k_c`) and actual rows `R = A[I, :]` (`k_r × n`) of `A`,
/// preserving sparsity and non-negativity, connected by a compact `k_c × k_r` core matrix `U`.
///
/// # Algorithm
/// 1. **Column selection**: Selects `k_c` skeleton column indices `J` via direct or randomized
///    column-pivoted QR ([`crate::geqp3()`]) and gathers `C = A[:, J]` on GPU.
/// 2. **Row selection**:
///    - When `config.row_rank <= k_c` (or adaptive `tol` already truncated `k_c < config.col_rank`),
///      pivots directly on `Cᵀ` (`k_c × m`) via `geqp3`, maximizing the conditioning of the
///      intersection submatrix `A[I, J]` in `O(m k_c²)` time (Voronin & Martinsson, 2017).
///    - When oversampled rows (`config.row_rank > k_c`) are requested, builds an independent
///      Row-ID sketch of `A` so up to `row_rank` linearly independent rows can be selected.
///    - Gathers `R = A[I, :]` on GPU.
/// 3. **Core matrix construction (`U ∈ ℝ^(k_c × k_r)`)**:
///    - [`CurCoreMethod::LeastSquares`] (default): Computes thin QR factorizations `C = Q_C R_C`
///      and `Rᵀ = Q_R R_R`, projects `M = Q_Cᵀ A Q_R` using the lower-FLOP contraction order
///      without forming any `m × n` temporary, and forms the globally Frobenius-optimal core
///      `U = C⁺ A R⁺ = R_C⁺ M (R_R⁺)ᵀ` via truncated SVD pseudoinverses with cutoff `rcond`.
///    - [`CurCoreMethod::Intersection`]: Extracts the `k_r × k_c` intersection submatrix
///      `W = A[I, J] = C[I, :]` and computes the cross/skeleton core `U = W⁺` via truncated
///      SVD pseudoinverse.
///
/// # Parameters
/// - `client`: Active CubeCL GPU compute client.
/// - `a`: Input `m × n` GPU-resident [`DenseMatrix`].
/// - `config`: [`CurConfig`] specifying target column/row ranks (`col_rank`, `row_rank`),
///   selection method, core construction method, randomized sketching parameters, adaptive
///   pivoting tolerance `tol`, pseudoinverse `rcond`, and PRNG seed.
///
/// # Returns
/// A [`CurDecomposition`] containing 0-based `col_indices`, `row_indices`, and GPU-resident
/// factors `c`, `u`, and `r`.
///
/// # Errors
/// - [`LibreSparseError::EmptyInput`] if `a` has zero rows or zero columns.
/// - [`LibreSparseError::InvalidConfig`] if `col_rank` or `row_rank` is outside
///   `1..=min(m, n)`, or if `tol` or `rcond` is negative or non-finite.
/// - Propagates any GPU factorization or BLAS error from internal `geqp3`, QR, SVD, or `gemm`
///   calls.
///
/// # References
/// - Mahoney, M. W., & Drineas, P. (2009).
///   *CUR Matrix Decompositions for Improved Data Analysis*. PNAS, 106(3), 697–702.
/// - Voronin, S., & Martinsson, P.-G. (2017).
///   *Efficient Algorithms for CUR and Interpolative Matrix Decompositions*. Adv. Comput. Math.,
///   43(3), 495–516.
/// - Sorensen, D. C., & Embree, M. (2016).
///   *A DEIM Induced CUR Factorization*. SIAM J. Sci. Comput., 38(3), A1454–A1482.
/// - Cheng, H., Gimbutas, Z., Martinsson, P.-G., & Rokhlin, V. (2005).
///   *On the Compression of Low Rank Matrices*. SIAM J. Sci. Comput., 26(4), 1389–1404.
pub fn cur_decomp<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    config: &CurConfig,
) -> Result<CurDecomposition<R, F>> {
    let m = a.nrows();
    let n = a.ncols();
    config.validate(m, n)?;

    // 1. Column selection -> J (length k_c) and C = A[:, J] (m x k_c).
    let mut col_sketch = build_column_sketch(
        client,
        a,
        config.col_rank,
        config.method,
        config.oversampling,
        config.power_iters,
        config.seed,
    )?;
    let col_pivots =
        factor_sketch_pivots(client, &mut col_sketch, config.col_rank, m, n, config.tol)?;
    let col_indices = col_pivots.indices;
    let kc = col_pivots.k_eff;
    let c = gather_cols_gpu(client, a, &col_indices);

    // 2. Row selection -> I (length k_r) and R = A[I, :] (k_r x n).
    //    When target row_rank <= kc (or tol truncated kc), pivot directly on C^T (kc x m) to
    //    maximize conditioning of A[I, J] at O(m * kc^2) cost. When row_rank > kc (oversampled
    //    rows), select rows directly from A so up to row_rank independent rows can be chosen.
    let row_indices = if config.row_rank <= kc {
        let mut c_t = dense_transpose_gpu(client, &c);
        factor_sketch_pivots(client, &mut c_t, config.row_rank, m, kc, config.tol)?.indices
    } else if config.tol.is_some() && kc < config.col_rank {
        // Adaptive tolerance already determined the numerical column rank <= kc.
        let mut c_t = dense_transpose_gpu(client, &c);
        let target_r = config.row_rank.min(kc);
        factor_sketch_pivots(client, &mut c_t, target_r, m, kc, config.tol)?.indices
    } else {
        let row_seed = config.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut row_sketch = build_row_sketch(
            client,
            a,
            config.row_rank,
            config.method,
            config.oversampling,
            config.power_iters,
            row_seed,
        )?;
        factor_sketch_pivots(client, &mut row_sketch, config.row_rank, m, n, config.tol)?.indices
    };
    let kr = row_indices.len();
    let r = gather_rows_gpu(client, a, &row_indices);

    // 3. Core linking matrix U (kc x kr).
    let rcond_eff = config
        .rcond
        .unwrap_or_else(|| (kc.max(kr) as f64) * scalar_eps::<F>());

    let u = match config.core_method {
        CurCoreMethod::Intersection => {
            // W = A[I, J] = C[I, :] (kr x kc), U = W^+ (kc x kr).
            let w = gather_rows_gpu(client, &c, &row_indices);
            if kc.max(kr) <= CPU_SMALL_PINV_MAX_K {
                let w_host = dense_to_f64_col_major(client, &w)?;
                let u_host = cpu_pinv_f64(kr, kc, &w_host, rcond_eff);
                f64_col_major_to_dense::<R, F>(client, kc, kr, &u_host)?
            } else {
                gpu_pinv(client, &w, rcond_eff)?
            }
        }
        CurCoreMethod::LeastSquares => {
            // Exact Frobenius-optimal U = C^+ A R^+ = R_C^+ (Q_C^T A Q_R) (R_R^+)^T.
            let mut c_work = c.clone_device(client);
            let (q_c, r_c_opt) = thin_qr_orthonormalize_host_r(client, &mut c_work, true, true)?;
            let r_c_host = r_c_opt.expect("want_r = true");

            let mut r_t = dense_transpose_gpu(client, &r);
            let (q_r, r_r_opt) = thin_qr_orthonormalize_host_r(client, &mut r_t, true, true)?;
            let r_r_host = r_r_opt.expect("want_r = true");

            // Project M = Q_C^T A Q_R (kc x kr) using cheaper contraction order.
            let mut mid = DenseMatrix::<R, F>::uninit(client, kc, kr);
            let cost_right = m
                .saturating_mul(n)
                .saturating_mul(kr)
                .saturating_add(m.saturating_mul(kc).saturating_mul(kr));
            let cost_left = m
                .saturating_mul(n)
                .saturating_mul(kc)
                .saturating_add(n.saturating_mul(kc).saturating_mul(kr));
            if cost_right <= cost_left {
                let mut a_qr = DenseMatrix::<R, F>::uninit(client, m, kr);
                gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    F::new(1.0),
                    a,
                    &q_r,
                    F::new(0.0),
                    &mut a_qr,
                )?;
                gemm(
                    client,
                    Transpose::Trans,
                    Transpose::NoTrans,
                    F::new(1.0),
                    &q_c,
                    &a_qr,
                    F::new(0.0),
                    &mut mid,
                )?;
            } else {
                let mut qct_a = DenseMatrix::<R, F>::uninit(client, kc, n);
                gemm(
                    client,
                    Transpose::Trans,
                    Transpose::NoTrans,
                    F::new(1.0),
                    &q_c,
                    a,
                    F::new(0.0),
                    &mut qct_a,
                )?;
                gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    F::new(1.0),
                    &qct_a,
                    &q_r,
                    F::new(0.0),
                    &mut mid,
                )?;
            }

            if kc.max(kr) <= CPU_SMALL_PINV_MAX_K {
                let m_host = dense_to_f64_col_major(client, &mid)?;
                let rc_pinv = cpu_pinv_f64(kc, kc, &r_c_host, rcond_eff);
                let rr_pinv = cpu_pinv_f64(kr, kr, &r_r_host, rcond_eff);
                // (R_R^+)^T (kr x kr)
                let mut rr_pinv_t = vec![0.0f64; kr * kr];
                for col in 0..kr {
                    for row in 0..kr {
                        rr_pinv_t[col + row * kr] = rr_pinv[row + col * kr];
                    }
                }
                let tmp = cpu_gemm_f64(kc, kr, kc, &rc_pinv, &m_host);
                let u_host = cpu_gemm_f64(kc, kr, kr, &tmp, &rr_pinv_t);
                f64_col_major_to_dense::<R, F>(client, kc, kr, &u_host)?
            } else {
                let rc_dev = f64_col_major_to_dense::<R, F>(client, kc, kc, &r_c_host)?;
                let rr_dev = f64_col_major_to_dense::<R, F>(client, kr, kr, &r_r_host)?;
                let rc_pinv = gpu_pinv(client, &rc_dev, rcond_eff)?;
                let rr_pinv = gpu_pinv(client, &rr_dev, rcond_eff)?;
                let mut tmp = DenseMatrix::<R, F>::uninit(client, kc, kr);
                gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    F::new(1.0),
                    &rc_pinv,
                    &mid,
                    F::new(0.0),
                    &mut tmp,
                )?;
                let mut u_dev = DenseMatrix::<R, F>::uninit(client, kc, kr);
                gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::Trans,
                    F::new(1.0),
                    &tmp,
                    &rr_pinv,
                    F::new(0.0),
                    &mut u_dev,
                )?;
                u_dev
            }
        }
    };

    Ok(CurDecomposition {
        col_indices,
        row_indices,
        c,
        u,
        r,
    })
}
