//! Portable GPU Dense Tensor Container and Multilinear Tensor Decompositions.
//!
//! # Containers & Primitives
//! - **[`DenseTensor`]**: Device-resident `N`-way tensor in column-major (Fortran) order
//!   matching [`DenseMatrix`] and Kolda & Bader (2009) conventions. Provides GPU mode-`n`
//!   unfolding ([`DenseTensor::unfold`]), folding ([`DenseTensor::fold`]), mode-`n`
//!   tensor-matrix product ([`DenseTensor::ttm`]), multi-mode contraction
//!   ([`DenseTensor::ttm_chain`]), Frobenius norm, and zero-copy 2D matrix/vector views.
//! - **[`mttkrp`]**: Progressive dimension-tree GPU Matricized Tensor Times Khatri–Rao Product
//!   (MTTKRP) for arbitrary tensor order `N >= 2`, using zero-copy BLAS-3 GEMM for the largest
//!   outer contraction followed by portable mode-reduction kernels (zero Khatri–Rao
//!   materialization).
//!
//! # Decompositions
//! - **Tucker / ST-HOSVD & HOOI** ([`hosvd`], [`hosvd_with_config`], [`tucker_hooi`],
//!   [`TuckerConfig`], [`TuckerDecomposition`]): Sequentially truncated Higher-Order SVD and
//!   Higher-Order Orthogonal Iteration (`T ≈ G ×₀ U₀ ×₁ U₁ … ×_{N-1} U_{N-1}`) reusing GPU
//!   [`gesvd`] / [`rsvd_dense`]. Ideal for multilinear subspace compression of scientific
//!   simulation fields, hyperspectral imagery, and video tensors.
//! - **CP-ALS** ([`cp_als`], [`CpConfig`], [`CpInit`], [`CpDecomposition`]): Canonical
//!   Polyadic (PARAFAC / Kruskal) decomposition via progressive GPU MTTKRP, high-precision
//!   Gram normal equations, and `O(I R + R²)` exact fit tracking without full reconstruction.
//!   Widely used for latent factor discovery in chemometrics, neuroimaging (fMRI/EEG),
//!   recommender systems, and signal processing.
//! - **Tensor-Train SVD & Rounding** ([`tt_svd`], [`tt_round`], [`TtConfig`], [`TtTensor`]):
//!   Oseledets (2011) sequential SVD compression and QR+SVD compressed-format rounding with
//!   zero-copy column-major bond reshaping, breaking the curse of dimensionality (`O(N I r²)`
//!   storage) for high-dimensional PDEs, quantum many-body states (MPS), and ML model
//!   compression.
//!
//! # References
//! - Kolda, T. G., & Bader, B. W. (2009). *Tensor Decompositions and Applications*.
//!   SIAM Review, 51(3), 455–500.
//! - De Lathauwer, L., De Moor, B., & Vandewalle, J. (2000a).
//!   *A Multilinear Singular Value Decomposition*. SIAM J. Matrix Anal. Appl., 21(4), 1253–1278.
//! - De Lathauwer, L., De Moor, B., & Vandewalle, J. (2000b).
//!   *On the Best Rank-(R₁, R₂, …, R_N) Approximation of Higher-Order Tensors*.
//!   SIAM J. Matrix Anal. Appl., 21(4), 1324–1342.
//! - Carroll, J. D., & Chang, J. J. (1970). *Analysis of Individual Differences in
//!   Multidimensional Scaling via an N-way Generalization of "Eckart–Young" Decomposition*.
//!   Psychometrika, 35(3), 283–319.
//! - Harshman, R. A. (1970). *Foundations of the PARAFAC Procedure: Models and Conditions
//!   for an "Explanatory" Multi-Modal Factor Analysis*. UCLA Working Papers in Phonetics, 16, 1–84.
//! - Oseledets, I. V. (2011). *Tensor-Train Decomposition*.
//!   SIAM J. Sci. Comput., 33(5), 2295–2317.
//!
//! All GPU kernels are strictly portable across CUDA, Vulkan (`wgpu-spirv`), and WebGPU/WGSL
//! (`wgpu`): pure-`u32` indexing (no `u64`), zero float atomics, `<= 3` storage buffers, and
//! zero shared memory.

use core::marker::PhantomData;
use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::{axpy, nrm2};
use crate::blas3::gemm;
use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::qr::{geqrf, ormqr};
use crate::rsvd::{RsvdConfig, rsvd_dense};
use crate::spectral_common::{
    cpu_small_svd, dense_col_norms, dense_transpose_gpu, f64_to_scalar, random_gaussian_matrix,
};
use crate::svd::{SvdJob, gesvd};
use crate::types::{DeviceVec, launch_config_1d};

// ============================================================================
// Portable GPU Tensor Kernels (Pure-u32, Zero Atomics, <= 3 Buffers)
// ============================================================================

/// Mode-`n` unfolding: `X` with logical shape `(i_before, i_n, i_after)` (column-major) ->
/// column-major `dst` of shape `i_n x (i_before * i_after)`.
#[cube(launch_unchecked)]
fn tensor_unfold_kernel<F: Float>(
    src: &[F],
    dst: &mut [F],
    i_before_u32: u32,
    i_n_u32: u32,
    i_after_u32: u32,
) {
    let i_before = i_before_u32 as usize;
    let i_n = i_n_u32 as usize;
    let i_after = i_after_u32 as usize;
    let slab = i_before * i_n;
    let total = slab * i_after;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let ia = idx / slab;
        let rem = idx - ia * slab;
        let in_idx = rem / i_before;
        let ib = rem - in_idx * i_before;
        let col = ib + ia * i_before;
        dst[in_idx + col * i_n] = src[idx];
        idx += stride;
    }
}

/// Mode-`n` folding (exact inverse of `tensor_unfold_kernel`):
/// column-major `src` of shape `i_n x (i_before * i_after)` ->
/// column-major tensor `dst` of logical shape `(i_before, i_n, i_after)`.
#[cube(launch_unchecked)]
fn tensor_fold_kernel<F: Float>(
    src: &[F],
    dst: &mut [F],
    i_before_u32: u32,
    i_n_u32: u32,
    i_after_u32: u32,
    src_ld_u32: u32,
) {
    let i_before = i_before_u32 as usize;
    let i_n = i_n_u32 as usize;
    let i_after = i_after_u32 as usize;
    let src_ld = src_ld_u32 as usize;
    let slab = i_before * i_n;
    let total = slab * i_after;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let ia = idx / slab;
        let rem = idx - ia * slab;
        let in_idx = rem / i_before;
        let ib = rem - in_idx * i_before;
        let col = ib + ia * i_before;
        dst[idx] = src[in_idx + col * src_ld];
        idx += stride;
    }
}

/// Copy the first `k` columns of column-major `src` (`m x n`, `ld = src_ld`) into tightly-packed
/// `dst` (`m x k`, `ld = m`).
#[cube(launch_unchecked)]
fn copy_prefix_cols_kernel<F: Float>(
    src: &[F],
    dst: &mut [F],
    m_u32: u32,
    k_u32: u32,
    src_ld_u32: u32,
) {
    let m = m_u32 as usize;
    let k = k_u32 as usize;
    let src_ld = src_ld_u32 as usize;
    let total = m * k;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let c = idx / m;
        let r = idx - c * m;
        dst[idx] = src[r + c * src_ld];
        idx += stride;
    }
}

/// Copy top `k` rows of column-major `src` (`src_ld` leading dimension, `ncols` columns) into
/// tightly-packed `dst` (`k x ncols`) while multiplying row `r` by `scales[r]`.
#[cube(launch_unchecked)]
fn scale_rows_slice_kernel<F: Float>(
    src: &[F],
    scales: &[F],
    dst: &mut [F],
    k_u32: u32,
    ncols_u32: u32,
    src_ld_u32: u32,
) {
    let k = k_u32 as usize;
    let ncols = ncols_u32 as usize;
    let src_ld = src_ld_u32 as usize;
    let total = k * ncols;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let c = idx / k;
        let r = idx - c * k;
        dst[idx] = src[r + c * src_ld] * scales[r];
        idx += stride;
    }
}

/// Scale column `c` of column-major `src` (`m x k`, `src_ld`) by `scales[c]` into `dst` (`m x k`).
#[cube(launch_unchecked)]
fn scale_cols_kernel<F: Float>(
    src: &[F],
    scales: &[F],
    dst: &mut [F],
    m_u32: u32,
    k_u32: u32,
    src_ld_u32: u32,
) {
    let m = m_u32 as usize;
    let k = k_u32 as usize;
    let src_ld = src_ld_u32 as usize;
    let total = m * k;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let c = idx / m;
        let r = idx - c * m;
        dst[idx] = src[r + c * src_ld] * scales[c];
        idx += stride;
    }
}

/// Progressive MTTKRP mode contraction with component index `r` as the outermost dimension:
/// `src` has layout `(i_before, i_m, i_mid, rank)`, `factor` is `i_m x rank` (column-major),
/// `dst` has layout `(i_before, i_mid, rank)`.
#[cube(launch_unchecked)]
fn contract_mode_r_outer_kernel<F: Float>(
    src: &[F],
    factor: &[F],
    dst: &mut [F],
    i_before_u32: u32,
    i_m_u32: u32,
    i_mid_u32: u32,
    rank_u32: u32,
) {
    let i_before = i_before_u32 as usize;
    let i_m = i_m_u32 as usize;
    let i_mid = i_mid_u32 as usize;
    let rank = rank_u32 as usize;
    let out_slab = i_before * i_mid;
    let in_mid_stride = i_before * i_m;
    let in_slab = in_mid_stride * i_mid;
    let total = out_slab * rank;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx / out_slab;
        let rem = idx - r * out_slab;
        let imid = rem / i_before;
        let ib = rem - imid * i_before;
        let src_base = ib + imid * in_mid_stride + r * in_slab;
        let fac_base = r * i_m;
        let mut acc = F::new(0.0_f32);
        for im in 0..i_m {
            acc += src[src_base + im * i_before] * factor[fac_base + im];
        }
        dst[idx] = acc;
        idx += stride;
    }
}

/// Progressive MTTKRP mode contraction with component index `r` as the innermost dimension:
/// `src` has layout `(rank, i_mid1, i_m, i_after)`, `factor` is `i_m x rank` (column-major),
/// `dst` has layout `(rank, i_mid1, i_after)`.
#[cube(launch_unchecked)]
fn contract_mode_r_inner_kernel<F: Float>(
    src: &[F],
    factor: &[F],
    dst: &mut [F],
    rank_u32: u32,
    i_mid1_u32: u32,
    i_m_u32: u32,
    i_after_u32: u32,
) {
    let rank = rank_u32 as usize;
    let i_mid1 = i_mid1_u32 as usize;
    let i_m = i_m_u32 as usize;
    let i_after = i_after_u32 as usize;
    let out_plane = rank * i_mid1;
    let in_after_stride = out_plane * i_m;
    let total = out_plane * i_after;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let ia = idx / out_plane;
        let rem = idx - ia * out_plane;
        let im1 = rem / rank;
        let r = rem - im1 * rank;
        let src_base = r + im1 * rank + ia * in_after_stride;
        let fac_base = r * i_m;
        let mut acc = F::new(0.0_f32);
        for im in 0..i_m {
            acc += src[src_base + im * out_plane] * factor[fac_base + im];
        }
        dst[idx] = acc;
        idx += stride;
    }
}

/// Column-wise Khatri–Rao product: `a` (`m x r`) and `b` (`n x r`) -> `dst` (`(m * n) x r`)
/// where `dst[(i + j * m) + c * (m * n)] = a[i + c * m] * b[j + c * n]`.
#[cube(launch_unchecked)]
fn khatri_rao_kernel<F: Float>(
    a: &[F],
    b: &[F],
    dst: &mut [F],
    m_u32: u32,
    n_u32: u32,
    r_u32: u32,
) {
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let r = r_u32 as usize;
    let mn = m * n;
    let total = mn * r;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let c = idx / mn;
        let rem = idx - c * mn;
        let j = rem / m;
        let i = rem - j * m;
        dst[idx] = a[i + c * m] * b[j + c * n];
        idx += stride;
    }
}

/// Extract upper-triangular `R` (`k x n`) from a `geqrf` matrix (`m x n`, `ld_qr`) where
/// `k = min(m, n)`.
#[cube(launch_unchecked)]
fn extract_upper_rect_r_kernel<F: Float>(
    qr: &[F],
    r_out: &mut [F],
    k_u32: u32,
    n_u32: u32,
    ld_qr_u32: u32,
) {
    let k = k_u32 as usize;
    let n = n_u32 as usize;
    let ld_qr = ld_qr_u32 as usize;
    let total = k * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let c = idx / k;
        let r = idx - c * k;
        r_out[idx] = if r <= c {
            qr[r + c * ld_qr]
        } else {
            F::new(0.0_f32)
        };
        idx += stride;
    }
}

// ============================================================================
// DenseTensor<R, F> Container
// ============================================================================

/// Checked element count for a tensor shape.
fn checked_numel(shape: &[usize]) -> Result<usize> {
    if shape.is_empty() {
        return Err(LibreSparseError::InvalidConfig(
            "DenseTensor shape must have at least 1 dimension".into(),
        ));
    }
    let mut n = 1usize;
    for &d in shape {
        n = n.checked_mul(d).ok_or_else(|| {
            LibreSparseError::InvalidMatrix("DenseTensor element count overflows usize".into())
        })?;
    }
    Ok(n)
}

/// Device-resident `N`-way dense tensor stored in column-major (Fortran) order.
///
/// Element `(i_0, i_1, …, i_{N-1})` resides at linear offset
/// `Σ_{k=0}^{N-1} i_k · Π_{m < k} I_m`, where mode `0` varies fastest and mode `N - 1`
/// varies slowest. This layout matches [`DenseMatrix`] when `N = 2` and follows the
/// standard Kolda & Bader (2009) matricization convention so that mode-`0` unfolding and
/// Tensor-Train bond reshapes are zero-copy views.
///
/// Commonly used to store multi-dimensional scientific datasets on GPU — such as 3D/4D
/// PDE simulation fields, hyperspectral imagery, chemometric excitation-emission matrices,
/// neuroimaging volumes, and multi-way recommender arrays — and serves as the primary
/// input/output container for [`hosvd`], [`tucker_hooi`], [`cp_als`], [`tt_svd`], and
/// [`mttkrp`].
pub struct DenseTensor<F: Float> {
    handle: Handle,
    shape: Vec<usize>,
    numel: usize,
    _marker: PhantomData<F>,
}

impl<F: Float> DenseTensor<F> {
    /// Mode dimensions `[I_0, I_1, …, I_{N-1}]`.
    ///
    /// # Returns
    /// Slice of extents along each mode.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of modes (tensor order `N`).
    ///
    /// # Returns
    /// Number of dimensions `self.shape().len()`.
    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Total number of stored scalar elements `Π_{k=0}^{N-1} I_k`.
    ///
    /// # Returns
    /// Total element count.
    #[inline]
    pub fn numel(&self) -> usize {
        self.numel
    }

    /// Returns `true` if any dimension has extent zero (`numel() == 0`).
    ///
    /// # Returns
    /// `true` if the tensor contains zero elements, `false` otherwise.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.numel == 0
    }

    /// Column-major (Fortran-order) linear strides `[1, I_0, I_0 * I_1, …]`.
    ///
    /// # Returns
    /// Vector of per-mode strides with length `self.ndim()`.
    pub fn strides(&self) -> Vec<usize> {
        let mut s = Vec::with_capacity(self.shape.len());
        let mut acc = 1usize;
        for &d in &self.shape {
            s.push(acc);
            acc = acc.saturating_mul(d);
        }
        s
    }

    /// Construct a CubeCL [`BufferArg`] referencing this tensor's contiguous device buffer.
    ///
    /// # Returns
    /// An [`BufferArg`] covering `self.numel().max(1)` elements for GPU kernel launches.
    #[inline]
    pub fn as_array_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.numel.max(1)) }
    }

    /// Zero-copy view of this tensor's device buffer as a tightly-packed `nrows × ncols`
    /// column-major [`DenseMatrix`] (`ld == nrows`, `nrows * ncols == numel`).
    ///
    /// Useful for viewing a mode-`0` unfolding (`I_0 × Π_{m > 0} I_m`), a mode-`(N-1)`
    /// right matricization (`Π_{m < N-1} I_m × I_{N-1}`), or a Tensor-Train bond reshaping
    /// directly as a BLAS-3 matrix without copying device memory.
    ///
    /// # Parameters
    /// - `nrows`: Number of rows of the returned matrix view.
    /// - `ncols`: Number of columns of the returned matrix view.
    ///
    /// # Returns
    /// A [`DenseMatrix`] aliasing the same underlying GPU buffer.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `nrows * ncols != self.numel()`.
    pub fn as_dense_view(&self, nrows: usize, ncols: usize) -> Result<DenseMatrix<F>> {
        if nrows.saturating_mul(ncols) != self.numel {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseTensor::as_dense_view",
                expected: self.numel,
                actual: nrows.saturating_mul(ncols),
            });
        }
        Ok(DenseMatrix::from_handle_packed(
            self.handle.clone(),
            nrows,
            ncols,
        ))
    }

    /// Zero-copy reshape of this tensor into a new logical shape with identical element count.
    ///
    /// # Parameters
    /// - `new_shape`: Target mode extents `[J_0, …, J_{M-1}]` whose product must equal
    ///   `self.numel()`.
    ///
    /// # Returns
    /// A new [`DenseTensor`] sharing the same underlying GPU buffer with shape `new_shape`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `new_shape` is empty.
    /// - [`LibreSparseError::InvalidMatrix`] if the product of `new_shape` overflows `usize`.
    /// - [`LibreSparseError::DimensionMismatch`] if `Π J_k != self.numel()`.
    pub fn reshape_view(&self, new_shape: &[usize]) -> Result<Self> {
        let new_numel = checked_numel(new_shape)?;
        if new_numel != self.numel {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseTensor::reshape_view",
                expected: self.numel,
                actual: new_numel,
            });
        }
        Ok(Self {
            handle: self.handle.clone(),
            shape: new_shape.to_vec(),
            numel: self.numel,
            _marker: PhantomData,
        })
    }

    /// Zero-copy view of this tensor's underlying buffer as a flat 1D [`DeviceVec`].
    ///
    /// # Returns
    /// A [`DeviceVec`] of length `self.numel()` aliasing the tensor's GPU memory.
    pub fn as_vec_view(&self) -> DeviceVec<F> {
        DeviceVec::from_handle_len(self.handle.clone(), self.numel)
    }

    /// Wrap an existing tightly-packed [`DenseMatrix`] (`ld == nrows`) zero-copy as a tensor of
    /// shape `shape` (`prod(shape) == nrows * ncols`).
    pub(crate) fn from_packed_dense(mat: &DenseMatrix<F>, shape: Vec<usize>) -> Result<Self> {
        let numel = checked_numel(&shape)?;
        let mat_numel = mat.nrows().saturating_mul(mat.ncols());
        if numel != mat_numel {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseTensor::from_packed_dense",
                expected: numel,
                actual: mat_numel,
            });
        }
        debug_assert_eq!(mat.ld(), mat.nrows());
        Ok(Self {
            handle: mat.handle().clone(),
            shape,
            numel,
            _marker: PhantomData,
        })
    }
}

impl<F: Float + CubeElement> DenseTensor<F> {
    /// Allocate an uninitialized [`DenseTensor`] of the given `shape` on GPU.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `shape`: Mode extents `[I_0, …, I_{N-1}]` (must be non-empty).
    ///
    /// # Returns
    /// A newly allocated GPU-resident [`DenseTensor`] with uninitialized memory.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `shape` is empty.
    /// - [`LibreSparseError::InvalidMatrix`] if `Π I_k` overflows `usize`.
    pub fn uninit(client: &Client, shape: &[usize]) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "uninit")?;
        let numel = checked_numel(shape)?;
        let handle = client.empty(numel.max(1) * size_of::<F>());
        Ok(Self {
            handle,
            shape: shape.to_vec(),
            numel,
            _marker: PhantomData,
        })
    }

    /// Allocate a zero-filled [`DenseTensor`] of the given `shape` on GPU.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `shape`: Mode extents `[I_0, …, I_{N-1}]` (must be non-empty).
    ///
    /// # Returns
    /// A newly allocated GPU-resident [`DenseTensor`] initialized to all zeros.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `shape` is empty.
    /// - [`LibreSparseError::InvalidMatrix`] if `Π I_k` overflows `usize`.
    pub fn zeros(client: &Client, shape: &[usize]) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "zeros")?;
        let numel = checked_numel(shape)?;
        let v = DeviceVec::<F>::zeros(client, numel);
        Ok(Self {
            handle: v.handle().clone(),
            shape: shape.to_vec(),
            numel,
            _marker: PhantomData,
        })
    }

    /// Upload a column-major (Fortran-order) host slice into a GPU [`DenseTensor`].
    ///
    /// Mode `0` varies fastest in `data` and mode `N - 1` varies slowest.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `shape`: Mode extents `[I_0, …, I_{N-1}]`.
    /// - `data`: Host slice of length `Π I_k` in column-major order.
    ///
    /// # Returns
    /// A newly allocated GPU-resident [`DenseTensor`] containing `data`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `shape` is empty.
    /// - [`LibreSparseError::InvalidMatrix`] if `Π I_k` overflows `usize`.
    /// - [`LibreSparseError::DimensionMismatch`] if `data.len() != Π I_k`.
    pub fn from_slice(client: &Client, shape: &[usize], data: &[F]) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_slice")?;
        let numel = checked_numel(shape)?;
        if data.len() != numel {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseTensor::from_slice",
                expected: numel,
                actual: data.len(),
            });
        }
        let handle = if numel == 0 {
            client.empty(size_of::<F>())
        } else {
            client.create_from_slice(F::as_bytes(data))
        };
        Ok(Self {
            handle,
            shape: shape.to_vec(),
            numel,
            _marker: PhantomData,
        })
    }

    /// Upload a row-major (C / NumPy-order) host slice into a column-major GPU [`DenseTensor`].
    ///
    /// Permutes `data` on the host from row-major layout (last index fastest) to column-major
    /// layout (first index fastest) before uploading to device memory.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `shape`: Mode extents `[I_0, …, I_{N-1}]`.
    /// - `data`: Host slice of length `Π I_k` in row-major (C) order.
    ///
    /// # Returns
    /// A newly allocated column-major GPU-resident [`DenseTensor`].
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `shape` is empty.
    /// - [`LibreSparseError::InvalidMatrix`] if `Π I_k` overflows `usize`.
    /// - [`LibreSparseError::DimensionMismatch`] if `data.len() != Π I_k`.
    pub fn from_row_major_slice(client: &Client, shape: &[usize], data: &[F]) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_row_major_slice")?;
        let numel = checked_numel(shape)?;
        if data.len() != numel {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseTensor::from_row_major_slice",
                expected: numel,
                actual: data.len(),
            });
        }
        if numel == 0 || shape.len() <= 1 {
            return Self::from_slice(client, shape, data);
        }
        let ndim = shape.len();
        let mut col_strides = vec![1usize; ndim];
        for k in 1..ndim {
            col_strides[k] = col_strides[k - 1] * shape[k - 1];
        }
        let mut col_data = vec![F::new(0.0); numel];
        let mut coords = vec![0usize; ndim];
        for &val in data {
            let mut col_idx = 0usize;
            for d in 0..ndim {
                col_idx += coords[d] * col_strides[d];
            }
            col_data[col_idx] = val;
            // Increment multi-index in row-major order (last index fastest)
            for d in (0..ndim).rev() {
                coords[d] += 1;
                if coords[d] < shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Self::from_slice(client, shape, &col_data)
    }

    /// Wrap a [`DenseMatrix`] as a 2-way [`DenseTensor`] of shape `[nrows, ncols]`.
    ///
    /// Zero-copy when `mat.ld() == mat.nrows()`; otherwise performs a GPU device copy to
    /// produce a tightly-packed tensor buffer.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `mat`: Source 2D [`DenseMatrix`].
    ///
    /// # Returns
    /// A 2-way [`DenseTensor`] with shape `[mat.nrows(), mat.ncols()]`.
    pub fn from_dense(client: &Client, mat: &DenseMatrix<F>) -> Self {
        if mat.ld() == mat.nrows() {
            Self {
                handle: mat.handle().clone(),
                shape: vec![mat.nrows(), mat.ncols()],
                numel: mat.nrows().saturating_mul(mat.ncols()),
                _marker: PhantomData,
            }
        } else {
            let cloned = mat.clone_device(client);
            Self {
                handle: cloned.handle().clone(),
                shape: vec![cloned.nrows(), cloned.ncols()],
                numel: cloned.nrows().saturating_mul(cloned.ncols()),
                _marker: PhantomData,
            }
        }
    }

    /// Download the tensor to a column-major (Fortran-order) host `Vec<F>`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    ///
    /// # Returns
    /// A host vector of length `self.numel()` in column-major order.
    ///
    /// # Errors
    /// Propagates any device-to-host read error from [`DeviceVec::to_vec`].
    pub fn to_vec(&self, client: &Client) -> Result<Vec<F>> {
        crate::context::require_float_support::<F>(client, "to_vec")?;
        self.as_vec_view().to_vec(client)
    }

    /// Download the tensor to a row-major (C / NumPy-order) host `Vec<F>`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    ///
    /// # Returns
    /// A host vector of length `self.numel()` ordered with the last mode varying fastest.
    ///
    /// # Errors
    /// Propagates any device-to-host read error from [`Self::to_vec`].
    pub fn to_row_major_vec(&self, client: &Client) -> Result<Vec<F>> {
        crate::context::require_float_support::<F>(client, "to_row_major_vec")?;
        let col_data = self.to_vec(client)?;
        if self.numel == 0 || self.shape.len() <= 1 {
            return Ok(col_data);
        }
        let ndim = self.shape.len();
        let col_strides = self.strides();
        let mut row_data = Vec::with_capacity(self.numel);
        let mut coords = vec![0usize; ndim];
        for _ in 0..self.numel {
            let mut col_idx = 0usize;
            for d in 0..ndim {
                col_idx += coords[d] * col_strides[d];
            }
            row_data.push(col_data[col_idx]);
            for d in (0..ndim).rev() {
                coords[d] += 1;
                if coords[d] < self.shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Ok(row_data)
    }

    /// Allocate a fresh device copy of this tensor entirely on GPU.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    ///
    /// # Returns
    /// An independent GPU-resident [`DenseTensor`] with identical shape and contents.
    pub fn clone_device(&self, client: &Client) -> Self {
        let cloned_vec = self.as_vec_view().clone_device(client);
        Self {
            handle: cloned_vec.handle().clone(),
            shape: self.shape.clone(),
            numel: self.numel,
            _marker: PhantomData,
        }
    }

    /// Mode-`n` unfolding (matricization) on GPU following Kolda & Bader (2009).
    ///
    /// Arranges the mode-`mode` fibers of `X` as the columns of a tightly-packed column-major
    /// [`DenseMatrix`] `X_(mode)` of shape `I_mode × (numel / I_mode)`, where the remaining
    /// modes `(0, …, mode - 1, mode + 1, …, N - 1)` are ordered in column-major (Fortran)
    /// order. For `mode == 0`, the tensor memory is already laid out as `X_(0)` and executes
    /// as a direct device copy without permutation.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `mode`: 0-based mode index to unfold (`0 <= mode < self.ndim()`).
    ///
    /// # Returns
    /// Tightly-packed `shape[mode] × (numel / shape[mode])` [`DenseMatrix`] `X_(mode)`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `mode >= self.ndim()`.
    ///
    /// # References
    /// - Kolda, T. G., & Bader, B. W. (2009). *Tensor Decompositions and Applications*.
    ///   SIAM Review, 51(3), 455–500.
    pub fn unfold(&self, client: &Client, mode: usize) -> Result<DenseMatrix<F>> {
        crate::context::require_float_support::<F>(client, "unfold")?;
        if mode >= self.shape.len() {
            return Err(LibreSparseError::InvalidConfig(format!(
                "unfold mode ({mode}) out of range for {}-way tensor",
                self.shape.len()
            )));
        }
        let i_before: usize = self.shape[..mode].iter().product();
        let i_n = self.shape[mode];
        let i_after: usize = self.shape[mode + 1..].iter().product();
        let ncols = i_before * i_after;
        if mode == 0 {
            let cloned = self.clone_device(client);
            return Ok(DenseMatrix::from_handle_packed(cloned.handle, i_n, ncols));
        }
        let out = DenseMatrix::<F>::uninit(client, i_n, ncols);
        if self.numel > 0 {
            let (cc, cd) = launch_config_1d(self.numel);
            unsafe {
                tensor_unfold_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    self.as_array_arg(),
                    out.as_array_arg(),
                    i_before as u32,
                    i_n as u32,
                    i_after as u32,
                );
            }
        }
        Ok(out)
    }

    /// Inverse mode-`n` unfolding (refolding) on GPU.
    ///
    /// Exact inverse of [`DenseTensor::unfold`]: converts a column-major matrix `mat` of shape
    /// `shape[mode] × (Π shape / shape[mode])` back into an `N`-way column-major
    /// [`DenseTensor`] of shape `shape`. For `mode == 0` with tightly-packed `mat`
    /// (`ld == nrows`), executes as a direct device copy.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `mat`: Mode-`mode` matricized [`DenseMatrix`].
    /// - `mode`: 0-based mode index corresponding to the rows of `mat` (`0 <= mode < shape.len()`).
    /// - `shape`: Target `N`-way tensor dimensions `[I_0, …, I_{N-1}]`.
    ///
    /// # Returns
    /// Reconstructed GPU-resident [`DenseTensor`] of shape `shape`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `shape` is empty or `mode >= shape.len()`.
    /// - [`LibreSparseError::InvalidMatrix`] if `Π shape` overflows `usize`.
    /// - [`LibreSparseError::DimensionMismatch`] if `mat.nrows() != shape[mode]` or
    ///   `mat.ncols() != (Π shape) / shape[mode]`.
    pub fn fold(
        client: &Client,
        mat: &DenseMatrix<F>,
        mode: usize,
        shape: &[usize],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "fold")?;
        let numel = checked_numel(shape)?;
        if mode >= shape.len() {
            return Err(LibreSparseError::InvalidConfig(format!(
                "fold mode ({mode}) out of range for {}-way tensor",
                shape.len()
            )));
        }
        let i_before: usize = shape[..mode].iter().product();
        let i_n = shape[mode];
        let i_after: usize = shape[mode + 1..].iter().product();
        let expected_cols = i_before * i_after;
        if mat.nrows() != i_n || mat.ncols() != expected_cols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseTensor::fold",
                expected: i_n * expected_cols,
                actual: mat.nrows() * mat.ncols(),
            });
        }
        if mode == 0 && mat.ld() == mat.nrows() {
            let cloned = mat.clone_device(client);
            return Ok(Self {
                handle: cloned.handle().clone(),
                shape: shape.to_vec(),
                numel,
                _marker: PhantomData,
            });
        }
        let out = Self::uninit(client, shape)?;
        if numel > 0 {
            let (cc, cd) = launch_config_1d(numel);
            unsafe {
                tensor_fold_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    mat.as_array_arg(),
                    out.as_array_arg(),
                    i_before as u32,
                    i_n as u32,
                    i_after as u32,
                    mat.ld() as u32,
                );
            }
        }
        Ok(out)
    }
}

impl<F: Float + CubeElement + num_traits::Float> DenseTensor<F> {
    /// Compute the Frobenius norm `‖X‖_F = (Σ X(i_0, …, i_{N-1})²)^(1/2)` entirely on GPU.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    ///
    /// # Returns
    /// Frobenius norm as `f64` (`0.0` for empty tensors).
    ///
    /// # Errors
    /// Propagates any GPU BLAS-1 [`nrm2`] error.
    pub fn frobenius_norm(&self, client: &Client) -> Result<f64> {
        crate::context::require_float_support::<F>(client, "frobenius_norm")?;
        if self.numel == 0 {
            return Ok(0.0);
        }
        let v = self.as_vec_view();
        let nrm = nrm2(client, &v)?;
        Ok(num_traits::ToPrimitive::to_f64(&nrm).unwrap_or(0.0))
    }

    /// Compute the relative Frobenius error `‖X - Y‖_F / ‖X‖_F` on GPU.
    ///
    /// When `‖X‖_F == 0`, returns the absolute error `‖X - Y‖_F`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `other`: Tensor `Y` to compare against `self` (`X`); must have identical shape.
    ///
    /// # Returns
    /// Relative Frobenius difference as `f64`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `self.shape() != other.shape()`.
    /// - Propagates any GPU BLAS-1 (`axpy`, `nrm2`) error.
    pub fn relative_error(&self, client: &Client, other: &Self) -> Result<f64> {
        crate::context::require_float_support::<F>(client, "relative_error")?;
        if self.shape != other.shape {
            return Err(LibreSparseError::InvalidConfig(format!(
                "DenseTensor::relative_error shape mismatch: {:?} vs {:?}",
                self.shape, other.shape
            )));
        }
        let ref_norm = self.frobenius_norm(client)?;
        let mut diff = self.as_vec_view().clone_device(client);
        let other_v = other.as_vec_view();
        axpy(client, F::new(-1.0), &other_v, &mut diff)?;
        let err_norm = num_traits::ToPrimitive::to_f64(&nrm2(client, &diff)?).unwrap_or(0.0);
        if ref_norm == 0.0 {
            Ok(err_norm)
        } else {
            Ok(err_norm / ref_norm)
        }
    }

    /// Mode-`n` tensor-matrix product (TTM) `Y = X ×_mode op(M)` on GPU.
    ///
    /// Multiplies every mode-`mode` fiber of `X` by `op(M)`:
    /// - If `trans == Transpose::NoTrans`: `mat` has shape `J × I_mode`, replacing
    ///   `shape[mode]` with `J`.
    /// - If `trans == Transpose::Trans`: `mat` has shape `I_mode × J`, contracting with
    ///   `Mᵀ` (`J × I_mode`), replacing `shape[mode]` with `J`.
    ///
    /// Boundary modes (`mode == 0` and `mode == ndim - 1`) execute as a single zero-copy
    /// BLAS-3 [`gemm`] without unfolding or refolding; interior modes unfold, multiply via
    /// [`gemm`], and refold on GPU.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `mode`: 0-based mode index along which to contract (`0 <= mode < self.ndim()`).
    /// - `mat`: Factor [`DenseMatrix`] `M`.
    /// - `trans`: Whether to contract with `M` ([`Transpose::NoTrans`]) or `Mᵀ`
    ///   ([`Transpose::Trans`]).
    ///
    /// # Returns
    /// Contracted [`DenseTensor`] `Y` with `shape[mode]` replaced by `J`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `mode >= self.ndim()`.
    /// - [`LibreSparseError::DimensionMismatch`] if the contracting dimension of `op(mat)`
    ///   does not equal `self.shape()[mode]`.
    /// - Propagates any GPU BLAS-3 [`gemm`] error.
    ///
    /// # References
    /// - Kolda, T. G., & Bader, B. W. (2009). *Tensor Decompositions and Applications*.
    ///   SIAM Review, 51(3), 455–500.
    pub fn ttm(
        &self,
        client: &Client,
        mode: usize,
        mat: &DenseMatrix<F>,
        trans: Transpose,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "ttm")?;
        let ndim = self.shape.len();
        if mode >= ndim {
            return Err(LibreSparseError::InvalidConfig(format!(
                "ttm mode ({mode}) out of range for {ndim}-way tensor"
            )));
        }
        let i_n = self.shape[mode];
        let (j_out, mat_contract) = match trans {
            Transpose::NoTrans => (mat.nrows(), mat.ncols()),
            Transpose::Trans => (mat.ncols(), mat.nrows()),
        };
        if mat_contract != i_n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseTensor::ttm",
                expected: i_n,
                actual: mat_contract,
            });
        }
        let mut out_shape = self.shape.clone();
        out_shape[mode] = j_out;
        let out_numel = checked_numel(&out_shape)?;
        if out_numel == 0 {
            return Self::zeros(client, &out_shape);
        }

        // Fast path 1: mode == 0 => Y_(0) = op(M) * X_(0), zero-copy column-major!
        if mode == 0 {
            let i_after = self.numel / i_n;
            let x_view = self.as_dense_view(i_n, i_after)?;
            let mut y_mat = DenseMatrix::<F>::zeros(client, j_out, i_after);
            gemm(
                client,
                trans,
                Transpose::NoTrans,
                F::new(1.0),
                mat,
                &x_view,
                F::new(0.0),
                &mut y_mat,
            )?;
            return Self::from_packed_dense(&y_mat, out_shape);
        }

        // Fast path 2: mode == ndim - 1 => Y_mat = X_mat * op(M)^T, zero-copy column-major!
        if mode == ndim - 1 {
            let i_before = self.numel / i_n;
            let x_view = self.as_dense_view(i_before, i_n)?;
            let rhs_trans = match trans {
                Transpose::NoTrans => Transpose::Trans,
                Transpose::Trans => Transpose::NoTrans,
            };
            let mut y_mat = DenseMatrix::<F>::zeros(client, i_before, j_out);
            gemm(
                client,
                Transpose::NoTrans,
                rhs_trans,
                F::new(1.0),
                &x_view,
                mat,
                F::new(0.0),
                &mut y_mat,
            )?;
            return Self::from_packed_dense(&y_mat, out_shape);
        }

        // General interior mode: unfold -> BLAS-3 GEMM -> fold
        let x_unf = self.unfold(client, mode)?;
        let mut y_unf = DenseMatrix::<F>::zeros(client, j_out, x_unf.ncols());
        gemm(
            client,
            trans,
            Transpose::NoTrans,
            F::new(1.0),
            mat,
            &x_unf,
            F::new(0.0),
            &mut y_unf,
        )?;
        Self::fold(client, &y_unf, mode, &out_shape)
    }

    /// Multi-mode tensor-matrix chain contraction (TTMc):
    /// `Y = X ×_{m ≠ skip_mode} op(U_m)`.
    ///
    /// Contracts all modes (except `skip_mode`, when `Some`) in greedy order of largest
    /// relative dimension reduction (`out_dim / in_dim` ascending) so intermediate tensors
    /// shrink as early as possible, minimizing memory traffic and FLOPs. This is the core
    /// operation for Tucker reconstruction (`skip_mode = None`, `Transpose::NoTrans`) and
    /// HOOI subproblem projections (`skip_mode = Some(n)`, `Transpose::Trans`).
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    /// - `factors`: Slice of `self.ndim()` factor matrices `[U_0, …, U_{N-1}]`.
    /// - `skip_mode`: Optional 0-based mode index to leave uncontracted (the corresponding
    ///   entry in `factors` is ignored).
    /// - `trans`: Whether to contract with `U_m` ([`Transpose::NoTrans`]) or `U_mᵀ`
    ///   ([`Transpose::Trans`]).
    ///
    /// # Returns
    /// Contracted GPU-resident [`DenseTensor`] `Y`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `factors.len() != self.ndim()` or any
    ///   contracted factor matrix has incompatible dimensions.
    /// - Propagates any error from [`DenseTensor::ttm`].
    pub fn ttm_chain(
        &self,
        client: &Client,
        factors: &[DenseMatrix<F>],
        skip_mode: Option<usize>,
        trans: Transpose,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "ttm_chain")?;
        let ndim = self.shape.len();
        if factors.len() != ndim {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DenseTensor::ttm_chain factors count",
                expected: ndim,
                actual: factors.len(),
            });
        }
        let mut modes: Vec<usize> = (0..ndim).filter(|&m| Some(m) != skip_mode).collect();
        // Sort by largest relative shrinkage (out_dim / in_dim ascending), breaking ties in favor
        // of boundary modes (0 and ndim-1) which are zero-copy GEMMs.
        modes.sort_by(|&a, &b| {
            let out_a = match trans {
                Transpose::NoTrans => factors[a].nrows(),
                Transpose::Trans => factors[a].ncols(),
            };
            let out_b = match trans {
                Transpose::NoTrans => factors[b].nrows(),
                Transpose::Trans => factors[b].ncols(),
            };
            let ra = (out_a as f64) / (self.shape[a].max(1) as f64);
            let rb = (out_b as f64) / (self.shape[b].max(1) as f64);
            ra.total_cmp(&rb)
        });
        if modes.is_empty() {
            return Ok(self.clone_device(client));
        }
        let mut cur = self.ttm(client, modes[0], &factors[modes[0]], trans)?;
        for &m in &modes[1..] {
            cur = cur.ttm(client, m, &factors[m], trans)?;
        }
        Ok(cur)
    }
}

// ============================================================================
// Internal GPU Helpers (Slicing, Left-Singular Vectors, Small-Matrix Solvers)
// ============================================================================

fn slice_prefix_cols<F: Float + CubeElement>(
    client: &Client,
    src: &DenseMatrix<F>,
    k: usize,
) -> DenseMatrix<F> {
    let m = src.nrows();
    let dst = DenseMatrix::<F>::uninit(client, m, k);
    let total = m * k;
    if total > 0 {
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            copy_prefix_cols_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                src.as_array_arg(),
                dst.as_array_arg(),
                m as u32,
                k as u32,
                src.ld() as u32,
            );
        }
    }
    dst
}

fn scale_top_rows<F: Float + CubeElement>(
    client: &Client,
    src: &DenseMatrix<F>,
    scales: &DeviceVec<F>,
    k: usize,
) -> DenseMatrix<F> {
    let ncols = src.ncols();
    let dst = DenseMatrix::<F>::uninit(client, k, ncols);
    let total = k * ncols;
    if total > 0 {
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            scale_rows_slice_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                src.as_array_arg(),
                scales.as_array_arg(),
                dst.as_array_arg(),
                k as u32,
                ncols as u32,
                src.ld() as u32,
            );
        }
    }
    dst
}

fn scale_cols<F: Float + CubeElement>(
    client: &Client,
    src: &DenseMatrix<F>,
    scales: &DeviceVec<F>,
) -> DenseMatrix<F> {
    let m = src.nrows();
    let k = src.ncols();
    let dst = DenseMatrix::<F>::uninit(client, m, k);
    let total = m * k;
    if total > 0 {
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            scale_cols_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                src.as_array_arg(),
                scales.as_array_arg(),
                dst.as_array_arg(),
                m as u32,
                k as u32,
                src.ld() as u32,
            );
        }
    }
    dst
}

fn extract_upper_rect_r<F: Float + CubeElement>(
    client: &Client,
    qr: &DenseMatrix<F>,
) -> DenseMatrix<F> {
    let m = qr.nrows();
    let n = qr.ncols();
    let k = m.min(n);
    let r_mat = DenseMatrix::<F>::uninit(client, k, n);
    let total = k * n;
    if total > 0 {
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            extract_upper_rect_r_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                qr.as_array_arg(),
                r_mat.as_array_arg(),
                k as u32,
                n as u32,
                qr.ld() as u32,
            );
        }
    }
    r_mat
}

/// Compute exact top-`k` left singular vectors `U` (`m x k`) of `a` (`m x n`) without
/// forming the right singular vectors `Vt` when `a` is wide (`n > 1.5 * m`), avoiding `ormqr`
/// back-transformation on the wide dimension.
fn left_singular_vectors<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    rank: usize,
    use_rsvd: bool,
    oversampling: usize,
    power_iters: usize,
    seed: u64,
) -> Result<(DenseMatrix<F>, Vec<f64>)> {
    let m = a.nrows();
    let n = a.ncols();
    let min_dim = m.min(n);
    let k = rank.min(min_dim);

    if use_rsvd && k + oversampling < min_dim {
        let cfg = RsvdConfig {
            rank: k,
            oversampling,
            power_iters,
            seed,
        };
        let res = rsvd_dense(client, a, &cfg)?;
        let sv: Vec<f64> = res
            .singular_values
            .to_vec(client)?
            .into_iter()
            .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
            .collect();
        return Ok((res.u, sv));
    }

    // Wide matrix fast path (n > 1.5 * m): A^T = Q R => A = R^T Q^T, so SVD(R^T) has identical
    // left singular vectors U and singular values s without running ormqr on the wide dimension!
    if n * 2 > m * 3 && m > 0 {
        let mut at = dense_transpose_gpu(client, a); // n x m (tall)
        let _tau = geqrf(client, &mut at)?;
        let r_mat = extract_upper_rect_r(client, &at); // m x m
        let rt = dense_transpose_gpu(client, &r_mat); // m x m
        let svd = gesvd(client, SvdJob::Thin, &rt)?;
        let u_full = svd.u.expect("SvdJob::Thin produces U");
        let u = if k < u_full.ncols() {
            slice_prefix_cols(client, &u_full, k)
        } else {
            u_full
        };
        let sv: Vec<f64> = svd
            .singular_values
            .to_vec(client)?
            .into_iter()
            .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
            .collect();
        return Ok((u, sv));
    }

    let svd = gesvd(client, SvdJob::Thin, a)?;
    let u_full = svd.u.expect("SvdJob::Thin produces U");
    let u = if k < u_full.ncols() {
        slice_prefix_cols(client, &u_full, k)
    } else {
        u_full
    };
    let sv: Vec<f64> = svd
        .singular_values
        .to_vec(client)?
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .collect();
    Ok((u, sv))
}

/// Choose truncation rank `r` (`1 <= r <= max_r`) such that
/// `Σ_{i >= r} σ_i² <= δ²`.
fn choose_truncation_rank(sv: &[f64], delta: f64, max_rank: usize) -> usize {
    let cap = max_rank.min(sv.len()).max(1);
    if sv.is_empty() || delta <= 0.0 {
        return cap;
    }
    let delta_sq = delta * delta;
    let mut tail_sq = 0.0f64;
    let mut r = sv.len();
    while r > 1 {
        let s = sv[r - 1];
        if tail_sq + s * s <= delta_sq {
            tail_sq += s * s;
            r -= 1;
        } else {
            break;
        }
    }
    r.clamp(1, cap)
}

/// Invert a small symmetric positive-(semi)definite `r x r` host matrix `v` (column-major `f64`)
/// with adaptive ridge / SVD pseudoinverse fallback so CP-ALS normal equations never fail.
fn invert_small_spd_host(v: &[f64], r: usize, reg: f64) -> Vec<f64> {
    // First attempt Cholesky factorization of V + reg * I
    let mut a = v.to_vec();
    let max_diag = (0..r).map(|i| a[i + i * r].abs()).fold(0.0f64, f64::max);
    let eff_reg = reg.max(1e-15 * max_diag.max(1.0));
    for i in 0..r {
        a[i + i * r] += eff_reg;
    }

    if let Some(l) = cpu_cholesky_lower(&a, r) {
        // Solve L * Y = I_r, then L^T * X = Y
        let mut inv = vec![0.0f64; r * r];
        for col in 0..r {
            // Forward substitution L y = e_col
            for i in col..r {
                let mut sum = if i == col { 1.0 } else { 0.0 };
                for k in col..i {
                    sum -= l[i + k * r] * inv[k + col * r];
                }
                inv[i + col * r] = sum / l[i + i * r];
            }
            // Backward substitution L^T x = y
            for i in (0..r).rev() {
                let mut sum = inv[i + col * r];
                for k in (i + 1)..r {
                    sum -= l[k + i * r] * inv[k + col * r];
                }
                inv[i + col * r] = sum / l[i + i * r];
            }
        }
        return inv;
    }

    // Fallback: SVD pseudoinverse of symmetrized V + eff_reg * I
    let (s, u, vt) = cpu_small_svd(r, &a);
    let s_max = s.first().copied().unwrap_or(0.0);
    let cutoff = (1e-12 * s_max).max(1e-30);
    let mut inv = vec![0.0f64; r * r];
    for j in 0..r {
        for i in 0..r {
            let mut acc = 0.0;
            for k in 0..r {
                if s[k] > cutoff {
                    // V^+ = V * S^{-1} * U^T, where V[i, k] = vt[k + i * r]
                    acc += vt[k + i * r] * (1.0 / s[k]) * u[j + k * r];
                }
            }
            inv[i + j * r] = acc;
        }
    }
    inv
}

fn cpu_cholesky_lower(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; n * n];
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
        let inv_ljj = 1.0 / ljj;
        for i in (j + 1)..n {
            let mut s = 0.0f64;
            for k in 0..j {
                s += l[i + k * n] * l[j + k * n];
            }
            l[i + j * n] = (a[i + j * n] - s) * inv_ljj;
        }
    }
    Some(l)
}

// ============================================================================
// Tucker Decomposition: ST-HOSVD & HOOI
// ============================================================================

/// Configuration for Tucker tensor decompositions ([`hosvd_with_config`], [`tucker_hooi`]).
///
/// Controls target multilinear ranks `[R_0, …, R_{N-1}]` (or adaptive Frobenius error
/// truncation via `rel_tol`), HOOI alternating iteration limits and stopping tolerance, and
/// whether mode factor extraction uses exact GPU SVD ([`gesvd`]) or randomized SVD
/// ([`rsvd_dense`]).
///
/// Commonly used for multilinear subspace compression of 3D/4D scientific simulation fields,
/// hyperspectral imaging, video tensors, and denoising via multilinear projection.
#[derive(Debug, Clone)]
pub struct TuckerConfig {
    /// Target multilinear ranks `[R_0, R_1, …, R_{N-1}]`.
    ///
    /// If empty (or any entry is `0` while `rel_tol` is `Some`), ST-HOSVD selects each mode
    /// rank adaptively to meet `rel_tol`. Non-zero entries act as upper bounds when `rel_tol`
    /// is also set.
    pub ranks: Vec<usize>,
    /// Optional relative Frobenius truncation tolerance `ε` for adaptive rank selection
    /// in ST-HOSVD (`None` uses fixed `ranks`). Each mode truncates tail singular energy
    /// `Σ_{i >= R_m} σ_i² <= (ε · ‖X‖_F)² / N`.
    pub rel_tol: Option<f64>,
    /// Maximum alternating sweeps for [`tucker_hooi`] (default: `50`).
    pub max_iters: usize,
    /// Relative core-norm convergence tolerance `|‖G_k‖_F - ‖G_{k-1}‖_F| / ‖X‖_F <= tol`
    /// for [`tucker_hooi`] (default: `1e-6`).
    pub tol: f64,
    /// Use GPU randomized SVD ([`rsvd_dense`]) instead of exact [`gesvd`] when
    /// `rank + oversampling < min(m, n)` (default: `false`).
    pub use_rsvd: bool,
    /// Randomized SVD oversampling columns `p` when `use_rsvd == true` (default: `8`).
    pub oversampling: usize,
    /// Randomized SVD power iterations `q` when `use_rsvd == true` (default: `1`).
    pub power_iters: usize,
    /// Deterministic PRNG seed for randomized SVD (default: `0x5EED_70C8_0000_0001`).
    pub seed: u64,
}

impl TuckerConfig {
    /// Create a fixed-rank Tucker configuration with exact GPU SVD.
    ///
    /// Defaults: `rel_tol = None`, `max_iters = 50`, `tol = 1e-6`, `use_rsvd = false`,
    /// `oversampling = 8`, `power_iters = 1`.
    ///
    /// # Parameters
    /// - `ranks`: Target multilinear ranks `[R_0, …, R_{N-1}]` (`1 <= R_m <= I_m`).
    ///
    /// # Returns
    /// A new [`TuckerConfig`].
    pub fn new(ranks: Vec<usize>) -> Self {
        Self {
            ranks,
            rel_tol: None,
            max_iters: 50,
            tol: 1e-6,
            use_rsvd: false,
            oversampling: 8,
            power_iters: 1,
            seed: 0x5EED_70C8_0000_0001,
        }
    }

    /// Create an adaptive tolerance-driven ST-HOSVD configuration.
    ///
    /// Leaves `ranks` empty so every mode rank is chosen automatically to satisfy
    /// `‖X - X̂‖_F <= rel_tol * ‖X‖_F`.
    ///
    /// # Parameters
    /// - `rel_tol`: Target relative Frobenius error tolerance `ε >= 0`.
    ///
    /// # Returns
    /// A new [`TuckerConfig`].
    pub fn with_rel_tol(rel_tol: f64) -> Self {
        Self {
            ranks: Vec::new(),
            rel_tol: Some(rel_tol),
            max_iters: 50,
            tol: 1e-6,
            use_rsvd: false,
            oversampling: 8,
            power_iters: 1,
            seed: 0x5EED_70C8_0000_0001,
        }
    }

    /// Set maximum alternating sweeps for [`tucker_hooi`].
    ///
    /// # Parameters
    /// - `max_iters`: Maximum HOOI iterations (`0` returns the ST-HOSVD initialization directly).
    ///
    /// # Returns
    /// Updated [`TuckerConfig`].
    pub fn with_max_iters(mut self, max_iters: usize) -> Self {
        self.max_iters = max_iters;
        self
    }

    /// Set relative core-norm convergence tolerance for [`tucker_hooi`].
    ///
    /// # Parameters
    /// - `tol`: Stopping threshold on `|‖G_k‖_F - ‖G_{k-1}‖_F| / ‖X‖_F`.
    ///
    /// # Returns
    /// Updated [`TuckerConfig`].
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Enable or disable GPU randomized SVD ([`rsvd_dense`]) for mode factor extraction.
    ///
    /// # Parameters
    /// - `use_rsvd`: If `true`, uses randomized SVD whenever `rank + oversampling < min(m, n)`
    ///   (and `rel_tol` is `None` in ST-HOSVD).
    ///
    /// # Returns
    /// Updated [`TuckerConfig`].
    pub fn with_rsvd(mut self, use_rsvd: bool) -> Self {
        self.use_rsvd = use_rsvd;
        self
    }

    /// Set deterministic PRNG seed for randomized SVD mode sketches.
    ///
    /// # Parameters
    /// - `seed`: 64-bit PRNG seed.
    ///
    /// # Returns
    /// Updated [`TuckerConfig`].
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// GPU-resident Tucker decomposition `X ≈ G ×₀ U₀ ×₁ U₁ … ×_{N-1} U_{N-1}`.
///
/// Represents an `N`-way tensor as a smaller dense core tensor `G` of shape
/// `[R_0, …, R_{N-1}]` multiplied along each mode `n` by a column-orthonormal factor matrix
/// `U_n ∈ ℝ^(I_n × R_n)` (`U_nᵀ U_n = I_{R_n}`).
///
/// Commonly used for multilinear PCA / subspace compression of scientific simulation fields,
/// hyperspectral/medical imaging, denoising, and dimensionality reduction where mode
/// subspaces interact through a dense coupling core `G`.
pub struct TuckerDecomposition<F: Float> {
    /// Compressed core tensor `G` of shape `[R_0, …, R_{N-1}]` on GPU.
    pub core: DenseTensor<F>,
    /// Column-orthonormal factor matrices `U_n ∈ ℝ^(I_n × R_n)` (`U_nᵀ U_n = I_{R_n}`) on GPU.
    pub factors: Vec<DenseMatrix<F>>,
    /// Number of HOOI alternating sweeps executed (`0` for direct ST-HOSVD).
    pub iterations: usize,
    /// `true` if HOOI met its convergence tolerance (always `true` for ST-HOSVD).
    pub converged: bool,
    /// Relative Frobenius approximation error `‖X - X̂‖_F / ‖X‖_F` computed via the
    /// orthogonality identity `‖X - X̂‖_F² = ‖X‖_F² - ‖G‖_F²`.
    pub rel_error: f64,
}

impl<F: Float> TuckerDecomposition<F> {
    /// Original tensor shape `[I_0, …, I_{N-1}]`.
    ///
    /// # Returns
    /// Vector of original mode extents inferred from the row counts of `factors`.
    pub fn shape(&self) -> Vec<usize> {
        self.factors.iter().map(DenseMatrix::nrows).collect()
    }

    /// Multilinear core ranks `[R_0, …, R_{N-1}]`.
    ///
    /// # Returns
    /// Slice of core tensor dimensions.
    pub fn ranks(&self) -> &[usize] {
        self.core.shape()
    }

    /// Storage compression ratio `(Π_n I_n) / (Π_n R_n + Σ_n I_n R_n)`.
    ///
    /// # Returns
    /// Ratio of uncompressed element count to total elements stored in `core` and `factors`.
    pub fn compression_ratio(&self) -> f64 {
        let orig: usize = self.factors.iter().map(DenseMatrix::nrows).product();
        let stored: usize = self.core.numel()
            + self
                .factors
                .iter()
                .map(|u| u.nrows() * u.ncols())
                .sum::<usize>();
        if stored == 0 {
            1.0
        } else {
            (orig as f64) / (stored as f64)
        }
    }
}

impl<F: Float + CubeElement + num_traits::Float> TuckerDecomposition<F> {
    /// Reconstruct the full dense tensor `X̂ = G ×₀ U₀ ×₁ … ×_{N-1} U_{N-1}` on GPU.
    ///
    /// Delegates to [`DenseTensor::ttm_chain`] so contractions proceed in optimal order.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    ///
    /// # Returns
    /// Reconstructed GPU-resident [`DenseTensor`] of shape `self.shape()`.
    ///
    /// # Errors
    /// Propagates any error from [`DenseTensor::ttm_chain`].
    pub fn reconstruct(&self, client: &Client) -> Result<DenseTensor<F>> {
        crate::context::require_float_support::<F>(client, "reconstruct")?;
        self.core
            .ttm_chain(client, &self.factors, None, Transpose::NoTrans)
    }
}

/// Sequentially Truncated Higher-Order SVD (ST-HOSVD) with fixed multilinear ranks `ranks`.
///
/// Convenience wrapper around [`hosvd_with_config`] using [`TuckerConfig::new`] (exact GPU
/// thin SVD on each mode unfolding). Computes a quasi-optimal Tucker approximation
/// `X ≈ G ×₀ U₀ ×₁ … ×_{N-1} U_{N-1}` satisfying `‖X - X̂‖_F <= √N · ‖X - X_best‖_F`.
///
/// # Parameters
/// - `client`: Active CubeCL GPU compute client.
/// - `tensor`: Input `N`-way GPU-resident [`DenseTensor`].
/// - `ranks`: Target multilinear ranks `[R_0, …, R_{N-1}]` (`1 <= R_m <= I_m`).
///
/// # Returns
/// A [`TuckerDecomposition`] with `iterations = 0`, `converged = true`, and exact `rel_error`.
///
/// # Errors
/// - [`LibreSparseError::EmptyInput`] if `tensor` is empty.
/// - [`LibreSparseError::DimensionMismatch`] if `ranks.len() != tensor.ndim()`.
/// - [`LibreSparseError::InvalidConfig`] if any rank is `0` or exceeds `tensor.shape()[m]`.
/// - Propagates any GPU SVD or unfolding/folding error.
///
/// # References
/// - De Lathauwer, L., De Moor, B., & Vandewalle, J. (2000a).
///   *A Multilinear Singular Value Decomposition*. SIAM J. Matrix Anal. Appl., 21(4), 1253–1278.
/// - Vannieuwenhoven, N., Vandebril, R., & Meerbergen, K. (2012).
///   *A New Truncation Strategy for the Higher-Order Singular Value Decomposition*.
///   SIAM J. Sci. Comput., 34(2), A1027–A1052.
/// - Kolda, T. G., & Bader, B. W. (2009). *Tensor Decompositions and Applications*.
///   SIAM Review, 51(3), 455–500.
pub fn hosvd<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    tensor: &DenseTensor<F>,
    ranks: &[usize],
) -> Result<TuckerDecomposition<F>> {
    crate::context::require_float_support::<F>(client, "hosvd")?;
    hosvd_with_config(client, tensor, &TuckerConfig::new(ranks.to_vec()))
}

/// Sequentially Truncated Higher-Order SVD (ST-HOSVD) with full [`TuckerConfig`] control.
///
/// Iterates over modes `m = 0, …, N - 1`, unfolding the current partially contracted core
/// along mode `m`, computing its thin SVD `G_(m) = U_m Σ_m V_mᵀ` (via GPU [`gesvd`] or
/// [`rsvd_dense`]), retaining the leading `R_m` columns of `U_m`, and folding
/// `Σ_m[0..R_m] V_mᵀ[0..R_m, :]` directly as the shrunk core for the next mode. Because each
/// mode shrinks the active core immediately, subsequent mode SVDs operate on progressively
/// smaller matrices.
///
/// Supports fixed multilinear ranks (`config.ranks`), adaptive relative Frobenius truncation
/// (`config.rel_tol` using per-mode energy budget `δ = rel_tol * ‖X‖_F / √N`), and optional
/// GPU randomized SVD (`config.use_rsvd`).
///
/// # Parameters
/// - `client`: Active CubeCL GPU compute client.
/// - `tensor`: Input `N`-way GPU-resident [`DenseTensor`].
/// - `config`: [`TuckerConfig`] controlling target ranks, adaptive tolerance, and SVD method.
///
/// # Returns
/// A [`TuckerDecomposition`] containing the compressed `core`, orthonormal `factors`, and
/// exact `rel_error`.
///
/// # Errors
/// - [`LibreSparseError::EmptyInput`] if `tensor` is empty.
/// - [`LibreSparseError::DimensionMismatch`] if `config.ranks` is non-empty and
///   `config.ranks.len() != tensor.ndim()`.
/// - [`LibreSparseError::InvalidConfig`] if a rank entry is `0` when `rel_tol` is `None`, or
///   exceeds the corresponding tensor mode extent.
/// - Propagates any GPU SVD (`gesvd`/`rsvd_dense`), unfolding, or folding error.
///
/// # References
/// - De Lathauwer, L., De Moor, B., & Vandewalle, J. (2000a).
///   *A Multilinear Singular Value Decomposition*. SIAM J. Matrix Anal. Appl., 21(4), 1253–1278.
/// - Vannieuwenhoven, N., Vandebril, R., & Meerbergen, K. (2012).
///   *A New Truncation Strategy for the Higher-Order Singular Value Decomposition*.
///   SIAM J. Sci. Comput., 34(2), A1027–A1052.
/// - Kolda, T. G., & Bader, B. W. (2009). *Tensor Decompositions and Applications*.
///   SIAM Review, 51(3), 455–500.
pub fn hosvd_with_config<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    tensor: &DenseTensor<F>,
    config: &TuckerConfig,
) -> Result<TuckerDecomposition<F>> {
    crate::context::require_float_support::<F>(client, "hosvd_with_config")?;
    let ndim = tensor.ndim();
    if ndim == 0 || tensor.is_empty() {
        return Err(LibreSparseError::EmptyInput("hosvd"));
    }
    if !config.ranks.is_empty() && config.ranks.len() != ndim {
        return Err(LibreSparseError::DimensionMismatch {
            context: "TuckerConfig::ranks length",
            expected: ndim,
            actual: config.ranks.len(),
        });
    }
    for (m, &r) in config.ranks.iter().enumerate() {
        if r == 0 && config.rel_tol.is_none() {
            return Err(LibreSparseError::InvalidConfig(format!(
                "TuckerConfig::ranks[{m}] must be >= 1 when rel_tol is None"
            )));
        }
        if r > tensor.shape()[m] {
            return Err(LibreSparseError::InvalidConfig(format!(
                "TuckerConfig::ranks[{m}] ({r}) exceeds tensor dimension {}",
                tensor.shape()[m]
            )));
        }
    }

    let x_norm = tensor.frobenius_norm(client)?;
    let delta_mode = config
        .rel_tol
        .map(|eps| eps.max(0.0) * x_norm / (ndim as f64).sqrt())
        .unwrap_or(0.0);

    let mut cur = tensor.clone_device(client);
    let mut cur_shape = tensor.shape().to_vec();
    let mut factors: Vec<DenseMatrix<F>> = Vec::with_capacity(ndim);

    for mode in 0..ndim {
        let unf = cur.unfold(client, mode)?;
        let m = unf.nrows();
        let n = unf.ncols();
        let min_dim = m.min(n);
        let requested_r = config.ranks.get(mode).copied().unwrap_or(0);
        let max_r = if requested_r == 0 {
            min_dim
        } else {
            requested_r.min(min_dim)
        };

        let use_rsvd = config.use_rsvd
            && config.rel_tol.is_none()
            && requested_r > 0
            && max_r + config.oversampling < min_dim;

        let (u_mode, core_unf, r_selected) = if use_rsvd {
            let rcfg = RsvdConfig {
                rank: max_r,
                oversampling: config.oversampling,
                power_iters: config.power_iters,
                seed: config
                    .seed
                    .wrapping_add((mode as u64).wrapping_mul(0x9E37_79B9)),
            };
            let res = rsvd_dense(client, &unf, &rcfg)?;
            let g_unf = scale_top_rows(client, &res.vt, &res.singular_values, max_r);
            (res.u, g_unf, max_r)
        } else {
            let svd = gesvd(client, SvdJob::Thin, &unf)?;
            let u_full = svd.u.expect("SvdJob::Thin produces U");
            let vt_full = svd.vt.expect("SvdJob::Thin produces Vt");
            let sv_host: Vec<f64> = svd
                .singular_values
                .to_vec(client)?
                .into_iter()
                .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
                .collect();
            let r_sel = if config.rel_tol.is_some() {
                choose_truncation_rank(&sv_host, delta_mode, max_r)
            } else {
                max_r
            };
            let u_k = if r_sel < u_full.ncols() {
                slice_prefix_cols(client, &u_full, r_sel)
            } else {
                u_full
            };
            // G_next unfolded along `mode` is directly diag(s[0..r_sel]) * Vt[0..r_sel, :]!
            let g_unf = scale_top_rows(client, &vt_full, &svd.singular_values, r_sel);
            (u_k, g_unf, r_sel)
        };

        cur_shape[mode] = r_selected;
        cur = DenseTensor::fold(client, &core_unf, mode, &cur_shape)?;
        factors.push(u_mode);
    }

    let g_norm = cur.frobenius_norm(client)?;
    let rel_error = if x_norm > 0.0 {
        (x_norm * x_norm - g_norm * g_norm).max(0.0).sqrt() / x_norm
    } else {
        0.0
    };

    Ok(TuckerDecomposition {
        core: cur,
        factors,
        iterations: 0,
        converged: true,
        rel_error,
    })
}

/// Higher-Order Orthogonal Iteration (HOOI) on GPU for best low multilinear-rank Tucker
/// approximation (De Lathauwer, De Moor & Vandewalle, 2000b).
///
/// # Algorithm
/// 1. **ST-HOSVD initialization**: Calls [`hosvd_with_config`] to determine multilinear ranks
///    `[R_0, …, R_{N-1}]` and high-quality initial orthonormal factor matrices `U_0, …, U_{N-1}`.
/// 2. **Alternating least-squares refinement**: In each sweep, for every mode `n = 0, …, N - 1`:
///    - Projects `Y = X ×_{m ≠ n} U_mᵀ` via [`DenseTensor::ttm_chain`].
///    - Unfolds `Y_(n)` and updates `U_n` to its leading `R_n` left singular vectors (using a
///      QR-compressed wide-matrix fast path when `ncols > 1.5 * nrows`, or [`rsvd_dense`] when
///      `config.use_rsvd == true`).
///    - Updates the core `G = Y_{N-1} ×_{N-1} U_{N-1}ᵀ` reusing the final mode's projection
///      and checks convergence `|‖G_k‖_F - ‖G_{k-1}‖_F| / ‖X‖_F <= config.tol`.
///
/// Monotonically increases `‖G‖_F` (equivalently decreasing `‖X - X̂‖_F`) at every sweep,
/// typically improving substantially upon direct ST-HOSVD for noisy or non-exact low-rank
/// tensors.
///
/// # Parameters
/// - `client`: Active CubeCL GPU compute client.
/// - `tensor`: Input `N`-way GPU-resident [`DenseTensor`].
/// - `config`: [`TuckerConfig`] controlling target ranks / adaptive tolerance, `max_iters`,
///   convergence `tol`, and optional randomized SVD parameters.
///
/// # Returns
/// A [`TuckerDecomposition`] with refined `core`, orthonormal `factors`, sweep count
/// `iterations`, `converged` flag, and exact `rel_error`.
///
/// # Errors
/// - [`LibreSparseError::EmptyInput`] if `tensor` is empty.
/// - Propagates any configuration validation, SVD, QR, or contraction errors from
///   [`hosvd_with_config`] and mode updates.
///
/// # References
/// - De Lathauwer, L., De Moor, B., & Vandewalle, J. (2000b).
///   *On the Best Rank-(R₁, R₂, …, R_N) Approximation of Higher-Order Tensors*.
///   SIAM J. Matrix Anal. Appl., 21(4), 1324–1342.
/// - Kolda, T. G., & Bader, B. W. (2009). *Tensor Decompositions and Applications*.
///   SIAM Review, 51(3), 455–500.
pub fn tucker_hooi<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    tensor: &DenseTensor<F>,
    config: &TuckerConfig,
) -> Result<TuckerDecomposition<F>> {
    crate::context::require_float_support::<F>(client, "tucker_hooi")?;
    let ndim = tensor.ndim();
    if ndim == 0 || tensor.is_empty() {
        return Err(LibreSparseError::EmptyInput("tucker_hooi"));
    }

    // 1. Initialize via ST-HOSVD
    let init = hosvd_with_config(client, tensor, config)?;
    let ranks = init.core.shape().to_vec();
    let mut factors = init.factors;
    let mut core = init.core;

    let x_norm = tensor.frobenius_norm(client)?;
    let mut prev_core_norm = core.frobenius_norm(client)?;
    if x_norm == 0.0 || config.max_iters == 0 {
        return Ok(TuckerDecomposition {
            core,
            factors,
            iterations: 0,
            converged: true,
            rel_error: init.rel_error,
        });
    }

    let mut converged = false;
    let mut iters = 0usize;

    for iter in 0..config.max_iters {
        iters = iter + 1;
        let mut last_y = None;
        for mode in 0..ndim {
            let y = tensor.ttm_chain(client, &factors, Some(mode), Transpose::Trans)?;
            let y_unf = y.unfold(client, mode)?;
            let (u_new, _) = left_singular_vectors(
                client,
                &y_unf,
                ranks[mode],
                config.use_rsvd,
                config.oversampling,
                config.power_iters,
                config
                    .seed
                    .wrapping_add(((iter * ndim + mode) as u64).wrapping_mul(0x9E37_79B9)),
            )?;
            factors[mode] = u_new;
            if mode + 1 == ndim {
                last_y = Some(y);
            }
        }
        // Core G = Y_{N-1} x_{N-1} U_{N-1}^T reusing the final mode's contracted tensor!
        let y_final = last_y.expect("ndim >= 1");
        core = y_final.ttm(client, ndim - 1, &factors[ndim - 1], Transpose::Trans)?;
        let core_norm = core.frobenius_norm(client)?;
        let delta = (core_norm - prev_core_norm).abs() / x_norm;
        prev_core_norm = core_norm;
        if delta <= config.tol {
            converged = true;
            break;
        }
    }

    let rel_error = (x_norm * x_norm - prev_core_norm * prev_core_norm)
        .max(0.0)
        .sqrt()
        / x_norm;

    Ok(TuckerDecomposition {
        core,
        factors,
        iterations: iters,
        converged,
        rel_error,
    })
}

// ============================================================================
// Progressive GPU MTTKRP & CP-ALS Decomposition
// ============================================================================

/// Compute the Matricized Tensor Times Khatri–Rao Product (MTTKRP) along `mode` on GPU:
/// `M^(n) = X_(n) · (⊙_{m ≠ n} A^(m)) ∈ ℝ^(I_n × R)`.
///
/// The MTTKRP is the dominant computational kernel of CP-ALS and tensor regression. Instead
/// of unfolding `X` or explicitly materializing the exponentially large Khatri–Rao matrix
/// `(Π_{m ≠ n} I_m) × R`, this implementation executes a progressive dimension-tree
/// contraction:
/// 1. For `N = 2`, executes a single zero-copy BLAS-3 [`gemm`].
/// 2. For `N >= 3` and `mode != N - 1`, contracts mode `N - 1` first via zero-copy BLAS-3
///    [`gemm`] (`(Π_{m < N-1} I_m) × I_{N-1}` times `A^(N-1)`), then contracts each remaining
///    mode `m ≠ mode` sequentially via a portable 3-buffer GPU reduction kernel with rank `R`
///    as the outermost dimension.
/// 3. For `N >= 3` and `mode == N - 1`, contracts mode `0` first via zero-copy BLAS-3
///    [`gemm`] (`(A^(0))ᵀ` times `I_0 × (Π_{m > 0} I_m)`), reduces intermediate modes with rank
///    `R` innermost, and transposes the final `R × I_{N-1}` matrix to `I_{N-1} × R`.
///
/// # Parameters
/// - `client`: Active CubeCL GPU compute client.
/// - `tensor`: Input `N`-way GPU-resident [`DenseTensor`] with `N >= 2`.
/// - `factors`: Slice of `N` factor matrices `[A^(0), …, A^(N-1)]` of common column count `R`;
///   for every `m != mode`, `factors[m].nrows()` must equal `tensor.shape()[m]`.
/// - `mode`: 0-based target mode `n` (`0 <= mode < tensor.ndim()`).
///
/// # Returns
/// A GPU-resident [`DenseMatrix`] of shape `tensor.shape()[mode] × R`.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `tensor.ndim() < 2` or `mode >= tensor.ndim()`.
/// - [`LibreSparseError::DimensionMismatch`] if `factors.len() != tensor.ndim()`, if any
///   `factors[m]` (`m != mode`) has `nrows() != tensor.shape()[m]`, or if factor column counts
///   do not match.
/// - Propagates any GPU BLAS-3 [`gemm`] error.
///
/// # References
/// - Kolda, T. G., & Bader, B. W. (2009). *Tensor Decompositions and Applications*.
///   SIAM Review, 51(3), 455–500.
/// - Phan, A.-H., Tichavský, P., & Cichocki, A. (2013). *Fast Alternating LS Algorithms for
///   High Order CANDECOMP/PARAFAC Tensor Factorizations*. IEEE Trans. Signal Process., 61(19).
pub fn mttkrp<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    tensor: &DenseTensor<F>,
    factors: &[DenseMatrix<F>],
    mode: usize,
) -> Result<DenseMatrix<F>> {
    crate::context::require_float_support::<F>(client, "mttkrp")?;
    let ndim = tensor.ndim();
    if ndim < 2 {
        return Err(LibreSparseError::InvalidConfig(
            "mttkrp requires a tensor with ndim >= 2".into(),
        ));
    }
    if mode >= ndim {
        return Err(LibreSparseError::InvalidConfig(format!(
            "mttkrp mode ({mode}) out of range for {ndim}-way tensor"
        )));
    }
    if factors.len() != ndim {
        return Err(LibreSparseError::DimensionMismatch {
            context: "mttkrp factors count",
            expected: ndim,
            actual: factors.len(),
        });
    }
    let rank = factors[0].ncols();
    for (m, fac) in factors.iter().enumerate() {
        if m != mode && fac.nrows() != tensor.shape()[m] {
            return Err(LibreSparseError::DimensionMismatch {
                context: "mttkrp factor nrows",
                expected: tensor.shape()[m],
                actual: fac.nrows(),
            });
        }
        if fac.ncols() != rank {
            return Err(LibreSparseError::DimensionMismatch {
                context: "mttkrp factor rank",
                expected: rank,
                actual: fac.ncols(),
            });
        }
    }

    let i_mode = tensor.shape()[mode];
    if rank == 0 || tensor.is_empty() {
        return Ok(DenseMatrix::zeros(client, i_mode, rank));
    }

    // 2D matrix base case: direct GEMM
    if ndim == 2 {
        let x_mat = tensor.as_dense_view(tensor.shape()[0], tensor.shape()[1])?;
        let mut out = DenseMatrix::<F>::zeros(client, i_mode, rank);
        if mode == 0 {
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                &x_mat,
                &factors[1],
                F::new(0.0),
                &mut out,
            )?;
        } else {
            gemm(
                client,
                Transpose::Trans,
                Transpose::NoTrans,
                F::new(1.0),
                &x_mat,
                &factors[0],
                F::new(0.0),
                &mut out,
            )?;
        }
        return Ok(out);
    }

    if mode != ndim - 1 {
        // Case A: Contract mode (N-1) first via zero-copy GEMM -> layout [I_0, ..., I_{N-2}, R]
        let i_last = tensor.shape()[ndim - 1];
        let i_rest = tensor.numel() / i_last;
        let x_mat = tensor.as_dense_view(i_rest, i_last)?;
        let mut cur_mat = DenseMatrix::<F>::zeros(client, i_rest, rank);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(1.0),
            &x_mat,
            &factors[ndim - 1],
            F::new(0.0),
            &mut cur_mat,
        )?;

        let mut active_dims: Vec<(usize, usize)> =
            (0..ndim - 1).map(|m| (m, tensor.shape()[m])).collect();
        let mut cur_buf = cur_mat;

        for m in (0..ndim - 1).rev() {
            if m == mode {
                continue;
            }
            let pos = active_dims
                .iter()
                .position(|&(orig_m, _)| orig_m == m)
                .unwrap();
            let i_before: usize = active_dims[..pos].iter().map(|&(_, d)| d).product();
            let i_m = active_dims[pos].1;
            let i_mid: usize = active_dims[pos + 1..].iter().map(|&(_, d)| d).product();
            let next_rows = i_before * i_mid;
            let next_buf = DenseMatrix::<F>::uninit(client, next_rows, rank);
            let total = next_rows * rank;
            if total > 0 {
                let (cc, cd) = launch_config_1d(total);
                unsafe {
                    contract_mode_r_outer_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        cur_buf.as_array_arg(),
                        factors[m].as_array_arg(),
                        next_buf.as_array_arg(),
                        i_before as u32,
                        i_m as u32,
                        i_mid as u32,
                        rank as u32,
                    );
                }
            }
            active_dims.remove(pos);
            cur_buf = next_buf;
        }
        debug_assert_eq!(cur_buf.nrows(), i_mode);
        debug_assert_eq!(cur_buf.ncols(), rank);
        Ok(cur_buf)
    } else {
        // Case B: mode == N-1. Contract mode 0 first via zero-copy GEMM -> layout [R, I_1, ..., I_{N-1}]
        let i_first = tensor.shape()[0];
        let i_rest = tensor.numel() / i_first;
        let x_mat = tensor.as_dense_view(i_first, i_rest)?;
        let mut cur_mat = DenseMatrix::<F>::zeros(client, rank, i_rest);
        gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            F::new(1.0),
            &factors[0],
            &x_mat,
            F::new(0.0),
            &mut cur_mat,
        )?;

        let mut active_dims: Vec<(usize, usize)> =
            (1..ndim).map(|m| (m, tensor.shape()[m])).collect();
        let mut cur_buf = cur_mat;

        for (m, factor_m) in factors.iter().enumerate().take(ndim - 1).skip(1) {
            let pos = active_dims
                .iter()
                .position(|&(orig_m, _)| orig_m == m)
                .unwrap();
            let i_mid1: usize = active_dims[..pos].iter().map(|&(_, d)| d).product();
            let i_m = active_dims[pos].1;
            let i_after: usize = active_dims[pos + 1..].iter().map(|&(_, d)| d).product();
            let next_cols = i_mid1 * i_after;
            let next_buf = DenseMatrix::<F>::uninit(client, rank, next_cols);
            let total = rank * next_cols;
            if total > 0 {
                let (cc, cd) = launch_config_1d(total);
                unsafe {
                    contract_mode_r_inner_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        cur_buf.as_array_arg(),
                        factor_m.as_array_arg(),
                        next_buf.as_array_arg(),
                        rank as u32,
                        i_mid1 as u32,
                        i_m as u32,
                        i_after as u32,
                    );
                }
            }
            active_dims.remove(pos);
            cur_buf = next_buf;
        }
        // cur_buf is rank x I_{N-1}; transpose to I_{N-1} x rank
        debug_assert_eq!(cur_buf.nrows(), rank);
        debug_assert_eq!(cur_buf.ncols(), i_mode);
        Ok(dense_transpose_gpu(client, &cur_buf))
    }
}

/// Factor matrix initialization strategy for Canonical Polyadic ALS ([`cp_als`]).
///
/// Initialization significantly influences convergence speed and local-minimum quality in
/// non-convex CP decomposition. [`CpInit::Hosvd`] is deterministic and usually converges in
/// fewer sweeps for well-conditioned low-rank tensors, while [`CpInit::Random`] allows
/// multi-start exploration via [`CpConfig::with_seed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpInit {
    /// Initialize modes `1..N` from the leading left singular vectors of each mode unfolding
    /// `X_(n)` (padded with deterministic Gaussian columns if `rank > I_n`), and mode `0`
    /// with a Gaussian matrix since mode `0` is updated first on sweep `0`.
    Hosvd,
    /// Initialize all factor matrices from deterministic GPU Gaussian random matrices seeded
    /// by [`CpConfig::seed`], normalized to unit column 2-norm.
    Random,
}

/// Configuration for Canonical Polyadic Alternating Least Squares ([`cp_als`]).
///
/// Controls target CP rank `R`, maximum alternating sweeps, fit-change convergence
/// tolerance, factor initialization strategy, ridge regularization for the `R × R` Gram
/// normal equations, and deterministic PRNG seed.
///
/// Commonly used in chemometrics (fluorescence spectroscopy / PARAFAC), neuroimaging
/// (fMRI/EEG multi-subject factor analysis), recommender systems, and multi-way latent
/// component discovery where rank-1 outer products are essentially unique under Kruskal's
/// theorem.
#[derive(Debug, Clone, Copy)]
pub struct CpConfig {
    /// Target CP rank `R >= 1` (number of rank-1 outer-product components).
    pub rank: usize,
    /// Maximum ALS sweeps over all `N` modes (default: `200`).
    pub max_iters: usize,
    /// Stopping tolerance on the absolute fit change `|fit_k - fit_{k-1}| <= tol`
    /// (default: `1e-6`).
    pub tol: f64,
    /// Factor initialization strategy (default: [`CpInit::Hosvd`]).
    pub init: CpInit,
    /// Ridge regularization `μ` added to the diagonal of the `R × R` Hadamard Gram matrix
    /// `V = *_{m ≠ n} (A^(m)ᵀ A^(m))` to guard against collinear factors (default: `1e-12`).
    pub regularization: f64,
    /// Deterministic PRNG seed for random initialization and Gaussian completion
    /// (default: `0x5EED_C0DE_0000_0001`).
    pub seed: u64,
}

impl CpConfig {
    /// Create a default CP-ALS configuration for target rank `rank`.
    ///
    /// Defaults: `max_iters = 200`, `tol = 1e-6`, `init = CpInit::Hosvd`,
    /// `regularization = 1e-12`, `seed = 0x5EED_C0DE_0000_0001`.
    ///
    /// # Parameters
    /// - `rank`: Target CP rank `R >= 1`.
    ///
    /// # Returns
    /// A new [`CpConfig`].
    pub fn new(rank: usize) -> Self {
        Self {
            rank,
            max_iters: 200,
            tol: 1e-6,
            init: CpInit::Hosvd,
            regularization: 1e-12,
            seed: 0x5EED_C0DE_0000_0001,
        }
    }

    /// Set maximum ALS sweeps.
    ///
    /// # Parameters
    /// - `max_iters`: Maximum number of full-mode ALS sweeps.
    ///
    /// # Returns
    /// Updated [`CpConfig`].
    pub fn with_max_iters(mut self, max_iters: usize) -> Self {
        self.max_iters = max_iters;
        self
    }

    /// Set relative fit-change convergence tolerance.
    ///
    /// # Parameters
    /// - `tol`: Convergence threshold on `|fit_k - fit_{k-1}|`.
    ///
    /// # Returns
    /// Updated [`CpConfig`].
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set factor initialization method ([`CpInit::Hosvd`] or [`CpInit::Random`]).
    ///
    /// # Parameters
    /// - `init`: Initialization strategy.
    ///
    /// # Returns
    /// Updated [`CpConfig`].
    pub fn with_init(mut self, init: CpInit) -> Self {
        self.init = init;
        self
    }

    /// Set ridge regularization added to the `R × R` Gram normal equations.
    ///
    /// # Parameters
    /// - `reg`: Non-negative diagonal ridge parameter `μ`.
    ///
    /// # Returns
    /// Updated [`CpConfig`].
    pub fn with_regularization(mut self, reg: f64) -> Self {
        self.regularization = reg;
        self
    }

    /// Set deterministic PRNG seed for random initialization or rank-completion padding.
    ///
    /// # Parameters
    /// - `seed`: 64-bit PRNG seed.
    ///
    /// # Returns
    /// Updated [`CpConfig`].
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// GPU-resident Canonical Polyadic (CP / PARAFAC / Kruskal) tensor decomposition:
/// `X ≈ Σ_{r=0}^{R-1} λ_r · a_r^(0) ∘ a_r^(1) ∘ … ∘ a_r^(N-1)`.
///
/// Represents an `N`-way tensor as a weighted sum of `R` rank-1 outer products with
/// unit-2-norm factor columns. Unlike Tucker decompositions, CP has no dense core tensor
/// (`O(R · Σ_n I_n)` storage) and its factors are essentially unique (up to column scaling
/// and permutation) under mild Kruskal-rank conditions, making it the standard tool for
/// interpretable latent factor extraction in chemometrics, neuroimaging (fMRI/EEG),
/// psychometrics, and multi-way signal processing.
pub struct CpDecomposition<F: Float> {
    /// Component weights `λ ∈ ℝ^R` stored on GPU.
    pub weights: DeviceVec<F>,
    /// Unit-column-norm factor matrices `A^(n) ∈ ℝ^(I_n × R)` stored on GPU.
    pub factors: Vec<DenseMatrix<F>>,
    /// Number of ALS sweeps executed.
    pub iterations: usize,
    /// `true` if `|fit_k - fit_{k-1}| <= tol` was satisfied before reaching `max_iters`.
    pub converged: bool,
    /// Goodness of fit `1 - ‖X - X̂‖_F / ‖X‖_F` (in `(-∞, 1]`; `1.0` is an exact fit).
    pub fit: f64,
    /// Relative Frobenius approximation error `‖X - X̂‖_F / ‖X‖_F`.
    pub rel_error: f64,
}

impl<F: Float> CpDecomposition<F> {
    /// Original tensor shape `[I_0, …, I_{N-1}]`.
    ///
    /// # Returns
    /// Vector of mode extents inferred from the row counts of `factors`.
    pub fn shape(&self) -> Vec<usize> {
        self.factors.iter().map(DenseMatrix::nrows).collect()
    }

    /// CP rank `R` (number of rank-1 outer-product components).
    ///
    /// # Returns
    /// Rank `R = self.weights.len()`.
    pub fn rank(&self) -> usize {
        self.weights.len()
    }
}

impl<F: Float + CubeElement + num_traits::Float> CpDecomposition<F> {
    /// Reconstruct the full dense tensor `X̂` on GPU via progressive Khatri–Rao product and
    /// BLAS-3 [`gemm`]: `X̂_(0) = (A^(0) diag(λ)) · (A^(1) ⊙ … ⊙ A^(N-1))ᵀ`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL GPU compute client.
    ///
    /// # Returns
    /// Reconstructed GPU-resident [`DenseTensor`] of shape `self.shape()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::EmptyInput`] if `self.factors` is empty.
    /// - Propagates any GPU BLAS-3 [`gemm`] or shape error.
    pub fn reconstruct(&self, client: &Client) -> Result<DenseTensor<F>> {
        crate::context::require_float_support::<F>(client, "reconstruct")?;
        let ndim = self.factors.len();
        if ndim == 0 {
            return Err(LibreSparseError::EmptyInput("CpDecomposition::reconstruct"));
        }
        let shape = self.shape();
        let rank = self.rank();
        let w0 = scale_cols(client, &self.factors[0], &self.weights);
        if ndim == 1 {
            // Sum columns of w0 into 1D tensor
            let ones = DenseMatrix::<F>::from_col_major(client, rank, 1, &vec![F::new(1.0); rank])?;
            let mut y = DenseMatrix::<F>::zeros(client, shape[0], 1);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                &w0,
                &ones,
                F::new(0.0),
                &mut y,
            )?;
            return DenseTensor::from_packed_dense(&y, shape);
        }

        // Build Khatri-Rao product K = A^{(1)} ⊙ A^{(2)} ⊙ ... ⊙ A^{(N-1)} (in Fortran order:
        // mode 1 varies fastest, mode N-1 slowest, matching X_(0) columns!)
        let mut kr = self.factors[1].clone_device(client);
        for fac in &self.factors[2..] {
            let m = kr.nrows();
            let n = fac.nrows();
            let next = DenseMatrix::<F>::uninit(client, m * n, rank);
            let total = m * n * rank;
            if total > 0 {
                let (cc, cd) = launch_config_1d(total);
                unsafe {
                    khatri_rao_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        kr.as_array_arg(),
                        fac.as_array_arg(),
                        next.as_array_arg(),
                        m as u32,
                        n as u32,
                        rank as u32,
                    );
                }
            }
            kr = next;
        }

        // X_(0) = W_0 * K^T (shape I_0 x (I_1 * ... * I_{N-1}), directly Fortran tensor layout!)
        let mut x_mat = DenseMatrix::<F>::zeros(client, shape[0], kr.nrows());
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::Trans,
            F::new(1.0),
            &w0,
            &kr,
            F::new(0.0),
            &mut x_mat,
        )?;
        DenseTensor::from_packed_dense(&x_mat, shape)
    }
}

/// Compute `G = Aᵀ A` (`r × r`) on GPU and download as column-major `f64` host slice.
fn factor_gram_host<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
) -> Result<Vec<f64>> {
    let r = a.ncols();
    let mut g = DenseMatrix::<F>::zeros(client, r, r);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        a,
        a,
        F::new(0.0),
        &mut g,
    )?;
    let raw = g.to_col_major_vec(client)?;
    Ok(raw
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .collect())
}

/// Normalize columns of `mat` in-place on GPU and return column 2-norms in `f64`.
fn normalize_factor_cols<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    mat: &DenseMatrix<F>,
) -> Result<(DenseMatrix<F>, Vec<f64>)> {
    let norms = dense_col_norms(client, mat)?;
    let inv_scales: Vec<F> = norms
        .iter()
        .map(|&nrm| {
            if nrm > 1e-30 {
                f64_to_scalar(1.0 / nrm)
            } else {
                F::new(0.0)
            }
        })
        .collect();
    let inv_dev = DeviceVec::<F>::from_slice(client, &inv_scales);
    let normalized = scale_cols(client, mat, &inv_dev);
    Ok((normalized, norms))
}

/// Compute column-wise inner products `Σ_i A[i, r] * B[i, r]` for `r = 0..R` on GPU.
fn col_inner_products_host<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DenseMatrix<F>,
) -> Result<Vec<f64>> {
    // Diagonal of A^T * B
    let r = a.ncols();
    let mut prod = DenseMatrix::<F>::zeros(client, r, r);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        a,
        b,
        F::new(0.0),
        &mut prod,
    )?;
    let raw = prod.to_col_major_vec(client)?;
    Ok((0..r)
        .map(|j| num_traits::ToPrimitive::to_f64(&raw[j + j * r]).unwrap_or(0.0))
        .collect())
}

/// Canonical Polyadic Alternating Least Squares (CP-ALS / PARAFAC) decomposition on GPU.
///
/// Fits `X ≈ Σ_{r=0}^{R-1} λ_r · a_r^(0) ∘ a_r^(1) ∘ … ∘ a_r^(N-1)` by solving a sequence of
/// mode-wise linear least-squares problems while holding all other factor matrices fixed.
///
/// # Algorithm
/// 1. **Initialization**: Builds unit-column-norm initial factors `A^(0..N)` via
///    [`CpInit::Hosvd`] (leading mode singular vectors) or [`CpInit::Random`] (GPU Gaussian),
///    and precomputes Gram matrices `G^(m) = (A^(m))ᵀ A^(m)` (`R × R`).
/// 2. **ALS sweep**: For each mode `n = 0, …, N - 1`:
///    - Computes `M = X_(n) · (⊙_{m ≠ n} A^(m))` via progressive GPU [`mttkrp`] without
///      materializing the Khatri–Rao product.
///    - Forms the Hadamard Gram matrix `V = *_{m ≠ n} G^(m)` in `f64` and solves the normal
///      equations `A_new V = M` via ridge-regularized Cholesky (with SVD pseudoinverse
///      fallback) followed by a single GPU BLAS-3 [`gemm`].
///    - Normalizes columns of `A_new` to unit 2-norm, storing the norms into `λ`, and updates
///      `G^(n)`.
/// 3. **Exact `O(I_{N-1} R + R²)` fit evaluation**: Reuses the final mode's MTTKRP `M^(N-1)`
///    to compute `⟨X, X̂⟩ = Σ_r λ_r ⟨A^(N-1)[:, r], M^(N-1)[:, r]⟩` and
///    `‖X̂‖_F² = Σ_{p, q} λ_p λ_q Π_m G^(m)[p, q]`, evaluating `‖X - X̂‖_F` exactly without
///    reconstructing the full tensor.
///
/// # Parameters
/// - `client`: Active CubeCL GPU compute client.
/// - `tensor`: Input non-empty `N`-way GPU-resident [`DenseTensor`] with `N >= 2`.
/// - `config`: [`CpConfig`] specifying rank `R`, maximum sweeps, convergence tolerance `tol`,
///   initialization strategy, Gram ridge regularization, and PRNG seed.
///
/// # Returns
/// A [`CpDecomposition`] containing GPU-resident `weights`, unit-norm `factors`, iteration
/// count, convergence flag, `fit`, and `rel_error`.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `tensor.ndim() < 2`, `tensor.is_empty()`, or
///   `config.rank == 0`.
/// - Propagates any GPU error from [`mttkrp`], SVD initialization, or BLAS-3 [`gemm`].
///
/// # References
/// - Carroll, J. D., & Chang, J. J. (1970). *Analysis of Individual Differences in
///   Multidimensional Scaling via an N-way Generalization of "Eckart–Young" Decomposition*.
///   Psychometrika, 35(3), 283–319.
/// - Harshman, R. A. (1970). *Foundations of the PARAFAC Procedure: Models and Conditions
///   for an "Explanatory" Multi-Modal Factor Analysis*. UCLA Working Papers in Phonetics, 16, 1–84.
/// - Kolda, T. G., & Bader, B. W. (2009). *Tensor Decompositions and Applications*.
///   SIAM Review, 51(3), 455–500.
pub fn cp_als<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    tensor: &DenseTensor<F>,
    config: &CpConfig,
) -> Result<CpDecomposition<F>> {
    crate::context::require_float_support::<F>(client, "cp_als")?;
    let ndim = tensor.ndim();
    if ndim < 2 || tensor.is_empty() {
        return Err(LibreSparseError::InvalidConfig(
            "cp_als requires a non-empty tensor with ndim >= 2".into(),
        ));
    }
    if config.rank == 0 {
        return Err(LibreSparseError::InvalidConfig(
            "CpConfig::rank must be >= 1".into(),
        ));
    }
    let rank = config.rank;
    let x_norm = tensor.frobenius_norm(client)?;
    let x_norm_sq = x_norm * x_norm;

    // 1. Initialize factor matrices A^{(0..N-1)} (each I_n x rank) with unit-norm columns
    let mut factors: Vec<DenseMatrix<F>> = Vec::with_capacity(ndim);
    for mode in 0..ndim {
        let dim = tensor.shape()[mode];
        let seed_m = config
            .seed
            .wrapping_add(((mode as u64) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let raw_fac = match config.init {
            CpInit::Random => random_gaussian_matrix::<F>(client, dim, rank, seed_m),
            CpInit::Hosvd => {
                if mode == 0 {
                    // Mode 0 is updated first in ALS, so random initialization suffices and saves an SVD!
                    random_gaussian_matrix::<F>(client, dim, rank, seed_m)
                } else {
                    let unf = tensor.unfold(client, mode)?;
                    let svd_r = rank.min(dim).min(unf.ncols());
                    let (u, _) = left_singular_vectors(client, &unf, svd_r, false, 8, 1, seed_m)?;
                    if svd_r == rank {
                        u
                    } else {
                        // Pad extra columns with deterministic Gaussian vectors when rank > dim
                        let u_host = u.to_col_major_vec(client)?;
                        let pad = random_gaussian_matrix::<F>(
                            client,
                            dim,
                            rank - svd_r,
                            seed_m ^ 0xA5A5_5A5A,
                        )
                        .to_col_major_vec(client)?;
                        let mut full = Vec::with_capacity(dim * rank);
                        full.extend_from_slice(&u_host);
                        full.extend_from_slice(&pad);
                        DenseMatrix::from_col_major(client, dim, rank, &full)?
                    }
                }
            }
        };
        let (normed, _) = normalize_factor_cols(client, &raw_fac)?;
        factors.push(normed);
    }

    if x_norm == 0.0 {
        return Ok(CpDecomposition {
            weights: DeviceVec::zeros(client, rank),
            factors,
            iterations: 0,
            converged: true,
            fit: 1.0,
            rel_error: 0.0,
        });
    }

    // Precompute Gram matrices G^{(m)} = (A^{(m)})^T A^{(m)}
    let mut grams: Vec<Vec<f64>> = Vec::with_capacity(ndim);
    for fac in &factors {
        grams.push(factor_gram_host(client, fac)?);
    }

    let mut weights_host = vec![1.0f64; rank];
    let mut prev_fit = -1.0f64;
    let mut fit = 0.0f64;
    let mut rel_error = 1.0f64;
    let mut converged = false;
    let mut iters = 0usize;

    for iter in 0..config.max_iters {
        iters = iter + 1;
        let mut last_mttkrp = None;

        for mode in 0..ndim {
            // 1. Progressive GPU MTTKRP: M = X_(mode) * (⊙_{m != mode} A^{(m)})
            let m_mat = mttkrp(client, tensor, &factors, mode)?;

            // 2. Hadamard product of all Gram matrices except `mode`
            let mut v_gram = vec![1.0f64; rank * rank];
            for (m, g) in grams.iter().enumerate() {
                if m != mode {
                    for idx in 0..(rank * rank) {
                        v_gram[idx] *= g[idx];
                    }
                }
            }

            // 3. Solve A_new * V = M via high-precision V^{-1} + single GPU GEMM
            let v_inv_f64 = invert_small_spd_host(&v_gram, rank, config.regularization);
            let v_inv_f: Vec<F> = v_inv_f64.iter().map(|&v| f64_to_scalar(v)).collect();
            let v_inv_dev = DenseMatrix::from_col_major(client, rank, rank, &v_inv_f)?;
            let mut a_unnorm = DenseMatrix::<F>::zeros(client, tensor.shape()[mode], rank);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                &m_mat,
                &v_inv_dev,
                F::new(0.0),
                &mut a_unnorm,
            )?;

            // 4. Normalize columns to absorb weights lambda_r and update Gram
            let (a_normed, norms) = normalize_factor_cols(client, &a_unnorm)?;
            factors[mode] = a_normed;
            weights_host = norms;
            grams[mode] = factor_gram_host(client, &factors[mode])?;

            if mode + 1 == ndim {
                last_mttkrp = Some(m_mat);
            }
        }

        // 5. Exact O(I_{N-1} R + R^2) fit computation without full tensor reconstruction!
        let m_last = last_mttkrp.expect("ndim >= 2");
        let col_dots = col_inner_products_host(client, &factors[ndim - 1], &m_last)?;
        let inner_prod: f64 = weights_host
            .iter()
            .zip(col_dots.iter())
            .map(|(&w, &d)| w * d)
            .sum();

        // ||X_hat||_F^2 = sum_{p, q} lambda_p * lambda_q * prod_m G^{(m)}[p, q]
        let mut norm_hat_sq = 0.0f64;
        for q in 0..rank {
            for p in 0..rank {
                let mut prod_g = 1.0f64;
                for g in &grams {
                    prod_g *= g[p + q * rank];
                }
                norm_hat_sq += weights_host[p] * weights_host[q] * prod_g;
            }
        }

        let err_sq = (x_norm_sq - 2.0 * inner_prod + norm_hat_sq).max(0.0);
        rel_error = err_sq.sqrt() / x_norm;
        fit = 1.0 - rel_error;

        if iter > 0 && (fit - prev_fit).abs() <= config.tol {
            converged = true;
            break;
        }
        prev_fit = fit;
    }

    let w_f: Vec<F> = weights_host.iter().map(|&v| f64_to_scalar(v)).collect();
    let weights = DeviceVec::from_slice(client, &w_f);

    Ok(CpDecomposition {
        weights,
        factors,
        iterations: iters,
        converged,
        fit,
        rel_error,
    })
}

// ============================================================================
// Tensor-Train Format, TT-SVD & TT-Rounding (Oseledets 2011)
// ============================================================================

/// Configuration for Tensor-Train SVD ([`tt_svd`]) and TT-rounding ([`tt_round`]).
///
/// Controls both accuracy-driven truncation (`rel_tol`) and optional explicit bond-rank caps
/// (`max_rank` or `max_ranks`) when compressing high-dimensional tensors into Tensor-Train
/// (Matrix Product State) format. Commonly used to trade off approximation error against the
/// `O(N I r²)` compressed memory footprint in quantum many-body simulations, high-dimensional
/// parametric PDEs, and neural-network weight compression.
///
/// # References
/// - Oseledets, I. V. (2011). "Tensor-Train Decomposition." *SIAM Journal on Scientific
///   Computing*, 33(5), 2295–2317.
#[derive(Debug, Clone)]
pub struct TtConfig {
    /// Target relative Frobenius approximation accuracy `ε ≥ 0` (default: `1e-6`).
    ///
    /// Distributed across the `N - 1` bonds using the per-bond SVD truncation threshold
    /// `δ = (ε / √(N - 1)) · ‖X‖_F`, which guarantees `‖X - X̂‖_F ≤ ε · ‖X‖_F` when bond
    /// ranks are uncapped. Set to `0.0` to truncate solely by rank caps.
    pub rel_tol: f64,
    /// Optional uniform maximum TT bond rank across all `N - 1` internal bonds
    /// (`None` = uncapped; must be `>= 1` if `Some`).
    pub max_rank: Option<usize>,
    /// Optional explicit per-bond maximum ranks `[R_1, ..., R_{N-1}]` (default: empty).
    ///
    /// When non-empty, overrides `max_rank`; must have length `ndim - 1` and all entries `>= 1`.
    pub max_ranks: Vec<usize>,
    /// Whether to use GPU randomized SVD ([`rsvd_dense`]) in [`tt_svd`] whenever a bond cap
    /// is specified and `cap + oversampling < min(m, n)` (default: `false`).
    pub use_rsvd: bool,
    /// Number of oversampling columns used when `use_rsvd` is enabled (default: `8`).
    pub oversampling: usize,
    /// Number of subspace power iterations used when `use_rsvd` is enabled (default: `1`).
    pub power_iters: usize,
    /// Deterministic PRNG seed for randomized SVD (default: `0x5EED_7750_0000_0001`).
    pub seed: u64,
}

impl Default for TtConfig {
    fn default() -> Self {
        Self {
            rel_tol: 1e-6,
            max_rank: None,
            max_ranks: Vec::new(),
            use_rsvd: false,
            oversampling: 8,
            power_iters: 1,
            seed: 0x5EED_7750_0000_0001,
        }
    }
}

impl TtConfig {
    /// Creates a tolerance-driven [`TtConfig`] with uncapped bond ranks.
    ///
    /// # Parameters
    /// - `rel_tol`: Target relative Frobenius error `ε ≥ 0`.
    ///
    /// # Returns
    /// A [`TtConfig`] initialized with `rel_tol` and default values for all other fields.
    pub fn with_rel_tol(rel_tol: f64) -> Self {
        Self {
            rel_tol,
            ..Default::default()
        }
    }

    /// Sets a uniform maximum TT bond rank across all `N - 1` internal bonds.
    ///
    /// # Parameters
    /// - `max_rank`: Maximum internal bond rank (`>= 1`).
    ///
    /// # Returns
    /// The updated [`TtConfig`] with `max_rank = Some(max_rank)`.
    pub fn with_max_rank(mut self, max_rank: usize) -> Self {
        self.max_rank = Some(max_rank);
        self
    }

    /// Sets explicit per-bond maximum ranks `[R_1, ..., R_{N-1}]`.
    ///
    /// Overrides `max_rank` when non-empty.
    ///
    /// # Parameters
    /// - `max_ranks`: Per-bond rank caps of length `N - 1` (each entry `>= 1`).
    ///
    /// # Returns
    /// The updated [`TtConfig`].
    pub fn with_max_ranks(mut self, max_ranks: Vec<usize>) -> Self {
        self.max_ranks = max_ranks;
        self
    }

    /// Enables or disables randomized SVD ([`rsvd_dense`]) for bounded-rank [`tt_svd`]
    /// compression.
    ///
    /// # Parameters
    /// - `use_rsvd`: If `true`, uses randomized SVD on each bond unfolding where
    ///   `cap + oversampling < min(m, n)`.
    ///
    /// # Returns
    /// The updated [`TtConfig`].
    pub fn with_rsvd(mut self, use_rsvd: bool) -> Self {
        self.use_rsvd = use_rsvd;
        self
    }

    fn validate(&self, ndim: usize) -> Result<()> {
        if !self.rel_tol.is_finite() || self.rel_tol < 0.0 {
            return Err(LibreSparseError::InvalidConfig(format!(
                "TtConfig::rel_tol must be finite and >= 0, got {}",
                self.rel_tol
            )));
        }
        if let Some(0) = self.max_rank {
            return Err(LibreSparseError::InvalidConfig(
                "TtConfig::max_rank must be >= 1".into(),
            ));
        }
        if !self.max_ranks.is_empty() {
            if self.max_ranks.len() + 1 != ndim {
                return Err(LibreSparseError::DimensionMismatch {
                    context: "TtConfig::max_ranks length (expected ndim - 1)",
                    expected: ndim - 1,
                    actual: self.max_ranks.len(),
                });
            }
            if self.max_ranks.contains(&0) {
                return Err(LibreSparseError::InvalidConfig(
                    "TtConfig::max_ranks entries must be >= 1".into(),
                ));
            }
        }
        Ok(())
    }

    fn bond_cap(&self, bond_idx: usize, fallback: usize) -> usize {
        if !self.max_ranks.is_empty() {
            self.max_ranks[bond_idx].min(fallback).max(1)
        } else if let Some(cap) = self.max_rank {
            cap.min(fallback).max(1)
        } else {
            fallback.max(1)
        }
    }
}

/// GPU-resident Tensor-Train (TT / Matrix Product State) decomposition.
///
/// Represents an `N`-way tensor `X` of shape `[I_0, ..., I_{N-1}]` as a chain of 3-way core
/// tensors `G_0, ..., G_{N-1}`:
///
/// `X(i_0, ..., i_{N-1}) = G_0[0, i_0, :] · G_1[:, i_1, :] · ... · G_{N-1}[:, i_{N-1}, 0]`
///
/// Each core `G_k` is stored as a 3D [`DenseTensor`] of shape `[r_k, I_k, r_{k+1}]` in
/// column-major order with boundary ranks `r_0 = r_N = 1`, enabling zero-copy bond reshaping
/// and BLAS-3 GEMM contractions.
///
/// By replacing exponential `O(I^N)` dense storage with linear-in-order `O(N I r²)` storage,
/// Tensor-Train format breaks the curse of dimensionality and is widely used for quantum
/// many-body states (MPS/DMRG), high-dimensional parametric PDEs and Fokker–Planck equations,
/// multivariate quadrature, and neural-network weight compression.
///
/// Produced by [`tt_svd`] and re-compressed in place (without reconstruction) by [`tt_round`].
///
/// # References
/// - Oseledets, I. V. (2011). "Tensor-Train Decomposition." *SIAM Journal on Scientific
///   Computing*, 33(5), 2295–2317.
pub struct TtTensor<F: Float> {
    /// 3D TT core tensors `G_0, ..., G_{N-1}`, where `cores[k]` has shape `[r_k, I_k, r_{k+1}]`.
    pub cores: Vec<DenseTensor<F>>,
    /// Logical tensor dimensions `[I_0, ..., I_{N-1}]`.
    pub shape: Vec<usize>,
    /// TT bond ranks `[1, r_1, ..., r_{N-1}, 1]` of length `ndim + 1`.
    pub ranks: Vec<usize>,
}

impl<F: Float> TtTensor<F> {
    /// Returns the tensor order (number of modes `N`).
    ///
    /// # Returns
    /// The number of modes `self.shape.len()`.
    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Returns the logical tensor dimensions `[I_0, ..., I_{N-1}]`.
    ///
    /// # Returns
    /// A slice of mode lengths.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the TT bond ranks `[1, r_1, ..., r_{N-1}, 1]`.
    ///
    /// # Returns
    /// A slice of length `N + 1` giving the left and right bond dimensions of every core.
    #[inline]
    pub fn ranks(&self) -> &[usize] {
        &self.ranks
    }

    /// Returns the maximum internal TT bond rank `max_k r_k`.
    ///
    /// # Returns
    /// The largest bond rank in `self.ranks`, or `1` if empty.
    pub fn max_rank(&self) -> usize {
        self.ranks.iter().copied().max().unwrap_or(1)
    }

    /// Returns the total number of scalar elements stored across all TT cores,
    /// `∑_k r_k · I_k · r_{k+1}`.
    ///
    /// # Returns
    /// Sum of element counts over `self.cores`.
    pub fn stored_numel(&self) -> usize {
        self.cores.iter().map(DenseTensor::numel).sum()
    }

    /// Returns the storage compression ratio `(∏_k I_k) / (∑_k r_k · I_k · r_{k+1})`.
    ///
    /// Values greater than `1.0` indicate net memory savings over the dense tensor.
    ///
    /// # Returns
    /// Ratio of dense element count to compressed TT core element count (`1.0` if empty).
    pub fn compression_ratio(&self) -> f64 {
        let orig: usize = self.shape.iter().product();
        let stored = self.stored_numel();
        if stored == 0 {
            1.0
        } else {
            (orig as f64) / (stored as f64)
        }
    }
}

impl<F: Float + CubeElement + num_traits::Float> TtTensor<F> {
    /// Reconstructs the full dense `N`-way tensor on GPU via sequential left-to-right
    /// zero-copy BLAS-3 GEMM core contractions.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to allocate buffers and dispatch GEMM kernels.
    ///
    /// # Returns
    /// A GPU-resident [`DenseTensor`] of shape `self.shape`.
    ///
    /// # Errors
    /// - [`LibreSparseError::EmptyInput`] if the TT tensor has zero cores (`ndim == 0`).
    /// - Propagates any internal view-reshaping or BLAS-3 GEMM errors.
    pub fn reconstruct(&self, client: &Client) -> Result<DenseTensor<F>> {
        crate::context::require_float_support::<F>(client, "reconstruct")?;
        let ndim = self.cores.len();
        if ndim == 0 {
            return Err(LibreSparseError::EmptyInput("TtTensor::reconstruct"));
        }
        // Start with core 0 viewed as (I_0) x r_1
        let mut cur = self.cores[0]
            .as_dense_view(self.shape[0], self.ranks[1])?
            .clone_device(client);
        let mut left_dim = self.shape[0];
        for k in 1..ndim {
            let rk = self.ranks[k];
            let ik = self.shape[k];
            let rk1 = self.ranks[k + 1];
            // Core k has shape [rk, ik, rk1] -> zero-copy view as rk x (ik * rk1)
            let g_mat = self.cores[k].as_dense_view(rk, ik * rk1)?;
            let mut next = DenseMatrix::<F>::zeros(client, left_dim, ik * rk1);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                &cur,
                &g_mat,
                F::new(0.0),
                &mut next,
            )?;
            left_dim *= ik;
            // Column-major (left_dim / ik) x (ik * rk1) is IDENTICAL to left_dim x rk1!
            cur = DenseMatrix::from_handle_packed(next.handle().clone(), left_dim, rk1);
        }
        DenseTensor::from_packed_dense(&cur, self.shape.clone())
    }

    /// Computes the exact Frobenius norm `‖X‖_F` directly in compressed TT format without
    /// reconstructing the full tensor.
    ///
    /// Performs a right-to-left QR orthogonalization sweep over cores `G_{N-1}, ..., G_1`,
    /// absorbing each triangular factor `Rᵀ` into core `G_{k-1}`. Because orthogonal
    /// transformations preserve the Frobenius norm, the exact norm equals `‖G_0‖_F` at the
    /// end of the sweep, avoiding the square-root precision loss of `√⟨X, X⟩`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to run QR, GEMM, and norm kernels.
    ///
    /// # Returns
    /// The exact Frobenius norm `‖X‖_F` as `f64` (`0.0` if `ndim == 0`).
    ///
    /// # Errors
    /// Propagates any GPU QR factorization, GEMM, or norm reduction errors.
    ///
    /// # References
    /// - Oseledets, I. V. (2011). "Tensor-Train Decomposition." *SIAM Journal on Scientific
    ///   Computing*, 33(5), 2295–2317 (Section 4.2).
    pub fn frobenius_norm(&self, client: &Client) -> Result<f64> {
        crate::context::require_float_support::<F>(client, "frobenius_norm")?;
        let ndim = self.cores.len();
        if ndim == 0 {
            return Ok(0.0);
        }
        let mut right_cores: Vec<DenseTensor<F>> =
            self.cores.iter().map(|c| c.clone_device(client)).collect();
        let mut r = self.ranks.clone();
        for k in (1..ndim).rev() {
            let rk = r[k];
            let ik = self.shape[k];
            let rk1 = r[k + 1];
            // Reshape core k as rk x (ik * rk1), transpose to (ik * rk1) x rk, QR -> R (r_new x rk)
            let g_wide = right_cores[k].as_dense_view(rk, ik * rk1)?;
            let mut gt = dense_transpose_gpu(client, &g_wide); // (ik * rk1) x rk
            let _tau = geqrf(client, &mut gt)?;
            let r_upper = extract_upper_rect_r(client, &gt); // r_new x rk
            let r_new = r_upper.nrows();
            // Absorb R^T into core k-1: G_{k-1} <- G_{k-1} * R^T
            let prev_rows = r[k - 1] * self.shape[k - 1];
            let g_prev = right_cores[k - 1].as_dense_view(prev_rows, rk)?;
            let mut merged = DenseMatrix::<F>::zeros(client, prev_rows, r_new);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::Trans,
                F::new(1.0),
                &g_prev,
                &r_upper,
                F::new(0.0),
                &mut merged,
            )?;
            right_cores[k - 1] =
                DenseTensor::from_packed_dense(&merged, vec![r[k - 1], self.shape[k - 1], r_new])?;
            r[k] = r_new;
        }
        right_cores[0].frobenius_norm(client)
    }

    /// Computes the exact Frobenius inner product `⟨X, Y⟩` between two TT tensors of identical
    /// shape directly in compressed TT format without reconstruction.
    ///
    /// Sweeps left-to-right across modes `k = 0, ..., N - 1`, updating a small transfer matrix
    /// `E_k` of shape `r^X_k × r^Y_k` via two BLAS-3 GEMMs per mode in `O(N I r³)` flops.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used for GPU GEMM contractions.
    /// - `other`: Second [`TtTensor`] with the same logical shape as `self`.
    ///
    /// # Returns
    /// The exact inner product `⟨self, other⟩` as `f64` (`0.0` if `ndim == 0`).
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `self.shape != other.shape`.
    /// - Propagates any GPU GEMM or device transfer errors.
    ///
    /// # References
    /// - Oseledets, I. V. (2011). "Tensor-Train Decomposition." *SIAM Journal on Scientific
    ///   Computing*, 33(5), 2295–2317 (Section 4.2).
    pub fn dot(&self, client: &Client, other: &Self) -> Result<f64> {
        crate::context::require_float_support::<F>(client, "dot")?;
        if self.shape != other.shape {
            return Err(LibreSparseError::InvalidConfig(format!(
                "TtTensor::dot shape mismatch: {:?} vs {:?}",
                self.shape, other.shape
            )));
        }
        let ndim = self.cores.len();
        if ndim == 0 {
            return Ok(0.0);
        }
        // Maintain transfer matrix E_k of shape rx_k x ry_k initialized to [1] (1 x 1)
        let mut e_mat = DenseMatrix::<F>::from_col_major(client, 1, 1, &[F::new(1.0)])?;
        for k in 0..ndim {
            let rx_k = self.ranks[k];
            let ry_k = other.ranks[k];
            let ik = self.shape[k];
            let rx_k1 = self.ranks[k + 1];
            let ry_k1 = other.ranks[k + 1];

            // W = E_k^T * Gx_k (ry_k x (ik * rx_k1)), reshaped zero-copy as (ry_k * ik) x rx_k1
            let gx_wide = self.cores[k].as_dense_view(rx_k, ik * rx_k1)?;
            let mut w_wide = DenseMatrix::<F>::zeros(client, ry_k, ik * rx_k1);
            gemm(
                client,
                Transpose::Trans,
                Transpose::NoTrans,
                F::new(1.0),
                &e_mat,
                &gx_wide,
                F::new(0.0),
                &mut w_wide,
            )?;
            let w_tall = DenseMatrix::from_handle_packed(w_wide.handle().clone(), ry_k * ik, rx_k1);

            // E_{k+1} = W^T * Gy_k_tall (rx_k1 x ry_k1)
            let gy_tall = other.cores[k].as_dense_view(ry_k * ik, ry_k1)?;
            let mut e_next = DenseMatrix::<F>::zeros(client, rx_k1, ry_k1);
            gemm(
                client,
                Transpose::Trans,
                Transpose::NoTrans,
                F::new(1.0),
                &w_tall,
                &gy_tall,
                F::new(0.0),
                &mut e_next,
            )?;
            e_mat = e_next;
        }
        let val = e_mat.to_col_major_vec(client)?;
        Ok(num_traits::ToPrimitive::to_f64(&val[0]).unwrap_or(0.0))
    }
}

/// Compresses an `N`-way [`DenseTensor`] into Tensor-Train format on GPU via TT-SVD.
///
/// Sequentially reshapes the remaining tensor `C` into `(r_k · I_k) × (I_{k+1} · ... · I_{N-1})`
/// via zero-copy column-major views and computes a truncated thin SVD (using [`gesvd`] or
/// optionally [`rsvd_dense`] when `config.use_rsvd` is enabled and a bond cap applies). Each
/// left singular factor `U_k` becomes left-orthogonal TT core `G_k` of shape
/// `[r_k, I_k, r_{k+1}]`, and `Σ_k V_kᵀ` carries forward to mode `k + 1`.
///
/// With uncapped ranks and `config.rel_tol = ε`, truncating each bond with threshold
/// `δ = (ε / √(N - 1)) · ‖X‖_F` guarantees the quasi-optimal global bound
/// `‖X - X̂‖_F ≤ ε · ‖X‖_F` (and within `√(N - 1)` of the best fixed-TT-rank approximation).
///
/// # Parameters
/// - `client`: CubeCL compute client used to run GPU SVD, norm, and reshaping kernels.
/// - `tensor`: Input GPU-resident `N`-way [`DenseTensor`] to compress.
/// - `config`: [`TtConfig`] specifying the target relative tolerance `rel_tol`, optional bond
///   rank caps (`max_rank` / `max_ranks`), and optional randomized SVD parameters.
///
/// # Returns
/// A GPU-resident [`TtTensor`] approximating `tensor`, with left-orthogonal cores
/// `G_0, ..., G_{N-2}` and all singular-value weight concentrated in `G_{N-1}`.
///
/// # Errors
/// - [`LibreSparseError::EmptyInput`] if `tensor` has zero dimensions or zero elements.
/// - [`LibreSparseError::InvalidConfig`] if `config.rel_tol` is negative or non-finite,
///   `config.max_rank == Some(0)`, or any entry of `config.max_ranks` is `0`.
/// - [`LibreSparseError::DimensionMismatch`] if `config.max_ranks` is non-empty and its length
///   is not `tensor.ndim() - 1`.
/// - Propagates any GPU SVD (`gesvd` / `rsvd_dense`) or device transfer errors.
///
/// # References
/// - Oseledets, I. V. (2011). "Tensor-Train Decomposition." *SIAM Journal on Scientific
///   Computing*, 33(5), 2295–2317 (Algorithm 1).
pub fn tt_svd<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    tensor: &DenseTensor<F>,
    config: &TtConfig,
) -> Result<TtTensor<F>> {
    crate::context::require_float_support::<F>(client, "tt_svd")?;
    let ndim = tensor.ndim();
    if ndim == 0 || tensor.is_empty() {
        return Err(LibreSparseError::EmptyInput("tt_svd"));
    }
    config.validate(ndim)?;
    if ndim == 1 {
        let core0 = tensor
            .reshape_view(&[1, tensor.shape()[0], 1])?
            .clone_device(client);
        return Ok(TtTensor {
            cores: vec![core0],
            shape: tensor.shape().to_vec(),
            ranks: vec![1, 1],
        });
    }

    let x_norm = tensor.frobenius_norm(client)?;
    let delta = if config.rel_tol > 0.0 && x_norm > 0.0 {
        config.rel_tol * x_norm / ((ndim - 1) as f64).sqrt()
    } else {
        0.0
    };

    let mut cores: Vec<DenseTensor<F>> = Vec::with_capacity(ndim);
    let mut ranks: Vec<usize> = Vec::with_capacity(ndim + 1);
    ranks.push(1);

    let mut cur = tensor.clone_device(client);
    let mut r_prev = 1usize;

    for k in 0..(ndim - 1) {
        let ik = tensor.shape()[k];
        let rows = r_prev * ik;
        let cols = cur.numel() / rows;
        let c_mat = cur.as_dense_view(rows, cols)?;
        let min_dim = rows.min(cols);
        let cap = config.bond_cap(k, min_dim);

        let use_rsvd = config.use_rsvd
            && (config.max_rank.is_some() || !config.max_ranks.is_empty())
            && cap + config.oversampling < min_dim;

        let (u_k, next_mat, r_next) = if use_rsvd {
            let rcfg = RsvdConfig {
                rank: cap,
                oversampling: config.oversampling,
                power_iters: config.power_iters,
                seed: config
                    .seed
                    .wrapping_add((k as u64).wrapping_mul(0x9E37_79B9)),
            };
            let res = rsvd_dense(client, &c_mat, &rcfg)?;
            let sv_host: Vec<f64> = res
                .singular_values
                .to_vec(client)?
                .into_iter()
                .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
                .collect();
            let r_sel = choose_truncation_rank(&sv_host, delta, cap);
            let u_sel = if r_sel < res.u.ncols() {
                slice_prefix_cols(client, &res.u, r_sel)
            } else {
                res.u
            };
            let c_next = scale_top_rows(client, &res.vt, &res.singular_values, r_sel);
            (u_sel, c_next, r_sel)
        } else {
            let svd = gesvd(client, SvdJob::Thin, &c_mat)?;
            let u_full = svd.u.expect("SvdJob::Thin produces U");
            let vt_full = svd.vt.expect("SvdJob::Thin produces Vt");
            let sv_host: Vec<f64> = svd
                .singular_values
                .to_vec(client)?
                .into_iter()
                .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
                .collect();
            let r_sel = choose_truncation_rank(&sv_host, delta, cap);
            let u_sel = if r_sel < u_full.ncols() {
                slice_prefix_cols(client, &u_full, r_sel)
            } else {
                u_full
            };
            let c_next = scale_top_rows(client, &vt_full, &svd.singular_values, r_sel);
            (u_sel, c_next, r_sel)
        };

        cores.push(DenseTensor::from_packed_dense(
            &u_k,
            vec![r_prev, ik, r_next],
        )?);
        ranks.push(r_next);
        // Zero-copy reshape of c_next (r_next x cols) for the next mode!
        cur = DenseTensor::from_packed_dense(&next_mat, vec![r_next, cols])?;
        r_prev = r_next;
    }

    let last_dim = tensor.shape()[ndim - 1];
    let last_core = cur.reshape_view(&[r_prev, last_dim, 1])?;
    cores.push(last_core);
    ranks.push(1);

    Ok(TtTensor {
        cores,
        shape: tensor.shape().to_vec(),
        ranks,
    })
}

/// Re-compresses an existing [`TtTensor`] directly in compressed TT format via TT-Rounding.
///
/// Performs a two-pass sweep on GPU without ever materializing the full `N`-way tensor,
/// costing `O(N I r³)` flops:
/// 1. **Right-to-left QR orthogonalization**: Makes cores `G_{N-1}, ..., G_1` right-orthogonal
///    and absorbs each triangular factor into the preceding core, so `‖G_0‖_F = ‖X‖_F`.
/// 2. **Left-to-right SVD truncation**: Computes a thin SVD ([`gesvd`]) of each core `G_k`
///    (reshaped as `(r_k · I_k) × r_{k+1}`), truncating singular values using per-bond
///    threshold `δ = (ε / √(N - 1)) · ‖X‖_F` and any configured bond rank caps, and absorbs
///    `Σ_k V_kᵀ` into `G_{k+1}`.
///
/// Commonly used after TT algebraic operations (addition, Hadamard product, or operator
/// application) that inflate internal bond ranks.
///
/// # Parameters
/// - `client`: CubeCL compute client used to run GPU QR, SVD, and GEMM kernels.
/// - `tt`: Existing GPU-resident [`TtTensor`] to re-compress.
/// - `config`: [`TtConfig`] specifying the target relative tolerance `rel_tol` and optional
///   bond rank caps (`max_rank` / `max_ranks`).
///
/// # Returns
/// A new GPU-resident [`TtTensor`] with reduced bond ranks satisfying `‖tt - rounded‖_F ≤
/// config.rel_tol · ‖tt‖_F` when bond ranks are uncapped.
///
/// # Errors
/// - [`LibreSparseError::EmptyInput`] if `tt` has zero modes (`tt.ndim() == 0`).
/// - [`LibreSparseError::InvalidConfig`] if `config.rel_tol` is negative or non-finite,
///   `config.max_rank == Some(0)`, or any entry of `config.max_ranks` is `0`.
/// - [`LibreSparseError::DimensionMismatch`] if `config.max_ranks` is non-empty and its length
///   is not `tt.ndim() - 1`.
/// - Propagates any GPU QR, SVD, or GEMM errors.
///
/// # References
/// - Oseledets, I. V. (2011). "Tensor-Train Decomposition." *SIAM Journal on Scientific
///   Computing*, 33(5), 2295–2317 (Algorithm 2).
pub fn tt_round<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    tt: &TtTensor<F>,
    config: &TtConfig,
) -> Result<TtTensor<F>> {
    crate::context::require_float_support::<F>(client, "tt_round")?;
    let ndim = tt.ndim();
    if ndim == 0 {
        return Err(LibreSparseError::EmptyInput("tt_round"));
    }
    config.validate(ndim)?;
    if ndim == 1 {
        return Ok(TtTensor {
            cores: vec![tt.cores[0].clone_device(client)],
            shape: tt.shape.clone(),
            ranks: tt.ranks.clone(),
        });
    }

    let mut cores: Vec<DenseTensor<F>> = tt.cores.iter().map(|c| c.clone_device(client)).collect();
    let mut ranks = tt.ranks.clone();

    // Pass 1: Right-to-left QR orthogonalization (makes cores 1..N-1 right-orthogonal)
    for k in (1..ndim).rev() {
        let rk = ranks[k];
        let ik = tt.shape[k];
        let rk1 = ranks[k + 1];
        let cols_k = ik * rk1;

        let g_wide = cores[k].as_dense_view(rk, cols_k)?;
        let mut gt = dense_transpose_gpu(client, &g_wide); // cols_k x rk
        let tau = geqrf(client, &mut gt)?;
        let r_upper = extract_upper_rect_r(client, &gt); // r_new x rk
        let r_new = r_upper.nrows();

        // Build explicit thin Q (cols_k x r_new) via ormqr on [I_{r_new}; 0]
        let mut q_eye = if r_new > 0 {
            let mut pad_host = vec![F::new(0.0); cols_k * r_new];
            for j in 0..r_new {
                pad_host[j + j * cols_k] = F::new(1.0);
            }
            DenseMatrix::from_col_major(client, cols_k, r_new, &pad_host)?
        } else {
            DenseMatrix::zeros(client, cols_k, r_new)
        };
        ormqr(client, Transpose::NoTrans, &gt, &tau, &mut q_eye)?;
        let qt = dense_transpose_gpu(client, &q_eye); // r_new x cols_k
        cores[k] = DenseTensor::from_packed_dense(&qt, vec![r_new, ik, rk1])?;

        // Absorb R^T into core k-1: G_{k-1} <- G_{k-1} * R^T
        let prev_rows = ranks[k - 1] * tt.shape[k - 1];
        let g_prev = cores[k - 1].as_dense_view(prev_rows, rk)?;
        let mut merged = DenseMatrix::<F>::zeros(client, prev_rows, r_new);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::Trans,
            F::new(1.0),
            &g_prev,
            &r_upper,
            F::new(0.0),
            &mut merged,
        )?;
        cores[k - 1] =
            DenseTensor::from_packed_dense(&merged, vec![ranks[k - 1], tt.shape[k - 1], r_new])?;
        ranks[k] = r_new;
    }

    // Exact Frobenius norm is now ||cores[0]||_F
    let x_norm = cores[0].frobenius_norm(client)?;
    let delta = if config.rel_tol > 0.0 && x_norm > 0.0 {
        config.rel_tol * x_norm / ((ndim - 1) as f64).sqrt()
    } else {
        0.0
    };

    // Pass 2: Left-to-right SVD truncation sweep
    for k in 0..(ndim - 1) {
        let rk = ranks[k];
        let ik = tt.shape[k];
        let rk1 = ranks[k + 1];
        let rows = rk * ik;
        let g_tall = cores[k].as_dense_view(rows, rk1)?;
        let svd = gesvd(client, SvdJob::Thin, &g_tall)?;
        let u_full = svd.u.expect("SvdJob::Thin produces U");
        let vt_full = svd.vt.expect("SvdJob::Thin produces Vt");
        let sv_host: Vec<f64> = svd
            .singular_values
            .to_vec(client)?
            .into_iter()
            .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
            .collect();

        let cap = config.bond_cap(k, rows.min(rk1));
        let r_new = choose_truncation_rank(&sv_host, delta, cap);
        let u_sel = if r_new < u_full.ncols() {
            slice_prefix_cols(client, &u_full, r_new)
        } else {
            u_full
        };
        let s_vt = scale_top_rows(client, &vt_full, &svd.singular_values, r_new); // r_new x rk1
        cores[k] = DenseTensor::from_packed_dense(&u_sel, vec![rk, ik, r_new])?;

        // Absorb s_vt into core k+1: G_{k+1} <- s_vt * G_{k+1}
        let next_cols = tt.shape[k + 1] * ranks[k + 2];
        let g_next = cores[k + 1].as_dense_view(rk1, next_cols)?;
        let mut merged = DenseMatrix::<F>::zeros(client, r_new, next_cols);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(1.0),
            &s_vt,
            &g_next,
            F::new(0.0),
            &mut merged,
        )?;
        cores[k + 1] =
            DenseTensor::from_packed_dense(&merged, vec![r_new, tt.shape[k + 1], ranks[k + 2]])?;
        ranks[k + 1] = r_new;
    }

    Ok(TtTensor {
        cores,
        shape: tt.shape.clone(),
        ranks,
    })
}
