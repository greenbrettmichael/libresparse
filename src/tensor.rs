//! Portable GPU Dense Tensor Container and Multilinear Tensor Decompositions.
//!
//! # Containers & Primitives
//! - **[`DenseTensor<R, F>`]**: Device-resident $N$-way tensor in column-major (Fortran) order
//!   matching [`DenseMatrix`] and Kolda & Bader (2009) conventions. Provides GPU mode-$n$
//!   unfolding ([`DenseTensor::unfold`]), folding ([`DenseTensor::fold`]), mode-$n$ tensor-matrix
//!   product ([`DenseTensor::ttm`]), multi-mode contraction ([`DenseTensor::ttm_chain`]),
//!   Frobenius norm, and zero-copy 2D matrix/vector views.
//! - **[`mttkrp`]**: Progressive dimension-tree GPU Matricized Tensor Times Khatri–Rao Product
//!   (MTTKRP) for arbitrary tensor order $N \ge 2$, using zero-copy BLAS-3 GEMM for the largest
//!   outer contraction followed by portable mode-reduction kernels (zero Khatri–Rao materialization).
//!
//! # Decompositions
//! - **Tucker / ST-HOSVD & HOOI** ([`hosvd`], [`hosvd_with_config`], [`tucker_hooi`],
//!   [`TuckerConfig`], [`TuckerDecomposition`]): Sequentially truncated HOSVD and Higher-Order
//!   Orthogonal Iteration reusing GPU [`gesvd`] / [`rsvd_dense`].
//! - **CP-ALS** ([`cp_als`], [`CpConfig`], [`CpInit`], [`CpDecomposition`]): Canonical Polyadic
//!   decomposition via progressive GPU MTTKRP, high-precision Gram normal equations, and $O(I R + R^2)$
//!   exact fit tracking without full reconstruction.
//! - **Tensor-Train SVD & Rounding** ([`tt_svd`], [`tt_round`], [`TtConfig`], [`TtTensor`]):
//!   Oseledets (2011) sequential SVD compression and QR+SVD compressed-format rounding with
//!   zero-copy column-major bond reshaping.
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
    src: &Array<F>,
    dst: &mut Array<F>,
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

/// Mode-`n` folding (exact inverse of [`tensor_unfold_kernel`]):
/// column-major `src` of shape `i_n x (i_before * i_after)` ->
/// column-major tensor `dst` of logical shape `(i_before, i_n, i_after)`.
#[cube(launch_unchecked)]
fn tensor_fold_kernel<F: Float>(
    src: &Array<F>,
    dst: &mut Array<F>,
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
    src: &Array<F>,
    dst: &mut Array<F>,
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
    src: &Array<F>,
    scales: &Array<F>,
    dst: &mut Array<F>,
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
    src: &Array<F>,
    scales: &Array<F>,
    dst: &mut Array<F>,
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
    src: &Array<F>,
    factor: &Array<F>,
    dst: &mut Array<F>,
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
        let mut acc = F::new(0.0);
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
    src: &Array<F>,
    factor: &Array<F>,
    dst: &mut Array<F>,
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
        let mut acc = F::new(0.0);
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
    a: &Array<F>,
    b: &Array<F>,
    dst: &mut Array<F>,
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
    qr: &Array<F>,
    r_out: &mut Array<F>,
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
            F::new(0.0)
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

/// Device-resident $N$-way dense tensor stored in column-major (Fortran) order.
///
/// Element $(i_0, i_1, \dots, i_{N-1})$ resides at linear index
/// $\sum_{k=0}^{N-1} i_k \prod_{m < k} I_m$, matching [`DenseMatrix`] when $N = 2$ and
/// Kolda & Bader (2009) tensor unfolding conventions.
pub struct DenseTensor<R: Runtime, F: Float> {
    handle: Handle,
    shape: Vec<usize>,
    numel: usize,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float> DenseTensor<R, F> {
    /// Dimensions `[I_0, I_1, ..., I_{N-1}]`.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of modes (order $N$).
    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Total number of elements $\prod_{k=0}^{N-1} I_k$.
    #[inline]
    pub fn numel(&self) -> usize {
        self.numel
    }

    /// Returns `true` if any dimension is zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.numel == 0
    }

    /// Column-major strides `[1, I_0, I_0 * I_1, ...]`.
    pub fn strides(&self) -> Vec<usize> {
        let mut s = Vec::with_capacity(self.shape.len());
        let mut acc = 1usize;
        for &d in &self.shape {
            s.push(acc);
            acc = acc.saturating_mul(d);
        }
        s
    }

    /// Underlying CubeCL buffer handle.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn handle(&self) -> &Handle {
        &self.handle
    }

    /// Construct a CubeCL [`ArrayArg`] referencing this tensor's device buffer.
    #[inline]
    pub fn as_array_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.handle.clone(), self.numel.max(1)) }
    }

    /// Zero-copy view of this tensor's buffer as a tightly-packed `nrows x ncols` [`DenseMatrix`]
    /// (`nrows * ncols == numel`).
    pub fn as_dense_view(&self, nrows: usize, ncols: usize) -> Result<DenseMatrix<R, F>> {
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

    /// Zero-copy reshape of this tensor into a new shape with the same total element count.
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

    /// Zero-copy view of this tensor's underlying buffer as a flat [`DeviceVec`].
    pub fn as_vec_view(&self) -> DeviceVec<R, F> {
        DeviceVec::from_handle_len(self.handle.clone(), self.numel)
    }

    /// Wrap an existing tightly-packed [`DenseMatrix`] (`ld == nrows`) zero-copy as a tensor of
    /// shape `shape` (`prod(shape) == nrows * ncols`).
    pub(crate) fn from_packed_dense(mat: &DenseMatrix<R, F>, shape: Vec<usize>) -> Result<Self> {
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

impl<R: Runtime, F: Float + CubeElement> DenseTensor<R, F> {
    /// Allocate an uninitialized tensor on GPU.
    pub fn uninit(client: &ComputeClient<R>, shape: &[usize]) -> Result<Self> {
        let numel = checked_numel(shape)?;
        let handle = client.empty(numel.max(1) * size_of::<F>());
        Ok(Self {
            handle,
            shape: shape.to_vec(),
            numel,
            _marker: PhantomData,
        })
    }

    /// Allocate a zero-filled tensor on GPU.
    pub fn zeros(client: &ComputeClient<R>, shape: &[usize]) -> Result<Self> {
        let numel = checked_numel(shape)?;
        let v = DeviceVec::<R, F>::zeros(client, numel);
        Ok(Self {
            handle: v.handle().clone(),
            shape: shape.to_vec(),
            numel,
            _marker: PhantomData,
        })
    }

    /// Upload a column-major (Fortran-order) host slice into a GPU [`DenseTensor`].
    pub fn from_slice(client: &ComputeClient<R>, shape: &[usize], data: &[F]) -> Result<Self> {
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

    /// Upload a row-major (C/NumPy-order) host slice into a column-major GPU [`DenseTensor`].
    pub fn from_row_major_slice(
        client: &ComputeClient<R>,
        shape: &[usize],
        data: &[F],
    ) -> Result<Self> {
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

    /// Wrap a [`DenseMatrix`] as a 2D [`DenseTensor`] (zero-copy if tightly packed, else copies on GPU).
    pub fn from_dense(client: &ComputeClient<R>, mat: &DenseMatrix<R, F>) -> Self {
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
    pub fn to_vec(&self, client: &ComputeClient<R>) -> Result<Vec<F>> {
        self.as_vec_view().to_vec(client)
    }

    /// Download the tensor to a row-major (C/NumPy-order) host `Vec<F>`.
    pub fn to_row_major_vec(&self, client: &ComputeClient<R>) -> Result<Vec<F>> {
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
    pub fn clone_device(&self, client: &ComputeClient<R>) -> Self {
        let cloned_vec = self.as_vec_view().clone_device(client);
        Self {
            handle: cloned_vec.handle().clone(),
            shape: self.shape.clone(),
            numel: self.numel,
            _marker: PhantomData,
        }
    }

    /// Mode-`n` unfolding (matricization) on GPU: returns a tightly-packed column-major
    /// [`DenseMatrix`] $X_{(n)}$ of shape `shape[mode] x (numel / shape[mode])`.
    ///
    /// For `mode == 0`, this is an $O(1)$ GPU copy (or contiguous layout without permutation).
    pub fn unfold(&self, client: &ComputeClient<R>, mode: usize) -> Result<DenseMatrix<R, F>> {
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
            return Ok(DenseMatrix::from_handle_packed(
                cloned.handle,
                i_n,
                ncols,
            ));
        }
        let out = DenseMatrix::<R, F>::uninit(client, i_n, ncols);
        if self.numel > 0 {
            let (cc, cd) = launch_config_1d(self.numel);
            unsafe {
                tensor_unfold_kernel::launch_unchecked::<F, R>(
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

    /// Inverse mode-`n` unfolding (folding) on GPU: converts a column-major matrix `mat` of shape
    /// `shape[mode] x (prod(shape) / shape[mode])` back into a [`DenseTensor`] of shape `shape`.
    pub fn fold(
        client: &ComputeClient<R>,
        mat: &DenseMatrix<R, F>,
        mode: usize,
        shape: &[usize],
    ) -> Result<Self> {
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
                tensor_fold_kernel::launch_unchecked::<F, R>(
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

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> DenseTensor<R, F> {
    /// Compute the Frobenius norm $\|\mathcal{X}\|_F$ entirely on GPU.
    pub fn frobenius_norm(&self, client: &ComputeClient<R>) -> Result<f64> {
        if self.numel == 0 {
            return Ok(0.0);
        }
        let v = self.as_vec_view();
        let nrm = nrm2(client, &v)?;
        Ok(num_traits::ToPrimitive::to_f64(&nrm).unwrap_or(0.0))
    }

    /// Compute relative Frobenius error $\|\mathcal{X} - \mathcal{Y}\|_F / \|\mathcal{X}\|_F$ on GPU.
    pub fn relative_error(&self, client: &ComputeClient<R>, other: &Self) -> Result<f64> {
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

    /// Mode-`n` tensor-matrix product $\mathcal{Y} = \mathcal{X} \times_n \operatorname{op}(M)$ on GPU.
    ///
    /// - If `trans == Transpose::NoTrans`: `mat` has shape `J x I_n`, replacing `shape[mode]` with `J`.
    /// - If `trans == Transpose::Trans`: `mat` has shape `I_n x J`, contracting with $M^T$ (`J x I_n`),
    ///   replacing `shape[mode]` with `J`.
    ///
    /// Modes `0` and `ndim - 1` execute as a single zero-copy BLAS-3 `gemm` with no unfold/fold copies.
    pub fn ttm(
        &self,
        client: &ComputeClient<R>,
        mode: usize,
        mat: &DenseMatrix<R, F>,
        trans: Transpose,
    ) -> Result<Self> {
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
            let mut y_mat = DenseMatrix::<R, F>::zeros(client, j_out, i_after);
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
            let mut y_mat = DenseMatrix::<R, F>::zeros(client, i_before, j_out);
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
        let mut y_unf = DenseMatrix::<R, F>::zeros(client, j_out, x_unf.ncols());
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

    /// Multi-mode tensor-matrix chain contraction:
    /// $\mathcal{Y} = \mathcal{X} \times_{m \ne \text{skip\_mode}} \operatorname{op}(U_m)$.
    ///
    /// Contracts modes in greedy order of largest dimension reduction ($R_m / I_m$ smallest first)
    /// to minimize intermediate tensor volume and FLOPs.
    pub fn ttm_chain(
        &self,
        client: &ComputeClient<R>,
        factors: &[DenseMatrix<R, F>],
        skip_mode: Option<usize>,
        trans: Transpose,
    ) -> Result<Self> {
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

fn slice_prefix_cols<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &DenseMatrix<R, F>,
    k: usize,
) -> DenseMatrix<R, F> {
    let m = src.nrows();
    let dst = DenseMatrix::<R, F>::uninit(client, m, k);
    let total = m * k;
    if total > 0 {
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            copy_prefix_cols_kernel::launch_unchecked::<F, R>(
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

fn scale_top_rows<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &DenseMatrix<R, F>,
    scales: &DeviceVec<R, F>,
    k: usize,
) -> DenseMatrix<R, F> {
    let ncols = src.ncols();
    let dst = DenseMatrix::<R, F>::uninit(client, k, ncols);
    let total = k * ncols;
    if total > 0 {
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            scale_rows_slice_kernel::launch_unchecked::<F, R>(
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

fn scale_cols<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &DenseMatrix<R, F>,
    scales: &DeviceVec<R, F>,
) -> DenseMatrix<R, F> {
    let m = src.nrows();
    let k = src.ncols();
    let dst = DenseMatrix::<R, F>::uninit(client, m, k);
    let total = m * k;
    if total > 0 {
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            scale_cols_kernel::launch_unchecked::<F, R>(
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

fn extract_upper_rect_r<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    qr: &DenseMatrix<R, F>,
) -> DenseMatrix<R, F> {
    let m = qr.nrows();
    let n = qr.ncols();
    let k = m.min(n);
    let r_mat = DenseMatrix::<R, F>::uninit(client, k, n);
    let total = k * n;
    if total > 0 {
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            extract_upper_rect_r_kernel::launch_unchecked::<F, R>(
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
fn left_singular_vectors<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    rank: usize,
    use_rsvd: bool,
    oversampling: usize,
    power_iters: usize,
    seed: u64,
) -> Result<(DenseMatrix<R, F>, Vec<f64>)> {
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
/// $\sum_{i \ge r} \sigma_i^2 \le \delta^2$.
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
    let max_diag = (0..r)
        .map(|i| a[i + i * r].abs())
        .fold(0.0f64, f64::max);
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

/// Configuration for Tucker decomposition ([`hosvd_with_config`], [`tucker_hooi`]).
#[derive(Debug, Clone)]
pub struct TuckerConfig {
    /// Target multilinear ranks `[R_0, R_1, ..., R_{N-1}]`.
    ///
    /// If empty (or any entry is `0` while `rel_tol` is `Some`), ST-HOSVD selects each mode rank
    /// adaptively to meet `rel_tol`.
    pub ranks: Vec<usize>,
    /// Optional relative Frobenius truncation tolerance $\varepsilon$ for adaptive rank selection
    /// in ST-HOSVD (`None` uses exact `ranks`).
    pub rel_tol: Option<f64>,
    /// Maximum alternating sweeps for [`tucker_hooi`] (default: `50`).
    pub max_iters: usize,
    /// Relative core-norm convergence tolerance for [`tucker_hooi`] (default: `1e-6`).
    pub tol: f64,
    /// Use GPU randomized SVD ([`rsvd_dense`]) instead of exact [`gesvd`] when
    /// `rank + oversampling < min(m, n)` (default: `false`).
    pub use_rsvd: bool,
    /// Randomized SVD oversampling columns $p$ when `use_rsvd == true` (default: `8`).
    pub oversampling: usize,
    /// Randomized SVD power iterations $q$ when `use_rsvd == true` (default: `1`).
    pub power_iters: usize,
    /// Deterministic PRNG seed for randomized SVD (default: `0x5EED_70C8_0000_0001`).
    pub seed: u64,
}

impl TuckerConfig {
    /// Create a fixed-rank Tucker configuration with exact GPU SVD.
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

    /// Set maximum HOOI iterations.
    pub fn with_max_iters(mut self, max_iters: usize) -> Self {
        self.max_iters = max_iters;
        self
    }

    /// Set HOOI convergence tolerance.
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Enable or disable GPU randomized SVD (`rsvd_dense`) for mode factor extraction.
    pub fn with_rsvd(mut self, use_rsvd: bool) -> Self {
        self.use_rsvd = use_rsvd;
        self
    }

    /// Set randomized SVD seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// GPU-resident Tucker decomposition $\mathcal{X} \approx \mathcal{G} \times_0 U_0 \times_1 \dots \times_{N-1} U_{N-1}$.
pub struct TuckerDecomposition<R: Runtime, F: Float> {
    /// Compressed core tensor $\mathcal{G}$ of shape `[R_0, ..., R_{N-1}]`.
    pub core: DenseTensor<R, F>,
    /// Orthonormal factor matrices $U_n \in \mathbb{R}^{I_n \times R_n}$ ($U_n^T U_n = I_{R_n}$).
    pub factors: Vec<DenseMatrix<R, F>>,
    /// Number of HOOI alternating sweeps executed (`0` for direct ST-HOSVD).
    pub iterations: usize,
    /// `true` if HOOI met its convergence tolerance (always `true` for ST-HOSVD).
    pub converged: bool,
    /// Relative Frobenius approximation error $\|\mathcal{X} - \hat{\mathcal{X}}\|_F / \|\mathcal{X}\|_F$.
    pub rel_error: f64,
}

impl<R: Runtime, F: Float> TuckerDecomposition<R, F> {
    /// Original tensor shape `[I_0, ..., I_{N-1}]`.
    pub fn shape(&self) -> Vec<usize> {
        self.factors.iter().map(DenseMatrix::nrows).collect()
    }

    /// Multilinear core ranks `[R_0, ..., R_{N-1}]`.
    pub fn ranks(&self) -> &[usize] {
        self.core.shape()
    }

    /// Compression ratio $\frac{\prod_n I_n}{\prod_n R_n + \sum_n I_n R_n}$.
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

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> TuckerDecomposition<R, F> {
    /// Reconstruct the full dense tensor $\hat{\mathcal{X}} = \mathcal{G} \times_0 U_0 \dots \times_{N-1} U_{N-1}$ on GPU.
    pub fn reconstruct(&self, client: &ComputeClient<R>) -> Result<DenseTensor<R, F>> {
        self.core
            .ttm_chain(client, &self.factors, None, Transpose::NoTrans)
    }
}

/// Sequentially Truncated Higher-Order SVD (ST-HOSVD) with fixed multilinear ranks `ranks`.
pub fn hosvd<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    tensor: &DenseTensor<R, F>,
    ranks: &[usize],
) -> Result<TuckerDecomposition<R, F>> {
    hosvd_with_config(client, tensor, &TuckerConfig::new(ranks.to_vec()))
}

/// Sequentially Truncated Higher-Order SVD (ST-HOSVD) with full [`TuckerConfig`] control
/// (fixed ranks, adaptive `rel_tol` truncation, and optional GPU `rsvd`).
pub fn hosvd_with_config<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    tensor: &DenseTensor<R, F>,
    config: &TuckerConfig,
) -> Result<TuckerDecomposition<R, F>> {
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
    let mut factors: Vec<DenseMatrix<R, F>> = Vec::with_capacity(ndim);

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
                seed: config.seed.wrapping_add((mode as u64).wrapping_mul(0x9E37_79B9)),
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

/// Higher-Order Orthogonal Iteration (HOOI) initialized from ST-HOSVD for best low multilinear
/// rank approximation on GPU (De Lathauwer–De Moor–Vandewalle 2000).
pub fn tucker_hooi<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    tensor: &DenseTensor<R, F>,
    config: &TuckerConfig,
) -> Result<TuckerDecomposition<R, F>> {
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
/// $$M^{(n)} = X_{(n)} \left(\bigodot_{m \ne n} A^{(m)}\right) \in \mathbb{R}^{I_n \times R}.$$
///
/// Uses progressive mode contraction: the first contraction executes as a zero-copy BLAS-3 GPU
/// `gemm`, and each remaining mode contracts via a lightweight 3-buffer GPU kernel without ever
/// materializing the full Khatri–Rao product or unfolding the tensor.
pub fn mttkrp<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    tensor: &DenseTensor<R, F>,
    factors: &[DenseMatrix<R, F>],
    mode: usize,
) -> Result<DenseMatrix<R, F>> {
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
        let mut out = DenseMatrix::<R, F>::zeros(client, i_mode, rank);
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
        let mut cur_mat = DenseMatrix::<R, F>::zeros(client, i_rest, rank);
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

        let mut active_dims: Vec<(usize, usize)> = (0..ndim - 1)
            .map(|m| (m, tensor.shape()[m]))
            .collect();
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
            let next_buf = DenseMatrix::<R, F>::uninit(client, next_rows, rank);
            let total = next_rows * rank;
            if total > 0 {
                let (cc, cd) = launch_config_1d(total);
                unsafe {
                    contract_mode_r_outer_kernel::launch_unchecked::<F, R>(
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
        let mut cur_mat = DenseMatrix::<R, F>::zeros(client, rank, i_rest);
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

        let mut active_dims: Vec<(usize, usize)> = (1..ndim)
            .map(|m| (m, tensor.shape()[m]))
            .collect();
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
            let next_buf = DenseMatrix::<R, F>::uninit(client, rank, next_cols);
            let total = rank * next_cols;
            if total > 0 {
                let (cc, cd) = launch_config_1d(total);
                unsafe {
                    contract_mode_r_inner_kernel::launch_unchecked::<F, R>(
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

/// Initialization strategy for [`cp_als`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpInit {
    /// Deterministic leading singular vectors along each mode (with Gaussian completion if `rank > I_n`).
    Hosvd,
    /// Deterministic GPU Gaussian random factor matrices seeded by [`CpConfig::seed`].
    Random,
}

/// Configuration for Canonical Polyadic Alternating Least Squares ([`cp_als`]).
#[derive(Debug, Clone, Copy)]
pub struct CpConfig {
    /// Target CP rank $R \ge 1$.
    pub rank: usize,
    /// Maximum ALS sweeps (default: `200`).
    pub max_iters: usize,
    /// Relative fit-change stopping tolerance (default: `1e-6`).
    pub tol: f64,
    /// Factor initialization strategy (default: [`CpInit::Hosvd`]).
    pub init: CpInit,
    /// Small ridge regularization added to the $R \times R$ Gram normal equations (default: `1e-12`).
    pub regularization: f64,
    /// Deterministic PRNG seed (default: `0x5EED_C0DE_0000_0001`).
    pub seed: u64,
}

impl CpConfig {
    /// Create a default CP-ALS configuration for target `rank`.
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

    /// Set maximum ALS iterations.
    pub fn with_max_iters(mut self, max_iters: usize) -> Self {
        self.max_iters = max_iters;
        self
    }

    /// Set relative fit-change convergence tolerance.
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set factor initialization method.
    pub fn with_init(mut self, init: CpInit) -> Self {
        self.init = init;
        self
    }

    /// Set Gram ridge regularization.
    pub fn with_regularization(mut self, reg: f64) -> Self {
        self.regularization = reg;
        self
    }

    /// Set deterministic PRNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// GPU-resident Canonical Polyadic (CP / Kruskal) decomposition:
/// $$\mathcal{X} \approx \sum_{r=0}^{R-1} \lambda_r\, a_r^{(0)} \circ a_r^{(1)} \circ \dots \circ a_r^{(N-1)}.$$
pub struct CpDecomposition<R: Runtime, F: Float> {
    /// Component weights $\lambda \in \mathbb{R}^R$ on GPU.
    pub weights: DeviceVec<R, F>,
    /// Unit-column-norm factor matrices $A^{(n)} \in \mathbb{R}^{I_n \times R}$ on GPU.
    pub factors: Vec<DenseMatrix<R, F>>,
    /// Number of ALS iterations executed.
    pub iterations: usize,
    /// `true` if relative fit change met `tol`.
    pub converged: bool,
    /// Goodness of fit $1 - \|\mathcal{X} - \hat{\mathcal{X}}\|_F / \|\mathcal{X}\|_F$.
    pub fit: f64,
    /// Relative Frobenius approximation error $\|\mathcal{X} - \hat{\mathcal{X}}\|_F / \|\mathcal{X}\|_F$.
    pub rel_error: f64,
}

impl<R: Runtime, F: Float> CpDecomposition<R, F> {
    /// Tensor shape `[I_0, ..., I_{N-1}]`.
    pub fn shape(&self) -> Vec<usize> {
        self.factors.iter().map(DenseMatrix::nrows).collect()
    }

    /// CP rank $R$.
    pub fn rank(&self) -> usize {
        self.weights.len()
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> CpDecomposition<R, F> {
    /// Reconstruct the full dense tensor $\hat{\mathcal{X}}$ on GPU via progressive Khatri–Rao + GEMM.
    pub fn reconstruct(&self, client: &ComputeClient<R>) -> Result<DenseTensor<R, F>> {
        let ndim = self.factors.len();
        if ndim == 0 {
            return Err(LibreSparseError::EmptyInput("CpDecomposition::reconstruct"));
        }
        let shape = self.shape();
        let rank = self.rank();
        let w0 = scale_cols(client, &self.factors[0], &self.weights);
        if ndim == 1 {
            // Sum columns of w0 into 1D tensor
            let ones = DenseMatrix::<R, F>::from_col_major(
                client,
                rank,
                1,
                &vec![F::new(1.0); rank],
            )?;
            let mut y = DenseMatrix::<R, F>::zeros(client, shape[0], 1);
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
            let next = DenseMatrix::<R, F>::uninit(client, m * n, rank);
            let total = m * n * rank;
            if total > 0 {
                let (cc, cd) = launch_config_1d(total);
                unsafe {
                    khatri_rao_kernel::launch_unchecked::<F, R>(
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
        let mut x_mat = DenseMatrix::<R, F>::zeros(client, shape[0], kr.nrows());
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

/// Compute $G = A^T A$ (`r x r`) on GPU and download as column-major `f64` host slice.
fn factor_gram_host<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
) -> Result<Vec<f64>> {
    let r = a.ncols();
    let mut g = DenseMatrix::<R, F>::zeros(client, r, r);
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
fn normalize_factor_cols<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    mat: &DenseMatrix<R, F>,
) -> Result<(DenseMatrix<R, F>, Vec<f64>)> {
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
    let inv_dev = DeviceVec::<R, F>::from_slice(client, &inv_scales);
    let normalized = scale_cols(client, mat, &inv_dev);
    Ok((normalized, norms))
}

/// Compute column-wise inner products $\sum_i A_{i, r} B_{i, r}$ for `r = 0..R` on GPU.
fn col_inner_products_host<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    b: &DenseMatrix<R, F>,
) -> Result<Vec<f64>> {
    // Diagonal of A^T * B
    let r = a.ncols();
    let mut prod = DenseMatrix::<R, F>::zeros(client, r, r);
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

/// Canonical Polyadic Alternating Least Squares (CP-ALS) decomposition on GPU.
///
/// Uses progressive GPU [`mttkrp`] (BLAS-3 GEMM + lightweight reduction kernels), high-precision
/// Gram normal equations, and $O(I R + R^2)$ exact fit evaluation without reconstructing the full
/// tensor at each iteration.
pub fn cp_als<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    tensor: &DenseTensor<R, F>,
    config: &CpConfig,
) -> Result<CpDecomposition<R, F>> {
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
    let mut factors: Vec<DenseMatrix<R, F>> = Vec::with_capacity(ndim);
    for mode in 0..ndim {
        let dim = tensor.shape()[mode];
        let seed_m = config
            .seed
            .wrapping_add(((mode as u64) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let raw_fac = match config.init {
            CpInit::Random => random_gaussian_matrix::<R, F>(client, dim, rank, seed_m),
            CpInit::Hosvd => {
                if mode == 0 {
                    // Mode 0 is updated first in ALS, so random initialization suffices and saves an SVD!
                    random_gaussian_matrix::<R, F>(client, dim, rank, seed_m)
                } else {
                    let unf = tensor.unfold(client, mode)?;
                    let svd_r = rank.min(dim).min(unf.ncols());
                    let (u, _) =
                        left_singular_vectors(client, &unf, svd_r, false, 8, 1, seed_m)?;
                    if svd_r == rank {
                        u
                    } else {
                        // Pad extra columns with deterministic Gaussian vectors when rank > dim
                        let u_host = u.to_col_major_vec(client)?;
                        let pad = random_gaussian_matrix::<R, F>(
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
            let mut a_unnorm = DenseMatrix::<R, F>::zeros(client, tensor.shape()[mode], rank);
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
#[derive(Debug, Clone)]
pub struct TtConfig {
    /// Target relative Frobenius approximation accuracy $\varepsilon$ (default: `1e-6`).
    pub rel_tol: f64,
    /// Optional uniform maximum TT bond rank across all $N - 1$ bonds (`None` = uncapped).
    pub max_rank: Option<usize>,
    /// Optional per-bond rank caps `[R_1, ..., R_{N-1}]` (overrides `max_rank` when non-empty).
    pub max_ranks: Vec<usize>,
    /// Use GPU randomized SVD (`rsvd_dense`) when a bond cap is specified and
    /// `max_rank + oversampling < min(m, n)` (default: `false`).
    pub use_rsvd: bool,
    /// Oversampling columns for randomized SVD (default: `8`).
    pub oversampling: usize,
    /// Power iterations for randomized SVD (default: `1`).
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
    /// Create a tolerance-driven TT configuration.
    pub fn with_rel_tol(rel_tol: f64) -> Self {
        Self {
            rel_tol,
            ..Default::default()
        }
    }

    /// Set a uniform maximum TT bond rank.
    pub fn with_max_rank(mut self, max_rank: usize) -> Self {
        self.max_rank = Some(max_rank);
        self
    }

    /// Set explicit per-bond maximum ranks `[R_1, ..., R_{N-1}]`.
    pub fn with_max_ranks(mut self, max_ranks: Vec<usize>) -> Self {
        self.max_ranks = max_ranks;
        self
    }

    /// Enable or disable randomized SVD for bounded-rank TT compression.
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

/// GPU-resident Tensor-Train (TT / Matrix Product State) decomposition:
/// $$\mathcal{X}(i_0, \dots, i_{N-1}) = G_0[0, i_0, :] \, G_1[:, i_1, :] \cdots G_{N-1}[:, i_{N-1}, 0].$$
///
/// Each core $G_k$ is stored as a 3D [`DenseTensor`] of shape `[r_k, I_k, r_{k+1}]` in column-major
/// order (`r_0 = r_N = 1`), enabling zero-copy bond reshaping and BLAS-3 GEMM contractions.
pub struct TtTensor<R: Runtime, F: Float> {
    /// 3D TT cores $G_0, \dots, G_{N-1}$, where `cores[k]` has shape `[r_k, I_k, r_{k+1}]`.
    pub cores: Vec<DenseTensor<R, F>>,
    /// Logical tensor shape `[I_0, ..., I_{N-1}]`.
    pub shape: Vec<usize>,
    /// TT bond ranks `[1, r_1, ..., r_{N-1}, 1]`.
    pub ranks: Vec<usize>,
}

impl<R: Runtime, F: Float> TtTensor<R, F> {
    /// Tensor order $N$.
    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Logical tensor dimensions `[I_0, ..., I_{N-1}]`.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// TT ranks `[1, r_1, ..., r_{N-1}, 1]`.
    #[inline]
    pub fn ranks(&self) -> &[usize] {
        &self.ranks
    }

    /// Maximum internal TT bond rank.
    pub fn max_rank(&self) -> usize {
        self.ranks.iter().copied().max().unwrap_or(1)
    }

    /// Total stored elements across all TT cores $\sum_k r_k I_k r_{k+1}$.
    pub fn stored_numel(&self) -> usize {
        self.cores.iter().map(DenseTensor::numel).sum()
    }

    /// Compression ratio $\frac{\prod_k I_k}{\sum_k r_k I_k r_{k+1}}$.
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

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> TtTensor<R, F> {
    /// Reconstruct the full dense tensor on GPU via sequential zero-copy BLAS-3 GEMM contractions.
    pub fn reconstruct(&self, client: &ComputeClient<R>) -> Result<DenseTensor<R, F>> {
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
            let mut next = DenseMatrix::<R, F>::zeros(client, left_dim, ik * rk1);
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

    /// Exact Frobenius norm $\|\mathcal{X}\|_F$ computed directly in TT format via right-to-left
    /// QR orthogonalization (without reconstructing the full tensor).
    pub fn frobenius_norm(&self, client: &ComputeClient<R>) -> Result<f64> {
        let ndim = self.cores.len();
        if ndim == 0 {
            return Ok(0.0);
        }
        let mut right_cores: Vec<DenseTensor<R, F>> =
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
            let mut merged = DenseMatrix::<R, F>::zeros(client, prev_rows, r_new);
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

    /// Exact inner product $\langle \mathcal{X}, \mathcal{Y} \rangle$ between two TT tensors of
    /// identical shape computed directly in compressed TT format without reconstruction.
    pub fn dot(&self, client: &ComputeClient<R>, other: &Self) -> Result<f64> {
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
        let mut e_mat = DenseMatrix::<R, F>::from_col_major(client, 1, 1, &[F::new(1.0)])?;
        for k in 0..ndim {
            let rx_k = self.ranks[k];
            let ry_k = other.ranks[k];
            let ik = self.shape[k];
            let rx_k1 = self.ranks[k + 1];
            let ry_k1 = other.ranks[k + 1];

            // W = E_k^T * Gx_k (ry_k x (ik * rx_k1)), reshaped zero-copy as (ry_k * ik) x rx_k1
            let gx_wide = self.cores[k].as_dense_view(rx_k, ik * rx_k1)?;
            let mut w_wide = DenseMatrix::<R, F>::zeros(client, ry_k, ik * rx_k1);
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
            let w_tall =
                DenseMatrix::from_handle_packed(w_wide.handle().clone(), ry_k * ik, rx_k1);

            // E_{k+1} = W^T * Gy_k_tall (rx_k1 x ry_k1)
            let gy_tall = other.cores[k].as_dense_view(ry_k * ik, ry_k1)?;
            let mut e_next = DenseMatrix::<R, F>::zeros(client, rx_k1, ry_k1);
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

/// Tensor-Train SVD (TT-SVD, Oseledets 2011 Algorithm 1) on GPU.
///
/// Compresses an $N$-way [`DenseTensor`] into [`TtTensor`] format with relative Frobenius accuracy
/// `config.rel_tol` and optional bond rank caps, using zero-copy column-major bond reshaping.
pub fn tt_svd<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    tensor: &DenseTensor<R, F>,
    config: &TtConfig,
) -> Result<TtTensor<R, F>> {
    let ndim = tensor.ndim();
    if ndim == 0 || tensor.is_empty() {
        return Err(LibreSparseError::EmptyInput("tt_svd"));
    }
    config.validate(ndim)?;
    if ndim == 1 {
        let core0 = tensor.reshape_view(&[1, tensor.shape()[0], 1])?.clone_device(client);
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

    let mut cores: Vec<DenseTensor<R, F>> = Vec::with_capacity(ndim);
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
                seed: config.seed.wrapping_add((k as u64).wrapping_mul(0x9E37_79B9)),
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

        cores.push(DenseTensor::from_packed_dense(&u_k, vec![r_prev, ik, r_next])?);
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

/// Tensor-Train Rounding (Oseledets 2011 Algorithm 2) on GPU.
///
/// Re-compresses an existing [`TtTensor`] to accuracy `config.rel_tol` and/or lower bond rank caps
/// directly in compressed TT format (right-to-left QR orthogonalization sweep followed by
/// left-to-right SVD truncation sweep), never materializing the full $N$-way tensor.
pub fn tt_round<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    tt: &TtTensor<R, F>,
    config: &TtConfig,
) -> Result<TtTensor<R, F>> {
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

    let mut cores: Vec<DenseTensor<R, F>> =
        tt.cores.iter().map(|c| c.clone_device(client)).collect();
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
        let mut merged = DenseMatrix::<R, F>::zeros(client, prev_rows, r_new);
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
        let mut merged = DenseMatrix::<R, F>::zeros(client, r_new, next_cols);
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
