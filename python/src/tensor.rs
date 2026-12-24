//! Python `PyO3` bindings for GPU Multilinear Algebra and Tensor Decompositions:
//! `DenseTensor`, `TuckerResult`, `CpResult`, `TtResult`, `hosvd`, `tucker_hooi`,
//! `mttkrp`, `cp_als`, `tt_svd`, and `tt_round`.
//!
//! Supports GPU-accelerated higher-order SVD (ST-HOSVD), Tucker HOOI, Canonical Polyadic
//! Alternating Least Squares (CP-ALS), and Tensor-Train (TT / MPS) compression and rounding.

#[cfg(feature = "cuda")]
use libresparse::CudaRuntime;
#[cfg(feature = "wgpu")]
use libresparse::WgpuRuntime;
use libresparse::{
    CpConfig, CpDecomposition, CpInit, DenseTensor, Transpose, TtConfig, TtTensor, TuckerConfig,
    TuckerDecomposition, cp_als as core_cp_als, hosvd_with_config, mttkrp as core_mttkrp,
    tt_round as core_tt_round, tt_svd as core_tt_svd, tucker_hooi as core_tucker_hooi,
};

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::{
    ClientHandle, DenseInner, Dtype, PyContext, PyDenseMatrix, PyDeviceVec, VecInner, map_err,
};

// ============================================================================
// Inner Enums
// ============================================================================

pub(crate) enum TensorInner {
    #[cfg(feature = "cuda")]
    CudaF32(DenseTensor<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(DenseTensor<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(DenseTensor<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(DenseTensor<WgpuRuntime, f64>),
}

enum TuckerInner {
    #[cfg(feature = "cuda")]
    CudaF32(TuckerDecomposition<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(TuckerDecomposition<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(TuckerDecomposition<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(TuckerDecomposition<WgpuRuntime, f64>),
}

enum CpInner {
    #[cfg(feature = "cuda")]
    CudaF32(CpDecomposition<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(CpDecomposition<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(CpDecomposition<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(CpDecomposition<WgpuRuntime, f64>),
}

enum TtInner {
    #[cfg(feature = "cuda")]
    CudaF32(TtTensor<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(TtTensor<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(TtTensor<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(TtTensor<WgpuRuntime, f64>),
}

fn check_f64_supported(ctx: &PyContext) -> PyResult<()> {
    if !ctx.handle.supports_f64() {
        return Err(PyValueError::new_err(
            "float64 is not supported on this backend (use cuda or wgpu-spirv, or pass float32)",
        ));
    }
    Ok(())
}

fn parse_cp_init(s: &str) -> PyResult<CpInit> {
    match s.to_ascii_lowercase().as_str() {
        "hosvd" | "svd" => Ok(CpInit::Hosvd),
        "random" | "rand" => Ok(CpInit::Random),
        other => Err(PyValueError::new_err(format!(
            "unknown CP init `{other}` (expected 'hosvd' or 'random')"
        ))),
    }
}

fn build_tt_config(
    rel_tol: f64,
    max_rank: Option<usize>,
    max_ranks: Option<Vec<usize>>,
    use_rsvd: bool,
    oversampling: usize,
    power_iters: usize,
    seed: Option<u64>,
) -> TtConfig {
    let mut cfg = TtConfig::with_rel_tol(rel_tol).with_rsvd(use_rsvd);
    if let Some(r) = max_rank {
        cfg = cfg.with_max_rank(r);
    }
    if let Some(rs) = max_ranks {
        cfg = cfg.with_max_ranks(rs);
    }
    cfg.oversampling = oversampling;
    cfg.power_iters = power_iters;
    if let Some(s) = seed {
        cfg.seed = s;
    }
    cfg
}

// ============================================================================
// PyDenseTensor
// ============================================================================

/// GPU-resident N-way dense tensor for multilinear algebra and tensor decompositions.
///
/// Stores an arbitrary-order real tensor ``T ∈ ℝ^(I₁ × I₂ × … × I_d)`` on the GPU
/// in column-major (Fortran) mode ordering for zero-copy BLAS-3 contractions and
/// matricizations, while automatically converting to and from standard NumPy
/// C-order (row-major) arrays in `from_numpy` and `to_numpy`.
///
/// Commonly used as the input and core representation for Tucker decompositions
/// (`hosvd`, `tucker_hooi`), Canonical Polyadic decompositions (`cp_als`),
/// Tensor-Train compression (`tt_svd`), mode-n products (`ttm`), and MTTKRP
/// kernels (`mttkrp`).
///
/// Attributes
/// ----------
/// shape : tuple[int, ...]
///     Tuple of mode dimensions ``(I₁, I₂, ..., I_d)``.
/// ndim : int
///     Tensor order (number of modes ``d``).
/// numel : int
///     Total number of scalar entries ``∏ I_k``.
/// dtype : str
///     Element data type, either ``'float32'`` or ``'float64'``.
#[pyclass(name = "DenseTensor")]
pub struct PyDenseTensor {
    pub(crate) ctx: PyContext,
    pub(crate) inner: TensorInner,
}

impl PyDenseTensor {
    fn shape_slice(&self) -> &[usize] {
        match &self.inner {
            #[cfg(feature = "cuda")]
            TensorInner::CudaF32(t) => t.shape(),
            #[cfg(feature = "cuda")]
            TensorInner::CudaF64(t) => t.shape(),
            #[cfg(feature = "wgpu")]
            TensorInner::WgpuF32(t) => t.shape(),
            #[cfg(feature = "wgpu-spirv")]
            TensorInner::WgpuF64(t) => t.shape(),
        }
    }

    fn dtype_str(&self) -> &'static str {
        match &self.inner {
            #[cfg(feature = "cuda")]
            TensorInner::CudaF32(_) => "float32",
            #[cfg(feature = "cuda")]
            TensorInner::CudaF64(_) => "float64",
            #[cfg(feature = "wgpu")]
            TensorInner::WgpuF32(_) => "float32",
            #[cfg(feature = "wgpu-spirv")]
            TensorInner::WgpuF64(_) => "float64",
        }
    }
}

#[pymethods]
impl PyDenseTensor {
    /// Allocate a zero-initialized GPU tensor of the given shape.
    ///
    /// Parameters
    /// ----------
    /// ctx : Context
    ///     GPU execution context on which to allocate the tensor.
    /// shape : Sequence[int]
    ///     Mode dimensions ``(I₁, I₂, ..., I_d)`` of the tensor.
    /// dtype : str, default='float64'
    ///     Element data type: ``'float64'`` (alias ``'f64'``) or
    ///     ``'float32'`` (alias ``'f32'``).
    ///
    /// Returns
    /// -------
    /// DenseTensor
    ///     Zero-initialized GPU tensor with the requested `shape` and `dtype`.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `dtype` is unrecognized or ``'float64'`` is requested on a WGPU
    ///     backend without `wgpu-spirv` FP64 support.
    /// RuntimeError
    ///     If `shape` is invalid (e.g., empty or zero-sized mode) or GPU
    ///     allocation fails.
    #[staticmethod]
    #[pyo3(signature = (ctx, shape, dtype="float64"))]
    fn zeros(ctx: PyContext, shape: Vec<usize>, dtype: &str) -> PyResult<Self> {
        let dt = Dtype::parse(dtype)?;
        if dt == Dtype::F64 {
            check_f64_supported(&ctx)?;
        }
        let inner = match (&*ctx.handle, dt) {
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F32) => {
                TensorInner::CudaF32(DenseTensor::zeros(client, &shape).map_err(map_err)?)
            }
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F64) => {
                TensorInner::CudaF64(DenseTensor::zeros(client, &shape).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F32) => {
                TensorInner::WgpuF32(DenseTensor::zeros(client, &shape).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F64) => {
                TensorInner::WgpuF64(DenseTensor::zeros(client, &shape).map_err(map_err)?)
            }
            #[cfg(not(feature = "wgpu-spirv"))]
            (ClientHandle::Wgpu { .. }, Dtype::F64) => {
                return Err(PyValueError::new_err("float64 requires cuda or wgpu-spirv"));
            }
        };
        Ok(Self { ctx, inner })
    }

    /// Upload an N-dimensional NumPy array (C-order) to the GPU as a `DenseTensor`.
    ///
    /// Automatically converts standard NumPy row-major (C-order) layout to the
    /// internal column-major GPU tensor layout while preserving the logical
    /// shape ``(I₁, I₂, ..., I_d)``.
    ///
    /// Parameters
    /// ----------
    /// ctx : Context
    ///     GPU execution context on which to allocate the tensor.
    /// array : numpy.ndarray
    ///     Input N-D NumPy array with dtype ``float64`` or ``float32``.
    ///
    /// Returns
    /// -------
    /// DenseTensor
    ///     GPU-resident tensor containing the uploaded values.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If `array` is not a ``float64`` or ``float32`` NumPy `ndarray`.
    /// ValueError
    ///     If `array` has dtype ``float64`` on a WGPU backend without
    ///     `wgpu-spirv` FP64 support.
    /// RuntimeError
    ///     If `array` has an invalid shape or host-to-device upload fails.
    #[staticmethod]
    fn from_numpy(ctx: PyContext, array: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(arr) = array.extract::<PyReadonlyArrayDyn<'_, f64>>() {
            check_f64_supported(&ctx)?;
            let shape: Vec<usize> = arr.shape().to_vec();
            let data: Vec<f64> = arr.as_array().iter().copied().collect();
            let inner = match &*ctx.handle {
                #[cfg(feature = "cuda")]
                ClientHandle::Cuda { client, .. } => TensorInner::CudaF64(
                    DenseTensor::from_row_major_slice(client, &shape, &data).map_err(map_err)?,
                ),
                #[cfg(feature = "wgpu-spirv")]
                ClientHandle::Wgpu { client, .. } => TensorInner::WgpuF64(
                    DenseTensor::from_row_major_slice(client, &shape, &data).map_err(map_err)?,
                ),
                #[cfg(all(feature = "wgpu", not(feature = "wgpu-spirv")))]
                ClientHandle::Wgpu { .. } => {
                    return Err(PyValueError::new_err("float64 requires cuda or wgpu-spirv"));
                }
            };
            return Ok(Self { ctx, inner });
        }
        if let Ok(arr) = array.extract::<PyReadonlyArrayDyn<'_, f32>>() {
            let shape: Vec<usize> = arr.shape().to_vec();
            let data: Vec<f32> = arr.as_array().iter().copied().collect();
            let inner = match &*ctx.handle {
                #[cfg(feature = "cuda")]
                ClientHandle::Cuda { client, .. } => TensorInner::CudaF32(
                    DenseTensor::from_row_major_slice(client, &shape, &data).map_err(map_err)?,
                ),
                #[cfg(feature = "wgpu")]
                ClientHandle::Wgpu { client, .. } => TensorInner::WgpuF32(
                    DenseTensor::from_row_major_slice(client, &shape, &data).map_err(map_err)?,
                ),
            };
            return Ok(Self { ctx, inner });
        }
        Err(PyTypeError::new_err(
            "expected a NumPy float64 or float32 ndarray",
        ))
    }

    /// Download this GPU tensor to a standard C-order NumPy `ndarray`.
    ///
    /// Converts from the internal GPU column-major layout back to standard
    /// NumPy row-major (C-order) memory layout with shape ``self.shape``.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     Contiguous NumPy array with shape ``self.shape`` and dtype
    ///     ``float32`` or ``float64``.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If device-to-host transfer fails.
    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let shape: Vec<usize> = self.shape_slice().to_vec();
        match (&self.inner, &*self.ctx.handle) {
            #[cfg(feature = "cuda")]
            (TensorInner::CudaF32(t), ClientHandle::Cuda { client, .. }) => {
                let data = t.to_row_major_vec(client).map_err(map_err)?;
                let arr = PyArray1::from_vec(py, data).reshape(shape)?;
                Ok(arr.into_any())
            }
            #[cfg(feature = "cuda")]
            (TensorInner::CudaF64(t), ClientHandle::Cuda { client, .. }) => {
                let data = t.to_row_major_vec(client).map_err(map_err)?;
                let arr = PyArray1::from_vec(py, data).reshape(shape)?;
                Ok(arr.into_any())
            }
            #[cfg(feature = "wgpu")]
            (TensorInner::WgpuF32(t), ClientHandle::Wgpu { client, .. }) => {
                let data = t.to_row_major_vec(client).map_err(map_err)?;
                let arr = PyArray1::from_vec(py, data).reshape(shape)?;
                Ok(arr.into_any())
            }
            #[cfg(feature = "wgpu-spirv")]
            (TensorInner::WgpuF64(t), ClientHandle::Wgpu { client, .. }) => {
                let data = t.to_row_major_vec(client).map_err(map_err)?;
                let arr = PyArray1::from_vec(py, data).reshape(shape)?;
                Ok(arr.into_any())
            }
            _ => unreachable!(),
        }
    }

    /// Tuple of mode dimensions ``(I₁, I₂, ..., I_d)``.
    ///
    /// Returns
    /// -------
    /// tuple[int, ...]
    ///     Size of the tensor along each mode.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.shape_slice())
    }

    /// Tensor order (number of modes ``d``).
    ///
    /// Returns
    /// -------
    /// int
    ///     Number of dimensions.
    #[getter]
    fn ndim(&self) -> usize {
        self.shape_slice().len()
    }

    /// Total number of scalar elements ``∏ I_k``.
    ///
    /// Returns
    /// -------
    /// int
    ///     Element count.
    #[getter]
    fn numel(&self) -> usize {
        self.shape_slice().iter().product()
    }

    /// Scalar element data type.
    ///
    /// Returns
    /// -------
    /// str
    ///     Either ``'float32'`` or ``'float64'``.
    #[getter]
    fn dtype(&self) -> &'static str {
        self.dtype_str()
    }

    /// Compute the mode-``mode`` matricization (unfolding) ``X_(mode)`` on GPU.
    ///
    /// Arranges the mode-``mode`` fibers of this tensor as columns of a GPU
    /// `DenseMatrix` of shape ``(I_mode, ∏_{k != mode} I_k)`` following the
    /// standard Kolda & Bader (2009) column ordering.
    ///
    /// Parameters
    /// ----------
    /// mode : int
    ///     0-based mode index ``0 <= mode < ndim`` to unfold along.
    ///
    /// Returns
    /// -------
    /// DenseMatrix
    ///     GPU-resident matricized tensor of shape ``(I_mode, numel // I_mode)``.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If `mode >= ndim` or GPU execution fails.
    ///
    /// References
    /// ----------
    /// Kolda, T. G., & Bader, B. W. (2009). "Tensor decompositions and
    /// applications." *SIAM Review*, 51(3), 455–500.
    fn unfold(&self, mode: usize) -> PyResult<PyDenseMatrix> {
        let inner = match (&self.inner, &*self.ctx.handle) {
            #[cfg(feature = "cuda")]
            (TensorInner::CudaF32(t), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF32(t.unfold(client, mode).map_err(map_err)?)
            }
            #[cfg(feature = "cuda")]
            (TensorInner::CudaF64(t), ClientHandle::Cuda { client, .. }) => {
                DenseInner::CudaF64(t.unfold(client, mode).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            (TensorInner::WgpuF32(t), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF32(t.unfold(client, mode).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            (TensorInner::WgpuF64(t), ClientHandle::Wgpu { client, .. }) => {
                DenseInner::WgpuF64(t.unfold(client, mode).map_err(map_err)?)
            }
            _ => unreachable!(),
        };
        Ok(PyDenseMatrix {
            ctx: self.ctx.clone(),
            inner,
        })
    }

    /// Fold a mode-``mode`` matricization back into an N-way `DenseTensor` on GPU.
    ///
    /// Exact inverse of `unfold(mode)`: reshapes and permutes a GPU
    /// `DenseMatrix` of shape ``(shape[mode], ∏_{k != mode} shape[k])`` back
    /// into a `DenseTensor` of shape `shape`.
    ///
    /// Parameters
    /// ----------
    /// mat : DenseMatrix
    ///     Mode-``mode`` unfolded matrix on GPU.
    /// mode : int
    ///     0-based mode index ``0 <= mode < len(shape)``.
    /// shape : Sequence[int]
    ///     Target tensor shape ``(I₁, I₂, ..., I_d)``.
    ///
    /// Returns
    /// -------
    /// DenseTensor
    ///     Folded GPU tensor with shape `shape` and the same dtype/backend as
    ///     `mat`.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If `mode` is out of bounds or `mat.shape` does not match the
    ///     unfolding dimensions of `shape`.
    #[staticmethod]
    fn fold(mat: &PyDenseMatrix, mode: usize, shape: Vec<usize>) -> PyResult<Self> {
        let inner = match (&mat.inner, &*mat.ctx.handle) {
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF32(m), ClientHandle::Cuda { client, .. }) => {
                TensorInner::CudaF32(DenseTensor::fold(client, m, mode, &shape).map_err(map_err)?)
            }
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF64(m), ClientHandle::Cuda { client, .. }) => {
                TensorInner::CudaF64(DenseTensor::fold(client, m, mode, &shape).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            (DenseInner::WgpuF32(m), ClientHandle::Wgpu { client, .. }) => {
                TensorInner::WgpuF32(DenseTensor::fold(client, m, mode, &shape).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            (DenseInner::WgpuF64(m), ClientHandle::Wgpu { client, .. }) => {
                TensorInner::WgpuF64(DenseTensor::fold(client, m, mode, &shape).map_err(map_err)?)
            }
            _ => unreachable!(),
        };
        Ok(Self {
            ctx: mat.ctx.clone(),
            inner,
        })
    }

    /// Compute the mode-``mode`` tensor-matrix product (TTM) on GPU.
    ///
    /// Contracts mode ``mode`` of this tensor with matrix ``M = op(mat)``:
    /// ``Y = X ×_{mode} M``, where ``op(mat) = mat`` if ``trans=False`` or
    /// ``matᵀ`` if ``trans=True``. If ``op(mat)`` has shape ``(J, I_mode)``,
    /// the output tensor has the same shape as `self` except dimension `mode`
    /// becomes ``J``.
    ///
    /// Parameters
    /// ----------
    /// mode : int
    ///     0-based mode index ``0 <= mode < ndim`` along which to contract.
    /// mat : DenseMatrix
    ///     Contraction matrix on the same GPU backend and dtype as `self`.
    ///     Must have ``mat.ncols == self.shape[mode]`` when ``trans=False``,
    ///     or ``mat.nrows == self.shape[mode]`` when ``trans=True``.
    /// trans : bool, default=False
    ///     If `True`, contract with ``matᵀ`` instead of ``mat``.
    ///
    /// Returns
    /// -------
    /// DenseTensor
    ///     Contracted GPU tensor with updated mode-``mode`` dimension.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `self` and `mat` have mismatched GPU backends or dtypes.
    /// RuntimeError
    ///     If `mode >= ndim`, dimensions do not conform, or GPU execution fails.
    ///
    /// References
    /// ----------
    /// Kolda, T. G., & Bader, B. W. (2009). "Tensor decompositions and
    /// applications." *SIAM Review*, 51(3), 455–500.
    #[pyo3(signature = (mode, mat, trans=false))]
    fn ttm(&self, mode: usize, mat: &PyDenseMatrix, trans: bool) -> PyResult<Self> {
        let tr = if trans {
            Transpose::Trans
        } else {
            Transpose::NoTrans
        };
        let inner = match (&self.inner, &mat.inner, &*self.ctx.handle) {
            #[cfg(feature = "cuda")]
            (
                TensorInner::CudaF32(t),
                DenseInner::CudaF32(m),
                ClientHandle::Cuda { client, .. },
            ) => TensorInner::CudaF32(t.ttm(client, mode, m, tr).map_err(map_err)?),
            #[cfg(feature = "cuda")]
            (
                TensorInner::CudaF64(t),
                DenseInner::CudaF64(m),
                ClientHandle::Cuda { client, .. },
            ) => TensorInner::CudaF64(t.ttm(client, mode, m, tr).map_err(map_err)?),
            #[cfg(feature = "wgpu")]
            (
                TensorInner::WgpuF32(t),
                DenseInner::WgpuF32(m),
                ClientHandle::Wgpu { client, .. },
            ) => TensorInner::WgpuF32(t.ttm(client, mode, m, tr).map_err(map_err)?),
            #[cfg(feature = "wgpu-spirv")]
            (
                TensorInner::WgpuF64(t),
                DenseInner::WgpuF64(m),
                ClientHandle::Wgpu { client, .. },
            ) => TensorInner::WgpuF64(t.ttm(client, mode, m, tr).map_err(map_err)?),
            _ => {
                return Err(PyValueError::new_err(
                    "tensor and matrix must have matching backend and dtype",
                ));
            }
        };
        Ok(Self {
            ctx: self.ctx.clone(),
            inner,
        })
    }

    /// Compute the Frobenius norm ``‖T‖_F = √(∑ T[i₁,…,i_d]²)`` on GPU.
    ///
    /// Returns
    /// -------
    /// float
    ///     Non-negative Frobenius norm as a Python ``float``.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If the GPU reduction fails.
    fn frobenius_norm(&self) -> PyResult<f64> {
        match (&self.inner, &*self.ctx.handle) {
            #[cfg(feature = "cuda")]
            (TensorInner::CudaF32(t), ClientHandle::Cuda { client, .. }) => {
                t.frobenius_norm(client).map_err(map_err)
            }
            #[cfg(feature = "cuda")]
            (TensorInner::CudaF64(t), ClientHandle::Cuda { client, .. }) => {
                t.frobenius_norm(client).map_err(map_err)
            }
            #[cfg(feature = "wgpu")]
            (TensorInner::WgpuF32(t), ClientHandle::Wgpu { client, .. }) => {
                t.frobenius_norm(client).map_err(map_err)
            }
            #[cfg(feature = "wgpu-spirv")]
            (TensorInner::WgpuF64(t), ClientHandle::Wgpu { client, .. }) => {
                t.frobenius_norm(client).map_err(map_err)
            }
            _ => unreachable!(),
        }
    }

    /// Compute the relative Frobenius error ``‖self - other‖_F / ‖self‖_F`` on GPU.
    ///
    /// Convenient for evaluating the reconstruction accuracy of `TuckerResult`,
    /// `CpResult`, and `TtResult` approximations against the original tensor.
    ///
    /// Parameters
    /// ----------
    /// other : DenseTensor
    ///     Comparison tensor with the same shape, dtype, and GPU backend as
    ///     `self`.
    ///
    /// Returns
    /// -------
    /// float
    ///     Relative Frobenius error ``‖self - other‖_F / ‖self‖_F``.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `self` and `other` have mismatched GPU backends or dtypes.
    /// RuntimeError
    ///     If tensor shapes differ or GPU execution fails.
    fn relative_error(&self, other: &Self) -> PyResult<f64> {
        match (&self.inner, &other.inner, &*self.ctx.handle) {
            #[cfg(feature = "cuda")]
            (
                TensorInner::CudaF32(a),
                TensorInner::CudaF32(b),
                ClientHandle::Cuda { client, .. },
            ) => a.relative_error(client, b).map_err(map_err),
            #[cfg(feature = "cuda")]
            (
                TensorInner::CudaF64(a),
                TensorInner::CudaF64(b),
                ClientHandle::Cuda { client, .. },
            ) => a.relative_error(client, b).map_err(map_err),
            #[cfg(feature = "wgpu")]
            (
                TensorInner::WgpuF32(a),
                TensorInner::WgpuF32(b),
                ClientHandle::Wgpu { client, .. },
            ) => a.relative_error(client, b).map_err(map_err),
            #[cfg(feature = "wgpu-spirv")]
            (
                TensorInner::WgpuF64(a),
                TensorInner::WgpuF64(b),
                ClientHandle::Wgpu { client, .. },
            ) => a.relative_error(client, b).map_err(map_err),
            _ => Err(PyValueError::new_err(
                "tensors must have matching backend and dtype",
            )),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "DenseTensor(shape={:?}, dtype='{}')",
            self.shape_slice(),
            self.dtype_str()
        )
    }
}

// ============================================================================
// PyTuckerResult
// ============================================================================

/// GPU-resident Tucker tensor decomposition: ``T ≈ G ×₁ U₁ ×₂ U₂ … ×_d U_d``.
///
/// Returned by `hosvd` and `tucker_hooi`. Represents a ``d``-way tensor ``T``
/// of shape ``(I₁, …, I_d)`` as a smaller ``d``-way core tensor ``G`` of shape
/// ``(R₁, …, R_d)`` multiplied along each mode ``n`` by an orthonormal factor
/// matrix ``U_n ∈ ℝ^(I_n × R_n)``. Widely used for multilinear dimensionality
/// reduction, scientific data compression, and denoising.
///
/// Attributes
/// ----------
/// shape : tuple of int
///     Shape ``(I₁, …, I_d)`` of the original tensor.
/// ranks : tuple of int
///     Multilinear Tucker ranks ``(R₁, …, R_d)`` (shape of `core`).
/// iterations : int
///     Number of HOOI sweeps performed (``0`` for single-pass ST-HOSVD).
/// converged : bool
///     Whether HOOI met its convergence tolerance (``True`` for ST-HOSVD).
/// compression_ratio : float
///     Ratio of original tensor element count to total stored Tucker entries
///     (core plus all factor matrices).
/// core : DenseTensor
///     GPU-resident core tensor ``G`` of shape `ranks`.
/// factors : list of DenseMatrix
///     Orthonormal mode factor matrices ``[U₁, …, U_d]`` on GPU, where
///     ``U_n`` has shape ``(I_n, R_n)``.
///
/// References
/// ----------
/// Kolda, T. G., & Bader, B. W. (2009). "Tensor decompositions and
/// applications." *SIAM Review*, 51(3), 455–500.
///
/// De Lathauwer, L., De Moor, B., & Vandewalle, J. (2000a). "A multilinear
/// singular value decomposition." *SIAM Journal on Matrix Analysis and
/// Applications*, 21(4), 1253–1278.
///
/// De Lathauwer, L., De Moor, B., & Vandewalle, J. (2000b). "On the best
/// rank-1 and rank-(R₁, R₂, …, R_N) approximation of higher-order tensors."
/// *SIAM Journal on Matrix Analysis and Applications*, 21(4), 1324–1342.
#[pyclass(name = "TuckerResult")]
pub struct PyTuckerResult {
    ctx: PyContext,
    inner: TuckerInner,
}

#[pymethods]
impl PyTuckerResult {
    /// Shape ``(I₁, …, I_d)`` of the original decomposed tensor.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let s = match &self.inner {
            #[cfg(feature = "cuda")]
            TuckerInner::CudaF32(t) => t.shape(),
            #[cfg(feature = "cuda")]
            TuckerInner::CudaF64(t) => t.shape(),
            #[cfg(feature = "wgpu")]
            TuckerInner::WgpuF32(t) => t.shape(),
            #[cfg(feature = "wgpu-spirv")]
            TuckerInner::WgpuF64(t) => t.shape(),
        };
        PyTuple::new(py, s)
    }

    /// Multilinear Tucker ranks ``(R₁, …, R_d)``, equal to ``core.shape``.
    #[getter]
    fn ranks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let r = match &self.inner {
            #[cfg(feature = "cuda")]
            TuckerInner::CudaF32(t) => t.ranks(),
            #[cfg(feature = "cuda")]
            TuckerInner::CudaF64(t) => t.ranks(),
            #[cfg(feature = "wgpu")]
            TuckerInner::WgpuF32(t) => t.ranks(),
            #[cfg(feature = "wgpu-spirv")]
            TuckerInner::WgpuF64(t) => t.ranks(),
        };
        PyTuple::new(py, r)
    }

    /// Number of HOOI iterations executed (``0`` for ST-HOSVD).
    #[getter]
    fn iterations(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            TuckerInner::CudaF32(t) => t.iterations,
            #[cfg(feature = "cuda")]
            TuckerInner::CudaF64(t) => t.iterations,
            #[cfg(feature = "wgpu")]
            TuckerInner::WgpuF32(t) => t.iterations,
            #[cfg(feature = "wgpu-spirv")]
            TuckerInner::WgpuF64(t) => t.iterations,
        }
    }

    /// Whether the decomposition converged within tolerance.
    #[getter]
    fn converged(&self) -> bool {
        match &self.inner {
            #[cfg(feature = "cuda")]
            TuckerInner::CudaF32(t) => t.converged,
            #[cfg(feature = "cuda")]
            TuckerInner::CudaF64(t) => t.converged,
            #[cfg(feature = "wgpu")]
            TuckerInner::WgpuF32(t) => t.converged,
            #[cfg(feature = "wgpu-spirv")]
            TuckerInner::WgpuF64(t) => t.converged,
        }
    }

    /// Storage compression ratio ``∏ I_n / (∏ R_n + ∑ I_n R_n)``.
    #[getter]
    fn compression_ratio(&self) -> f64 {
        match &self.inner {
            #[cfg(feature = "cuda")]
            TuckerInner::CudaF32(t) => t.compression_ratio(),
            #[cfg(feature = "cuda")]
            TuckerInner::CudaF64(t) => t.compression_ratio(),
            #[cfg(feature = "wgpu")]
            TuckerInner::WgpuF32(t) => t.compression_ratio(),
            #[cfg(feature = "wgpu-spirv")]
            TuckerInner::WgpuF64(t) => t.compression_ratio(),
        }
    }

    /// Device-cloned GPU core tensor ``G`` of shape `ranks`.
    #[getter]
    fn core(&self) -> PyDenseTensor {
        let inner = match (&self.inner, &*self.ctx.handle) {
            #[cfg(feature = "cuda")]
            (TuckerInner::CudaF32(t), ClientHandle::Cuda { client, .. }) => {
                TensorInner::CudaF32(t.core.clone_device(client))
            }
            #[cfg(feature = "cuda")]
            (TuckerInner::CudaF64(t), ClientHandle::Cuda { client, .. }) => {
                TensorInner::CudaF64(t.core.clone_device(client))
            }
            #[cfg(feature = "wgpu")]
            (TuckerInner::WgpuF32(t), ClientHandle::Wgpu { client, .. }) => {
                TensorInner::WgpuF32(t.core.clone_device(client))
            }
            #[cfg(feature = "wgpu-spirv")]
            (TuckerInner::WgpuF64(t), ClientHandle::Wgpu { client, .. }) => {
                TensorInner::WgpuF64(t.core.clone_device(client))
            }
            _ => unreachable!(),
        };
        PyDenseTensor {
            ctx: self.ctx.clone(),
            inner,
        }
    }

    /// Device-cloned list of orthonormal mode factor matrices ``[U₁, …, U_d]``.
    #[getter]
    fn factors(&self) -> Vec<PyDenseMatrix> {
        match (&self.inner, &*self.ctx.handle) {
            #[cfg(feature = "cuda")]
            (TuckerInner::CudaF32(t), ClientHandle::Cuda { client, .. }) => t
                .factors
                .iter()
                .map(|f| PyDenseMatrix {
                    ctx: self.ctx.clone(),
                    inner: DenseInner::CudaF32(f.clone_device(client)),
                })
                .collect(),
            #[cfg(feature = "cuda")]
            (TuckerInner::CudaF64(t), ClientHandle::Cuda { client, .. }) => t
                .factors
                .iter()
                .map(|f| PyDenseMatrix {
                    ctx: self.ctx.clone(),
                    inner: DenseInner::CudaF64(f.clone_device(client)),
                })
                .collect(),
            #[cfg(feature = "wgpu")]
            (TuckerInner::WgpuF32(t), ClientHandle::Wgpu { client, .. }) => t
                .factors
                .iter()
                .map(|f| PyDenseMatrix {
                    ctx: self.ctx.clone(),
                    inner: DenseInner::WgpuF32(f.clone_device(client)),
                })
                .collect(),
            #[cfg(feature = "wgpu-spirv")]
            (TuckerInner::WgpuF64(t), ClientHandle::Wgpu { client, .. }) => t
                .factors
                .iter()
                .map(|f| PyDenseMatrix {
                    ctx: self.ctx.clone(),
                    inner: DenseInner::WgpuF64(f.clone_device(client)),
                })
                .collect(),
            _ => unreachable!(),
        }
    }

    /// Reconstruct the full dense tensor ``T̂ = G ×₁ U₁ … ×_d U_d`` on GPU.
    ///
    /// Contracts the core tensor with every mode factor matrix in sequence.
    ///
    /// Returns
    /// -------
    /// DenseTensor
    ///     Reconstructed GPU tensor of shape `shape`.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If GPU contraction or allocation fails.
    fn reconstruct(&self) -> PyResult<PyDenseTensor> {
        let inner = match (&self.inner, &*self.ctx.handle) {
            #[cfg(feature = "cuda")]
            (TuckerInner::CudaF32(t), ClientHandle::Cuda { client, .. }) => {
                TensorInner::CudaF32(t.reconstruct(client).map_err(map_err)?)
            }
            #[cfg(feature = "cuda")]
            (TuckerInner::CudaF64(t), ClientHandle::Cuda { client, .. }) => {
                TensorInner::CudaF64(t.reconstruct(client).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            (TuckerInner::WgpuF32(t), ClientHandle::Wgpu { client, .. }) => {
                TensorInner::WgpuF32(t.reconstruct(client).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            (TuckerInner::WgpuF64(t), ClientHandle::Wgpu { client, .. }) => {
                TensorInner::WgpuF64(t.reconstruct(client).map_err(map_err)?)
            }
            _ => unreachable!(),
        };
        Ok(PyDenseTensor {
            ctx: self.ctx.clone(),
            inner,
        })
    }
}

// ============================================================================
// PyCpResult
// ============================================================================

/// GPU-resident CP (CANDECOMP/PARAFAC) tensor decomposition.
///
/// Returned by `cp_als`. Represents a ``d``-way tensor ``T`` of shape
/// ``(I₁, …, I_d)`` as a weighted sum of ``R`` rank-1 outer products:
///
///     T ≈ ∑_{r=1}^R λ_r · (a₁^(r) ∘ a₂^(r) ∘ … ∘ a_d^(r))
///
/// where ``λ`` is the weight vector of length ``R`` and each factor matrix
/// ``A_n ∈ ℝ^(I_n × R)`` has unit-norm columns. Widely used in chemometrics,
/// signal processing, latent factor analysis, and multi-way recommender
/// systems where unique, interpretable rank-1 components are desired.
///
/// Attributes
/// ----------
/// shape : tuple of int
///     Shape ``(I₁, …, I_d)`` of the original tensor.
/// rank : int
///     CP rank ``R`` (number of rank-1 components).
/// iterations : int
///     Number of alternating least-squares (ALS) sweeps executed.
/// converged : bool
///     Whether relative fit change fell below tolerance before `max_iters`.
/// fit : float
///     Explained-variance fit ``1 - ‖T - T̂‖_F / ‖T‖_F ∈ (-∞, 1]``.
/// weights : DeviceVec
///     GPU vector ``λ`` of length ``R`` holding component magnitudes.
/// factors : list of DenseMatrix
///     Unit-column factor matrices ``[A₁, …, A_d]`` on GPU, where ``A_n`` has
///     shape ``(I_n, R)``.
///
/// References
/// ----------
/// Kolda, T. G., & Bader, B. W. (2009). "Tensor decompositions and
/// applications." *SIAM Review*, 51(3), 455–500.
///
/// Carroll, J. D., & Chang, J. J. (1970). "Analysis of individual differences
/// in multidimensional scaling via an N-way generalization of 'Eckart–Young'
/// decomposition." *Psychometrika*, 35(3), 283–319.
///
/// Harshman, R. A. (1970). "Foundations of the PARAFAC procedure: Models and
/// conditions for an 'explanatory' multimodal factor analysis." *UCLA Working
/// Papers in Phonetics*, 16, 1–84.
#[pyclass(name = "CpResult")]
pub struct PyCpResult {
    ctx: PyContext,
    inner: CpInner,
}

#[pymethods]
impl PyCpResult {
    /// Shape ``(I₁, …, I_d)`` of the original decomposed tensor.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let s = match &self.inner {
            #[cfg(feature = "cuda")]
            CpInner::CudaF32(c) => c.shape(),
            #[cfg(feature = "cuda")]
            CpInner::CudaF64(c) => c.shape(),
            #[cfg(feature = "wgpu")]
            CpInner::WgpuF32(c) => c.shape(),
            #[cfg(feature = "wgpu-spirv")]
            CpInner::WgpuF64(c) => c.shape(),
        };
        PyTuple::new(py, s)
    }

    /// CP rank ``R`` (number of rank-1 outer-product components).
    #[getter]
    fn rank(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            CpInner::CudaF32(c) => c.rank(),
            #[cfg(feature = "cuda")]
            CpInner::CudaF64(c) => c.rank(),
            #[cfg(feature = "wgpu")]
            CpInner::WgpuF32(c) => c.rank(),
            #[cfg(feature = "wgpu-spirv")]
            CpInner::WgpuF64(c) => c.rank(),
        }
    }

    /// Number of CP-ALS iterations performed.
    #[getter]
    fn iterations(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            CpInner::CudaF32(c) => c.iterations,
            #[cfg(feature = "cuda")]
            CpInner::CudaF64(c) => c.iterations,
            #[cfg(feature = "wgpu")]
            CpInner::WgpuF32(c) => c.iterations,
            #[cfg(feature = "wgpu-spirv")]
            CpInner::WgpuF64(c) => c.iterations,
        }
    }

    /// Whether CP-ALS converged within tolerance before `max_iters`.
    #[getter]
    fn converged(&self) -> bool {
        match &self.inner {
            #[cfg(feature = "cuda")]
            CpInner::CudaF32(c) => c.converged,
            #[cfg(feature = "cuda")]
            CpInner::CudaF64(c) => c.converged,
            #[cfg(feature = "wgpu")]
            CpInner::WgpuF32(c) => c.converged,
            #[cfg(feature = "wgpu-spirv")]
            CpInner::WgpuF64(c) => c.converged,
        }
    }

    /// Final explained-variance fit ``1 - ‖T - T̂‖_F / ‖T‖_F``.
    #[getter]
    fn fit(&self) -> f64 {
        match &self.inner {
            #[cfg(feature = "cuda")]
            CpInner::CudaF32(c) => c.fit,
            #[cfg(feature = "cuda")]
            CpInner::CudaF64(c) => c.fit,
            #[cfg(feature = "wgpu")]
            CpInner::WgpuF32(c) => c.fit,
            #[cfg(feature = "wgpu-spirv")]
            CpInner::WgpuF64(c) => c.fit,
        }
    }

    /// Device-cloned GPU vector of component weights ``λ`` of length `rank`.
    #[getter]
    fn weights(&self) -> PyDeviceVec {
        let inner = match (&self.inner, &*self.ctx.handle) {
            #[cfg(feature = "cuda")]
            (CpInner::CudaF32(c), ClientHandle::Cuda { client, .. }) => {
                VecInner::CudaF32(c.weights.clone_device(client))
            }
            #[cfg(feature = "cuda")]
            (CpInner::CudaF64(c), ClientHandle::Cuda { client, .. }) => {
                VecInner::CudaF64(c.weights.clone_device(client))
            }
            #[cfg(feature = "wgpu")]
            (CpInner::WgpuF32(c), ClientHandle::Wgpu { client, .. }) => {
                VecInner::WgpuF32(c.weights.clone_device(client))
            }
            #[cfg(feature = "wgpu-spirv")]
            (CpInner::WgpuF64(c), ClientHandle::Wgpu { client, .. }) => {
                VecInner::WgpuF64(c.weights.clone_device(client))
            }
            _ => unreachable!(),
        };
        PyDeviceVec {
            ctx: self.ctx.clone(),
            inner,
        }
    }

    /// Device-cloned list of unit-column factor matrices ``[A₁, …, A_d]``.
    #[getter]
    fn factors(&self) -> Vec<PyDenseMatrix> {
        match (&self.inner, &*self.ctx.handle) {
            #[cfg(feature = "cuda")]
            (CpInner::CudaF32(c), ClientHandle::Cuda { client, .. }) => c
                .factors
                .iter()
                .map(|f| PyDenseMatrix {
                    ctx: self.ctx.clone(),
                    inner: DenseInner::CudaF32(f.clone_device(client)),
                })
                .collect(),
            #[cfg(feature = "cuda")]
            (CpInner::CudaF64(c), ClientHandle::Cuda { client, .. }) => c
                .factors
                .iter()
                .map(|f| PyDenseMatrix {
                    ctx: self.ctx.clone(),
                    inner: DenseInner::CudaF64(f.clone_device(client)),
                })
                .collect(),
            #[cfg(feature = "wgpu")]
            (CpInner::WgpuF32(c), ClientHandle::Wgpu { client, .. }) => c
                .factors
                .iter()
                .map(|f| PyDenseMatrix {
                    ctx: self.ctx.clone(),
                    inner: DenseInner::WgpuF32(f.clone_device(client)),
                })
                .collect(),
            #[cfg(feature = "wgpu-spirv")]
            (CpInner::WgpuF64(c), ClientHandle::Wgpu { client, .. }) => c
                .factors
                .iter()
                .map(|f| PyDenseMatrix {
                    ctx: self.ctx.clone(),
                    inner: DenseInner::WgpuF64(f.clone_device(client)),
                })
                .collect(),
            _ => unreachable!(),
        }
    }

    /// Reconstruct the full dense Kruskal tensor ``T̂ = ⟦λ; A₁, …, A_d⟧`` on GPU.
    ///
    /// Returns
    /// -------
    /// DenseTensor
    ///     Reconstructed GPU tensor of shape `shape`.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If GPU reconstruction or allocation fails.
    fn reconstruct(&self) -> PyResult<PyDenseTensor> {
        let inner = match (&self.inner, &*self.ctx.handle) {
            #[cfg(feature = "cuda")]
            (CpInner::CudaF32(c), ClientHandle::Cuda { client, .. }) => {
                TensorInner::CudaF32(c.reconstruct(client).map_err(map_err)?)
            }
            #[cfg(feature = "cuda")]
            (CpInner::CudaF64(c), ClientHandle::Cuda { client, .. }) => {
                TensorInner::CudaF64(c.reconstruct(client).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            (CpInner::WgpuF32(c), ClientHandle::Wgpu { client, .. }) => {
                TensorInner::WgpuF32(c.reconstruct(client).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            (CpInner::WgpuF64(c), ClientHandle::Wgpu { client, .. }) => {
                TensorInner::WgpuF64(c.reconstruct(client).map_err(map_err)?)
            }
            _ => unreachable!(),
        };
        Ok(PyDenseTensor {
            ctx: self.ctx.clone(),
            inner,
        })
    }
}

// ============================================================================
// PyTtResult
// ============================================================================

/// GPU-resident Tensor-Train (TT / Matrix Product State) decomposition.
///
/// Returned by `tt_svd` and `tt_round` / `TtResult.round`. Represents a
/// ``d``-way tensor ``T`` of shape ``(I₁, …, I_d)`` as a chain of 3-way core
/// tensors ``G₁, …, G_d`` of shapes ``(r_{k-1}, I_k, r_k)`` with boundary
/// ranks ``r₀ = r_d = 1``:
///
///     T(i₁, …, i_d) ≈ G₁[:, i₁, :] G₂[:, i₂, :] … G_d[:, i_d, :]
///
/// Storage grows linearly with dimension ``d`` as ``O(d · I · r²)`` rather
/// than exponentially, circumventing the curse of dimensionality for
/// high-dimensional PDEs, quantum many-body states (MPS), and stochastic
/// collocation.
///
/// Attributes
/// ----------
/// shape : tuple of int
///     Mode dimensions ``(I₁, …, I_d)`` of the represented tensor.
/// ranks : tuple of int
///     TT bond ranks ``(r₀, r₁, …, r_d)`` of length ``ndim + 1`` with
///     ``r₀ = r_d = 1``.
/// ndim : int
///     Tensor order ``d`` (number of TT cores).
/// max_rank : int
///     Maximum internal TT rank ``max_k r_k``.
/// compression_ratio : float
///     Ratio of dense element count ``∏ I_k`` to total TT core entries
///     ``∑ r_{k-1} I_k r_k``.
/// cores : list of DenseTensor
///     GPU-resident 3-way core tensors ``[G₁, …, G_d]``, where ``G_k`` has
///     shape ``(r_{k-1}, I_k, r_k)``.
///
/// References
/// ----------
/// Oseledets, I. V. (2011). "Tensor-Train decomposition." *SIAM Journal on
/// Scientific Computing*, 33(5), 2295–2317.
#[pyclass(name = "TtResult")]
pub struct PyTtResult {
    ctx: PyContext,
    inner: TtInner,
}

#[pymethods]
impl PyTtResult {
    /// Mode dimensions ``(I₁, …, I_d)`` of the represented tensor.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let s = match &self.inner {
            #[cfg(feature = "cuda")]
            TtInner::CudaF32(t) => t.shape(),
            #[cfg(feature = "cuda")]
            TtInner::CudaF64(t) => t.shape(),
            #[cfg(feature = "wgpu")]
            TtInner::WgpuF32(t) => t.shape(),
            #[cfg(feature = "wgpu-spirv")]
            TtInner::WgpuF64(t) => t.shape(),
        };
        PyTuple::new(py, s)
    }

    /// TT bond ranks ``(r₀, r₁, …, r_d)`` of length ``ndim + 1`` (``r₀ = r_d = 1``).
    #[getter]
    fn ranks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let r = match &self.inner {
            #[cfg(feature = "cuda")]
            TtInner::CudaF32(t) => t.ranks(),
            #[cfg(feature = "cuda")]
            TtInner::CudaF64(t) => t.ranks(),
            #[cfg(feature = "wgpu")]
            TtInner::WgpuF32(t) => t.ranks(),
            #[cfg(feature = "wgpu-spirv")]
            TtInner::WgpuF64(t) => t.ranks(),
        };
        PyTuple::new(py, r)
    }

    /// Tensor order ``d`` (number of modes / TT cores).
    #[getter]
    fn ndim(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            TtInner::CudaF32(t) => t.ndim(),
            #[cfg(feature = "cuda")]
            TtInner::CudaF64(t) => t.ndim(),
            #[cfg(feature = "wgpu")]
            TtInner::WgpuF32(t) => t.ndim(),
            #[cfg(feature = "wgpu-spirv")]
            TtInner::WgpuF64(t) => t.ndim(),
        }
    }

    /// Maximum TT bond rank ``max_k r_k``.
    #[getter]
    fn max_rank(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            TtInner::CudaF32(t) => t.max_rank(),
            #[cfg(feature = "cuda")]
            TtInner::CudaF64(t) => t.max_rank(),
            #[cfg(feature = "wgpu")]
            TtInner::WgpuF32(t) => t.max_rank(),
            #[cfg(feature = "wgpu-spirv")]
            TtInner::WgpuF64(t) => t.max_rank(),
        }
    }

    /// Storage compression ratio ``∏ I_k / ∑ (r_{k-1} · I_k · r_k)``.
    #[getter]
    fn compression_ratio(&self) -> f64 {
        match &self.inner {
            #[cfg(feature = "cuda")]
            TtInner::CudaF32(t) => t.compression_ratio(),
            #[cfg(feature = "cuda")]
            TtInner::CudaF64(t) => t.compression_ratio(),
            #[cfg(feature = "wgpu")]
            TtInner::WgpuF32(t) => t.compression_ratio(),
            #[cfg(feature = "wgpu-spirv")]
            TtInner::WgpuF64(t) => t.compression_ratio(),
        }
    }

    /// Device-cloned list of 3-way TT cores ``[G₁, …, G_d]`` on GPU.
    #[getter]
    fn cores(&self) -> Vec<PyDenseTensor> {
        match (&self.inner, &*self.ctx.handle) {
            #[cfg(feature = "cuda")]
            (TtInner::CudaF32(t), ClientHandle::Cuda { client, .. }) => t
                .cores
                .iter()
                .map(|c| PyDenseTensor {
                    ctx: self.ctx.clone(),
                    inner: TensorInner::CudaF32(c.clone_device(client)),
                })
                .collect(),
            #[cfg(feature = "cuda")]
            (TtInner::CudaF64(t), ClientHandle::Cuda { client, .. }) => t
                .cores
                .iter()
                .map(|c| PyDenseTensor {
                    ctx: self.ctx.clone(),
                    inner: TensorInner::CudaF64(c.clone_device(client)),
                })
                .collect(),
            #[cfg(feature = "wgpu")]
            (TtInner::WgpuF32(t), ClientHandle::Wgpu { client, .. }) => t
                .cores
                .iter()
                .map(|c| PyDenseTensor {
                    ctx: self.ctx.clone(),
                    inner: TensorInner::WgpuF32(c.clone_device(client)),
                })
                .collect(),
            #[cfg(feature = "wgpu-spirv")]
            (TtInner::WgpuF64(t), ClientHandle::Wgpu { client, .. }) => t
                .cores
                .iter()
                .map(|c| PyDenseTensor {
                    ctx: self.ctx.clone(),
                    inner: TensorInner::WgpuF64(c.clone_device(client)),
                })
                .collect(),
            _ => unreachable!(),
        }
    }

    /// Reconstruct the full dense tensor from the Tensor-Train cores on GPU.
    ///
    /// Contracts all cores ``G₁, …, G_d`` sequentially along their bond
    /// indices to materialize a dense tensor of shape `shape`.
    ///
    /// Returns
    /// -------
    /// DenseTensor
    ///     Reconstructed GPU tensor of shape `shape`.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If GPU contraction or memory allocation fails.
    fn reconstruct(&self) -> PyResult<PyDenseTensor> {
        let inner = match (&self.inner, &*self.ctx.handle) {
            #[cfg(feature = "cuda")]
            (TtInner::CudaF32(t), ClientHandle::Cuda { client, .. }) => {
                TensorInner::CudaF32(t.reconstruct(client).map_err(map_err)?)
            }
            #[cfg(feature = "cuda")]
            (TtInner::CudaF64(t), ClientHandle::Cuda { client, .. }) => {
                TensorInner::CudaF64(t.reconstruct(client).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            (TtInner::WgpuF32(t), ClientHandle::Wgpu { client, .. }) => {
                TensorInner::WgpuF32(t.reconstruct(client).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            (TtInner::WgpuF64(t), ClientHandle::Wgpu { client, .. }) => {
                TensorInner::WgpuF64(t.reconstruct(client).map_err(map_err)?)
            }
            _ => unreachable!(),
        };
        Ok(PyDenseTensor {
            ctx: self.ctx.clone(),
            inner,
        })
    }

    /// Compute the Frobenius norm ``‖T‖_F`` directly in Tensor-Train format on GPU.
    ///
    /// Contracts transfer matrices core-by-core in ``O(d · I · r³)``
    /// operations without materializing the full dense tensor.
    ///
    /// Returns
    /// -------
    /// float
    ///     Frobenius norm ``‖T‖_F = √⟨T, T⟩``.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If GPU contraction fails.
    fn frobenius_norm(&self) -> PyResult<f64> {
        match (&self.inner, &*self.ctx.handle) {
            #[cfg(feature = "cuda")]
            (TtInner::CudaF32(t), ClientHandle::Cuda { client, .. }) => {
                t.frobenius_norm(client).map_err(map_err)
            }
            #[cfg(feature = "cuda")]
            (TtInner::CudaF64(t), ClientHandle::Cuda { client, .. }) => {
                t.frobenius_norm(client).map_err(map_err)
            }
            #[cfg(feature = "wgpu")]
            (TtInner::WgpuF32(t), ClientHandle::Wgpu { client, .. }) => {
                t.frobenius_norm(client).map_err(map_err)
            }
            #[cfg(feature = "wgpu-spirv")]
            (TtInner::WgpuF64(t), ClientHandle::Wgpu { client, .. }) => {
                t.frobenius_norm(client).map_err(map_err)
            }
            _ => unreachable!(),
        }
    }

    /// Compute the Frobenius inner product ``⟨self, other⟩`` directly in TT format on GPU.
    ///
    /// Evaluates the inner product of two Tensor-Train tensors of identical
    /// shape in ``O(d · I · r³)`` operations without forming dense tensors.
    ///
    /// Parameters
    /// ----------
    /// other : TtResult
    ///     Second Tensor-Train tensor with the same shape, dtype, and GPU
    ///     backend as `self`.
    ///
    /// Returns
    /// -------
    /// float
    ///     Scalar inner product ``∑_{i₁,…,i_d} self(i₁,…,i_d) · other(i₁,…,i_d)``.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `self` and `other` have mismatched GPU backends or dtypes.
    /// RuntimeError
    ///     If shapes differ or GPU contraction fails.
    fn dot(&self, other: &Self) -> PyResult<f64> {
        match (&self.inner, &other.inner, &*self.ctx.handle) {
            #[cfg(feature = "cuda")]
            (TtInner::CudaF32(a), TtInner::CudaF32(b), ClientHandle::Cuda { client, .. }) => {
                a.dot(client, b).map_err(map_err)
            }
            #[cfg(feature = "cuda")]
            (TtInner::CudaF64(a), TtInner::CudaF64(b), ClientHandle::Cuda { client, .. }) => {
                a.dot(client, b).map_err(map_err)
            }
            #[cfg(feature = "wgpu")]
            (TtInner::WgpuF32(a), TtInner::WgpuF32(b), ClientHandle::Wgpu { client, .. }) => {
                a.dot(client, b).map_err(map_err)
            }
            #[cfg(feature = "wgpu-spirv")]
            (TtInner::WgpuF64(a), TtInner::WgpuF64(b), ClientHandle::Wgpu { client, .. }) => {
                a.dot(client, b).map_err(map_err)
            }
            _ => Err(PyValueError::new_err(
                "TT tensors must have matching backend and dtype",
            )),
        }
    }

    /// Re-compress (round) this Tensor-Train tensor on GPU (Oseledets Algorithm 2).
    ///
    /// Convenience method equivalent to ``tt_round(self, ...)``. Performs a
    /// right-to-left QR orthogonalization sweep followed by a left-to-right
    /// SVD truncation sweep to reduce TT ranks while guaranteeing
    /// ``‖T - T_round‖_F <= rel_tol · ‖T‖_F`` (unless further capped by
    /// `max_rank` or `max_ranks`).
    ///
    /// Parameters
    /// ----------
    /// rel_tol : float, default=1e-6
    ///     Target relative Frobenius truncation error ``ε``.
    /// max_rank : int, optional
    ///     Uniform upper bound on every internal TT bond rank.
    /// max_ranks : sequence of int, optional
    ///     Per-bond upper bounds on internal TT ranks (length ``ndim - 1`` or
    ///     ``ndim + 1``).
    /// use_rsvd : bool, default=False
    ///     If ``True``, use randomized SVD during the truncation sweep.
    /// oversampling : int, default=8
    ///     Randomized SVD oversampling parameter when ``use_rsvd=True``.
    /// power_iters : int, default=1
    ///     Randomized SVD power iterations when ``use_rsvd=True``.
    /// seed : int, optional
    ///     Optional PRNG seed for deterministic randomized SVD.
    ///
    /// Returns
    /// -------
    /// TtResult
    ///     Re-compressed Tensor-Train tensor on GPU.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If rank bounds are invalid or GPU rounding fails.
    #[pyo3(signature = (*, rel_tol=1e-6, max_rank=None, max_ranks=None, use_rsvd=false, oversampling=8, power_iters=1, seed=None))]
    #[allow(clippy::too_many_arguments)]
    fn round(
        &self,
        rel_tol: f64,
        max_rank: Option<usize>,
        max_ranks: Option<Vec<usize>>,
        use_rsvd: bool,
        oversampling: usize,
        power_iters: usize,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        tt_round(
            self,
            rel_tol,
            max_rank,
            max_ranks,
            use_rsvd,
            oversampling,
            power_iters,
            seed,
        )
    }
}

// ============================================================================
// Top-Level Tensor Decomposition Functions
// ============================================================================

/// Compute a Sequentially Truncated Higher-Order SVD (ST-HOSVD) Tucker decomposition on GPU.
///
/// Computes a Tucker factorization ``T ≈ G ×₁ U₁ ×₂ U₂ … ×_d U_d`` by
/// sequentially unfolding along each mode ``n = 0, …, d - 1``, extracting the
/// leading left singular vectors ``U_n``, and projecting the intermediate core
/// tensor before moving to the next mode. This single-pass quasi-optimal
/// decomposition satisfies ``‖T - T̂‖_F <= √d · ‖T - T_best‖_F`` and is
/// commonly used directly for multilinear compression or as the initialization
/// for `tucker_hooi`.
///
/// Parameters
/// ----------
/// tensor : DenseTensor
///     Input ``d``-way GPU tensor of shape ``(I₁, …, I_d)`` (``float32`` or
///     ``float64``).
/// ranks : sequence of int, optional
///     Target multilinear ranks ``(R₁, …, R_d)`` of length ``tensor.ndim``.
///     At least one of `ranks` or `rel_tol` must be provided.
/// rel_tol : float, optional
///     Target relative Frobenius truncation error ``ε`` for adaptive rank
///     selection (each mode truncates to error ``ε / √d``). When combined with
///     `ranks`, both constraints are enforced.
/// use_rsvd : bool, default=False
///     If ``True``, use randomized SVD for mode unfoldings instead of full SVD.
/// oversampling : int, default=8
///     Gaussian sketch oversampling parameter when ``use_rsvd=True``.
/// power_iters : int, default=1
///     Subspace power iterations when ``use_rsvd=True``.
/// seed : int, optional
///     Optional PRNG seed for deterministic randomized SVD.
///
/// Returns
/// -------
/// TuckerResult
///     GPU-resident Tucker decomposition containing `core`, orthonormal
///     `factors`, `ranks`, and `compression_ratio`.
///
/// Raises
/// ------
/// ValueError
///     If both `ranks` and `rel_tol` are ``None``.
/// RuntimeError
///     If `ranks` length or bounds are invalid, or if GPU SVD / contraction
///     fails.
///
/// References
/// ----------
/// De Lathauwer, L., De Moor, B., & Vandewalle, J. (2000a). "A multilinear
/// singular value decomposition." *SIAM Journal on Matrix Analysis and
/// Applications*, 21(4), 1253–1278.
///
/// Kolda, T. G., & Bader, B. W. (2009). "Tensor decompositions and
/// applications." *SIAM Review*, 51(3), 455–500.
#[pyfunction]
#[pyo3(signature = (tensor, ranks=None, *, rel_tol=None, use_rsvd=false, oversampling=8, power_iters=1, seed=None))]
#[allow(clippy::too_many_arguments)]
fn hosvd(
    tensor: &PyDenseTensor,
    ranks: Option<Vec<usize>>,
    rel_tol: Option<f64>,
    use_rsvd: bool,
    oversampling: usize,
    power_iters: usize,
    seed: Option<u64>,
) -> PyResult<PyTuckerResult> {
    let mut cfg = match (ranks, rel_tol) {
        (Some(rs), None) => TuckerConfig::new(rs),
        (None, Some(eps)) => TuckerConfig::with_rel_tol(eps),
        (Some(rs), Some(eps)) => {
            let mut c = TuckerConfig::new(rs);
            c.rel_tol = Some(eps);
            c
        }
        (None, None) => {
            return Err(PyValueError::new_err(
                "hosvd requires either `ranks` or `rel_tol`",
            ));
        }
    };
    cfg = cfg.with_rsvd(use_rsvd);
    cfg.oversampling = oversampling;
    cfg.power_iters = power_iters;
    if let Some(s) = seed {
        cfg = cfg.with_seed(s);
    }

    let inner = match (&tensor.inner, &*tensor.ctx.handle) {
        #[cfg(feature = "cuda")]
        (TensorInner::CudaF32(t), ClientHandle::Cuda { client, .. }) => {
            TuckerInner::CudaF32(hosvd_with_config(client, t, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "cuda")]
        (TensorInner::CudaF64(t), ClientHandle::Cuda { client, .. }) => {
            TuckerInner::CudaF64(hosvd_with_config(client, t, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "wgpu")]
        (TensorInner::WgpuF32(t), ClientHandle::Wgpu { client, .. }) => {
            TuckerInner::WgpuF32(hosvd_with_config(client, t, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "wgpu-spirv")]
        (TensorInner::WgpuF64(t), ClientHandle::Wgpu { client, .. }) => {
            TuckerInner::WgpuF64(hosvd_with_config(client, t, &cfg).map_err(map_err)?)
        }
        _ => unreachable!(),
    };
    Ok(PyTuckerResult {
        ctx: tensor.ctx.clone(),
        inner,
    })
}

/// Compute a Higher-Order Orthogonal Iteration (HOOI) Tucker decomposition on GPU.
///
/// Finds a locally optimal multilinear rank-``(R₁, …, R_d)`` Tucker
/// approximation ``T ≈ G ×₁ U₁ ×₂ U₂ … ×_d U_d`` minimizing
/// ``‖T - G ×₁ U₁ … ×_d U_d‖_F`` over orthonormal factor matrices ``U_n``.
/// Initializes from ST-HOSVD (`hosvd`) and alternates mode-by-mode subspace
/// projections until the relative change in core Frobenius norm falls below
/// `tol` or `max_iters` sweeps are completed.
///
/// Parameters
/// ----------
/// tensor : DenseTensor
///     Input ``d``-way GPU tensor of shape ``(I₁, …, I_d)`` (``float32`` or
///     ``float64``).
/// ranks : sequence of int
///     Target multilinear Tucker ranks ``(R₁, …, R_d)`` of length
///     ``tensor.ndim`` with ``1 <= R_n <= I_n``.
/// max_iters : int, default=50
///     Maximum number of alternating HOOI sweeps.
/// tol : float, default=1e-6
///     Convergence tolerance on relative core-norm improvement between sweeps.
/// use_rsvd : bool, default=False
///     If ``True``, use randomized SVD for mode projections instead of full SVD.
/// oversampling : int, default=8
///     Gaussian sketch oversampling parameter when ``use_rsvd=True``.
/// power_iters : int, default=1
///     Subspace power iterations when ``use_rsvd=True``.
/// seed : int, optional
///     Optional PRNG seed for deterministic randomized SVD.
///
/// Returns
/// -------
/// TuckerResult
///     GPU-resident Tucker decomposition containing `core`, orthonormal
///     `factors`, `iterations`, `converged`, and `compression_ratio`.
///
/// Raises
/// ------
/// RuntimeError
///     If `ranks` length or bounds are invalid, or if GPU SVD / contraction
///     fails.
///
/// References
/// ----------
/// De Lathauwer, L., De Moor, B., & Vandewalle, J. (2000b). "On the best
/// rank-1 and rank-(R₁, R₂, …, R_N) approximation of higher-order tensors."
/// *SIAM Journal on Matrix Analysis and Applications*, 21(4), 1324–1342.
///
/// Kolda, T. G., & Bader, B. W. (2009). "Tensor decompositions and
/// applications." *SIAM Review*, 51(3), 455–500.
#[pyfunction]
#[pyo3(signature = (tensor, ranks, *, max_iters=50, tol=1e-6, use_rsvd=false, oversampling=8, power_iters=1, seed=None))]
#[allow(clippy::too_many_arguments)]
fn tucker_hooi(
    tensor: &PyDenseTensor,
    ranks: Vec<usize>,
    max_iters: usize,
    tol: f64,
    use_rsvd: bool,
    oversampling: usize,
    power_iters: usize,
    seed: Option<u64>,
) -> PyResult<PyTuckerResult> {
    let mut cfg = TuckerConfig::new(ranks)
        .with_max_iters(max_iters)
        .with_tol(tol)
        .with_rsvd(use_rsvd);
    cfg.oversampling = oversampling;
    cfg.power_iters = power_iters;
    if let Some(s) = seed {
        cfg = cfg.with_seed(s);
    }

    let inner = match (&tensor.inner, &*tensor.ctx.handle) {
        #[cfg(feature = "cuda")]
        (TensorInner::CudaF32(t), ClientHandle::Cuda { client, .. }) => {
            TuckerInner::CudaF32(core_tucker_hooi(client, t, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "cuda")]
        (TensorInner::CudaF64(t), ClientHandle::Cuda { client, .. }) => {
            TuckerInner::CudaF64(core_tucker_hooi(client, t, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "wgpu")]
        (TensorInner::WgpuF32(t), ClientHandle::Wgpu { client, .. }) => {
            TuckerInner::WgpuF32(core_tucker_hooi(client, t, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "wgpu-spirv")]
        (TensorInner::WgpuF64(t), ClientHandle::Wgpu { client, .. }) => {
            TuckerInner::WgpuF64(core_tucker_hooi(client, t, &cfg).map_err(map_err)?)
        }
        _ => unreachable!(),
    };
    Ok(PyTuckerResult {
        ctx: tensor.ctx.clone(),
        inner,
    })
}

/// Compute the Matricized Tensor Times Khatri–Rao Product (MTTKRP) on GPU.
///
/// Evaluates the mode-``n`` matricized product
///
///     M = T_(n) · (A_d ⊙ … ⊙ A_{n+1} ⊙ A_{n-1} ⊙ … ⊙ A₁)
///
/// where ``T_(n)`` is the mode-``n`` unfolding of `tensor` and ``⊙`` denotes
/// the column-wise Khatri–Rao product of all factor matrices except mode
/// `mode`. MTTKRP is the core computational kernel of CP-ALS (`cp_als`) and
/// gradient-based CP optimization.
///
/// Parameters
/// ----------
/// tensor : DenseTensor
///     Input ``d``-way GPU tensor of shape ``(I₁, …, I_d)`` (``float32`` or
///     ``float64``).
/// factors : sequence of DenseMatrix
///     List of ``d`` GPU factor matrices ``[A₁, …, A_d]`` sharing the same
///     backend and dtype as `tensor`, where ``A_k`` has shape ``(I_k, R)``.
///     (The `mode`-th entry is ignored in the Khatri–Rao product but must
///     still have matching backend and dtype.)
/// mode : int
///     Target mode index ``n ∈ [0, tensor.ndim)``.
///
/// Returns
/// -------
/// DenseMatrix
///     GPU matrix of shape ``(I_n, R)`` containing the mode-``n`` MTTKRP.
///
/// Raises
/// ------
/// ValueError
///     If any factor matrix has a mismatched GPU backend or dtype.
/// RuntimeError
///     If `mode` is out of range, factor dimensions are incompatible, or GPU
///     execution fails.
///
/// References
/// ----------
/// Kolda, T. G., & Bader, B. W. (2009). "Tensor decompositions and
/// applications." *SIAM Review*, 51(3), 455–500.
#[pyfunction]
fn mttkrp(
    tensor: &PyDenseTensor,
    factors: Vec<PyRef<'_, PyDenseMatrix>>,
    mode: usize,
) -> PyResult<PyDenseMatrix> {
    let inner = match (&tensor.inner, &*tensor.ctx.handle) {
        #[cfg(feature = "cuda")]
        (TensorInner::CudaF32(t), ClientHandle::Cuda { client, .. }) => {
            let mut fs = Vec::with_capacity(factors.len());
            for f in &factors {
                if let DenseInner::CudaF32(m) = &f.inner {
                    fs.push(m.clone_device(client));
                } else {
                    return Err(PyValueError::new_err("factor backend/dtype mismatch"));
                }
            }
            DenseInner::CudaF32(core_mttkrp(client, t, &fs, mode).map_err(map_err)?)
        }
        #[cfg(feature = "cuda")]
        (TensorInner::CudaF64(t), ClientHandle::Cuda { client, .. }) => {
            let mut fs = Vec::with_capacity(factors.len());
            for f in &factors {
                if let DenseInner::CudaF64(m) = &f.inner {
                    fs.push(m.clone_device(client));
                } else {
                    return Err(PyValueError::new_err("factor backend/dtype mismatch"));
                }
            }
            DenseInner::CudaF64(core_mttkrp(client, t, &fs, mode).map_err(map_err)?)
        }
        #[cfg(feature = "wgpu")]
        (TensorInner::WgpuF32(t), ClientHandle::Wgpu { client, .. }) => {
            let mut fs = Vec::with_capacity(factors.len());
            for f in &factors {
                if let DenseInner::WgpuF32(m) = &f.inner {
                    fs.push(m.clone_device(client));
                } else {
                    return Err(PyValueError::new_err("factor backend/dtype mismatch"));
                }
            }
            DenseInner::WgpuF32(core_mttkrp(client, t, &fs, mode).map_err(map_err)?)
        }
        #[cfg(feature = "wgpu-spirv")]
        (TensorInner::WgpuF64(t), ClientHandle::Wgpu { client, .. }) => {
            let mut fs = Vec::with_capacity(factors.len());
            for f in &factors {
                if let DenseInner::WgpuF64(m) = &f.inner {
                    fs.push(m.clone_device(client));
                } else {
                    return Err(PyValueError::new_err("factor backend/dtype mismatch"));
                }
            }
            DenseInner::WgpuF64(core_mttkrp(client, t, &fs, mode).map_err(map_err)?)
        }
        _ => unreachable!(),
    };
    Ok(PyDenseMatrix {
        ctx: tensor.ctx.clone(),
        inner,
    })
}

/// Compute a Canonical Polyadic Alternating Least Squares (CP-ALS) decomposition on GPU.
///
/// Approximates a ``d``-way tensor ``T`` of shape ``(I₁, …, I_d)`` as a
/// weighted sum of ``R`` rank-1 outer products:
///
///     T ≈ ∑_{r=1}^R λ_r · (a₁^(r) ∘ a₂^(r) ∘ … ∘ a_d^(r))
///
/// Alternates across modes ``n = 0, …, d - 1``, forming the mode-``n`` MTTKRP
/// and solving the ``R × R`` Gram normal equations (with optional Tikhonov
/// regularization) to update factor matrix ``A_n`` and normalize its columns
/// into weight vector ``λ``.
///
/// Parameters
/// ----------
/// tensor : DenseTensor
///     Input ``d``-way GPU tensor of shape ``(I₁, …, I_d)`` (``float32`` or
///     ``float64``).
/// rank : int
///     Target CP rank ``R >= 1`` (number of rank-1 components).
/// max_iters : int, default=100
///     Maximum number of ALS sweeps.
/// tol : float, default=1e-6
///     Convergence tolerance on the relative change in explained-variance fit
///     between consecutive sweeps.
/// init : str, default='hosvd'
///     Factor initialization strategy: ``'hosvd'`` (alias ``'svd'``) for
///     leading mode singular vectors, or ``'random'`` (alias ``'rand'``) for
///     random Gaussian factors.
/// regularization : float, default=0.0
///     Non-negative Tikhonov / ridge regularization added to the ``R × R``
///     Gram matrix diagonal in each mode update to stabilize ill-conditioned
///     subproblems.
/// seed : int, optional
///     Optional PRNG seed for deterministic initialization when
///     ``init='random'``.
///
/// Returns
/// -------
/// CpResult
///     GPU-resident CP decomposition containing `weights`, unit-column
///     `factors`, `fit`, `iterations`, and `converged`.
///
/// Raises
/// ------
/// ValueError
///     If `init` is unrecognized.
/// RuntimeError
///     If `rank` is invalid or GPU ALS execution fails.
///
/// References
/// ----------
/// Kolda, T. G., & Bader, B. W. (2009). "Tensor decompositions and
/// applications." *SIAM Review*, 51(3), 455–500.
///
/// Carroll, J. D., & Chang, J. J. (1970). "Analysis of individual differences
/// in multidimensional scaling via an N-way generalization of 'Eckart–Young'
/// decomposition." *Psychometrika*, 35(3), 283–319.
///
/// Harshman, R. A. (1970). "Foundations of the PARAFAC procedure: Models and
/// conditions for an 'explanatory' multimodal factor analysis." *UCLA Working
/// Papers in Phonetics*, 16, 1–84.
#[pyfunction]
#[pyo3(signature = (tensor, rank, *, max_iters=100, tol=1e-6, init="hosvd", regularization=0.0, seed=None))]
#[allow(clippy::too_many_arguments)]
fn cp_als(
    tensor: &PyDenseTensor,
    rank: usize,
    max_iters: usize,
    tol: f64,
    init: &str,
    regularization: f64,
    seed: Option<u64>,
) -> PyResult<PyCpResult> {
    let mut cfg = CpConfig::new(rank)
        .with_max_iters(max_iters)
        .with_tol(tol)
        .with_init(parse_cp_init(init)?)
        .with_regularization(regularization);
    if let Some(s) = seed {
        cfg = cfg.with_seed(s);
    }

    let inner = match (&tensor.inner, &*tensor.ctx.handle) {
        #[cfg(feature = "cuda")]
        (TensorInner::CudaF32(t), ClientHandle::Cuda { client, .. }) => {
            CpInner::CudaF32(core_cp_als(client, t, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "cuda")]
        (TensorInner::CudaF64(t), ClientHandle::Cuda { client, .. }) => {
            CpInner::CudaF64(core_cp_als(client, t, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "wgpu")]
        (TensorInner::WgpuF32(t), ClientHandle::Wgpu { client, .. }) => {
            CpInner::WgpuF32(core_cp_als(client, t, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "wgpu-spirv")]
        (TensorInner::WgpuF64(t), ClientHandle::Wgpu { client, .. }) => {
            CpInner::WgpuF64(core_cp_als(client, t, &cfg).map_err(map_err)?)
        }
        _ => unreachable!(),
    };
    Ok(PyCpResult {
        ctx: tensor.ctx.clone(),
        inner,
    })
}

/// Compute a Tensor-Train SVD (TT-SVD, Oseledets Algorithm 1) decomposition on GPU.
///
/// Decomposes a dense ``d``-way tensor ``T`` into a Tensor-Train (Matrix
/// Product State) chain of 3-way cores ``G₁, …, G_d`` by sequential
/// left-to-right unfolding and truncated SVD. Each intermediate bond SVD
/// truncates singular values at threshold ``δ = (rel_tol / √(d - 1)) · ‖T‖_F``,
/// guaranteeing a quasi-optimal global Frobenius error
/// ``‖T - T_TT‖_F <= rel_tol · ‖T‖_F`` (when not further restricted by
/// `max_rank` or `max_ranks`).
///
/// Parameters
/// ----------
/// tensor : DenseTensor
///     Input ``d``-way GPU tensor of shape ``(I₁, …, I_d)`` (``float32`` or
///     ``float64``).
/// rel_tol : float, default=1e-6
///     Target relative Frobenius accuracy ``ε``.
/// max_rank : int, optional
///     Optional uniform cap on every internal TT bond rank ``r_k``.
/// max_ranks : sequence of int, optional
///     Optional per-bond rank caps (length ``ndim - 1`` or ``ndim + 1``).
/// use_rsvd : bool, default=False
///     If ``True``, use randomized SVD at each unfolding step.
/// oversampling : int, default=8
///     Gaussian sketch oversampling parameter when ``use_rsvd=True``.
/// power_iters : int, default=1
///     Subspace power iterations when ``use_rsvd=True``.
/// seed : int, optional
///     Optional PRNG seed for deterministic randomized SVD.
///
/// Returns
/// -------
/// TtResult
///     GPU-resident Tensor-Train decomposition containing `cores`, `ranks`,
///     `max_rank`, and `compression_ratio`.
///
/// Raises
/// ------
/// RuntimeError
///     If rank constraints are invalid or GPU SVD / reshaping fails.
///
/// References
/// ----------
/// Oseledets, I. V. (2011). "Tensor-Train decomposition." *SIAM Journal on
/// Scientific Computing*, 33(5), 2295–2317.
#[pyfunction]
#[pyo3(signature = (tensor, *, rel_tol=1e-6, max_rank=None, max_ranks=None, use_rsvd=false, oversampling=8, power_iters=1, seed=None))]
#[allow(clippy::too_many_arguments)]
fn tt_svd(
    tensor: &PyDenseTensor,
    rel_tol: f64,
    max_rank: Option<usize>,
    max_ranks: Option<Vec<usize>>,
    use_rsvd: bool,
    oversampling: usize,
    power_iters: usize,
    seed: Option<u64>,
) -> PyResult<PyTtResult> {
    let cfg = build_tt_config(
        rel_tol,
        max_rank,
        max_ranks,
        use_rsvd,
        oversampling,
        power_iters,
        seed,
    );
    let inner = match (&tensor.inner, &*tensor.ctx.handle) {
        #[cfg(feature = "cuda")]
        (TensorInner::CudaF32(t), ClientHandle::Cuda { client, .. }) => {
            TtInner::CudaF32(core_tt_svd(client, t, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "cuda")]
        (TensorInner::CudaF64(t), ClientHandle::Cuda { client, .. }) => {
            TtInner::CudaF64(core_tt_svd(client, t, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "wgpu")]
        (TensorInner::WgpuF32(t), ClientHandle::Wgpu { client, .. }) => {
            TtInner::WgpuF32(core_tt_svd(client, t, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "wgpu-spirv")]
        (TensorInner::WgpuF64(t), ClientHandle::Wgpu { client, .. }) => {
            TtInner::WgpuF64(core_tt_svd(client, t, &cfg).map_err(map_err)?)
        }
        _ => unreachable!(),
    };
    Ok(PyTtResult {
        ctx: tensor.ctx.clone(),
        inner,
    })
}

/// Re-compress (round) a Tensor-Train tensor on GPU (Oseledets Algorithm 2).
///
/// Reduces inflated TT bond ranks (for instance after TT addition or Hadamard
/// products) without materializing the dense tensor. Performs a right-to-left
/// QR orthogonalization sweep followed by a left-to-right truncated SVD sweep
/// in ``O(d · I · r³)`` operations, guaranteeing
/// ``‖T - T_round‖_F <= rel_tol · ‖T‖_F`` (unless further capped by `max_rank`
/// or `max_ranks`).
///
/// Parameters
/// ----------
/// tt : TtResult
///     Input GPU-resident Tensor-Train tensor.
/// rel_tol : float, default=1e-6
///     Target relative Frobenius truncation error ``ε``.
/// max_rank : int, optional
///     Optional uniform cap on every internal TT bond rank ``r_k``.
/// max_ranks : sequence of int, optional
///     Optional per-bond rank caps (length ``ndim - 1`` or ``ndim + 1``).
/// use_rsvd : bool, default=False
///     If ``True``, use randomized SVD during the truncation sweep.
/// oversampling : int, default=8
///     Gaussian sketch oversampling parameter when ``use_rsvd=True``.
/// power_iters : int, default=1
///     Subspace power iterations when ``use_rsvd=True``.
/// seed : int, optional
///     Optional PRNG seed for deterministic randomized SVD.
///
/// Returns
/// -------
/// TtResult
///     Rounded GPU-resident Tensor-Train tensor with reduced bond ranks.
///
/// Raises
/// ------
/// RuntimeError
///     If rank constraints are invalid or GPU QR / SVD fails.
///
/// References
/// ----------
/// Oseledets, I. V. (2011). "Tensor-Train decomposition." *SIAM Journal on
/// Scientific Computing*, 33(5), 2295–2317.
#[pyfunction]
#[pyo3(signature = (tt, *, rel_tol=1e-6, max_rank=None, max_ranks=None, use_rsvd=false, oversampling=8, power_iters=1, seed=None))]
#[allow(clippy::too_many_arguments)]
fn tt_round(
    tt: &PyTtResult,
    rel_tol: f64,
    max_rank: Option<usize>,
    max_ranks: Option<Vec<usize>>,
    use_rsvd: bool,
    oversampling: usize,
    power_iters: usize,
    seed: Option<u64>,
) -> PyResult<PyTtResult> {
    let cfg = build_tt_config(
        rel_tol,
        max_rank,
        max_ranks,
        use_rsvd,
        oversampling,
        power_iters,
        seed,
    );
    let inner = match (&tt.inner, &*tt.ctx.handle) {
        #[cfg(feature = "cuda")]
        (TtInner::CudaF32(t), ClientHandle::Cuda { client, .. }) => {
            TtInner::CudaF32(core_tt_round(client, t, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "cuda")]
        (TtInner::CudaF64(t), ClientHandle::Cuda { client, .. }) => {
            TtInner::CudaF64(core_tt_round(client, t, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "wgpu")]
        (TtInner::WgpuF32(t), ClientHandle::Wgpu { client, .. }) => {
            TtInner::WgpuF32(core_tt_round(client, t, &cfg).map_err(map_err)?)
        }
        #[cfg(feature = "wgpu-spirv")]
        (TtInner::WgpuF64(t), ClientHandle::Wgpu { client, .. }) => {
            TtInner::WgpuF64(core_tt_round(client, t, &cfg).map_err(map_err)?)
        }
        _ => unreachable!(),
    };
    Ok(PyTtResult {
        ctx: tt.ctx.clone(),
        inner,
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDenseTensor>()?;
    m.add_class::<PyTuckerResult>()?;
    m.add_class::<PyCpResult>()?;
    m.add_class::<PyTtResult>()?;
    m.add_function(wrap_pyfunction!(hosvd, m)?)?;
    m.add_function(wrap_pyfunction!(tucker_hooi, m)?)?;
    m.add_function(wrap_pyfunction!(mttkrp, m)?)?;
    m.add_function(wrap_pyfunction!(cp_als, m)?)?;
    m.add_function(wrap_pyfunction!(tt_svd, m)?)?;
    m.add_function(wrap_pyfunction!(tt_round, m)?)?;
    Ok(())
}
