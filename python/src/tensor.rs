//! Python `PyO3` bindings for GPU Tensor Decompositions:
//! `DenseTensor`, `TuckerResult`, `CpResult`, `TtResult`, `hosvd`, `tucker_hooi`,
//! `mttkrp`, `cp_als`, `tt_svd`, and `tt_round`.

use libresparse::{
    CpConfig, CpDecomposition, CpInit, DenseTensor, Transpose, TtConfig, TtTensor, TuckerConfig,
    TuckerDecomposition, cp_als as core_cp_als, hosvd_with_config, mttkrp as core_mttkrp,
    tt_round as core_tt_round, tt_svd as core_tt_svd, tucker_hooi as core_tucker_hooi,
};
#[cfg(feature = "cuda")]
use libresparse::CudaRuntime;
#[cfg(feature = "wgpu")]
use libresparse::WgpuRuntime;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::{ClientHandle, DenseInner, Dtype, PyContext, PyDenseMatrix, PyDeviceVec, VecInner, map_err};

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

/// GPU-resident N-way dense tensor.
///
/// NumPy interoperability (`from_numpy` / `to_numpy`) uses standard NumPy C (row-major) order
/// automatically, while GPU storage uses column-major layout for zero-copy BLAS-3 contractions.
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
    /// Allocate a zero-initialized GPU tensor of `shape`.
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

    /// Upload an N-D NumPy `float64` or `float32` array (standard C-order) to the GPU.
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

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.shape_slice())
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.shape_slice().len()
    }

    #[getter]
    fn numel(&self) -> usize {
        self.shape_slice().iter().product()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.dtype_str()
    }

    /// Mode-`mode` matricization (unfolding) on GPU.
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

    /// Inverse mode-`mode` unfolding (folding) from a `DenseMatrix` back into a `DenseTensor`.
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

    /// Mode-`mode` tensor-matrix product `X x_mode op(mat)` on GPU.
    #[pyo3(signature = (mode, mat, trans=false))]
    fn ttm(&self, mode: usize, mat: &PyDenseMatrix, trans: bool) -> PyResult<Self> {
        let tr = if trans {
            Transpose::Trans
        } else {
            Transpose::NoTrans
        };
        let inner = match (&self.inner, &mat.inner, &*self.ctx.handle) {
            #[cfg(feature = "cuda")]
            (TensorInner::CudaF32(t), DenseInner::CudaF32(m), ClientHandle::Cuda { client, .. }) => {
                TensorInner::CudaF32(t.ttm(client, mode, m, tr).map_err(map_err)?)
            }
            #[cfg(feature = "cuda")]
            (TensorInner::CudaF64(t), DenseInner::CudaF64(m), ClientHandle::Cuda { client, .. }) => {
                TensorInner::CudaF64(t.ttm(client, mode, m, tr).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            (TensorInner::WgpuF32(t), DenseInner::WgpuF32(m), ClientHandle::Wgpu { client, .. }) => {
                TensorInner::WgpuF32(t.ttm(client, mode, m, tr).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            (TensorInner::WgpuF64(t), DenseInner::WgpuF64(m), ClientHandle::Wgpu { client, .. }) => {
                TensorInner::WgpuF64(t.ttm(client, mode, m, tr).map_err(map_err)?)
            }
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

    /// Frobenius norm computed on GPU.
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

    /// Relative Frobenius error `||self - other||_F / ||self||_F` on GPU.
    fn relative_error(&self, other: &Self) -> PyResult<f64> {
        match (&self.inner, &other.inner, &*self.ctx.handle) {
            #[cfg(feature = "cuda")]
            (TensorInner::CudaF32(a), TensorInner::CudaF32(b), ClientHandle::Cuda { client, .. }) => {
                a.relative_error(client, b).map_err(map_err)
            }
            #[cfg(feature = "cuda")]
            (TensorInner::CudaF64(a), TensorInner::CudaF64(b), ClientHandle::Cuda { client, .. }) => {
                a.relative_error(client, b).map_err(map_err)
            }
            #[cfg(feature = "wgpu")]
            (TensorInner::WgpuF32(a), TensorInner::WgpuF32(b), ClientHandle::Wgpu { client, .. }) => {
                a.relative_error(client, b).map_err(map_err)
            }
            #[cfg(feature = "wgpu-spirv")]
            (TensorInner::WgpuF64(a), TensorInner::WgpuF64(b), ClientHandle::Wgpu { client, .. }) => {
                a.relative_error(client, b).map_err(map_err)
            }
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

/// GPU-resident Tucker decomposition (`core`, orthonormal `factors`, `reconstruct`).
#[pyclass(name = "TuckerResult")]
pub struct PyTuckerResult {
    ctx: PyContext,
    inner: TuckerInner,
}

#[pymethods]
impl PyTuckerResult {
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

/// GPU-resident CP (CANDECOMP/PARAFAC) decomposition (`weights`, `factors`, `fit`, `reconstruct`).
#[pyclass(name = "CpResult")]
pub struct PyCpResult {
    ctx: PyContext,
    inner: CpInner,
}

#[pymethods]
impl PyCpResult {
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

/// GPU-resident Tensor-Train (TT / MPS) decomposition (`cores`, `ranks`, `frobenius_norm`, `dot`, `round`).
#[pyclass(name = "TtResult")]
pub struct PyTtResult {
    ctx: PyContext,
    inner: TtInner,
}

#[pymethods]
impl PyTtResult {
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

/// Sequentially Truncated Higher-Order SVD (ST-HOSVD) on GPU.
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

/// Higher-Order Orthogonal Iteration (HOOI) Tucker decomposition on GPU.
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

/// Matricized Tensor Times Khatri–Rao Product (MTTKRP) on GPU.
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

/// Canonical Polyadic Alternating Least Squares (CP-ALS) decomposition on GPU.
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

/// Tensor-Train SVD (TT-SVD, Oseledets Algorithm 1) on GPU.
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

/// Tensor-Train Rounding (Oseledets Algorithm 2) on GPU.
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
