//! PyO3 + DLPack v1.0 Python bindings for `libresparse`.

mod distributed;
mod dlpack;
mod id_cur;
mod nystrom;
mod tensor;
mod tensor_core;
mod tier17;
mod trace;

use std::sync::Arc;

use libresparse::{
    AdditiveSchwarzPreconditioner, AmgConfig, AmgPreconditioner, BlockedEllMatrix, BsrMatrix,
    CoarseSpaceKind, ComputeClient, CsrMatrix, CsrTriangularAnalysis, DenseMatrix, DeviceVec, Diag,
    EigenTarget, GmresConfig, GpuContext, Ic0Preconditioner, IdentityPreconditioner,
    Ilu0Preconditioner, IterativeConfig, JacobiPreconditioner, LinearOperator, LobpcgConfig,
    LocalSolverKind, Ordering, Preconditioner, RsvdConfig, SchwarzConfig, SchwarzVariant,
    SellCsConfig, SellCsMatrix, SolveReport, SparseCholesky, SparseLdlt, SparseLu, SparseLuConfig,
    SparseQr, Transpose, Uplo, bicgstab_solve, blocked_ell_spmm, blocked_ell_spmv,
    bsr_to_blocked_ell, csr_sddmm, csr_spmm, csr_spmv, csr_spsm, csr_to_blocked_ell,
    csr_to_sellcs_with_config, gmres_solve, lobpcg_solve, minres_solve, pcg_solve, rsvd_csr,
    sellcs_spmm, sellcs_spmv, sync_device,
};
#[cfg(feature = "cuda")]
use libresparse::{
    CudaRuntime, cuda_memcpy_dtoh, dense_as_cuda_view, dense_from_cuda_ptr, vec_as_cuda_view,
    vec_from_cuda_ptr,
};
#[cfg(feature = "wgpu")]
use libresparse::WgpuRuntime;

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::dlpack::{
    DlFloatKind, ImportedDlTensor, KDL_CPU, KDL_CUDA, MatrixOrder, consume_dlpack, export_cpu_f32,
    export_cpu_f64,
};
#[cfg(feature = "cuda")]
use crate::dlpack::export_cuda_view;

pub(crate) fn map_err(e: libresparse::LibreSparseError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

// ============================================================================
// Runtime Backend & Typed Container Enums
// ============================================================================

#[derive(Clone)]
pub(crate) enum ClientHandle {
    #[cfg(feature = "cuda")]
    Cuda {
        client: ComputeClient<CudaRuntime>,
        device_id: i32,
    },
    #[cfg(feature = "wgpu")]
    Wgpu {
        client: ComputeClient<WgpuRuntime>,
        spirv: bool,
    },
}

impl ClientHandle {
    fn backend_name(&self) -> &'static str {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { .. } => "cuda",
            #[cfg(feature = "wgpu")]
            Self::Wgpu { spirv: true, .. } => "wgpu-spirv",
            #[cfg(feature = "wgpu")]
            Self::Wgpu { spirv: false, .. } => "wgpu",
        }
    }

    pub(crate) fn supports_f64(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { .. } => true,
            #[cfg(feature = "wgpu")]
            Self::Wgpu { spirv, .. } => *spirv,
        }
    }

    fn dlpack_device(&self) -> (i32, i32) {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { device_id, .. } => (KDL_CUDA, *device_id),
            #[cfg(feature = "wgpu")]
            Self::Wgpu { .. } => (KDL_CPU, 0),
        }
    }

    fn sync(&self) -> PyResult<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { client, .. } => sync_device(client).map_err(map_err),
            #[cfg(feature = "wgpu")]
            Self::Wgpu { client, .. } => sync_device(client).map_err(map_err),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dtype {
    F32,
    F64,
}

impl Dtype {
    pub(crate) fn parse(s: &str) -> PyResult<Self> {
        match s {
            "f32" | "float32" => Ok(Self::F32),
            "f64" | "float64" => Ok(Self::F64),
            other => Err(PyValueError::new_err(format!(
                "unsupported dtype `{other}` (expected 'float32'/'f32' or 'float64'/'f64')"
            ))),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "float32",
            Self::F64 => "float64",
        }
    }
}

pub(crate) fn parse_ordering(s: &str) -> PyResult<Ordering> {
    match s.to_ascii_lowercase().as_str() {
        "amd" => Ok(Ordering::Amd),
        "colamd" => Ok(Ordering::Colamd),
        "nd" | "nested_dissection" | "nesteddissection" => Ok(Ordering::NestedDissection),
        "natural" | "none" => Ok(Ordering::Natural),
        other => Err(PyValueError::new_err(format!(
            "unknown ordering `{other}` (expected 'amd', 'colamd', 'nd', or 'natural')"
        ))),
    }
}

fn parse_schwarz_variant(s: &str) -> PyResult<SchwarzVariant> {
    match s.to_ascii_lowercase().as_str() {
        "ras" | "restricted" => Ok(SchwarzVariant::Restricted),
        "as" | "additive" => Ok(SchwarzVariant::Additive),
        "scaled" | "scaled_additive" | "scaledadditive" => Ok(SchwarzVariant::ScaledAdditive),
        other => Err(PyValueError::new_err(format!(
            "unknown Schwarz variant `{other}` (expected 'restricted'/'ras', 'additive'/'as', or 'scaled_additive')"
        ))),
    }
}

fn parse_local_solver(s: &str) -> PyResult<LocalSolverKind> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(LocalSolverKind::Auto),
        "cholesky" | "chol" => Ok(LocalSolverKind::Cholesky),
        "lu" => Ok(LocalSolverKind::Lu),
        other => Err(PyValueError::new_err(format!(
            "unknown local_solver `{other}` (expected 'auto', 'cholesky', or 'lu')"
        ))),
    }
}

fn parse_coarse_space(s: &str) -> PyResult<CoarseSpaceKind> {
    match s.to_ascii_lowercase().as_str() {
        "none" => Ok(CoarseSpaceKind::None),
        "nicolaides" => Ok(CoarseSpaceKind::Nicolaides),
        "spectral" | "geneo" => Ok(CoarseSpaceKind::Spectral),
        "schur" | "schur_interface" | "schurinterface" => Ok(CoarseSpaceKind::SchurInterface),
        other => Err(PyValueError::new_err(format!(
            "unknown coarse_space `{other}` (expected 'none', 'nicolaides', 'spectral', or 'schur_interface')"
        ))),
    }
}

// ============================================================================
// Context
// ============================================================================

/// GPU execution context managing a CUDA or WGPU compute client.
#[pyclass(name = "Context")]
#[derive(Clone)]
pub struct PyContext {
    pub(crate) handle: Arc<ClientHandle>,
}

#[pymethods]
impl PyContext {
    #[new]
    #[pyo3(signature = (backend="auto", device_id=0))]
    fn new(backend: &str, device_id: i32) -> PyResult<Self> {
        let lower = backend.to_ascii_lowercase();
        let handle = match lower.as_str() {
            "auto" => {
                #[cfg(feature = "cuda")]
                {
                    let client = GpuContext::cuda(device_id as usize).client().clone();
                    ClientHandle::Cuda { client, device_id }
                }
                #[cfg(all(not(feature = "cuda"), feature = "wgpu"))]
                {
                    let _ = device_id;
                    let client = GpuContext::wgpu().client().clone();
                    ClientHandle::Wgpu {
                        client,
                        spirv: cfg!(feature = "wgpu-spirv"),
                    }
                }
                #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
                {
                    let _ = device_id;
                    return Err(PyRuntimeError::new_err(
                        "libresparse was compiled without any GPU backend",
                    ));
                }
            }
            "cuda" => {
                #[cfg(feature = "cuda")]
                {
                    let client = GpuContext::cuda(device_id as usize).client().clone();
                    ClientHandle::Cuda { client, device_id }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = device_id;
                    return Err(PyRuntimeError::new_err(
                        "libresparse was compiled without the `cuda` feature",
                    ));
                }
            }
            "wgpu" | "wgpu-spirv" => {
                #[cfg(feature = "wgpu")]
                {
                    let _ = device_id;
                    let client = GpuContext::wgpu().client().clone();
                    ClientHandle::Wgpu {
                        client,
                        spirv: cfg!(feature = "wgpu-spirv"),
                    }
                }
                #[cfg(not(feature = "wgpu"))]
                {
                    let _ = device_id;
                    return Err(PyRuntimeError::new_err(
                        "libresparse was compiled without the `wgpu` feature",
                    ));
                }
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown backend `{other}` (expected 'auto', 'cuda', or 'wgpu')"
                )));
            }
        };
        Ok(Self {
            handle: Arc::new(handle),
        })
    }

    /// Active backend name (`"cuda"`, `"wgpu-spirv"`, or `"wgpu"`).
    #[getter]
    fn backend(&self) -> &'static str {
        self.handle.backend_name()
    }

    /// Whether 64-bit floating-point (`float64`) is supported on this backend.
    #[getter]
    fn supports_f64(&self) -> bool {
        self.handle.supports_f64()
    }

    /// Block until all queued GPU operations on this context finish.
    fn sync(&self) -> PyResult<()> {
        self.handle.sync()
    }

    fn __repr__(&self) -> String {
        format!(
            "Context(backend='{}', supports_f64={})",
            self.handle.backend_name(),
            self.handle.supports_f64()
        )
    }
}

// ============================================================================
// DeviceVec (with DLPack v1.0 Zero-Copy Export & Import)
// ============================================================================

pub(crate) enum VecInner {
    #[cfg(feature = "cuda")]
    CudaF32(DeviceVec<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(DeviceVec<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(DeviceVec<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(DeviceVec<WgpuRuntime, f64>),
}

/// GPU-resident 1D dense vector (`float32` or `float64`) supporting zero-copy DLPack v1.0.
#[pyclass(name = "DeviceVec")]
pub struct PyDeviceVec {
    pub(crate) ctx: PyContext,
    pub(crate) inner: VecInner,
}

impl PyDeviceVec {
    fn dtype_enum(&self) -> Dtype {
        match &self.inner {
            #[cfg(feature = "cuda")]
            VecInner::CudaF32(_) => Dtype::F32,
            #[cfg(feature = "cuda")]
            VecInner::CudaF64(_) => Dtype::F64,
            #[cfg(feature = "wgpu")]
            VecInner::WgpuF32(_) => Dtype::F32,
            #[cfg(feature = "wgpu-spirv")]
            VecInner::WgpuF64(_) => Dtype::F64,
        }
    }

    fn len_usize(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            VecInner::CudaF32(v) => v.len(),
            #[cfg(feature = "cuda")]
            VecInner::CudaF64(v) => v.len(),
            #[cfg(feature = "wgpu")]
            VecInner::WgpuF32(v) => v.len(),
            #[cfg(feature = "wgpu-spirv")]
            VecInner::WgpuF64(v) => v.len(),
        }
    }

    fn from_f32_slice(ctx: &PyContext, data: &[f32]) -> Self {
        let inner = match ctx.handle.as_ref() {
            #[cfg(feature = "cuda")]
            ClientHandle::Cuda { client, .. } => {
                VecInner::CudaF32(DeviceVec::from_slice(client, data))
            }
            #[cfg(feature = "wgpu")]
            ClientHandle::Wgpu { client, .. } => {
                VecInner::WgpuF32(DeviceVec::from_slice(client, data))
            }
        };
        Self {
            ctx: ctx.clone(),
            inner,
        }
    }

    fn from_f64_slice(ctx: &PyContext, data: &[f64]) -> PyResult<Self> {
        let inner = match ctx.handle.as_ref() {
            #[cfg(feature = "cuda")]
            ClientHandle::Cuda { client, .. } => {
                VecInner::CudaF64(DeviceVec::from_slice(client, data))
            }
            #[cfg(feature = "wgpu")]
            ClientHandle::Wgpu {
                client,
                spirv: true,
            } => {
                #[cfg(feature = "wgpu-spirv")]
                {
                    VecInner::WgpuF64(DeviceVec::from_slice(client, data))
                }
                #[cfg(not(feature = "wgpu-spirv"))]
                {
                    let _ = client;
                    return Err(PyRuntimeError::new_err(
                        "float64 requires CUDA or wgpu-spirv backend",
                    ));
                }
            }
            #[cfg(feature = "wgpu")]
            ClientHandle::Wgpu { spirv: false, .. } => {
                return Err(PyRuntimeError::new_err(
                    "float64 is not supported on WGSL WGPU backend; use float32 or CUDA",
                ));
            }
        };
        Ok(Self {
            ctx: ctx.clone(),
            inner,
        })
    }

    pub(crate) fn zeros_typed(ctx: &PyContext, len: usize, dtype: Dtype) -> PyResult<Self> {
        let inner = match (ctx.handle.as_ref(), dtype) {
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F32) => {
                VecInner::CudaF32(DeviceVec::zeros(client, len))
            }
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F64) => {
                VecInner::CudaF64(DeviceVec::zeros(client, len))
            }
            #[cfg(feature = "wgpu")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F32) => {
                VecInner::WgpuF32(DeviceVec::zeros(client, len))
            }
            #[cfg(feature = "wgpu-spirv")]
            (
                ClientHandle::Wgpu {
                    client,
                    spirv: true,
                },
                Dtype::F64,
            ) => VecInner::WgpuF64(DeviceVec::zeros(client, len)),
            #[cfg(feature = "wgpu")]
            (ClientHandle::Wgpu { .. }, Dtype::F64) => {
                return Err(PyRuntimeError::new_err(
                    "float64 requires CUDA or wgpu-spirv backend",
                ));
            }
        };
        Ok(Self {
            ctx: ctx.clone(),
            inner,
        })
    }
}

#[pymethods]
impl PyDeviceVec {
    /// Allocate a zero-initialized GPU vector.
    #[staticmethod]
    #[pyo3(signature = (ctx, length, dtype="float64"))]
    fn zeros(ctx: &PyContext, length: usize, dtype: &str) -> PyResult<Self> {
        Self::zeros_typed(ctx, length, Dtype::parse(dtype)?)
    }

    /// Upload a 1D NumPy `float32` or `float64` array to the GPU.
    #[staticmethod]
    fn from_numpy(ctx: &PyContext, arr: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(a64) = arr.extract::<PyReadonlyArray1<'_, f64>>() {
            let slice = a64.as_slice().map_err(|_| {
                PyValueError::new_err("array must be contiguous; pass np.ascontiguousarray(arr)")
            })?;
            return Self::from_f64_slice(ctx, slice);
        }
        if let Ok(a32) = arr.extract::<PyReadonlyArray1<'_, f32>>() {
            let slice = a32.as_slice().map_err(|_| {
                PyValueError::new_err("array must be contiguous; pass np.ascontiguousarray(arr)")
            })?;
            return Ok(Self::from_f32_slice(ctx, slice));
        }
        Err(PyTypeError::new_err(
            "expected a 1D numpy ndarray of dtype float32 or float64",
        ))
    }

    /// Import a 1D tensor via the DLPack v1.0 / legacy protocol (zero host round-trip on CUDA!).
    #[staticmethod]
    fn from_dlpack(py: Python<'_>, ctx: &PyContext, obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let imported = consume_dlpack(py, obj)?;
        match imported {
            ImportedDlTensor::CpuF32 { shape, data } => {
                if shape.len() != 1 {
                    return Err(PyValueError::new_err("DeviceVec.from_dlpack expects a 1D tensor"));
                }
                Ok(Self::from_f32_slice(ctx, &data))
            }
            ImportedDlTensor::CpuF64 { shape, data } => {
                if shape.len() != 1 {
                    return Err(PyValueError::new_err("DeviceVec.from_dlpack expects a 1D tensor"));
                }
                Self::from_f64_slice(ctx, &data)
            }
            ImportedDlTensor::CudaContiguous {
                ptr,
                device_id,
                dtype,
                shape,
                _guard,
                ..
            } => {
                if shape.len() != 1 {
                    return Err(PyValueError::new_err("DeviceVec.from_dlpack expects a 1D tensor"));
                }
                let n = shape[0];
                #[cfg(feature = "cuda")]
                if let ClientHandle::Cuda {
                    client,
                    device_id: ctx_dev,
                } = ctx.handle.as_ref()
                {
                    if device_id != *ctx_dev {
                        return Err(PyValueError::new_err(format!(
                            "DLPack CUDA device mismatch: tensor is on cuda:{device_id}, context is on cuda:{ctx_dev}"
                        )));
                    }
                    let inner = match dtype {
                        DlFloatKind::F32 => {
                            let v = unsafe { vec_from_cuda_ptr::<f32>(client, ptr, n) }
                                .map_err(map_err)?;
                            VecInner::CudaF32(v)
                        }
                        DlFloatKind::F64 => {
                            let v = unsafe { vec_from_cuda_ptr::<f64>(client, ptr, n) }
                                .map_err(map_err)?;
                            VecInner::CudaF64(v)
                        }
                    };
                    drop(_guard);
                    return Ok(Self {
                        ctx: ctx.clone(),
                        inner,
                    });
                }
                #[cfg(feature = "cuda")]
                {
                    // Fallback: importing a CUDA DLPack tensor into a WGPU context via DtoH staging.
                    let out = match dtype {
                        DlFloatKind::F32 => {
                            let mut bytes = vec![0u8; n * 4];
                            unsafe { cuda_memcpy_dtoh(&mut bytes, ptr) }.map_err(map_err)?;
                            let vals: Vec<f32> = bytes
                                .chunks_exact(4)
                                .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                                .collect();
                            Self::from_f32_slice(ctx, &vals)
                        }
                        DlFloatKind::F64 => {
                            let mut bytes = vec![0u8; n * 8];
                            unsafe { cuda_memcpy_dtoh(&mut bytes, ptr) }.map_err(map_err)?;
                            let vals: Vec<f64> = bytes
                                .chunks_exact(8)
                                .map(|c| {
                                    f64::from_ne_bytes([
                                        c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                                    ])
                                })
                                .collect();
                            Self::from_f64_slice(ctx, &vals)?
                        }
                    };
                    drop(_guard);
                    Ok(out)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (ptr, dtype, n, _guard);
                    Err(PyRuntimeError::new_err(
                        "cannot import CUDA DLPack tensor without the `cuda` feature",
                    ))
                }
            }
        }
    }

    /// Download the vector to a 1D NumPy array.
    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (VecInner::CudaF32(v), ClientHandle::Cuda { client, .. }) => {
                let data = v.to_vec(client).map_err(map_err)?;
                Ok(data.into_pyarray(py).into_any())
            }
            #[cfg(feature = "cuda")]
            (VecInner::CudaF64(v), ClientHandle::Cuda { client, .. }) => {
                let data = v.to_vec(client).map_err(map_err)?;
                Ok(data.into_pyarray(py).into_any())
            }
            #[cfg(feature = "wgpu")]
            (VecInner::WgpuF32(v), ClientHandle::Wgpu { client, .. }) => {
                let data = v.to_vec(client).map_err(map_err)?;
                Ok(data.into_pyarray(py).into_any())
            }
            #[cfg(feature = "wgpu-spirv")]
            (VecInner::WgpuF64(v), ClientHandle::Wgpu { client, .. }) => {
                let data = v.to_vec(client).map_err(map_err)?;
                Ok(data.into_pyarray(py).into_any())
            }
            _ => unreachable!("mismatched context and vector backend"),
        }
    }

    /// DLPack device tuple `(device_type, device_id)` (`(2, id)` on CUDA, `(1, 0)` on WGPU).
    fn __dlpack_device__(&self) -> (i32, i32) {
        self.ctx.handle.dlpack_device()
    }

    /// Export this vector via DLPack v1.0 (zero-copy `CUdeviceptr` on CUDA!).
    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<&Bound<'_, PyAny>>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = stream;
        let versioned = max_version.is_some_and(|(maj, _)| maj >= 1);
        let force_cpu = dl_device.is_some_and(|(dt, _)| dt == KDL_CPU);
        let force_copy = copy.unwrap_or(false);
        let shape = vec![self.len_usize() as i64];
        let strides = vec![1i64];

        match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (VecInner::CudaF32(v), ClientHandle::Cuda { client, .. }) => {
                if force_cpu {
                    let data = v.to_vec(client).map_err(map_err)?;
                    export_cpu_f32(py, data, shape, strides, versioned)
                } else if force_copy {
                    let cloned = v.clone_device(client);
                    let view = vec_as_cuda_view(client, &cloned).map_err(map_err)?;
                    export_cuda_view(py, view, 32, shape, strides, versioned)
                } else {
                    let view = vec_as_cuda_view(client, v).map_err(map_err)?;
                    export_cuda_view(py, view, 32, shape, strides, versioned)
                }
            }
            #[cfg(feature = "cuda")]
            (VecInner::CudaF64(v), ClientHandle::Cuda { client, .. }) => {
                if force_cpu {
                    let data = v.to_vec(client).map_err(map_err)?;
                    export_cpu_f64(py, data, shape, strides, versioned)
                } else if force_copy {
                    let cloned = v.clone_device(client);
                    let view = vec_as_cuda_view(client, &cloned).map_err(map_err)?;
                    export_cuda_view(py, view, 64, shape, strides, versioned)
                } else {
                    let view = vec_as_cuda_view(client, v).map_err(map_err)?;
                    export_cuda_view(py, view, 64, shape, strides, versioned)
                }
            }
            #[cfg(feature = "wgpu")]
            (VecInner::WgpuF32(v), ClientHandle::Wgpu { client, .. }) => {
                let data = v.to_vec(client).map_err(map_err)?;
                export_cpu_f32(py, data, shape, strides, versioned)
            }
            #[cfg(feature = "wgpu-spirv")]
            (VecInner::WgpuF64(v), ClientHandle::Wgpu { client, .. }) => {
                let data = v.to_vec(client).map_err(map_err)?;
                export_cpu_f64(py, data, shape, strides, versioned)
            }
            _ => unreachable!("mismatched context and vector backend"),
        }
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.dtype_enum().as_str()
    }

    #[getter]
    fn shape(&self) -> (usize,) {
        (self.len_usize(),)
    }

    fn __len__(&self) -> usize {
        self.len_usize()
    }

    fn __repr__(&self) -> String {
        format!(
            "DeviceVec(len={}, dtype='{}', backend='{}')",
            self.len_usize(),
            self.dtype_enum().as_str(),
            self.ctx.handle.backend_name()
        )
    }
}

// ============================================================================
// DenseMatrix (Column-Major, with DLPack v1.0 Zero-Copy Export & Import)
// ============================================================================

pub(crate) enum DenseInner {
    #[cfg(feature = "cuda")]
    CudaF32(DenseMatrix<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(DenseMatrix<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(DenseMatrix<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(DenseMatrix<WgpuRuntime, f64>),
}

/// GPU-resident column-major 2D dense matrix (`float32` or `float64`) with DLPack v1.0 interop.
#[pyclass(name = "DenseMatrix")]
pub struct PyDenseMatrix {
    pub(crate) ctx: PyContext,
    pub(crate) inner: DenseInner,
}

impl PyDenseMatrix {
    pub(crate) fn dtype_enum(&self) -> Dtype {
        match &self.inner {
            #[cfg(feature = "cuda")]
            DenseInner::CudaF32(_) => Dtype::F32,
            #[cfg(feature = "cuda")]
            DenseInner::CudaF64(_) => Dtype::F64,
            #[cfg(feature = "wgpu")]
            DenseInner::WgpuF32(_) => Dtype::F32,
            #[cfg(feature = "wgpu-spirv")]
            DenseInner::WgpuF64(_) => Dtype::F64,
        }
    }

    pub(crate) fn shape_tuple(&self) -> (usize, usize) {
        self.dims()
    }

    fn dims(&self) -> (usize, usize) {
        match &self.inner {
            #[cfg(feature = "cuda")]
            DenseInner::CudaF32(m) => (m.nrows(), m.ncols()),
            #[cfg(feature = "cuda")]
            DenseInner::CudaF64(m) => (m.nrows(), m.ncols()),
            #[cfg(feature = "wgpu")]
            DenseInner::WgpuF32(m) => (m.nrows(), m.ncols()),
            #[cfg(feature = "wgpu-spirv")]
            DenseInner::WgpuF64(m) => (m.nrows(), m.ncols()),
        }
    }

    fn from_col_major_f32(
        ctx: &PyContext,
        nrows: usize,
        ncols: usize,
        data: &[f32],
    ) -> PyResult<Self> {
        let inner = match ctx.handle.as_ref() {
            #[cfg(feature = "cuda")]
            ClientHandle::Cuda { client, .. } => {
                DenseInner::CudaF32(DenseMatrix::from_col_major(client, nrows, ncols, data).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            ClientHandle::Wgpu { client, .. } => {
                DenseInner::WgpuF32(DenseMatrix::from_col_major(client, nrows, ncols, data).map_err(map_err)?)
            }
        };
        Ok(Self {
            ctx: ctx.clone(),
            inner,
        })
    }

    fn from_col_major_f64(
        ctx: &PyContext,
        nrows: usize,
        ncols: usize,
        data: &[f64],
    ) -> PyResult<Self> {
        let inner = match ctx.handle.as_ref() {
            #[cfg(feature = "cuda")]
            ClientHandle::Cuda { client, .. } => {
                DenseInner::CudaF64(DenseMatrix::from_col_major(client, nrows, ncols, data).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            ClientHandle::Wgpu {
                client,
                spirv: true,
            } => DenseInner::WgpuF64(
                DenseMatrix::from_col_major(client, nrows, ncols, data).map_err(map_err)?,
            ),
            #[cfg(feature = "wgpu")]
            ClientHandle::Wgpu { .. } => {
                return Err(PyRuntimeError::new_err(
                    "float64 requires CUDA or wgpu-spirv backend",
                ));
            }
        };
        Ok(Self {
            ctx: ctx.clone(),
            inner,
        })
    }

    pub(crate) fn zeros_typed(
        ctx: &PyContext,
        nrows: usize,
        ncols: usize,
        dt: Dtype,
    ) -> PyResult<Self> {
        let inner = match (ctx.handle.as_ref(), dt) {
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F32) => {
                DenseInner::CudaF32(DenseMatrix::zeros(client, nrows, ncols))
            }
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F64) => {
                DenseInner::CudaF64(DenseMatrix::zeros(client, nrows, ncols))
            }
            #[cfg(feature = "wgpu")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F32) => {
                DenseInner::WgpuF32(DenseMatrix::zeros(client, nrows, ncols))
            }
            #[cfg(feature = "wgpu-spirv")]
            (
                ClientHandle::Wgpu {
                    client,
                    spirv: true,
                },
                Dtype::F64,
            ) => DenseInner::WgpuF64(DenseMatrix::zeros(client, nrows, ncols)),
            #[cfg(feature = "wgpu")]
            (ClientHandle::Wgpu { .. }, Dtype::F64) => {
                return Err(PyRuntimeError::new_err(
                    "float64 requires CUDA or wgpu-spirv backend",
                ));
            }
        };
        Ok(Self {
            ctx: ctx.clone(),
            inner,
        })
    }
}

#[pymethods]
impl PyDenseMatrix {
    #[staticmethod]
    #[pyo3(signature = (ctx, nrows, ncols, dtype="float64"))]
    fn zeros(ctx: &PyContext, nrows: usize, ncols: usize, dtype: &str) -> PyResult<Self> {
        Self::zeros_typed(ctx, nrows, ncols, Dtype::parse(dtype)?)
    }

    /// Upload a 2D NumPy `float32` or `float64` array (either C- or F-contiguous) to GPU.
    #[staticmethod]
    fn from_numpy(ctx: &PyContext, arr: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(a64) = arr.extract::<PyReadonlyArray2<'_, f64>>() {
            let (nrows, ncols) = (a64.shape()[0], a64.shape()[1]);
            let view = a64.as_array();
            let mut col_major = Vec::with_capacity(nrows * ncols);
            for c in 0..ncols {
                for r in 0..nrows {
                    col_major.push(view[(r, c)]);
                }
            }
            return Self::from_col_major_f64(ctx, nrows, ncols, &col_major);
        }
        if let Ok(a32) = arr.extract::<PyReadonlyArray2<'_, f32>>() {
            let (nrows, ncols) = (a32.shape()[0], a32.shape()[1]);
            let view = a32.as_array();
            let mut col_major = Vec::with_capacity(nrows * ncols);
            for c in 0..ncols {
                for r in 0..nrows {
                    col_major.push(view[(r, c)]);
                }
            }
            return Self::from_col_major_f32(ctx, nrows, ncols, &col_major);
        }
        Err(PyTypeError::new_err(
            "expected a 2D numpy ndarray of dtype float32 or float64",
        ))
    }

    /// Import a 2D tensor via DLPack v1.0 (zero host round-trip for F-contiguous CUDA tensors).
    #[staticmethod]
    fn from_dlpack(py: Python<'_>, ctx: &PyContext, obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let imported = consume_dlpack(py, obj)?;
        match imported {
            ImportedDlTensor::CpuF32 { shape, data } => {
                if shape.len() != 2 {
                    return Err(PyValueError::new_err("DenseMatrix.from_dlpack expects a 2D tensor"));
                }
                Self::from_col_major_f32(ctx, shape[0], shape[1], &data)
            }
            ImportedDlTensor::CpuF64 { shape, data } => {
                if shape.len() != 2 {
                    return Err(PyValueError::new_err("DenseMatrix.from_dlpack expects a 2D tensor"));
                }
                Self::from_col_major_f64(ctx, shape[0], shape[1], &data)
            }
            ImportedDlTensor::CudaContiguous {
                ptr,
                device_id,
                dtype,
                shape,
                order,
                _guard,
            } => {
                if shape.len() != 2 {
                    return Err(PyValueError::new_err("DenseMatrix.from_dlpack expects a 2D tensor"));
                }
                let (nrows, ncols) = (shape[0], shape[1]);
                #[cfg(feature = "cuda")]
                if let ClientHandle::Cuda {
                    client,
                    device_id: ctx_dev,
                } = ctx.handle.as_ref()
                    && order == MatrixOrder::ColMajor
                {
                    if device_id != *ctx_dev {
                        return Err(PyValueError::new_err(format!(
                            "DLPack CUDA device mismatch: tensor is on cuda:{device_id}, context is on cuda:{ctx_dev}"
                        )));
                    }
                    let inner = match dtype {
                        DlFloatKind::F32 => DenseInner::CudaF32(
                            unsafe { dense_from_cuda_ptr::<f32>(client, nrows, ncols, ptr) }
                                .map_err(map_err)?,
                        ),
                        DlFloatKind::F64 => DenseInner::CudaF64(
                            unsafe { dense_from_cuda_ptr::<f64>(client, nrows, ncols, ptr) }
                                .map_err(map_err)?,
                        ),
                    };
                    drop(_guard);
                    return Ok(Self {
                        ctx: ctx.clone(),
                        inner,
                    });
                }
                #[cfg(feature = "cuda")]
                {
                    let n = nrows * ncols;
                    let out = match dtype {
                        DlFloatKind::F32 => {
                            let mut bytes = vec![0u8; n * 4];
                            unsafe { cuda_memcpy_dtoh(&mut bytes, ptr) }.map_err(map_err)?;
                            let raw: Vec<f32> = bytes
                                .chunks_exact(4)
                                .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                                .collect();
                            let col = if order == MatrixOrder::ColMajor {
                                raw
                            } else {
                                let mut cm = vec![0.0f32; n];
                                for r in 0..nrows {
                                    for c in 0..ncols {
                                        cm[c * nrows + r] = raw[r * ncols + c];
                                    }
                                }
                                cm
                            };
                            Self::from_col_major_f32(ctx, nrows, ncols, &col)?
                        }
                        DlFloatKind::F64 => {
                            let mut bytes = vec![0u8; n * 8];
                            unsafe { cuda_memcpy_dtoh(&mut bytes, ptr) }.map_err(map_err)?;
                            let raw: Vec<f64> = bytes
                                .chunks_exact(8)
                                .map(|c| {
                                    f64::from_ne_bytes([
                                        c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                                    ])
                                })
                                .collect();
                            let col = if order == MatrixOrder::ColMajor {
                                raw
                            } else {
                                let mut cm = vec![0.0f64; n];
                                for r in 0..nrows {
                                    for c in 0..ncols {
                                        cm[c * nrows + r] = raw[r * ncols + c];
                                    }
                                }
                                cm
                            };
                            Self::from_col_major_f64(ctx, nrows, ncols, &col)?
                        }
                    };
                    drop(_guard);
                    Ok(out)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (ptr, dtype, nrows, ncols, order, _guard);
                    Err(PyRuntimeError::new_err(
                        "cannot import CUDA DLPack tensor without the `cuda` feature",
                    ))
                }
            }
        }
    }

    /// Download the dense matrix to a 2D NumPy array (C-order `(nrows, ncols)`).
    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let (nrows, ncols) = self.dims();
        match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF32(m), ClientHandle::Cuda { client, .. }) => {
                let cm = m.to_col_major_vec(client).map_err(map_err)?;
                let mut rm = vec![0.0f32; nrows * ncols];
                for c in 0..ncols {
                    for r in 0..nrows {
                        rm[r * ncols + c] = cm[c * nrows + r];
                    }
                }
                Ok(PyArray2::from_vec2(py, &rm.chunks(ncols.max(1)).take(nrows).map(|s| s.to_vec()).collect::<Vec<_>>())
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                    .into_any())
            }
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF64(m), ClientHandle::Cuda { client, .. }) => {
                let cm = m.to_col_major_vec(client).map_err(map_err)?;
                let mut rm = vec![0.0f64; nrows * ncols];
                for c in 0..ncols {
                    for r in 0..nrows {
                        rm[r * ncols + c] = cm[c * nrows + r];
                    }
                }
                Ok(PyArray2::from_vec2(py, &rm.chunks(ncols.max(1)).take(nrows).map(|s| s.to_vec()).collect::<Vec<_>>())
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                    .into_any())
            }
            #[cfg(feature = "wgpu")]
            (DenseInner::WgpuF32(m), ClientHandle::Wgpu { client, .. }) => {
                let cm = m.to_col_major_vec(client).map_err(map_err)?;
                let mut rm = vec![0.0f32; nrows * ncols];
                for c in 0..ncols {
                    for r in 0..nrows {
                        rm[r * ncols + c] = cm[c * nrows + r];
                    }
                }
                Ok(PyArray2::from_vec2(py, &rm.chunks(ncols.max(1)).take(nrows).map(|s| s.to_vec()).collect::<Vec<_>>())
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                    .into_any())
            }
            #[cfg(feature = "wgpu-spirv")]
            (DenseInner::WgpuF64(m), ClientHandle::Wgpu { client, .. }) => {
                let cm = m.to_col_major_vec(client).map_err(map_err)?;
                let mut rm = vec![0.0f64; nrows * ncols];
                for c in 0..ncols {
                    for r in 0..nrows {
                        rm[r * ncols + c] = cm[c * nrows + r];
                    }
                }
                Ok(PyArray2::from_vec2(py, &rm.chunks(ncols.max(1)).take(nrows).map(|s| s.to_vec()).collect::<Vec<_>>())
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                    .into_any())
            }
            _ => unreachable!("mismatched context and dense matrix backend"),
        }
    }

    fn __dlpack_device__(&self) -> (i32, i32) {
        self.ctx.handle.dlpack_device()
    }

    /// Export this column-major matrix via DLPack v1.0 (`strides=(1, nrows)` — zero-copy on CUDA!).
    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<&Bound<'_, PyAny>>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = stream;
        let versioned = max_version.is_some_and(|(maj, _)| maj >= 1);
        let force_cpu = dl_device.is_some_and(|(dt, _)| dt == KDL_CPU);
        let force_copy = copy.unwrap_or(false);
        let (nrows, ncols) = self.dims();
        let shape = vec![nrows as i64, ncols as i64];
        let strides = vec![1i64, nrows as i64];

        match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF32(m), ClientHandle::Cuda { client, .. }) => {
                if force_cpu {
                    let data = m.to_col_major_vec(client).map_err(map_err)?;
                    export_cpu_f32(py, data, shape, strides, versioned)
                } else if force_copy {
                    let cloned = m.clone_device(client);
                    let view = dense_as_cuda_view(client, &cloned).map_err(map_err)?;
                    export_cuda_view(py, view, 32, shape, strides, versioned)
                } else {
                    let view = dense_as_cuda_view(client, m).map_err(map_err)?;
                    export_cuda_view(py, view, 32, shape, strides, versioned)
                }
            }
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF64(m), ClientHandle::Cuda { client, .. }) => {
                if force_cpu {
                    let data = m.to_col_major_vec(client).map_err(map_err)?;
                    export_cpu_f64(py, data, shape, strides, versioned)
                } else if force_copy {
                    let cloned = m.clone_device(client);
                    let view = dense_as_cuda_view(client, &cloned).map_err(map_err)?;
                    export_cuda_view(py, view, 64, shape, strides, versioned)
                } else {
                    let view = dense_as_cuda_view(client, m).map_err(map_err)?;
                    export_cuda_view(py, view, 64, shape, strides, versioned)
                }
            }
            #[cfg(feature = "wgpu")]
            (DenseInner::WgpuF32(m), ClientHandle::Wgpu { client, .. }) => {
                let data = m.to_col_major_vec(client).map_err(map_err)?;
                export_cpu_f32(py, data, shape, strides, versioned)
            }
            #[cfg(feature = "wgpu-spirv")]
            (DenseInner::WgpuF64(m), ClientHandle::Wgpu { client, .. }) => {
                let data = m.to_col_major_vec(client).map_err(map_err)?;
                export_cpu_f64(py, data, shape, strides, versioned)
            }
            _ => unreachable!("mismatched context and dense matrix backend"),
        }
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        self.dims()
    }

    #[getter]
    fn nrows(&self) -> usize {
        self.dims().0
    }

    #[getter]
    fn ncols(&self) -> usize {
        self.dims().1
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.dtype_enum().as_str()
    }

    fn __repr__(&self) -> String {
        let (r, c) = self.dims();
        format!(
            "DenseMatrix(shape=({r}, {c}), dtype='{}', backend='{}')",
            self.dtype_enum().as_str(),
            self.ctx.handle.backend_name()
        )
    }
}

// ============================================================================
// CsrMatrix (SciPy First-Class Ingestion/Export + SpMV/SpMM/SDDMM/SpSM)
// ============================================================================

pub(crate) enum CsrInner {
    #[cfg(feature = "cuda")]
    CudaF32(CsrMatrix<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(CsrMatrix<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(CsrMatrix<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(CsrMatrix<WgpuRuntime, f64>),
}

/// GPU-resident Compressed Sparse Row (`CSR`) matrix with first-class `scipy.sparse` interop.
#[pyclass(name = "CsrMatrix")]
pub struct PyCsrMatrix {
    pub(crate) ctx: PyContext,
    pub(crate) inner: CsrInner,
}

fn extract_i32_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<i32>> {
    if let Ok(a32) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(a32.as_array().iter().copied().collect());
    }
    if let Ok(a64) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(a64.as_array().iter().map(|&x| x as i32).collect());
    }
    obj.extract::<Vec<i32>>()
}

impl PyCsrMatrix {
    fn from_host_f32(
        ctx: &PyContext,
        nrows: usize,
        ncols: usize,
        rp: &[i32],
        ci: &[i32],
        vals: &[f32],
    ) -> PyResult<Self> {
        let inner = match ctx.handle.as_ref() {
            #[cfg(feature = "cuda")]
            ClientHandle::Cuda { client, .. } => {
                CsrInner::CudaF32(CsrMatrix::from_host(client, nrows, ncols, rp, ci, vals).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            ClientHandle::Wgpu { client, .. } => {
                CsrInner::WgpuF32(CsrMatrix::from_host(client, nrows, ncols, rp, ci, vals).map_err(map_err)?)
            }
        };
        Ok(Self {
            ctx: ctx.clone(),
            inner,
        })
    }

    fn from_host_f64(
        ctx: &PyContext,
        nrows: usize,
        ncols: usize,
        rp: &[i32],
        ci: &[i32],
        vals: &[f64],
    ) -> PyResult<Self> {
        let inner = match ctx.handle.as_ref() {
            #[cfg(feature = "cuda")]
            ClientHandle::Cuda { client, .. } => {
                CsrInner::CudaF64(CsrMatrix::from_host(client, nrows, ncols, rp, ci, vals).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            ClientHandle::Wgpu {
                client,
                spirv: true,
            } => CsrInner::WgpuF64(
                CsrMatrix::from_host(client, nrows, ncols, rp, ci, vals).map_err(map_err)?,
            ),
            #[cfg(feature = "wgpu")]
            ClientHandle::Wgpu { .. } => {
                return Err(PyRuntimeError::new_err(
                    "float64 requires CUDA or wgpu-spirv backend",
                ));
            }
        };
        Ok(Self {
            ctx: ctx.clone(),
            inner,
        })
    }

    pub(crate) fn shape_nnz(&self) -> (usize, usize, usize, Dtype) {
        match &self.inner {
            #[cfg(feature = "cuda")]
            CsrInner::CudaF32(a) => (a.nrows(), a.ncols(), a.nnz(), Dtype::F32),
            #[cfg(feature = "cuda")]
            CsrInner::CudaF64(a) => (a.nrows(), a.ncols(), a.nnz(), Dtype::F64),
            #[cfg(feature = "wgpu")]
            CsrInner::WgpuF32(a) => (a.nrows(), a.ncols(), a.nnz(), Dtype::F32),
            #[cfg(feature = "wgpu-spirv")]
            CsrInner::WgpuF64(a) => (a.nrows(), a.ncols(), a.nnz(), Dtype::F64),
        }
    }
}

#[pymethods]
impl PyCsrMatrix {
    /// Upload a CSR matrix from `(nrows, ncols, indptr, indices, data)` arrays.
    #[staticmethod]
    fn from_arrays(
        ctx: &PyContext,
        nrows: usize,
        ncols: usize,
        indptr: &Bound<'_, PyAny>,
        indices: &Bound<'_, PyAny>,
        data: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let rp = extract_i32_vec(indptr)?;
        let ci = extract_i32_vec(indices)?;
        if let Ok(d64) = data.extract::<PyReadonlyArray1<'_, f64>>() {
            let vals: Vec<f64> = d64.as_array().iter().copied().collect();
            return Self::from_host_f64(ctx, nrows, ncols, &rp, &ci, &vals);
        }
        if let Ok(d32) = data.extract::<PyReadonlyArray1<'_, f32>>() {
            let vals: Vec<f32> = d32.as_array().iter().copied().collect();
            return Self::from_host_f32(ctx, nrows, ncols, &rp, &ci, &vals);
        }
        Err(PyTypeError::new_err(
            "CSR `data` must be a 1D float32 or float64 numpy array",
        ))
    }

    /// Ingest any `scipy.sparse` matrix (`csr_matrix`, `csc_matrix`, `coo_matrix`, `bsr_matrix`,
    /// or `*_array`), automatically converting to canonical sorted CSR.
    #[staticmethod]
    #[pyo3(signature = (ctx, mat, dtype=None))]
    fn from_scipy(
        ctx: &PyContext,
        mat: &Bound<'_, PyAny>,
        dtype: Option<&str>,
    ) -> PyResult<Self> {
        let csr = mat.call_method0("tocsr")?;
        csr.call_method0("sort_indices")?;
        let shape: (usize, usize) = csr.getattr("shape")?.extract()?;
        let indptr = csr.getattr("indptr")?;
        let indices = csr.getattr("indices")?;
        let mut data = csr.getattr("data")?;
        if let Some(dt) = dtype {
            let target = match Dtype::parse(dt)? {
                Dtype::F32 => "float32",
                Dtype::F64 => "float64",
            };
            data = data.call_method1("astype", (target,))?;
        }
        Self::from_arrays(ctx, shape.0, shape.1, &indptr, &indices, &data)
    }

    /// Export back to a `scipy.sparse.csr_matrix`.
    fn to_scipy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let sp = py.import("scipy.sparse")?;
        let (nrows, ncols, _, _) = self.shape_nnz();
        match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF32(a), ClientHandle::Cuda { client, .. }) => {
                let (rp, ci, vals) = a.to_host(client).map_err(map_err)?;
                sp.getattr("csr_matrix")?.call1((
                    (
                        PyArray1::from_vec(py, vals),
                        PyArray1::from_vec(py, ci),
                        PyArray1::from_vec(py, rp),
                    ),
                    (nrows, ncols),
                ))
            }
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF64(a), ClientHandle::Cuda { client, .. }) => {
                let (rp, ci, vals) = a.to_host(client).map_err(map_err)?;
                sp.getattr("csr_matrix")?.call1((
                    (
                        PyArray1::from_vec(py, vals),
                        PyArray1::from_vec(py, ci),
                        PyArray1::from_vec(py, rp),
                    ),
                    (nrows, ncols),
                ))
            }
            #[cfg(feature = "wgpu")]
            (CsrInner::WgpuF32(a), ClientHandle::Wgpu { client, .. }) => {
                let (rp, ci, vals) = a.to_host(client).map_err(map_err)?;
                sp.getattr("csr_matrix")?.call1((
                    (
                        PyArray1::from_vec(py, vals),
                        PyArray1::from_vec(py, ci),
                        PyArray1::from_vec(py, rp),
                    ),
                    (nrows, ncols),
                ))
            }
            #[cfg(feature = "wgpu-spirv")]
            (CsrInner::WgpuF64(a), ClientHandle::Wgpu { client, .. }) => {
                let (rp, ci, vals) = a.to_host(client).map_err(map_err)?;
                sp.getattr("csr_matrix")?.call1((
                    (
                        PyArray1::from_vec(py, vals),
                        PyArray1::from_vec(py, ci),
                        PyArray1::from_vec(py, rp),
                    ),
                    (nrows, ncols),
                ))
            }
            _ => unreachable!("mismatched context and CSR backend"),
        }
    }

    /// Compute `y = alpha * A * x` on GPU.
    #[pyo3(signature = (x, alpha=1.0))]
    fn spmv(&self, x: &PyDeviceVec, alpha: f64) -> PyResult<PyDeviceVec> {
        let (nrows, _, _, dt) = self.shape_nnz();
        let mut y = PyDeviceVec::zeros_typed(&self.ctx, nrows, dt)?;
        match (&self.inner, &x.inner, &mut y.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (
                CsrInner::CudaF32(a),
                VecInner::CudaF32(xv),
                VecInner::CudaF32(yv),
                ClientHandle::Cuda { client, .. },
            ) => csr_spmv(client, alpha as f32, a, xv, 0.0, yv).map_err(map_err)?,
            #[cfg(feature = "cuda")]
            (
                CsrInner::CudaF64(a),
                VecInner::CudaF64(xv),
                VecInner::CudaF64(yv),
                ClientHandle::Cuda { client, .. },
            ) => csr_spmv(client, alpha, a, xv, 0.0, yv).map_err(map_err)?,
            #[cfg(feature = "wgpu")]
            (
                CsrInner::WgpuF32(a),
                VecInner::WgpuF32(xv),
                VecInner::WgpuF32(yv),
                ClientHandle::Wgpu { client, .. },
            ) => csr_spmv(client, alpha as f32, a, xv, 0.0, yv).map_err(map_err)?,
            #[cfg(feature = "wgpu-spirv")]
            (
                CsrInner::WgpuF64(a),
                VecInner::WgpuF64(xv),
                VecInner::WgpuF64(yv),
                ClientHandle::Wgpu { client, .. },
            ) => csr_spmv(client, alpha, a, xv, 0.0, yv).map_err(map_err)?,
            _ => {
                return Err(PyTypeError::new_err(
                    "backend or dtype mismatch between CsrMatrix and DeviceVec",
                ));
            }
        }
        Ok(y)
    }

    /// Compute `C = alpha * A * B` (CSR × Dense SpMM) on GPU.
    #[pyo3(signature = (b, alpha=1.0))]
    fn spmm(&self, b: &PyDenseMatrix, alpha: f64) -> PyResult<PyDenseMatrix> {
        let (nrows, _, _, dt) = self.shape_nnz();
        let (_, k) = b.dims();
        let mut c = PyDenseMatrix::zeros(&self.ctx, nrows, k, dt.as_str())?;
        match (&self.inner, &b.inner, &mut c.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (
                CsrInner::CudaF32(a),
                DenseInner::CudaF32(bm),
                DenseInner::CudaF32(cm),
                ClientHandle::Cuda { client, .. },
            ) => csr_spmm(client, Transpose::NoTrans, alpha as f32, a, bm, 0.0, cm).map_err(map_err)?,
            #[cfg(feature = "cuda")]
            (
                CsrInner::CudaF64(a),
                DenseInner::CudaF64(bm),
                DenseInner::CudaF64(cm),
                ClientHandle::Cuda { client, .. },
            ) => csr_spmm(client, Transpose::NoTrans, alpha, a, bm, 0.0, cm).map_err(map_err)?,
            #[cfg(feature = "wgpu")]
            (
                CsrInner::WgpuF32(a),
                DenseInner::WgpuF32(bm),
                DenseInner::WgpuF32(cm),
                ClientHandle::Wgpu { client, .. },
            ) => csr_spmm(client, Transpose::NoTrans, alpha as f32, a, bm, 0.0, cm).map_err(map_err)?,
            #[cfg(feature = "wgpu-spirv")]
            (
                CsrInner::WgpuF64(a),
                DenseInner::WgpuF64(bm),
                DenseInner::WgpuF64(cm),
                ClientHandle::Wgpu { client, .. },
            ) => csr_spmm(client, Transpose::NoTrans, alpha, a, bm, 0.0, cm).map_err(map_err)?,
            _ => {
                return Err(PyTypeError::new_err(
                    "backend or dtype mismatch between CsrMatrix and DenseMatrix",
                ));
            }
        }
        Ok(c)
    }

    /// In-place GPU SDDMM: `self <- alpha * (A @ B) ⊙ pattern(self) + beta * self`.
    #[pyo3(signature = (a, b, alpha=1.0, beta=0.0, trans_a=false, trans_b=false))]
    fn sddmm_inplace(
        &mut self,
        a: &PyDenseMatrix,
        b: &PyDenseMatrix,
        alpha: f64,
        beta: f64,
        trans_a: bool,
        trans_b: bool,
    ) -> PyResult<()> {
        let ta = if trans_a { Transpose::Trans } else { Transpose::NoTrans };
        let tb = if trans_b { Transpose::Trans } else { Transpose::NoTrans };
        match (&mut self.inner, &a.inner, &b.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (
                CsrInner::CudaF32(c),
                DenseInner::CudaF32(am),
                DenseInner::CudaF32(bm),
                ClientHandle::Cuda { client, .. },
            ) => csr_sddmm(client, ta, tb, alpha as f32, am, bm, beta as f32, c).map_err(map_err),
            #[cfg(feature = "cuda")]
            (
                CsrInner::CudaF64(c),
                DenseInner::CudaF64(am),
                DenseInner::CudaF64(bm),
                ClientHandle::Cuda { client, .. },
            ) => csr_sddmm(client, ta, tb, alpha, am, bm, beta, c).map_err(map_err),
            #[cfg(feature = "wgpu")]
            (
                CsrInner::WgpuF32(c),
                DenseInner::WgpuF32(am),
                DenseInner::WgpuF32(bm),
                ClientHandle::Wgpu { client, .. },
            ) => csr_sddmm(client, ta, tb, alpha as f32, am, bm, beta as f32, c).map_err(map_err),
            #[cfg(feature = "wgpu-spirv")]
            (
                CsrInner::WgpuF64(c),
                DenseInner::WgpuF64(am),
                DenseInner::WgpuF64(bm),
                ClientHandle::Wgpu { client, .. },
            ) => csr_sddmm(client, ta, tb, alpha, am, bm, beta, c).map_err(map_err),
            _ => Err(PyTypeError::new_err("backend or dtype mismatch in sddmm")),
        }
    }

    /// Multi-RHS sparse triangular solve `op(T) X = alpha * B` (`SpSM`) on GPU.
    #[pyo3(signature = (b, lower=true, unit_diag=false, alpha=1.0))]
    fn spsm(
        &self,
        b: &PyDenseMatrix,
        lower: bool,
        unit_diag: bool,
        alpha: f64,
    ) -> PyResult<PyDenseMatrix> {
        let uplo = if lower { Uplo::Lower } else { Uplo::Upper };
        let diag = if unit_diag { Diag::Unit } else { Diag::NonUnit };
        let (nrows, _, _, dt) = self.shape_nnz();
        let (_, k) = b.dims();
        let mut x = PyDenseMatrix::zeros(&self.ctx, nrows, k, dt.as_str())?;
        match (&self.inner, &b.inner, &mut x.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (
                CsrInner::CudaF32(a),
                DenseInner::CudaF32(bm),
                DenseInner::CudaF32(xm),
                ClientHandle::Cuda { client, .. },
            ) => {
                let analysis =
                    CsrTriangularAnalysis::analyze_csr(client, a, uplo).map_err(map_err)?;
                csr_spsm(client, &analysis, a, diag, alpha as f32, bm, xm).map_err(map_err)?;
            }
            #[cfg(feature = "cuda")]
            (
                CsrInner::CudaF64(a),
                DenseInner::CudaF64(bm),
                DenseInner::CudaF64(xm),
                ClientHandle::Cuda { client, .. },
            ) => {
                let analysis =
                    CsrTriangularAnalysis::analyze_csr(client, a, uplo).map_err(map_err)?;
                csr_spsm(client, &analysis, a, diag, alpha, bm, xm).map_err(map_err)?;
            }
            #[cfg(feature = "wgpu")]
            (
                CsrInner::WgpuF32(a),
                DenseInner::WgpuF32(bm),
                DenseInner::WgpuF32(xm),
                ClientHandle::Wgpu { client, .. },
            ) => {
                let analysis =
                    CsrTriangularAnalysis::analyze_csr(client, a, uplo).map_err(map_err)?;
                csr_spsm(client, &analysis, a, diag, alpha as f32, bm, xm).map_err(map_err)?;
            }
            #[cfg(feature = "wgpu-spirv")]
            (
                CsrInner::WgpuF64(a),
                DenseInner::WgpuF64(bm),
                DenseInner::WgpuF64(xm),
                ClientHandle::Wgpu { client, .. },
            ) => {
                let analysis =
                    CsrTriangularAnalysis::analyze_csr(client, a, uplo).map_err(map_err)?;
                csr_spsm(client, &analysis, a, diag, alpha, bm, xm).map_err(map_err)?;
            }
            _ => return Err(PyTypeError::new_err("backend or dtype mismatch in spsm")),
        }
        Ok(x)
    }

    /// Convert to [`SellCsMatrix`] (`SELL-C-σ`).
    #[pyo3(signature = (slice_size=32, sigma=256))]
    fn to_sellcs(&self, slice_size: usize, sigma: usize) -> PyResult<PySellCsMatrix> {
        PySellCsMatrix::from_csr(self, slice_size, sigma)
    }

    /// Convert to [`BlockedEllMatrix`].
    fn to_blocked_ell(&self, block_size: usize) -> PyResult<PyBlockedEllMatrix> {
        PyBlockedEllMatrix::from_csr(self, block_size)
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        let (r, c, _, _) = self.shape_nnz();
        (r, c)
    }

    #[getter]
    fn nnz(&self) -> usize {
        self.shape_nnz().2
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.shape_nnz().3.as_str()
    }

    fn __repr__(&self) -> String {
        let (r, c, nnz, dt) = self.shape_nnz();
        format!(
            "CsrMatrix(shape=({r}, {c}), nnz={nnz}, dtype='{}', backend='{}')",
            dt.as_str(),
            self.ctx.handle.backend_name()
        )
    }
}

// ============================================================================
// SellCsMatrix & BlockedEllMatrix (Tier 16 Pillar 1)
// ============================================================================

enum SellInner {
    #[cfg(feature = "cuda")]
    CudaF32(SellCsMatrix<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(SellCsMatrix<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(SellCsMatrix<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(SellCsMatrix<WgpuRuntime, f64>),
}

/// GPU-resident Sliced ELLPACK (`SELL-C-σ`) sparse matrix.
#[pyclass(name = "SellCsMatrix")]
pub struct PySellCsMatrix {
    ctx: PyContext,
    inner: SellInner,
}

#[pymethods]
impl PySellCsMatrix {
    #[staticmethod]
    #[pyo3(signature = (csr, slice_size=32, sigma=256))]
    fn from_csr(csr: &PyCsrMatrix, slice_size: usize, sigma: usize) -> PyResult<Self> {
        let cfg = SellCsConfig { slice_size, sigma };
        let inner = match (&csr.inner, csr.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF32(a), ClientHandle::Cuda { client, .. }) => {
                SellInner::CudaF32(csr_to_sellcs_with_config(client, a, cfg).map_err(map_err)?)
            }
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF64(a), ClientHandle::Cuda { client, .. }) => {
                SellInner::CudaF64(csr_to_sellcs_with_config(client, a, cfg).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            (CsrInner::WgpuF32(a), ClientHandle::Wgpu { client, .. }) => {
                SellInner::WgpuF32(csr_to_sellcs_with_config(client, a, cfg).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            (CsrInner::WgpuF64(a), ClientHandle::Wgpu { client, .. }) => {
                SellInner::WgpuF64(csr_to_sellcs_with_config(client, a, cfg).map_err(map_err)?)
            }
            _ => unreachable!(),
        };
        Ok(Self {
            ctx: csr.ctx.clone(),
            inner,
        })
    }

    fn to_csr(&self) -> PyResult<PyCsrMatrix> {
        let inner = match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (SellInner::CudaF32(a), ClientHandle::Cuda { client, .. }) => {
                CsrInner::CudaF32(a.to_csr(client).map_err(map_err)?)
            }
            #[cfg(feature = "cuda")]
            (SellInner::CudaF64(a), ClientHandle::Cuda { client, .. }) => {
                CsrInner::CudaF64(a.to_csr(client).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            (SellInner::WgpuF32(a), ClientHandle::Wgpu { client, .. }) => {
                CsrInner::WgpuF32(a.to_csr(client).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            (SellInner::WgpuF64(a), ClientHandle::Wgpu { client, .. }) => {
                CsrInner::WgpuF64(a.to_csr(client).map_err(map_err)?)
            }
            _ => unreachable!(),
        };
        Ok(PyCsrMatrix {
            ctx: self.ctx.clone(),
            inner,
        })
    }

    #[pyo3(signature = (x, alpha=1.0))]
    fn spmv(&self, x: &PyDeviceVec, alpha: f64) -> PyResult<PyDeviceVec> {
        let (nrows, _, _, dt) = self.meta();
        let mut y = PyDeviceVec::zeros_typed(&self.ctx, nrows, dt)?;
        match (&self.inner, &x.inner, &mut y.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (
                SellInner::CudaF32(a),
                VecInner::CudaF32(xv),
                VecInner::CudaF32(yv),
                ClientHandle::Cuda { client, .. },
            ) => sellcs_spmv(client, a, xv, yv, alpha as f32, 0.0).map_err(map_err)?,
            #[cfg(feature = "cuda")]
            (
                SellInner::CudaF64(a),
                VecInner::CudaF64(xv),
                VecInner::CudaF64(yv),
                ClientHandle::Cuda { client, .. },
            ) => sellcs_spmv(client, a, xv, yv, alpha, 0.0).map_err(map_err)?,
            #[cfg(feature = "wgpu")]
            (
                SellInner::WgpuF32(a),
                VecInner::WgpuF32(xv),
                VecInner::WgpuF32(yv),
                ClientHandle::Wgpu { client, .. },
            ) => sellcs_spmv(client, a, xv, yv, alpha as f32, 0.0).map_err(map_err)?,
            #[cfg(feature = "wgpu-spirv")]
            (
                SellInner::WgpuF64(a),
                VecInner::WgpuF64(xv),
                VecInner::WgpuF64(yv),
                ClientHandle::Wgpu { client, .. },
            ) => sellcs_spmv(client, a, xv, yv, alpha, 0.0).map_err(map_err)?,
            _ => return Err(PyTypeError::new_err("backend or dtype mismatch in sellcs_spmv")),
        }
        Ok(y)
    }

    #[pyo3(signature = (b, alpha=1.0))]
    fn spmm(&self, b: &PyDenseMatrix, alpha: f64) -> PyResult<PyDenseMatrix> {
        let (nrows, _, _, dt) = self.meta();
        let (_, k) = b.dims();
        let mut c = PyDenseMatrix::zeros(&self.ctx, nrows, k, dt.as_str())?;
        match (&self.inner, &b.inner, &mut c.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (
                SellInner::CudaF32(a),
                DenseInner::CudaF32(bm),
                DenseInner::CudaF32(cm),
                ClientHandle::Cuda { client, .. },
            ) => sellcs_spmm(client, a, bm, cm, alpha as f32, 0.0).map_err(map_err)?,
            #[cfg(feature = "cuda")]
            (
                SellInner::CudaF64(a),
                DenseInner::CudaF64(bm),
                DenseInner::CudaF64(cm),
                ClientHandle::Cuda { client, .. },
            ) => sellcs_spmm(client, a, bm, cm, alpha, 0.0).map_err(map_err)?,
            #[cfg(feature = "wgpu")]
            (
                SellInner::WgpuF32(a),
                DenseInner::WgpuF32(bm),
                DenseInner::WgpuF32(cm),
                ClientHandle::Wgpu { client, .. },
            ) => sellcs_spmm(client, a, bm, cm, alpha as f32, 0.0).map_err(map_err)?,
            #[cfg(feature = "wgpu-spirv")]
            (
                SellInner::WgpuF64(a),
                DenseInner::WgpuF64(bm),
                DenseInner::WgpuF64(cm),
                ClientHandle::Wgpu { client, .. },
            ) => sellcs_spmm(client, a, bm, cm, alpha, 0.0).map_err(map_err)?,
            _ => return Err(PyTypeError::new_err("backend or dtype mismatch in sellcs_spmm")),
        }
        Ok(c)
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        let (r, c, _, _) = self.meta();
        (r, c)
    }

    #[getter]
    fn fill_ratio(&self) -> f64 {
        match &self.inner {
            #[cfg(feature = "cuda")]
            SellInner::CudaF32(a) => a.fill_ratio(),
            #[cfg(feature = "cuda")]
            SellInner::CudaF64(a) => a.fill_ratio(),
            #[cfg(feature = "wgpu")]
            SellInner::WgpuF32(a) => a.fill_ratio(),
            #[cfg(feature = "wgpu-spirv")]
            SellInner::WgpuF64(a) => a.fill_ratio(),
        }
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.meta().3.as_str()
    }
}

impl PySellCsMatrix {
    fn meta(&self) -> (usize, usize, usize, Dtype) {
        match &self.inner {
            #[cfg(feature = "cuda")]
            SellInner::CudaF32(a) => (a.nrows(), a.ncols(), a.nnz(), Dtype::F32),
            #[cfg(feature = "cuda")]
            SellInner::CudaF64(a) => (a.nrows(), a.ncols(), a.nnz(), Dtype::F64),
            #[cfg(feature = "wgpu")]
            SellInner::WgpuF32(a) => (a.nrows(), a.ncols(), a.nnz(), Dtype::F32),
            #[cfg(feature = "wgpu-spirv")]
            SellInner::WgpuF64(a) => (a.nrows(), a.ncols(), a.nnz(), Dtype::F64),
        }
    }
}

enum BlockedEllInner {
    #[cfg(feature = "cuda")]
    CudaF32(BlockedEllMatrix<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(BlockedEllMatrix<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(BlockedEllMatrix<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(BlockedEllMatrix<WgpuRuntime, f64>),
}

/// GPU-resident Blocked-ELLPACK (`CUSPARSE_FORMAT_BLOCKED_ELL`) sparse matrix.
#[pyclass(name = "BlockedEllMatrix")]
pub struct PyBlockedEllMatrix {
    ctx: PyContext,
    inner: BlockedEllInner,
}

#[pymethods]
impl PyBlockedEllMatrix {
    #[staticmethod]
    fn from_csr(csr: &PyCsrMatrix, block_size: usize) -> PyResult<Self> {
        let inner = match (&csr.inner, csr.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF32(a), ClientHandle::Cuda { client, .. }) => {
                BlockedEllInner::CudaF32(csr_to_blocked_ell(client, a, block_size).map_err(map_err)?)
            }
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF64(a), ClientHandle::Cuda { client, .. }) => {
                BlockedEllInner::CudaF64(csr_to_blocked_ell(client, a, block_size).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            (CsrInner::WgpuF32(a), ClientHandle::Wgpu { client, .. }) => {
                BlockedEllInner::WgpuF32(csr_to_blocked_ell(client, a, block_size).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            (CsrInner::WgpuF64(a), ClientHandle::Wgpu { client, .. }) => {
                BlockedEllInner::WgpuF64(csr_to_blocked_ell(client, a, block_size).map_err(map_err)?)
            }
            _ => unreachable!(),
        };
        Ok(Self {
            ctx: csr.ctx.clone(),
            inner,
        })
    }

    /// Ingest a `scipy.sparse.bsr_matrix` (or any SciPy sparse matrix via `.tobsr()`) directly.
    #[staticmethod]
    fn from_scipy_bsr(ctx: &PyContext, mat: &Bound<'_, PyAny>) -> PyResult<Self> {
        let bsr = mat.call_method0("tobsr")?;
        let blocksize: (usize, usize) = bsr.getattr("blocksize")?.extract()?;
        if blocksize.0 != blocksize.1 || blocksize.0 == 0 {
            return Err(PyValueError::new_err(format!(
                "BlockedEllMatrix requires square blocks, got blocksize={blocksize:?}"
            )));
        }
        let b = blocksize.0;
        let shape: (usize, usize) = bsr.getattr("shape")?.extract()?;
        let mb = shape.0 / b;
        let nb = shape.1 / b;
        let rp = extract_i32_vec(&bsr.getattr("indptr")?)?;
        let ci = extract_i32_vec(&bsr.getattr("indices")?)?;
        let flat = bsr.getattr("data")?.call_method0("ravel")?;
        if let Ok(d64) = flat.extract::<PyReadonlyArray1<'_, f64>>() {
            let vals: Vec<f64> = d64.as_array().iter().copied().collect();
            let inner = match ctx.handle.as_ref() {
                #[cfg(feature = "cuda")]
                ClientHandle::Cuda { client, .. } => {
                    let bsr_m = BsrMatrix::from_host(client, mb, nb, b, &rp, &ci, &vals)
                        .map_err(map_err)?;
                    BlockedEllInner::CudaF64(bsr_to_blocked_ell(client, &bsr_m).map_err(map_err)?)
                }
                #[cfg(feature = "wgpu-spirv")]
                ClientHandle::Wgpu {
                    client,
                    spirv: true,
                } => {
                    let bsr_m = BsrMatrix::from_host(client, mb, nb, b, &rp, &ci, &vals)
                        .map_err(map_err)?;
                    BlockedEllInner::WgpuF64(bsr_to_blocked_ell(client, &bsr_m).map_err(map_err)?)
                }
                #[cfg(feature = "wgpu")]
                ClientHandle::Wgpu { .. } => {
                    return Err(PyRuntimeError::new_err(
                        "float64 requires CUDA or wgpu-spirv backend",
                    ));
                }
            };
            return Ok(Self {
                ctx: ctx.clone(),
                inner,
            });
        }
        if let Ok(d32) = flat.extract::<PyReadonlyArray1<'_, f32>>() {
            let vals: Vec<f32> = d32.as_array().iter().copied().collect();
            let inner = match ctx.handle.as_ref() {
                #[cfg(feature = "cuda")]
                ClientHandle::Cuda { client, .. } => {
                    let bsr_m = BsrMatrix::from_host(client, mb, nb, b, &rp, &ci, &vals)
                        .map_err(map_err)?;
                    BlockedEllInner::CudaF32(bsr_to_blocked_ell(client, &bsr_m).map_err(map_err)?)
                }
                #[cfg(feature = "wgpu")]
                ClientHandle::Wgpu { client, .. } => {
                    let bsr_m = BsrMatrix::from_host(client, mb, nb, b, &rp, &ci, &vals)
                        .map_err(map_err)?;
                    BlockedEllInner::WgpuF32(bsr_to_blocked_ell(client, &bsr_m).map_err(map_err)?)
                }
            };
            return Ok(Self {
                ctx: ctx.clone(),
                inner,
            });
        }
        Err(PyTypeError::new_err(
            "BSR data must be float32 or float64",
        ))
    }

    fn to_csr(&self) -> PyResult<PyCsrMatrix> {
        let inner = match (&self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (BlockedEllInner::CudaF32(a), ClientHandle::Cuda { client, .. }) => {
                CsrInner::CudaF32(a.to_csr(client).map_err(map_err)?)
            }
            #[cfg(feature = "cuda")]
            (BlockedEllInner::CudaF64(a), ClientHandle::Cuda { client, .. }) => {
                CsrInner::CudaF64(a.to_csr(client).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            (BlockedEllInner::WgpuF32(a), ClientHandle::Wgpu { client, .. }) => {
                CsrInner::WgpuF32(a.to_csr(client).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            (BlockedEllInner::WgpuF64(a), ClientHandle::Wgpu { client, .. }) => {
                CsrInner::WgpuF64(a.to_csr(client).map_err(map_err)?)
            }
            _ => unreachable!(),
        };
        Ok(PyCsrMatrix {
            ctx: self.ctx.clone(),
            inner,
        })
    }

    #[pyo3(signature = (x, alpha=1.0))]
    fn spmv(&self, x: &PyDeviceVec, alpha: f64) -> PyResult<PyDeviceVec> {
        let (nrows, _, _, dt) = self.meta();
        let mut y = PyDeviceVec::zeros_typed(&self.ctx, nrows, dt)?;
        match (&self.inner, &x.inner, &mut y.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (
                BlockedEllInner::CudaF32(a),
                VecInner::CudaF32(xv),
                VecInner::CudaF32(yv),
                ClientHandle::Cuda { client, .. },
            ) => blocked_ell_spmv(client, a, xv, yv, alpha as f32, 0.0).map_err(map_err)?,
            #[cfg(feature = "cuda")]
            (
                BlockedEllInner::CudaF64(a),
                VecInner::CudaF64(xv),
                VecInner::CudaF64(yv),
                ClientHandle::Cuda { client, .. },
            ) => blocked_ell_spmv(client, a, xv, yv, alpha, 0.0).map_err(map_err)?,
            #[cfg(feature = "wgpu")]
            (
                BlockedEllInner::WgpuF32(a),
                VecInner::WgpuF32(xv),
                VecInner::WgpuF32(yv),
                ClientHandle::Wgpu { client, .. },
            ) => blocked_ell_spmv(client, a, xv, yv, alpha as f32, 0.0).map_err(map_err)?,
            #[cfg(feature = "wgpu-spirv")]
            (
                BlockedEllInner::WgpuF64(a),
                VecInner::WgpuF64(xv),
                VecInner::WgpuF64(yv),
                ClientHandle::Wgpu { client, .. },
            ) => blocked_ell_spmv(client, a, xv, yv, alpha, 0.0).map_err(map_err)?,
            _ => return Err(PyTypeError::new_err("backend or dtype mismatch in blocked_ell_spmv")),
        }
        Ok(y)
    }

    #[pyo3(signature = (b, alpha=1.0))]
    fn spmm(&self, b: &PyDenseMatrix, alpha: f64) -> PyResult<PyDenseMatrix> {
        let (nrows, _, _, dt) = self.meta();
        let (_, k) = b.dims();
        let mut c = PyDenseMatrix::zeros(&self.ctx, nrows, k, dt.as_str())?;
        match (&self.inner, &b.inner, &mut c.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (
                BlockedEllInner::CudaF32(a),
                DenseInner::CudaF32(bm),
                DenseInner::CudaF32(cm),
                ClientHandle::Cuda { client, .. },
            ) => blocked_ell_spmm(client, a, bm, cm, alpha as f32, 0.0).map_err(map_err)?,
            #[cfg(feature = "cuda")]
            (
                BlockedEllInner::CudaF64(a),
                DenseInner::CudaF64(bm),
                DenseInner::CudaF64(cm),
                ClientHandle::Cuda { client, .. },
            ) => blocked_ell_spmm(client, a, bm, cm, alpha, 0.0).map_err(map_err)?,
            #[cfg(feature = "wgpu")]
            (
                BlockedEllInner::WgpuF32(a),
                DenseInner::WgpuF32(bm),
                DenseInner::WgpuF32(cm),
                ClientHandle::Wgpu { client, .. },
            ) => blocked_ell_spmm(client, a, bm, cm, alpha as f32, 0.0).map_err(map_err)?,
            #[cfg(feature = "wgpu-spirv")]
            (
                BlockedEllInner::WgpuF64(a),
                DenseInner::WgpuF64(bm),
                DenseInner::WgpuF64(cm),
                ClientHandle::Wgpu { client, .. },
            ) => blocked_ell_spmm(client, a, bm, cm, alpha, 0.0).map_err(map_err)?,
            _ => return Err(PyTypeError::new_err("backend or dtype mismatch in blocked_ell_spmm")),
        }
        Ok(c)
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        let (r, c, _, _) = self.meta();
        (r, c)
    }

    #[getter]
    fn block_size(&self) -> usize {
        self.meta().2
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.meta().3.as_str()
    }
}

impl PyBlockedEllMatrix {
    fn meta(&self) -> (usize, usize, usize, Dtype) {
        match &self.inner {
            #[cfg(feature = "cuda")]
            BlockedEllInner::CudaF32(a) => (a.nrows(), a.ncols(), a.block_size(), Dtype::F32),
            #[cfg(feature = "cuda")]
            BlockedEllInner::CudaF64(a) => (a.nrows(), a.ncols(), a.block_size(), Dtype::F64),
            #[cfg(feature = "wgpu")]
            BlockedEllInner::WgpuF32(a) => (a.nrows(), a.ncols(), a.block_size(), Dtype::F32),
            #[cfg(feature = "wgpu-spirv")]
            BlockedEllInner::WgpuF64(a) => (a.nrows(), a.ncols(), a.block_size(), Dtype::F64),
        }
    }
}

// ============================================================================
// Direct Sparse Solvers (Cholesky, LDLT, LU, QR)
// ============================================================================

macro_rules! define_direct_solver {
    ($py_name:ident, $py_str:literal, $enum_name:ident, $rust_ty:ident, $analyze_expr:expr, $solve_method:ident $(, lowp = $has_lowp:tt)?) => {
        pub(crate) enum $enum_name {
            #[cfg(feature = "cuda")]
            CudaF32($rust_ty<CudaRuntime, f32>),
            #[cfg(feature = "cuda")]
            CudaF64($rust_ty<CudaRuntime, f64>),
            #[cfg(feature = "wgpu")]
            WgpuF32($rust_ty<WgpuRuntime, f32>),
            #[cfg(feature = "wgpu-spirv")]
            WgpuF64($rust_ty<WgpuRuntime, f64>),
        }

        #[pyclass(name = $py_str)]
        pub struct $py_name {
            ctx: PyContext,
            n_out: usize,
            dtype: Dtype,
            pub(crate) inner: $enum_name,
        }

        #[pymethods]
        impl $py_name {
            /// Analyze and factorize a GPU [`CsrMatrix`].
            #[staticmethod]
            #[pyo3(signature = (a, ordering="amd"))]
            fn factorize(a: &PyCsrMatrix, ordering: &str) -> PyResult<Self> {
                let ord = parse_ordering(ordering)?;
                let (_, ncols, _, dt) = a.shape_nnz();
                let inner = match (&a.inner, a.ctx.handle.as_ref()) {
                    #[cfg(feature = "cuda")]
                    (CsrInner::CudaF32(m), ClientHandle::Cuda { client, .. }) => {
                        let mut s = ($analyze_expr)(client, m, ord).map_err(map_err)?;
                        let _ = s.factorize(client, m).map_err(map_err)?;
                        $enum_name::CudaF32(s)
                    }
                    #[cfg(feature = "cuda")]
                    (CsrInner::CudaF64(m), ClientHandle::Cuda { client, .. }) => {
                        let mut s = ($analyze_expr)(client, m, ord).map_err(map_err)?;
                        let _ = s.factorize(client, m).map_err(map_err)?;
                        $enum_name::CudaF64(s)
                    }
                    #[cfg(feature = "wgpu")]
                    (CsrInner::WgpuF32(m), ClientHandle::Wgpu { client, .. }) => {
                        let mut s = ($analyze_expr)(client, m, ord).map_err(map_err)?;
                        let _ = s.factorize(client, m).map_err(map_err)?;
                        $enum_name::WgpuF32(s)
                    }
                    #[cfg(feature = "wgpu-spirv")]
                    (CsrInner::WgpuF64(m), ClientHandle::Wgpu { client, .. }) => {
                        let mut s = ($analyze_expr)(client, m, ord).map_err(map_err)?;
                        let _ = s.factorize(client, m).map_err(map_err)?;
                        $enum_name::WgpuF64(s)
                    }
                    _ => unreachable!(),
                };
                Ok(Self {
                    ctx: a.ctx.clone(),
                    n_out: ncols,
                    dtype: dt,
                    inner,
                })
            }

            /// Re-factorize with updated numerical values on the same sparsity pattern.
            fn refactorize(&mut self, a: &PyCsrMatrix) -> PyResult<()> {
                match (&mut self.inner, &a.inner, self.ctx.handle.as_ref()) {
                    #[cfg(feature = "cuda")]
                    ($enum_name::CudaF32(s), CsrInner::CudaF32(m), ClientHandle::Cuda { client, .. }) => {
                        let _ = s.factorize(client, m).map_err(map_err)?;
                        Ok(())
                    }
                    #[cfg(feature = "cuda")]
                    ($enum_name::CudaF64(s), CsrInner::CudaF64(m), ClientHandle::Cuda { client, .. }) => {
                        let _ = s.factorize(client, m).map_err(map_err)?;
                        Ok(())
                    }
                    #[cfg(feature = "wgpu")]
                    ($enum_name::WgpuF32(s), CsrInner::WgpuF32(m), ClientHandle::Wgpu { client, .. }) => {
                        let _ = s.factorize(client, m).map_err(map_err)?;
                        Ok(())
                    }
                    #[cfg(feature = "wgpu-spirv")]
                    ($enum_name::WgpuF64(s), CsrInner::WgpuF64(m), ClientHandle::Wgpu { client, .. }) => {
                        let _ = s.factorize(client, m).map_err(map_err)?;
                        Ok(())
                    }
                    _ => Err(PyTypeError::new_err("backend or dtype mismatch in refactorize")),
                }
            }

            /// Solve `A x = b` for a single RHS [`DeviceVec`].
            fn solve(&mut self, b: &PyDeviceVec) -> PyResult<PyDeviceVec> {
                let mut x = PyDeviceVec::zeros_typed(&self.ctx, self.n_out, self.dtype)?;
                match (&mut self.inner, &b.inner, &mut x.inner, self.ctx.handle.as_ref()) {
                    #[cfg(feature = "cuda")]
                    ($enum_name::CudaF32(s), VecInner::CudaF32(bv), VecInner::CudaF32(xv), ClientHandle::Cuda { client, .. }) => {
                        s.$solve_method(client, bv, xv).map_err(map_err)?
                    }
                    #[cfg(feature = "cuda")]
                    ($enum_name::CudaF64(s), VecInner::CudaF64(bv), VecInner::CudaF64(xv), ClientHandle::Cuda { client, .. }) => {
                        s.$solve_method(client, bv, xv).map_err(map_err)?
                    }
                    #[cfg(feature = "wgpu")]
                    ($enum_name::WgpuF32(s), VecInner::WgpuF32(bv), VecInner::WgpuF32(xv), ClientHandle::Wgpu { client, .. }) => {
                        s.$solve_method(client, bv, xv).map_err(map_err)?
                    }
                    #[cfg(feature = "wgpu-spirv")]
                    ($enum_name::WgpuF64(s), VecInner::WgpuF64(bv), VecInner::WgpuF64(xv), ClientHandle::Wgpu { client, .. }) => {
                        s.$solve_method(client, bv, xv).map_err(map_err)?
                    }
                    _ => return Err(PyTypeError::new_err("backend or dtype mismatch in solve")),
                }
                Ok(x)
            }

            $(
                /// Configure optional Tensor Core low-precision (`'f16'`, `'bf16'`, `'tf32'`, or `None`)
                /// for frontal Schur updates on `float32` factorizations.
                #[pyo3(signature = (precision=None))]
                fn set_low_precision(&mut self, precision: Option<&str>) -> PyResult<()> {
                    let _ = $has_lowp;
                    let opt = match precision {
                        Some(p) => Some(crate::tensor_core::parse_low_precision(p)?),
                        None => None,
                    };
                    match &mut self.inner {
                        #[cfg(feature = "cuda")]
                        $enum_name::CudaF32(s) => s.set_low_precision(opt),
                        #[cfg(feature = "cuda")]
                        $enum_name::CudaF64(s) => s.set_low_precision(opt),
                        #[cfg(feature = "wgpu")]
                        $enum_name::WgpuF32(s) => s.set_low_precision(opt),
                        #[cfg(feature = "wgpu-spirv")]
                        $enum_name::WgpuF64(s) => s.set_low_precision(opt),
                    }
                    Ok(())
                }
            )?
        }
    };
}

define_direct_solver!(
    PySparseCholesky,
    "SparseCholesky",
    CholInner,
    SparseCholesky,
    SparseCholesky::analyze_csr,
    solve,
    lowp = true
);
define_direct_solver!(
    PySparseLdlt,
    "SparseLdlt",
    LdltInner,
    SparseLdlt,
    SparseLdlt::analyze_csr,
    solve
);
define_direct_solver!(
    PySparseLu,
    "SparseLu",
    LuInner,
    SparseLu,
    |client, m, ord| {
        let cfg = SparseLuConfig {
            ordering: ord,
            ..SparseLuConfig::default()
        };
        SparseLu::analyze_csr_with_config(client, m, &cfg)
    },
    solve,
    lowp = true
);
define_direct_solver!(
    PySparseQr,
    "SparseQr",
    QrInner,
    SparseQr,
    SparseQr::analyze_csr,
    solve_ls
);

// ============================================================================
// Preconditioners (AMG, Overlapping Schwarz, ILU0, IC0, Jacobi)
// ============================================================================

pub(crate) enum PrecondInner {
    #[cfg(feature = "cuda")]
    CudaF32(Box<dyn Preconditioner<CudaRuntime, f32> + Send + Sync>),
    #[cfg(feature = "cuda")]
    CudaF64(Box<dyn Preconditioner<CudaRuntime, f64> + Send + Sync>),
    #[cfg(feature = "wgpu")]
    WgpuF32(Box<dyn Preconditioner<WgpuRuntime, f32> + Send + Sync>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(Box<dyn Preconditioner<WgpuRuntime, f64> + Send + Sync>),
}

/// GPU preconditioner usable with [`pcg`], [`gmres`], [`bicgstab`], [`minres`], or `.apply(r)`.
#[pyclass(name = "Preconditioner")]
pub struct PyPreconditioner {
    ctx: PyContext,
    n: usize,
    dtype: Dtype,
    kind: &'static str,
    pub(crate) inner: PrecondInner,
}

impl PyPreconditioner {
    pub(crate) fn from_parts(
        ctx: PyContext,
        n: usize,
        dtype: Dtype,
        kind: &'static str,
        inner: PrecondInner,
    ) -> Self {
        Self {
            ctx,
            n,
            dtype,
            kind,
            inner,
        }
    }
}

#[pymethods]
impl PyPreconditioner {
    /// Build an Algebraic Multigrid (`AmgPreconditioner`) on GPU.
    #[staticmethod]
    fn amg(a: &PyCsrMatrix) -> PyResult<Self> {
        let (n, _, _, dt) = a.shape_nnz();
        let cfg = AmgConfig::default();
        let inner = match (&a.inner, a.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF32(m), ClientHandle::Cuda { client, .. }) => PrecondInner::CudaF32(
                Box::new(AmgPreconditioner::from_csr_with_config(client, m, cfg).map_err(map_err)?),
            ),
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF64(m), ClientHandle::Cuda { client, .. }) => PrecondInner::CudaF64(
                Box::new(AmgPreconditioner::from_csr_with_config(client, m, cfg).map_err(map_err)?),
            ),
            #[cfg(feature = "wgpu")]
            (CsrInner::WgpuF32(m), ClientHandle::Wgpu { client, .. }) => PrecondInner::WgpuF32(
                Box::new(AmgPreconditioner::from_csr_with_config(client, m, cfg).map_err(map_err)?),
            ),
            #[cfg(feature = "wgpu-spirv")]
            (CsrInner::WgpuF64(m), ClientHandle::Wgpu { client, .. }) => PrecondInner::WgpuF64(
                Box::new(AmgPreconditioner::from_csr_with_config(client, m, cfg).map_err(map_err)?),
            ),
            _ => unreachable!(),
        };
        Ok(Self {
            ctx: a.ctx.clone(),
            n,
            dtype: dt,
            kind: "amg",
            inner,
        })
    }

    /// Build a 1-level or 2-level Overlapping Domain Decomposition (`AdditiveSchwarzPreconditioner`).
    #[staticmethod]
    #[pyo3(signature = (
        a,
        num_subdomains=0,
        overlap=1,
        variant="restricted",
        local_solver="auto",
        coarse_space="nicolaides",
        coarse_modes=2,
        multiplicative_coarse=false,
        use_gpu_batched=true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn schwarz(
        a: &PyCsrMatrix,
        num_subdomains: usize,
        overlap: usize,
        variant: &str,
        local_solver: &str,
        coarse_space: &str,
        coarse_modes: usize,
        multiplicative_coarse: bool,
        use_gpu_batched: bool,
    ) -> PyResult<Self> {
        let cfg = SchwarzConfig {
            num_subdomains,
            overlap,
            variant: parse_schwarz_variant(variant)?,
            local_solver: parse_local_solver(local_solver)?,
            coarse_space: parse_coarse_space(coarse_space)?,
            coarse_modes_per_subdomain: coarse_modes,
            multiplicative_coarse,
            use_gpu_batched,
        };
        let (n, _, _, dt) = a.shape_nnz();
        let inner = match (&a.inner, a.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF32(m), ClientHandle::Cuda { client, .. }) => PrecondInner::CudaF32(
                Box::new(AdditiveSchwarzPreconditioner::build(client, m, cfg).map_err(map_err)?),
            ),
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF64(m), ClientHandle::Cuda { client, .. }) => PrecondInner::CudaF64(
                Box::new(AdditiveSchwarzPreconditioner::build(client, m, cfg).map_err(map_err)?),
            ),
            #[cfg(feature = "wgpu")]
            (CsrInner::WgpuF32(m), ClientHandle::Wgpu { client, .. }) => PrecondInner::WgpuF32(
                Box::new(AdditiveSchwarzPreconditioner::build(client, m, cfg).map_err(map_err)?),
            ),
            #[cfg(feature = "wgpu-spirv")]
            (CsrInner::WgpuF64(m), ClientHandle::Wgpu { client, .. }) => PrecondInner::WgpuF64(
                Box::new(AdditiveSchwarzPreconditioner::build(client, m, cfg).map_err(map_err)?),
            ),
            _ => unreachable!(),
        };
        Ok(Self {
            ctx: a.ctx.clone(),
            n,
            dtype: dt,
            kind: "schwarz",
            inner,
        })
    }

    /// Build a GPU ILU(0) preconditioner.
    #[staticmethod]
    fn ilu0(a: &PyCsrMatrix) -> PyResult<Self> {
        let (n, _, _, dt) = a.shape_nnz();
        let inner = match (&a.inner, a.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF32(m), ClientHandle::Cuda { client, .. }) => PrecondInner::CudaF32(
                Box::new(Ilu0Preconditioner::from_csr(client, m).map_err(map_err)?),
            ),
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF64(m), ClientHandle::Cuda { client, .. }) => PrecondInner::CudaF64(
                Box::new(Ilu0Preconditioner::from_csr(client, m).map_err(map_err)?),
            ),
            #[cfg(feature = "wgpu")]
            (CsrInner::WgpuF32(m), ClientHandle::Wgpu { client, .. }) => PrecondInner::WgpuF32(
                Box::new(Ilu0Preconditioner::from_csr(client, m).map_err(map_err)?),
            ),
            #[cfg(feature = "wgpu-spirv")]
            (CsrInner::WgpuF64(m), ClientHandle::Wgpu { client, .. }) => PrecondInner::WgpuF64(
                Box::new(Ilu0Preconditioner::from_csr(client, m).map_err(map_err)?),
            ),
            _ => unreachable!(),
        };
        Ok(Self {
            ctx: a.ctx.clone(),
            n,
            dtype: dt,
            kind: "ilu0",
            inner,
        })
    }

    /// Build a GPU IC(0) preconditioner for SPD matrices.
    #[staticmethod]
    fn ic0(a: &PyCsrMatrix) -> PyResult<Self> {
        let (n, _, _, dt) = a.shape_nnz();
        let inner = match (&a.inner, a.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF32(m), ClientHandle::Cuda { client, .. }) => PrecondInner::CudaF32(
                Box::new(Ic0Preconditioner::from_csr(client, m).map_err(map_err)?),
            ),
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF64(m), ClientHandle::Cuda { client, .. }) => PrecondInner::CudaF64(
                Box::new(Ic0Preconditioner::from_csr(client, m).map_err(map_err)?),
            ),
            #[cfg(feature = "wgpu")]
            (CsrInner::WgpuF32(m), ClientHandle::Wgpu { client, .. }) => PrecondInner::WgpuF32(
                Box::new(Ic0Preconditioner::from_csr(client, m).map_err(map_err)?),
            ),
            #[cfg(feature = "wgpu-spirv")]
            (CsrInner::WgpuF64(m), ClientHandle::Wgpu { client, .. }) => PrecondInner::WgpuF64(
                Box::new(Ic0Preconditioner::from_csr(client, m).map_err(map_err)?),
            ),
            _ => unreachable!(),
        };
        Ok(Self {
            ctx: a.ctx.clone(),
            n,
            dtype: dt,
            kind: "ic0",
            inner,
        })
    }

    /// Build a GPU diagonal Jacobi preconditioner.
    #[staticmethod]
    fn jacobi(a: &PyCsrMatrix) -> PyResult<Self> {
        let (n, _, _, dt) = a.shape_nnz();
        let inner = match (&a.inner, a.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF32(m), ClientHandle::Cuda { client, .. }) => PrecondInner::CudaF32(
                Box::new(JacobiPreconditioner::from_csr(client, m).map_err(map_err)?),
            ),
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF64(m), ClientHandle::Cuda { client, .. }) => PrecondInner::CudaF64(
                Box::new(JacobiPreconditioner::from_csr(client, m).map_err(map_err)?),
            ),
            #[cfg(feature = "wgpu")]
            (CsrInner::WgpuF32(m), ClientHandle::Wgpu { client, .. }) => PrecondInner::WgpuF32(
                Box::new(JacobiPreconditioner::from_csr(client, m).map_err(map_err)?),
            ),
            #[cfg(feature = "wgpu-spirv")]
            (CsrInner::WgpuF64(m), ClientHandle::Wgpu { client, .. }) => PrecondInner::WgpuF64(
                Box::new(JacobiPreconditioner::from_csr(client, m).map_err(map_err)?),
            ),
            _ => unreachable!(),
        };
        Ok(Self {
            ctx: a.ctx.clone(),
            n,
            dtype: dt,
            kind: "jacobi",
            inner,
        })
    }

    /// Build a GPU Frangella–Tropp–Udell Randomized Nyström preconditioner for `(A + mu * I)`.
    #[staticmethod]
    #[pyo3(signature = (
        a,
        mu=0.0,
        rank=16,
        oversampling=0,
        shift=None,
        power_iters=0,
        sketch="gaussian",
        seed=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn nystrom(
        a: &Bound<'_, PyAny>,
        mu: f64,
        rank: usize,
        oversampling: usize,
        shift: Option<f64>,
        power_iters: usize,
        sketch: &str,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        crate::nystrom::build_nystrom_precond(
            a,
            mu,
            rank,
            oversampling,
            shift,
            power_iters,
            sketch,
            seed,
        )
    }

    /// Apply preconditioner `z = M^{-1} r` on GPU.
    fn apply(&self, r: &PyDeviceVec) -> PyResult<PyDeviceVec> {
        let mut z = PyDeviceVec::zeros_typed(&self.ctx, self.n, self.dtype)?;
        match (&self.inner, &r.inner, &mut z.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (
                PrecondInner::CudaF32(p),
                VecInner::CudaF32(rv),
                VecInner::CudaF32(zv),
                ClientHandle::Cuda { client, .. },
            ) => p.apply(client, rv, zv).map_err(map_err)?,
            #[cfg(feature = "cuda")]
            (
                PrecondInner::CudaF64(p),
                VecInner::CudaF64(rv),
                VecInner::CudaF64(zv),
                ClientHandle::Cuda { client, .. },
            ) => p.apply(client, rv, zv).map_err(map_err)?,
            #[cfg(feature = "wgpu")]
            (
                PrecondInner::WgpuF32(p),
                VecInner::WgpuF32(rv),
                VecInner::WgpuF32(zv),
                ClientHandle::Wgpu { client, .. },
            ) => p.apply(client, rv, zv).map_err(map_err)?,
            #[cfg(feature = "wgpu-spirv")]
            (
                PrecondInner::WgpuF64(p),
                VecInner::WgpuF64(rv),
                VecInner::WgpuF64(zv),
                ClientHandle::Wgpu { client, .. },
            ) => p.apply(client, rv, zv).map_err(map_err)?,
            _ => return Err(PyTypeError::new_err("backend or dtype mismatch in Preconditioner.apply")),
        }
        Ok(z)
    }

    #[getter]
    fn kind(&self) -> &'static str {
        self.kind
    }

    fn __repr__(&self) -> String {
        format!(
            "Preconditioner(kind='{}', n={}, dtype='{}')",
            self.kind,
            self.n,
            self.dtype.as_str()
        )
    }
}

// ============================================================================
// Iterative Krylov Solvers (PCG, GMRES, BiCGSTAB, MINRES)
// ============================================================================

/// Convergence summary returned by iterative Krylov solvers.
#[pyclass(name = "SolveReport")]
#[derive(Clone)]
pub struct PySolveReport {
    #[pyo3(get)]
    pub converged: bool,
    #[pyo3(get)]
    pub iterations: usize,
    #[pyo3(get)]
    pub residual_norm: f64,
    #[pyo3(get)]
    pub initial_residual_norm: f64,
}

impl From<SolveReport> for PySolveReport {
    fn from(r: SolveReport) -> Self {
        Self {
            converged: r.converged,
            iterations: r.iterations,
            residual_norm: r.residual_norm,
            initial_residual_norm: r.initial_residual_norm,
        }
    }
}

#[pymethods]
impl PySolveReport {
    fn __repr__(&self) -> String {
        format!(
            "SolveReport(converged={}, iterations={}, residual_norm={:.3e})",
            self.converged, self.iterations, self.residual_norm
        )
    }
}

#[derive(Clone, Copy)]
enum KrylovKind {
    Pcg,
    Gmres { restart: usize },
    BiCgStab,
    Minres,
}

#[allow(clippy::too_many_arguments)]
fn run_krylov_typed<R, F>(
    client: &ComputeClient<R>,
    op: &dyn LinearOperator<R, F>,
    precond: Option<&dyn Preconditioner<R, F>>,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    kind: KrylovKind,
    rtol: f64,
    max_iters: usize,
) -> PyResult<SolveReport>
where
    R: libresparse::Backend,
    F: libresparse::Scalar,
{
    let id = IdentityPreconditioner;
    let p: &dyn Preconditioner<R, F> = precond.unwrap_or(&id);
    let icfg = IterativeConfig {
        max_iters,
        rtol,
        atol: 0.0,
        ..IterativeConfig::default()
    };
    let rep = match kind {
        KrylovKind::Pcg => pcg_solve(client, op, p, b, x, &icfg),
        KrylovKind::BiCgStab => bicgstab_solve(client, op, p, b, x, &icfg),
        KrylovKind::Minres => minres_solve(client, op, p, b, x, &icfg),
        KrylovKind::Gmres { restart } => {
            let gcfg = GmresConfig {
                restart,
                max_iters,
                rtol,
                atol: 0.0,
                ..GmresConfig::default()
            };
            gmres_solve(client, op, p, b, x, &gcfg)
        }
    };
    rep.map_err(map_err)
}

fn dispatch_krylov(
    a: &PyCsrMatrix,
    b: &PyDeviceVec,
    precond: Option<&PyPreconditioner>,
    kind: KrylovKind,
    rtol: f64,
    max_iters: usize,
) -> PyResult<(PyDeviceVec, PySolveReport)> {
    let (n, _, _, dt) = a.shape_nnz();
    let mut x = PyDeviceVec::zeros_typed(&a.ctx, n, dt)?;
    let report = match (&a.inner, &b.inner, &mut x.inner, a.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (
            CsrInner::CudaF32(am),
            VecInner::CudaF32(bv),
            VecInner::CudaF32(xv),
            ClientHandle::Cuda { client, .. },
        ) => {
            let p = match precond {
                Some(pr) => match &pr.inner {
                    PrecondInner::CudaF32(bx) => Some(bx.as_ref() as &dyn Preconditioner<CudaRuntime, f32>),
                    _ => return Err(PyTypeError::new_err("preconditioner backend/dtype mismatch")),
                },
                None => None,
            };
            run_krylov_typed(client, am, p, bv, xv, kind, rtol, max_iters)?
        }
        #[cfg(feature = "cuda")]
        (
            CsrInner::CudaF64(am),
            VecInner::CudaF64(bv),
            VecInner::CudaF64(xv),
            ClientHandle::Cuda { client, .. },
        ) => {
            let p = match precond {
                Some(pr) => match &pr.inner {
                    PrecondInner::CudaF64(bx) => Some(bx.as_ref() as &dyn Preconditioner<CudaRuntime, f64>),
                    _ => return Err(PyTypeError::new_err("preconditioner backend/dtype mismatch")),
                },
                None => None,
            };
            run_krylov_typed(client, am, p, bv, xv, kind, rtol, max_iters)?
        }
        #[cfg(feature = "wgpu")]
        (
            CsrInner::WgpuF32(am),
            VecInner::WgpuF32(bv),
            VecInner::WgpuF32(xv),
            ClientHandle::Wgpu { client, .. },
        ) => {
            let p = match precond {
                Some(pr) => match &pr.inner {
                    PrecondInner::WgpuF32(bx) => Some(bx.as_ref() as &dyn Preconditioner<WgpuRuntime, f32>),
                    _ => return Err(PyTypeError::new_err("preconditioner backend/dtype mismatch")),
                },
                None => None,
            };
            run_krylov_typed(client, am, p, bv, xv, kind, rtol, max_iters)?
        }
        #[cfg(feature = "wgpu-spirv")]
        (
            CsrInner::WgpuF64(am),
            VecInner::WgpuF64(bv),
            VecInner::WgpuF64(xv),
            ClientHandle::Wgpu { client, .. },
        ) => {
            let p = match precond {
                Some(pr) => match &pr.inner {
                    PrecondInner::WgpuF64(bx) => Some(bx.as_ref() as &dyn Preconditioner<WgpuRuntime, f64>),
                    _ => return Err(PyTypeError::new_err("preconditioner backend/dtype mismatch")),
                },
                None => None,
            };
            run_krylov_typed(client, am, p, bv, xv, kind, rtol, max_iters)?
        }
        _ => return Err(PyTypeError::new_err("backend or dtype mismatch between A and b")),
    };
    Ok((x, report.into()))
}

#[pyfunction]
#[pyo3(signature = (a, b, precond=None, rtol=1e-8, max_iters=500))]
fn pcg(
    a: &PyCsrMatrix,
    b: &PyDeviceVec,
    precond: Option<&PyPreconditioner>,
    rtol: f64,
    max_iters: usize,
) -> PyResult<(PyDeviceVec, PySolveReport)> {
    dispatch_krylov(a, b, precond, KrylovKind::Pcg, rtol, max_iters)
}

#[pyfunction]
#[pyo3(signature = (a, b, precond=None, restart=30, rtol=1e-8, max_iters=500))]
fn gmres(
    a: &PyCsrMatrix,
    b: &PyDeviceVec,
    precond: Option<&PyPreconditioner>,
    restart: usize,
    rtol: f64,
    max_iters: usize,
) -> PyResult<(PyDeviceVec, PySolveReport)> {
    dispatch_krylov(a, b, precond, KrylovKind::Gmres { restart }, rtol, max_iters)
}

#[pyfunction]
#[pyo3(signature = (a, b, precond=None, rtol=1e-8, max_iters=500))]
fn bicgstab(
    a: &PyCsrMatrix,
    b: &PyDeviceVec,
    precond: Option<&PyPreconditioner>,
    rtol: f64,
    max_iters: usize,
) -> PyResult<(PyDeviceVec, PySolveReport)> {
    dispatch_krylov(a, b, precond, KrylovKind::BiCgStab, rtol, max_iters)
}

#[pyfunction]
#[pyo3(signature = (a, b, precond=None, rtol=1e-8, max_iters=500))]
fn minres(
    a: &PyCsrMatrix,
    b: &PyDeviceVec,
    precond: Option<&PyPreconditioner>,
    rtol: f64,
    max_iters: usize,
) -> PyResult<(PyDeviceVec, PySolveReport)> {
    dispatch_krylov(a, b, precond, KrylovKind::Minres, rtol, max_iters)
}

// ============================================================================
// Spectral & Truncated SVD (LOBPCG, rSVD)
// ============================================================================

/// Compute `k` extreme eigenpairs of a symmetric GPU [`CsrMatrix`] via LOBPCG.
/// Returns `(eigenvalues: np.ndarray[float64], eigenvectors: DenseMatrix, num_converged: int)`.
#[pyfunction]
#[pyo3(signature = (a, k=4, largest=false, precond=None, tol=1e-6, max_iter=300))]
fn lobpcg(
    py: Python<'_>,
    a: &PyCsrMatrix,
    k: usize,
    largest: bool,
    precond: Option<&PyPreconditioner>,
    tol: f64,
    max_iter: usize,
) -> PyResult<(Py<PyArray1<f64>>, PyDenseMatrix, usize)> {
    let cfg = LobpcgConfig {
        num_eigenvalues: k,
        target: if largest {
            EigenTarget::LargestAlgebraic
        } else {
            EigenTarget::SmallestAlgebraic
        },
        tol,
        max_iter,
        ..LobpcgConfig::default()
    };
    let id = IdentityPreconditioner;
    match (&a.inner, a.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (CsrInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => {
            let p: &dyn Preconditioner<CudaRuntime, f32> = match precond {
                Some(pr) => match &pr.inner {
                    PrecondInner::CudaF32(bx) => bx.as_ref(),
                    _ => return Err(PyTypeError::new_err("preconditioner backend/dtype mismatch")),
                },
                None => &id,
            };
            let res = lobpcg_solve(client, am, p, &cfg, None, None).map_err(map_err)?;
            Ok((
                res.eigenvalues.into_pyarray(py).unbind(),
                PyDenseMatrix {
                    ctx: a.ctx.clone(),
                    inner: DenseInner::CudaF32(res.eigenvectors),
                },
                res.num_converged,
            ))
        }
        #[cfg(feature = "cuda")]
        (CsrInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
            let p: &dyn Preconditioner<CudaRuntime, f64> = match precond {
                Some(pr) => match &pr.inner {
                    PrecondInner::CudaF64(bx) => bx.as_ref(),
                    _ => return Err(PyTypeError::new_err("preconditioner backend/dtype mismatch")),
                },
                None => &id,
            };
            let res = lobpcg_solve(client, am, p, &cfg, None, None).map_err(map_err)?;
            Ok((
                res.eigenvalues.into_pyarray(py).unbind(),
                PyDenseMatrix {
                    ctx: a.ctx.clone(),
                    inner: DenseInner::CudaF64(res.eigenvectors),
                },
                res.num_converged,
            ))
        }
        #[cfg(feature = "wgpu")]
        (CsrInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
            let p: &dyn Preconditioner<WgpuRuntime, f32> = match precond {
                Some(pr) => match &pr.inner {
                    PrecondInner::WgpuF32(bx) => bx.as_ref(),
                    _ => return Err(PyTypeError::new_err("preconditioner backend/dtype mismatch")),
                },
                None => &id,
            };
            let res = lobpcg_solve(client, am, p, &cfg, None, None).map_err(map_err)?;
            Ok((
                res.eigenvalues.into_pyarray(py).unbind(),
                PyDenseMatrix {
                    ctx: a.ctx.clone(),
                    inner: DenseInner::WgpuF32(res.eigenvectors),
                },
                res.num_converged,
            ))
        }
        #[cfg(feature = "wgpu-spirv")]
        (CsrInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
            let p: &dyn Preconditioner<WgpuRuntime, f64> = match precond {
                Some(pr) => match &pr.inner {
                    PrecondInner::WgpuF64(bx) => bx.as_ref(),
                    _ => return Err(PyTypeError::new_err("preconditioner backend/dtype mismatch")),
                },
                None => &id,
            };
            let res = lobpcg_solve(client, am, p, &cfg, None, None).map_err(map_err)?;
            Ok((
                res.eigenvalues.into_pyarray(py).unbind(),
                PyDenseMatrix {
                    ctx: a.ctx.clone(),
                    inner: DenseInner::WgpuF64(res.eigenvectors),
                },
                res.num_converged,
            ))
        }
        _ => unreachable!(),
    }
}

/// Compute rank-`rank` randomized truncated SVD `A ≈ U @ diag(s) @ Vt` on GPU.
/// Returns `(u: DenseMatrix, s: DeviceVec, vt: DenseMatrix)`.
#[pyfunction]
#[pyo3(signature = (a, rank=8, oversampling=6, power_iters=2))]
fn rsvd(
    a: &PyCsrMatrix,
    rank: usize,
    oversampling: usize,
    power_iters: usize,
) -> PyResult<(PyDenseMatrix, PyDeviceVec, PyDenseMatrix)> {
    let mut cfg = RsvdConfig::new(rank);
    cfg.oversampling = oversampling;
    cfg.power_iters = power_iters;
    match (&a.inner, a.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (CsrInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => {
            let res = rsvd_csr(client, am, &cfg).map_err(map_err)?;
            Ok((
                PyDenseMatrix {
                    ctx: a.ctx.clone(),
                    inner: DenseInner::CudaF32(res.u),
                },
                PyDeviceVec {
                    ctx: a.ctx.clone(),
                    inner: VecInner::CudaF32(res.singular_values),
                },
                PyDenseMatrix {
                    ctx: a.ctx.clone(),
                    inner: DenseInner::CudaF32(res.vt),
                },
            ))
        }
        #[cfg(feature = "cuda")]
        (CsrInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
            let res = rsvd_csr(client, am, &cfg).map_err(map_err)?;
            Ok((
                PyDenseMatrix {
                    ctx: a.ctx.clone(),
                    inner: DenseInner::CudaF64(res.u),
                },
                PyDeviceVec {
                    ctx: a.ctx.clone(),
                    inner: VecInner::CudaF64(res.singular_values),
                },
                PyDenseMatrix {
                    ctx: a.ctx.clone(),
                    inner: DenseInner::CudaF64(res.vt),
                },
            ))
        }
        #[cfg(feature = "wgpu")]
        (CsrInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
            let res = rsvd_csr(client, am, &cfg).map_err(map_err)?;
            Ok((
                PyDenseMatrix {
                    ctx: a.ctx.clone(),
                    inner: DenseInner::WgpuF32(res.u),
                },
                PyDeviceVec {
                    ctx: a.ctx.clone(),
                    inner: VecInner::WgpuF32(res.singular_values),
                },
                PyDenseMatrix {
                    ctx: a.ctx.clone(),
                    inner: DenseInner::WgpuF32(res.vt),
                },
            ))
        }
        #[cfg(feature = "wgpu-spirv")]
        (CsrInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
            let res = rsvd_csr(client, am, &cfg).map_err(map_err)?;
            Ok((
                PyDenseMatrix {
                    ctx: a.ctx.clone(),
                    inner: DenseInner::WgpuF64(res.u),
                },
                PyDeviceVec {
                    ctx: a.ctx.clone(),
                    inner: VecInner::WgpuF64(res.singular_values),
                },
                PyDenseMatrix {
                    ctx: a.ctx.clone(),
                    inner: DenseInner::WgpuF64(res.vt),
                },
            ))
        }
        _ => unreachable!(),
    }
}

/// Python module `_libresparse`.
#[pymodule]
fn _libresparse(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyContext>()?;
    m.add_class::<PyDeviceVec>()?;
    m.add_class::<PyDenseMatrix>()?;
    m.add_class::<PyCsrMatrix>()?;
    m.add_class::<PySellCsMatrix>()?;
    m.add_class::<PyBlockedEllMatrix>()?;
    m.add_class::<PySparseCholesky>()?;
    m.add_class::<PySparseLdlt>()?;
    m.add_class::<PySparseLu>()?;
    m.add_class::<PySparseQr>()?;
    m.add_class::<PyPreconditioner>()?;
    m.add_class::<PySolveReport>()?;
    m.add_function(wrap_pyfunction!(pcg, m)?)?;
    m.add_function(wrap_pyfunction!(gmres, m)?)?;
    m.add_function(wrap_pyfunction!(bicgstab, m)?)?;
    m.add_function(wrap_pyfunction!(minres, m)?)?;
    m.add_function(wrap_pyfunction!(lobpcg, m)?)?;
    m.add_function(wrap_pyfunction!(rsvd, m)?)?;
    tier17::register(m)?;
    nystrom::register(m)?;
    tensor::register(m)?;
    tensor_core::register(m)?;
    id_cur::register(m)?;
    trace::register(m)?;
    distributed::register(m)?;
    Ok(())
}
