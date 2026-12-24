//! PyO3 + DLPack v1.0 Python bindings for `libresparse`.
//!
//! Exposes GPU-accelerated sparse and dense linear algebra primitives to Python via the
//! `_libresparse` native extension module (re-exported by the `libresparse` Python package):
//!
//! - **Execution Context & Dense Containers**: [`PyContext`] (`Context`), [`PyDeviceVec`]
//!   (`DeviceVec`), and [`PyDenseMatrix`] (`DenseMatrix`) with zero-copy DLPack v1.0 CUDA/CPU
//!   interoperability.
//! - **Sparse Matrix Formats & SpBLAS**: [`PyCsrMatrix`] (`CsrMatrix`), [`PySellCsMatrix`]
//!   (`SellCsMatrix`), and [`PyBlockedEllMatrix`] (`BlockedEllMatrix`) with `scipy.sparse`
//!   ingestion/export, SpMV, SpMM, SDDMM, and multi-RHS triangular solves (SpSM).
//! - **Sparse Direct Solvers**: [`PySparseCholesky`] (`SparseCholesky`), [`PySparseLdlt`]
//!   (`SparseLdlt`), [`PySparseLu`] (`SparseLu`), and [`PySparseQr`] (`SparseQr`) supporting
//!   analyze-once / refactorize-many workflows.
//! - **Preconditioners & Iterative Krylov Solvers**: [`PyPreconditioner`] (`Preconditioner`)
//!   factories (`amg`, `schwarz`, `ilu0`, `ic0`, `jacobi`, `nystrom`), [`PySolveReport`]
//!   (`SolveReport`), and [`pcg`], [`gmres`], [`bicgstab`], [`minres`].
//! - **Spectral & Randomized Decompositions**: [`lobpcg`] and [`rsvd`], plus companion submodules
//!   for Nyström, ID/CUR, stochastic trace, tensors, Tensor Core mixed precision, optimization,
//!   and multi-GPU distributed solvers.

#![cfg_attr(
    not(all(feature = "cuda", feature = "wgpu-spirv")),
    allow(
        dead_code,
        unused_imports,
        unused_variables,
        unreachable_patterns,
        unreachable_code,
        irrefutable_let_patterns
    )
)]

mod distributed;
mod dlpack;
mod id_cur;
mod nystrom;
mod tensor;
mod tensor_core;
mod tier17;
mod trace;

use std::sync::Arc;

#[cfg(feature = "wgpu")]
use libresparse::WgpuRuntime;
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

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;

#[cfg(feature = "cuda")]
use crate::dlpack::export_cuda_view;
use crate::dlpack::{
    DlFloatKind, ImportedDlTensor, KDL_CPU, KDL_CUDA, MatrixOrder, consume_dlpack, export_cpu_f32,
    export_cpu_f64,
};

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
///
/// ``Context`` owns the device handle, command queue/stream, and CubeCL compute
/// runtime shared by all GPU containers (``DeviceVec``, ``DenseMatrix``,
/// ``CsrMatrix``, ``SellCsMatrix``, ``BlockedEllMatrix``) and solvers created
/// from it. Every GPU object retains a lightweight reference-counted handle to
/// its originating ``Context``.
///
/// Common Usage
/// ------------
/// Instantiate one ``Context`` at application startup and pass it to container
/// constructors (``CsrMatrix.from_scipy``, ``DeviceVec.from_numpy``,
/// ``from_dlpack``, etc.). Operations between two GPU objects require that both
/// reside on the same backend and dtype.
///
/// Backend Selection & ``float64`` Precision Rules
/// -----------------------------------------------
/// - ``"auto"``: Prefers CUDA when the extension was compiled with the ``cuda``
///   feature; otherwise falls back to WGPU.
/// - ``"cuda"``: NVIDIA CUDA backend on GPU ``device_id``. Supports both
///   ``float32`` and ``float64`` (``supports_f64 == True``) and zero-copy
///   DLPack v1.0 GPU tensor exchange.
/// - ``"wgpu"`` / ``"wgpu-spirv"``: Portable WGPU backend (Vulkan, Metal, DX12).
///   When compiled with ``wgpu-spirv`` (Vulkan SPIR-V), ``backend`` reports
///   ``"wgpu-spirv"`` and ``supports_f64 == True``. Otherwise ``backend`` reports
///   ``"wgpu"`` (WGSL), which supports ``float32`` only (``supports_f64 == False``).
///
/// Parameters
/// ----------
/// backend : str, default="auto"
///     GPU backend to initialize. Accepted values (case-insensitive): ``"auto"``,
///     ``"cuda"``, ``"wgpu"``, or ``"wgpu-spirv"``.
/// device_id : int, default=0
///     Zero-based CUDA GPU device ordinal. Ignored on WGPU backends.
///
/// Raises
/// ------
/// ValueError
///     If ``backend`` is not one of ``"auto"``, ``"cuda"``, ``"wgpu"``, or
///     ``"wgpu-spirv"``.
/// RuntimeError
///     If the requested backend was not enabled at compile time, or if no GPU
///     backend is compiled into ``libresparse``.
#[pyclass(name = "Context")]
#[derive(Clone)]
pub struct PyContext {
    pub(crate) handle: Arc<ClientHandle>,
}

#[pymethods]
impl PyContext {
    /// Create a new GPU execution context.
    ///
    /// Parameters
    /// ----------
    /// backend : str, default="auto"
    ///     Target GPU backend: ``"auto"``, ``"cuda"``, ``"wgpu"``, or
    ///     ``"wgpu-spirv"`` (case-insensitive).
    /// device_id : int, default=0
    ///     Zero-based CUDA device index (ignored on WGPU).
    ///
    /// Returns
    /// -------
    /// Context
    ///     Initialized GPU execution context.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``backend`` is unrecognized.
    /// RuntimeError
    ///     If the requested backend feature was not compiled in.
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

    /// Active GPU backend identifier.
    ///
    /// Returns
    /// -------
    /// str
    ///     One of ``"cuda"``, ``"wgpu-spirv"``, or ``"wgpu"``.
    #[getter]
    fn backend(&self) -> &'static str {
        self.handle.backend_name()
    }

    /// Whether 64-bit IEEE floating-point (``float64``) is supported on this context.
    ///
    /// Returns
    /// -------
    /// bool
    ///     ``True`` on ``"cuda"`` and ``"wgpu-spirv"``; ``False`` on WGSL ``"wgpu"``.
    #[getter]
    fn supports_f64(&self) -> bool {
        self.handle.supports_f64()
    }

    /// Block the calling host thread until all queued GPU operations complete.
    ///
    /// Useful for accurate wall-clock benchmarking of asynchronous GPU kernels
    /// and for synchronizing before external CUDA stream hand-offs.
    ///
    /// Returns
    /// -------
    /// None
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If device synchronization fails.
    fn sync(&self) -> PyResult<()> {
        self.handle.sync()
    }

    /// Return a human-readable string representation of the context.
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

/// GPU-resident 1D dense vector (``float32`` or ``float64``) with zero-copy DLPack v1.0 interop.
///
/// ``DeviceVec`` stores a contiguous 1D floating-point array in GPU memory and
/// serves as the primary vector container for SpMV (``CsrMatrix.spmv``,
/// ``SellCsMatrix.spmv``, ``BlockedEllMatrix.spmv``), direct solves
/// (``SparseCholesky.solve``, ``SparseLdlt.solve``, ``SparseLu.solve``,
/// ``SparseQr.solve``), preconditioner application (``Preconditioner.apply``),
/// and Krylov solvers (``pcg``, ``gmres``, ``bicgstab``, ``minres``).
///
/// Zero-Copy DLPack v1.0 Interop
/// -----------------------------
/// ``DeviceVec`` implements ``__dlpack__`` and ``__dlpack_device__``, and can
/// be constructed via ``DeviceVec.from_dlpack`` or ``libresparse.from_dlpack``:
///
/// - On CUDA, exporting via ``torch.from_dlpack(v)``, ``cp.from_dlpack(v)``, or
///   ``jax.dlpack.from_dlpack(v)`` shares the live ``CUdeviceptr`` with **zero
///   copies**; importing a CUDA tensor copies GPU-to-GPU via ``cuMemcpyDtoD_v2``
///   with zero host round-trip.
/// - On WGPU (or when a CPU consumer such as ``np.from_dlpack(v)`` requests
///   ``dl_device=(1, 0)``), data is staged through host memory automatically.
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
    ///
    /// Parameters
    /// ----------
    /// ctx : Context
    ///     Target GPU execution context.
    /// length : int
    ///     Number of elements in the vector.
    /// dtype : str, default="float64"
    ///     Floating-point precision: ``"float32"`` / ``"f32"`` or
    ///     ``"float64"`` / ``"f64"``.
    ///
    /// Returns
    /// -------
    /// DeviceVec
    ///     GPU vector of shape ``(length,)`` initialized to zeros.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``dtype`` is not a supported floating-point string literal.
    /// RuntimeError
    ///     If ``float64`` is requested on a WGSL WGPU context without ``float64``
    ///     support.
    #[staticmethod]
    #[pyo3(signature = (ctx, length, dtype="float64"))]
    fn zeros(ctx: &PyContext, length: usize, dtype: &str) -> PyResult<Self> {
        Self::zeros_typed(ctx, length, Dtype::parse(dtype)?)
    }

    /// Upload a contiguous 1D NumPy ``float32`` or ``float64`` array to the GPU.
    ///
    /// Parameters
    /// ----------
    /// ctx : Context
    ///     Target GPU execution context.
    /// arr : np.ndarray
    ///     1D contiguous NumPy array of dtype ``np.float32`` or ``np.float64``.
    ///     For non-contiguous slices, pass ``np.ascontiguousarray(arr)``.
    ///
    /// Returns
    /// -------
    /// DeviceVec
    ///     GPU vector containing a copy of ``arr`` with matching dtype.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``arr`` is not a 1D NumPy ``ndarray`` of dtype ``float32`` or
    ///     ``float64``.
    /// ValueError
    ///     If ``arr`` is not contiguous in memory.
    /// RuntimeError
    ///     If ``arr`` has dtype ``float64`` on a WGSL WGPU context.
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

    /// Import a 1D tensor via the DLPack v1.0 or legacy protocol.
    ///
    /// Accepts any Python object implementing ``__dlpack__`` (PyTorch CUDA/CPU
    /// tensors, CuPy, JAX, NumPy, or another ``DeviceVec``) as well as a raw
    /// DLPack ``PyCapsule``. On CUDA contexts, contiguous CUDA tensors are
    /// copied directly GPU-to-GPU via ``cuMemcpyDtoD_v2`` with zero host
    /// round-trip.
    ///
    /// Parameters
    /// ----------
    /// ctx : Context
    ///     Target GPU execution context.
    /// obj : object
    ///     1D DLPack producer object (``float32`` or ``float64``) or raw
    ///     unconsumed DLPack ``PyCapsule``.
    ///
    /// Returns
    /// -------
    /// DeviceVec
    ///     GPU vector populated from ``obj`` on ``ctx``.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``obj`` does not implement ``__dlpack__`` and is not a ``PyCapsule``.
    /// ValueError
    ///     If the tensor is not 1D, has an unsupported dtype or device type,
    ///     is a non-contiguous CUDA tensor, resides on a different CUDA device
    ///     ordinal than ``ctx``, or the capsule was already consumed.
    /// BufferError
    ///     If the DLPack capsule contains a null managed tensor pointer.
    /// RuntimeError
    ///     If ``float64`` is unsupported on ``ctx``, if a CUDA tensor is
    ///     imported without the ``cuda`` feature, or if device transfer fails.
    #[staticmethod]
    fn from_dlpack(py: Python<'_>, ctx: &PyContext, obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let imported = consume_dlpack(py, obj)?;
        match imported {
            ImportedDlTensor::CpuF32 { shape, data } => {
                if shape.len() != 1 {
                    return Err(PyValueError::new_err(
                        "DeviceVec.from_dlpack expects a 1D tensor",
                    ));
                }
                Ok(Self::from_f32_slice(ctx, &data))
            }
            ImportedDlTensor::CpuF64 { shape, data } => {
                if shape.len() != 1 {
                    return Err(PyValueError::new_err(
                        "DeviceVec.from_dlpack expects a 1D tensor",
                    ));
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
                    return Err(PyValueError::new_err(
                        "DeviceVec.from_dlpack expects a 1D tensor",
                    ));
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

    /// Download this GPU vector to a 1D host NumPy array.
    ///
    /// Returns
    /// -------
    /// np.ndarray
    ///     1D NumPy array of shape ``(len(self),)`` and dtype ``float32`` or
    ///     ``float64`` matching ``self.dtype``.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If the device-to-host transfer fails.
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

    /// Return the DLPack device tuple ``(device_type, device_id)``.
    ///
    /// Returns
    /// -------
    /// tuple[int, int]
    ///     ``(2, device_id)`` (``kDLCUDA``) on CUDA contexts, or ``(1, 0)``
    ///     (``kDLCPU``) on WGPU contexts (which export via host staging).
    fn __dlpack_device__(&self) -> (i32, i32) {
        self.ctx.handle.dlpack_device()
    }

    /// Export this vector as a DLPack v1.0 or legacy ``PyCapsule``.
    ///
    /// On CUDA contexts (when ``dl_device`` does not request CPU), pins the
    /// underlying GPU buffer and exposes its live ``CUdeviceptr`` with zero
    /// copies; the buffer is automatically unpinned when the consumer invokes
    /// the DLPack deleter.
    ///
    /// Parameters
    /// ----------
    /// stream : int or None, default=None
    ///     Optional consumer stream pointer (accepted for Array API compliance).
    /// max_version : tuple[int, int] or None, default=None
    ///     Maximum ``(major, minor)`` DLPack version accepted by the consumer.
    ///     Emits a ``"dltensor_versioned"`` v1.0 capsule when ``major >= 1``,
    ///     otherwise a legacy ``"dltensor"`` capsule.
    /// dl_device : tuple[int, int] or None, default=None
    ///     Optional requested target ``(device_type, device_id)``. When
    ///     ``device_type == 1`` (``kDLCPU``), downloads to CPU and exports a
    ///     host-backed capsule (e.g., for ``numpy.from_dlpack``).
    /// copy : bool or None, default=None
    ///     When ``True`` on CUDA, clones the GPU buffer before exporting so
    ///     consumer mutations cannot alias ``self``.
    ///
    /// Returns
    /// -------
    /// PyCapsule
    ///     DLPack capsule (``"dltensor_versioned"`` or ``"dltensor"``) of shape
    ///     ``(len(self),)`` and strides ``(1,)``.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If pinning the CUDA buffer or staging to host memory fails.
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

    /// Element scalar precision string (``"float32"`` or ``"float64"``).
    ///
    /// Returns
    /// -------
    /// str
    ///     ``"float32"`` or ``"float64"``.
    #[getter]
    fn dtype(&self) -> &'static str {
        self.dtype_enum().as_str()
    }

    /// 1-tuple vector shape ``(length,)``.
    ///
    /// Returns
    /// -------
    /// tuple[int]
    ///     Single-element tuple ``(len(self),)``.
    #[getter]
    fn shape(&self) -> (usize,) {
        (self.len_usize(),)
    }

    /// Number of scalar elements in the vector.
    ///
    /// Returns
    /// -------
    /// int
    ///     Vector length.
    fn __len__(&self) -> usize {
        self.len_usize()
    }

    /// Return a human-readable string representation of the vector.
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

/// GPU-resident column-major 2D dense matrix (``float32`` or ``float64``) with DLPack v1.0 interop.
///
/// ``DenseMatrix`` stores an ``nrows × ncols`` matrix in Fortran / column-major
/// layout (``strides = (1, nrows)``), matching BLAS/LAPACK conventions. It is
/// used as the dense operand and output container for sparse-dense operations
/// (``CsrMatrix.spmm``, ``CsrMatrix.sddmm_inplace``, ``CsrMatrix.spsm``,
/// ``SellCsMatrix.spmm``, ``BlockedEllMatrix.spmm``), eigensolvers
/// (``lobpcg`` eigenvectors), truncated SVD (``rsvd`` ``U`` and ``Vᵀ``),
/// randomized Nyström/ID/CUR, and Tensor Core mixed-precision GEMM.
///
/// Zero-Copy DLPack v1.0 Interop
/// -----------------------------
/// ``DenseMatrix`` implements ``__dlpack__`` and ``__dlpack_device__``, and can
/// be constructed via ``DenseMatrix.from_dlpack`` or ``libresparse.from_dlpack``:
///
/// - Exporting on CUDA exposes the pinned ``CUdeviceptr`` with **zero copies**
///   and Fortran strides ``(1, nrows)`` (understood natively by PyTorch, CuPy,
///   JAX, and NumPy).
/// - Importing a Fortran-contiguous CUDA tensor copies directly GPU-to-GPU via
///   ``cuMemcpyDtoD_v2`` with zero host round-trip. C-contiguous CUDA tensors
///   and CPU tensors are automatically transposed into column-major storage.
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
            ClientHandle::Cuda { client, .. } => DenseInner::CudaF32(
                DenseMatrix::from_col_major(client, nrows, ncols, data).map_err(map_err)?,
            ),
            #[cfg(feature = "wgpu")]
            ClientHandle::Wgpu { client, .. } => DenseInner::WgpuF32(
                DenseMatrix::from_col_major(client, nrows, ncols, data).map_err(map_err)?,
            ),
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
            ClientHandle::Cuda { client, .. } => DenseInner::CudaF64(
                DenseMatrix::from_col_major(client, nrows, ncols, data).map_err(map_err)?,
            ),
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
    /// Allocate a zero-initialized column-major GPU dense matrix.
    ///
    /// Parameters
    /// ----------
    /// ctx : Context
    ///     Target GPU execution context.
    /// nrows : int
    ///     Number of rows.
    /// ncols : int
    ///     Number of columns.
    /// dtype : str, default="float64"
    ///     Floating-point precision: ``"float32"`` / ``"f32"`` or
    ///     ``"float64"`` / ``"f64"``.
    ///
    /// Returns
    /// -------
    /// DenseMatrix
    ///     GPU matrix of shape ``(nrows, ncols)`` initialized to zeros.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``dtype`` is not a supported floating-point string literal.
    /// RuntimeError
    ///     If ``float64`` is requested on a WGSL WGPU context.
    #[staticmethod]
    #[pyo3(signature = (ctx, nrows, ncols, dtype="float64"))]
    fn zeros(ctx: &PyContext, nrows: usize, ncols: usize, dtype: &str) -> PyResult<Self> {
        Self::zeros_typed(ctx, nrows, ncols, Dtype::parse(dtype)?)
    }

    /// Upload a 2D NumPy ``float32`` or ``float64`` array to GPU column-major storage.
    ///
    /// Accepts any 2D NumPy array (C-contiguous, F-contiguous, or strided view)
    /// and packs it into column-major order before uploading.
    ///
    /// Parameters
    /// ----------
    /// ctx : Context
    ///     Target GPU execution context.
    /// arr : np.ndarray
    ///     2D NumPy array of shape ``(nrows, ncols)`` with dtype ``np.float32``
    ///     or ``np.float64``.
    ///
    /// Returns
    /// -------
    /// DenseMatrix
    ///     Column-major GPU dense matrix with matching shape and dtype.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``arr`` is not a 2D NumPy ``ndarray`` of dtype ``float32`` or
    ///     ``float64``.
    /// RuntimeError
    ///     If ``arr`` has dtype ``float64`` on a WGSL WGPU context, or if GPU
    ///     upload fails.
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

    /// Import a 2D tensor via the DLPack v1.0 or legacy protocol.
    ///
    /// Accepts any Python object implementing ``__dlpack__`` (PyTorch CUDA/CPU
    /// tensors, CuPy, JAX, NumPy, or another ``DenseMatrix``) as well as a raw
    /// DLPack ``PyCapsule``. Fortran-contiguous (column-major) CUDA tensors are
    /// copied directly GPU-to-GPU via ``cuMemcpyDtoD_v2`` with zero host
    /// round-trip; C-contiguous (row-major) CUDA tensors and CPU tensors are
    /// automatically converted into column-major order.
    ///
    /// Parameters
    /// ----------
    /// ctx : Context
    ///     Target GPU execution context.
    /// obj : object
    ///     2D DLPack producer object (``float32`` or ``float64``) or raw
    ///     unconsumed DLPack ``PyCapsule``.
    ///
    /// Returns
    /// -------
    /// DenseMatrix
    ///     Column-major GPU matrix populated from ``obj`` on ``ctx``.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``obj`` does not implement ``__dlpack__`` and is not a ``PyCapsule``.
    /// ValueError
    ///     If the tensor is not 2D, has an unsupported dtype or device type,
    ///     is neither C- nor F-contiguous on CUDA, resides on a different CUDA
    ///     device ordinal than ``ctx``, or the capsule was already consumed.
    /// BufferError
    ///     If the DLPack capsule contains a null managed tensor pointer.
    /// RuntimeError
    ///     If ``float64`` is unsupported on ``ctx``, if a CUDA tensor is
    ///     imported without the ``cuda`` feature, or if device transfer fails.
    #[staticmethod]
    fn from_dlpack(py: Python<'_>, ctx: &PyContext, obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let imported = consume_dlpack(py, obj)?;
        match imported {
            ImportedDlTensor::CpuF32 { shape, data } => {
                if shape.len() != 2 {
                    return Err(PyValueError::new_err(
                        "DenseMatrix.from_dlpack expects a 2D tensor",
                    ));
                }
                Self::from_col_major_f32(ctx, shape[0], shape[1], &data)
            }
            ImportedDlTensor::CpuF64 { shape, data } => {
                if shape.len() != 2 {
                    return Err(PyValueError::new_err(
                        "DenseMatrix.from_dlpack expects a 2D tensor",
                    ));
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
                    return Err(PyValueError::new_err(
                        "DenseMatrix.from_dlpack expects a 2D tensor",
                    ));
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

    /// Download this dense matrix to a 2D C-contiguous host NumPy array.
    ///
    /// Returns
    /// -------
    /// np.ndarray
    ///     2D C-order NumPy array of shape ``(nrows, ncols)`` and dtype
    ///     ``float32`` or ``float64`` matching ``self.dtype``.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If the device-to-host transfer or array construction fails.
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
                Ok(PyArray2::from_vec2(
                    py,
                    &rm.chunks(ncols.max(1))
                        .take(nrows)
                        .map(|s| s.to_vec())
                        .collect::<Vec<_>>(),
                )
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
                Ok(PyArray2::from_vec2(
                    py,
                    &rm.chunks(ncols.max(1))
                        .take(nrows)
                        .map(|s| s.to_vec())
                        .collect::<Vec<_>>(),
                )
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
                Ok(PyArray2::from_vec2(
                    py,
                    &rm.chunks(ncols.max(1))
                        .take(nrows)
                        .map(|s| s.to_vec())
                        .collect::<Vec<_>>(),
                )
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
                Ok(PyArray2::from_vec2(
                    py,
                    &rm.chunks(ncols.max(1))
                        .take(nrows)
                        .map(|s| s.to_vec())
                        .collect::<Vec<_>>(),
                )
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .into_any())
            }
            _ => unreachable!("mismatched context and dense matrix backend"),
        }
    }

    /// Return the DLPack device tuple ``(device_type, device_id)``.
    ///
    /// Returns
    /// -------
    /// tuple[int, int]
    ///     ``(2, device_id)`` (``kDLCUDA``) on CUDA contexts, or ``(1, 0)``
    ///     (``kDLCPU``) on WGPU contexts (which export via host staging).
    fn __dlpack_device__(&self) -> (i32, i32) {
        self.ctx.handle.dlpack_device()
    }

    /// Export this column-major matrix as a DLPack v1.0 or legacy ``PyCapsule``.
    ///
    /// Exports with ``shape = (nrows, ncols)`` and Fortran column-major
    /// ``strides = (1, nrows)``. On CUDA (when ``dl_device`` does not request
    /// CPU), pins the live ``CUdeviceptr`` with zero copies and releases it
    /// automatically when the consumer invokes the DLPack deleter.
    ///
    /// Parameters
    /// ----------
    /// stream : int or None, default=None
    ///     Optional consumer stream pointer (accepted for Array API compliance).
    /// max_version : tuple[int, int] or None, default=None
    ///     Maximum ``(major, minor)`` DLPack version accepted by the consumer.
    ///     Emits a ``"dltensor_versioned"`` v1.0 capsule when ``major >= 1``,
    ///     otherwise a legacy ``"dltensor"`` capsule.
    /// dl_device : tuple[int, int] or None, default=None
    ///     Optional requested target ``(device_type, device_id)``. When
    ///     ``device_type == 1`` (``kDLCPU``), downloads to CPU and exports a
    ///     host-backed capsule (e.g., for ``numpy.from_dlpack``).
    /// copy : bool or None, default=None
    ///     When ``True`` on CUDA, clones the GPU buffer before exporting so
    ///     consumer mutations cannot alias ``self``.
    ///
    /// Returns
    /// -------
    /// PyCapsule
    ///     DLPack capsule with ``shape=(nrows, ncols)`` and
    ///     ``strides=(1, nrows)``.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If pinning the CUDA buffer or staging to host memory fails.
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

    /// Matrix dimensions as ``(nrows, ncols)``.
    ///
    /// Returns
    /// -------
    /// tuple[int, int]
    ///     ``(nrows, ncols)`` extent tuple.
    #[getter]
    fn shape(&self) -> (usize, usize) {
        self.dims()
    }

    /// Number of rows in the matrix.
    ///
    /// Returns
    /// -------
    /// int
    ///     Row count ``nrows``.
    #[getter]
    fn nrows(&self) -> usize {
        self.dims().0
    }

    /// Number of columns in the matrix.
    ///
    /// Returns
    /// -------
    /// int
    ///     Column count ``ncols``.
    #[getter]
    fn ncols(&self) -> usize {
        self.dims().1
    }

    /// Element scalar precision string (``"float32"`` or ``"float64"``).
    ///
    /// Returns
    /// -------
    /// str
    ///     ``"float32"`` or ``"float64"``.
    #[getter]
    fn dtype(&self) -> &'static str {
        self.dtype_enum().as_str()
    }

    /// Return a human-readable string representation of the dense matrix.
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

/// GPU-resident Compressed Sparse Row (``CSR``) matrix with first-class ``scipy.sparse`` interop.
///
/// ``CsrMatrix`` is the primary general-purpose sparse matrix container in
/// ``libresparse``, storing row pointers (``int32``), sorted column indices
/// (``int32``), and nonzero values (``float32`` or ``float64``) in GPU memory.
/// It is accepted directly by all sparse direct solvers (``SparseCholesky``,
/// ``SparseLdlt``, ``SparseLu``, ``SparseQr``), preconditioners
/// (``Preconditioner``), Krylov solvers (``pcg``, ``gmres``, ``bicgstab``,
/// ``minres``), eigensolvers (``lobpcg``), and randomized decompositions
/// (``rsvd``, ``nystrom_approx``).
///
/// Sparse Format Trade-Offs
/// ------------------------
/// - ``CsrMatrix``: Minimal memory footprint (no padding), canonical input for
///   all solvers/preconditioners, ideal for irregular sparsity patterns and
///   general SpMV/SpMM/SDDMM/SpSM.
/// - ``SellCsMatrix`` (via ``to_sellcs``): Sliced ELLPACK (SELL-C-σ) sorts rows
///   within windows of size ``σ`` to deliver coalesced warp-level memory access
///   on GPUs when running repeated SpMV/SpMM on matrices with heterogeneous row
///   lengths.
/// - ``BlockedEllMatrix`` (via ``to_blocked_ell``): Dense ``b × b`` block
///   storage tailored to multi-DOF PDE / FEM / CFD discretizations and
///   high-throughput blocked SpMV/SpMM.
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
            ClientHandle::Cuda { client, .. } => CsrInner::CudaF32(
                CsrMatrix::from_host(client, nrows, ncols, rp, ci, vals).map_err(map_err)?,
            ),
            #[cfg(feature = "wgpu")]
            ClientHandle::Wgpu { client, .. } => CsrInner::WgpuF32(
                CsrMatrix::from_host(client, nrows, ncols, rp, ci, vals).map_err(map_err)?,
            ),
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
            ClientHandle::Cuda { client, .. } => CsrInner::CudaF64(
                CsrMatrix::from_host(client, nrows, ncols, rp, ci, vals).map_err(map_err)?,
            ),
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
    /// Upload a CSR sparse matrix from raw ``(nrows, ncols, indptr, indices, data)`` arrays.
    ///
    /// Parameters
    /// ----------
    /// ctx : Context
    ///     Target GPU execution context.
    /// nrows : int
    ///     Number of rows in the matrix.
    /// ncols : int
    ///     Number of columns in the matrix.
    /// indptr : np.ndarray or Sequence[int]
    ///     Row pointer array of length ``nrows + 1`` (``int32``, ``int64``, or
    ///     Python list of ints; cast to 32-bit indices internally).
    /// indices : np.ndarray or Sequence[int]
    ///     Column index array of length ``nnz`` (``int32``, ``int64``, or
    ///     Python list of ints), sorted ascending within each row for canonical CSR.
    /// data : np.ndarray
    ///     1D NumPy array of length ``nnz`` with dtype ``np.float32`` or
    ///     ``np.float64``.
    ///
    /// Returns
    /// -------
    /// CsrMatrix
    ///     GPU-resident CSR matrix with dtype matching ``data``.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``data`` is not a 1D ``float32`` or ``float64`` NumPy array, or if
    ///     ``indptr``/``indices`` cannot be converted to integer sequences.
    /// RuntimeError
    ///     If CSR invariants fail (invalid row pointers or out-of-range column
    ///     indices) or if ``float64`` is unsupported on ``ctx``.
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

    /// Ingest any ``scipy.sparse`` matrix or sparse array onto the GPU as canonical sorted CSR.
    ///
    /// Calls ``mat.tocsr()`` followed by ``sort_indices()`` so ``csr_matrix``,
    /// ``csc_matrix``, ``coo_matrix``, ``bsr_matrix``, and modern ``*_array``
    /// variants are all handled seamlessly.
    ///
    /// Parameters
    /// ----------
    /// ctx : Context
    ///     Target GPU execution context.
    /// mat : scipy.sparse.spmatrix or scipy.sparse.sparray
    ///     Any SciPy sparse matrix/array supporting ``.tocsr()`` and
    ///     ``.sort_indices()``.
    /// dtype : str or None, default=None
    ///     Optional precision override: ``"float32"`` / ``"f32"`` or
    ///     ``"float64"`` / ``"f64"``. When ``None``, preserves ``mat.dtype``.
    ///
    /// Returns
    /// -------
    /// CsrMatrix
    ///     Canonical sorted GPU CSR matrix.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``dtype`` is provided and not a valid floating-point string literal.
    /// TypeError
    ///     If the resulting data array is not ``float32`` or ``float64``.
    /// RuntimeError
    ///     If ``float64`` is requested on a WGSL WGPU context or validation fails.
    #[staticmethod]
    #[pyo3(signature = (ctx, mat, dtype=None))]
    fn from_scipy(ctx: &PyContext, mat: &Bound<'_, PyAny>, dtype: Option<&str>) -> PyResult<Self> {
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

    /// Download this GPU CSR matrix to a host ``scipy.sparse.csr_matrix``.
    ///
    /// Returns
    /// -------
    /// scipy.sparse.csr_matrix
    ///     Host SciPy CSR matrix with shape ``self.shape`` and dtype matching
    ///     ``self.dtype``.
    ///
    /// Raises
    /// ------
    /// ImportError
    ///     If ``scipy`` is not installed in the Python environment.
    /// RuntimeError
    ///     If the device-to-host transfer fails.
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

    /// Compute the sparse matrix-vector product ``y = α A x`` (CSR SpMV) on GPU.
    ///
    /// Parameters
    /// ----------
    /// x : DeviceVec
    ///     Input GPU vector of length ``self.shape[1]`` with matching backend
    ///     and dtype.
    /// alpha : float, default=1.0
    ///     Scalar multiplier ``α``.
    ///
    /// Returns
    /// -------
    /// DeviceVec
    ///     Output GPU vector ``y`` of length ``self.shape[0]``.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``self`` and ``x`` have mismatched backends or dtypes.
    /// RuntimeError
    ///     If dimensions do not match or kernel execution fails.
    ///
    /// References
    /// ----------
    /// - Bell, N. & Garland, M. (2009). *Implementing sparse matrix-vector
    ///   multiplication on throughput-oriented processors*. SC '09.
    #[pyo3(signature = (x, alpha=1.0))]
    fn spmv(&self, x: &PyDeviceVec, alpha: f64) -> PyResult<PyDeviceVec> {
        let (nrows, _, _, dt) = self.shape_nnz();
        let mut y = PyDeviceVec::zeros_typed(&self.ctx, nrows, dt)?;
        match (
            &self.inner,
            &x.inner,
            &mut y.inner,
            self.ctx.handle.as_ref(),
        ) {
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

    /// Compute the sparse-dense matrix product ``C = α A B`` (CSR SpMM) on GPU.
    ///
    /// Parameters
    /// ----------
    /// b : DenseMatrix
    ///     Dense GPU matrix of shape ``(ncols, k)`` with matching backend and dtype.
    /// alpha : float, default=1.0
    ///     Scalar multiplier ``α``.
    ///
    /// Returns
    /// -------
    /// DenseMatrix
    ///     Dense GPU matrix ``C`` of shape ``(nrows, k)``.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``self`` and ``b`` have mismatched backends or dtypes.
    /// RuntimeError
    ///     If inner dimensions do not match or kernel execution fails.
    ///
    /// References
    /// ----------
    /// - Hong, C. et al. (2019). *Adaptive sparse tiling for sparse matrix
    ///   multiplication*. PPoPP '19.
    #[pyo3(signature = (b, alpha=1.0))]
    fn spmm(&self, b: &PyDenseMatrix, alpha: f64) -> PyResult<PyDenseMatrix> {
        let (nrows, _, _, dt) = self.shape_nnz();
        let (_, k) = b.dims();
        let mut c = PyDenseMatrix::zeros(&self.ctx, nrows, k, dt.as_str())?;
        match (
            &self.inner,
            &b.inner,
            &mut c.inner,
            self.ctx.handle.as_ref(),
        ) {
            #[cfg(feature = "cuda")]
            (
                CsrInner::CudaF32(a),
                DenseInner::CudaF32(bm),
                DenseInner::CudaF32(cm),
                ClientHandle::Cuda { client, .. },
            ) => csr_spmm(client, Transpose::NoTrans, alpha as f32, a, bm, 0.0, cm)
                .map_err(map_err)?,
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
            ) => csr_spmm(client, Transpose::NoTrans, alpha as f32, a, bm, 0.0, cm)
                .map_err(map_err)?,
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

    /// Compute in-place Sampled Dense-Dense Matrix Multiplication (SDDMM) on GPU.
    ///
    /// Updates the nonzero entries of ``self`` according to:
    ///
    ///     self ← α · (op(A) op(B)) ⊙ pattern(self) + β · self
    ///
    /// where ``⊙ pattern(self)`` restricts evaluation exclusively to the
    /// stored sparsity pattern of ``self``. Widely used in graph neural
    /// networks (sparse attention), matrix completion, and factorized
    /// recommender systems.
    ///
    /// Parameters
    /// ----------
    /// a : DenseMatrix
    ///     Left dense factor ``A`` (shape ``(m, k)`` if ``trans_a=False``, or
    ///     ``(k, m)`` if ``trans_a=True``).
    /// b : DenseMatrix
    ///     Right dense factor ``B`` (shape ``(k, n)`` if ``trans_b=False``, or
    ///     ``(n, k)`` if ``trans_b=True``).
    /// alpha : float, default=1.0
    ///     Scalar multiplier ``α`` for the sampled product.
    /// beta : float, default=0.0
    ///     Scalar multiplier ``β`` for the existing values of ``self``.
    /// trans_a : bool, default=False
    ///     If ``True``, use ``Aᵀ`` in place of ``A``.
    /// trans_b : bool, default=False
    ///     If ``True``, use ``Bᵀ`` in place of ``B``.
    ///
    /// Returns
    /// -------
    /// None
    ///     Modifies ``self`` in place.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``self``, ``a``, and ``b`` have mismatched backends or dtypes.
    /// RuntimeError
    ///     If matrix dimensions are incompatible or kernel execution fails.
    ///
    /// References
    /// ----------
    /// - Nisa, I. et al. (2018). *Sampled dense matrix multiplication for
    ///   high-performance machine learning*. HiPC 2018.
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
        let ta = if trans_a {
            Transpose::Trans
        } else {
            Transpose::NoTrans
        };
        let tb = if trans_b {
            Transpose::Trans
        } else {
            Transpose::NoTrans
        };
        match (
            &mut self.inner,
            &a.inner,
            &b.inner,
            self.ctx.handle.as_ref(),
        ) {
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

    /// Solve a multi-RHS sparse triangular system ``T X = α B`` (SpSM) on GPU.
    ///
    /// Performs level-set dependency analysis on the lower or upper triangular
    /// part of ``self`` and solves for all ``k`` columns of ``X`` in parallel.
    ///
    /// Parameters
    /// ----------
    /// b : DenseMatrix
    ///     Right-hand-side dense matrix ``B`` of shape ``(n, k)`` with matching
    ///     backend and dtype.
    /// lower : bool, default=True
    ///     If ``True``, treat ``self`` as lower triangular (``L``); if ``False``,
    ///     treat ``self`` as upper triangular (``U``).
    /// unit_diag : bool, default=False
    ///     If ``True``, assume an implicit unit diagonal (``diag(T) = 1``) and
    ///     ignore stored diagonal entries.
    /// alpha : float, default=1.0
    ///     Scalar multiplier ``α`` applied to ``B``.
    ///
    /// Returns
    /// -------
    /// DenseMatrix
    ///     Solution matrix ``X`` of shape ``(n, k)``.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``self`` and ``b`` have mismatched backends or dtypes.
    /// RuntimeError
    ///     If ``self`` is non-square, singular (zero diagonal when
    ///     ``unit_diag=False``), or has incompatible dimensions with ``b``.
    ///
    /// References
    /// ----------
    /// - Naumov, M. (2011). *Parallel solution of sparse triangular linear
    ///   systems in the preconditioned iterative methods on the GPU*. NVIDIA
    ///   Technical Report NVR-2011-001.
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
        match (
            &self.inner,
            &b.inner,
            &mut x.inner,
            self.ctx.handle.as_ref(),
        ) {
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

    /// Convert this CSR matrix into Sliced ELLPACK (``SELL-C-σ``) format.
    ///
    /// Parameters
    /// ----------
    /// slice_size : int, default=32
    ///     Number of rows per slice ``C`` (typically 32 to match a GPU warp).
    /// sigma : int, default=256
    ///     Sorting window length ``σ`` (number of rows sorted by row length to
    ///     minimize padding; ``1`` disables sorting, larger values reduce padding).
    ///
    /// Returns
    /// -------
    /// SellCsMatrix
    ///     Converted GPU ``SELL-C-σ`` sparse matrix.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If ``slice_size`` or ``sigma`` is invalid or conversion fails.
    ///
    /// References
    /// ----------
    /// - Kreutzer, M., Hager, G., Wellein, G., Fehske, H., & Bishop, A. R.
    ///   (2014). *A unified sparse matrix data format for efficient general
    ///   sparse matrix-vector multiplication on modern processors with wide
    ///   SIMD units*. SIAM J. Sci. Comput., 36(5), C401–C423.
    #[pyo3(signature = (slice_size=32, sigma=256))]
    fn to_sellcs(&self, slice_size: usize, sigma: usize) -> PyResult<PySellCsMatrix> {
        PySellCsMatrix::from_csr(self, slice_size, sigma)
    }

    /// Convert this CSR matrix into Blocked-ELLPACK (``BlockedEllMatrix``) format.
    ///
    /// Parameters
    /// ----------
    /// block_size : int
    ///     Square block dimension ``b`` (must divide both ``nrows`` and ``ncols``
    ///     or satisfy backend padding rules).
    ///
    /// Returns
    /// -------
    /// BlockedEllMatrix
    ///     Converted GPU Blocked-ELLPACK sparse matrix with ``b × b`` blocks.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If ``block_size`` is zero or incompatible with matrix dimensions.
    fn to_blocked_ell(&self, block_size: usize) -> PyResult<PyBlockedEllMatrix> {
        PyBlockedEllMatrix::from_csr(self, block_size)
    }

    /// Matrix dimensions as ``(nrows, ncols)``.
    ///
    /// Returns
    /// -------
    /// tuple[int, int]
    ///     ``(nrows, ncols)`` extent tuple.
    #[getter]
    fn shape(&self) -> (usize, usize) {
        let (r, c, _, _) = self.shape_nnz();
        (r, c)
    }

    /// Number of stored nonzero entries in the CSR matrix.
    ///
    /// Returns
    /// -------
    /// int
    ///     Stored nonzero count ``nnz``.
    #[getter]
    fn nnz(&self) -> usize {
        self.shape_nnz().2
    }

    /// Element scalar precision string (``"float32"`` or ``"float64"``).
    ///
    /// Returns
    /// -------
    /// str
    ///     ``"float32"`` or ``"float64"``.
    #[getter]
    fn dtype(&self) -> &'static str {
        self.shape_nnz().3.as_str()
    }

    /// Return a human-readable string representation of the CSR matrix.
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

/// GPU-resident Sliced ELLPACK (``SELL-C-σ``) sparse matrix.
///
/// ``SellCsMatrix`` partitions rows into warp-sized slices of ``C`` rows
/// (``slice_size``) and locally sorts rows within windows of ``σ`` rows
/// (``sigma``) by decreasing row length before padding each slice to its local
/// maximum row length. This yields coalesced GPU memory accesses and high
/// memory bandwidth during repeated SpMV and SpMM operations, while avoiding
/// the excessive padding of global ELLPACK on power-law or variable-degree
/// matrices.
///
/// Common Usage
/// ------------
/// Convert a ``CsrMatrix`` once via ``SellCsMatrix.from_csr`` (or
/// ``csr.to_sellcs()``) when performing many matrix-vector or matrix-matrix
/// products (e.g., explicit time stepping, power iteration, or iterative
/// solvers). Inspect ``fill_ratio`` to verify low padding overhead (values
/// close to ``1.0`` indicate minimal zero-padding).
///
/// References
/// ----------
/// - Kreutzer, M., Hager, G., Wellein, G., Fehske, H., & Bishop, A. R. (2014).
///   *A unified sparse matrix data format for efficient general sparse
///   matrix-vector multiplication on modern processors with wide SIMD units*.
///   SIAM J. Sci. Comput., 36(5), C401–C423.
#[pyclass(name = "SellCsMatrix")]
pub struct PySellCsMatrix {
    ctx: PyContext,
    inner: SellInner,
}

#[pymethods]
impl PySellCsMatrix {
    /// Convert a GPU ``CsrMatrix`` into ``SELL-C-σ`` format.
    ///
    /// Parameters
    /// ----------
    /// csr : CsrMatrix
    ///     Source GPU CSR sparse matrix.
    /// slice_size : int, default=32
    ///     Slice height ``C`` (number of rows grouped into each SIMD/warp
    ///     slice; 32 matches a CUDA warp).
    /// sigma : int, default=256
    ///     Sorting scope ``σ`` (number of consecutive rows sorted by row
    ///     length before slicing; ``1`` disables sorting, larger multiples of
    ///     ``slice_size`` reduce padding at the cost of permutation).
    ///
    /// Returns
    /// -------
    /// SellCsMatrix
    ///     GPU ``SELL-C-σ`` matrix with the same shape, values, backend, and
    ///     dtype as ``csr``.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If ``slice_size`` or ``sigma`` is invalid or format conversion fails.
    ///
    /// References
    /// ----------
    /// - Kreutzer, M. et al. (2014). *SIAM J. Sci. Comput.*, 36(5), C401–C423.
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

    /// Convert this ``SELL-C-σ`` matrix back into canonical GPU ``CsrMatrix`` format.
    ///
    /// Reverses any row permutation introduced by sorting scope ``σ`` and
    /// strips padding entries.
    ///
    /// Returns
    /// -------
    /// CsrMatrix
    ///     Equivalent GPU CSR matrix.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If format conversion fails.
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

    /// Compute the sparse matrix-vector product ``y = α A x`` (SELL-C-σ SpMV) on GPU.
    ///
    /// Parameters
    /// ----------
    /// x : DeviceVec
    ///     Input GPU vector of length ``self.shape[1]`` with matching backend
    ///     and dtype.
    /// alpha : float, default=1.0
    ///     Scalar multiplier ``α``.
    ///
    /// Returns
    /// -------
    /// DeviceVec
    ///     Output GPU vector ``y`` of length ``self.shape[0]``.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``self`` and ``x`` have mismatched backends or dtypes.
    /// RuntimeError
    ///     If dimensions do not match or kernel execution fails.
    #[pyo3(signature = (x, alpha=1.0))]
    fn spmv(&self, x: &PyDeviceVec, alpha: f64) -> PyResult<PyDeviceVec> {
        let (nrows, _, _, dt) = self.meta();
        let mut y = PyDeviceVec::zeros_typed(&self.ctx, nrows, dt)?;
        match (
            &self.inner,
            &x.inner,
            &mut y.inner,
            self.ctx.handle.as_ref(),
        ) {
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
            _ => {
                return Err(PyTypeError::new_err(
                    "backend or dtype mismatch in sellcs_spmv",
                ));
            }
        }
        Ok(y)
    }

    /// Compute the sparse-dense matrix product ``C = α A B`` (SELL-C-σ SpMM) on GPU.
    ///
    /// Parameters
    /// ----------
    /// b : DenseMatrix
    ///     Dense GPU matrix of shape ``(ncols, k)`` with matching backend and dtype.
    /// alpha : float, default=1.0
    ///     Scalar multiplier ``α``.
    ///
    /// Returns
    /// -------
    /// DenseMatrix
    ///     Dense GPU matrix ``C`` of shape ``(nrows, k)``.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``self`` and ``b`` have mismatched backends or dtypes.
    /// RuntimeError
    ///     If inner dimensions do not match or kernel execution fails.
    #[pyo3(signature = (b, alpha=1.0))]
    fn spmm(&self, b: &PyDenseMatrix, alpha: f64) -> PyResult<PyDenseMatrix> {
        let (nrows, _, _, dt) = self.meta();
        let (_, k) = b.dims();
        let mut c = PyDenseMatrix::zeros(&self.ctx, nrows, k, dt.as_str())?;
        match (
            &self.inner,
            &b.inner,
            &mut c.inner,
            self.ctx.handle.as_ref(),
        ) {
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
            _ => {
                return Err(PyTypeError::new_err(
                    "backend or dtype mismatch in sellcs_spmm",
                ));
            }
        }
        Ok(c)
    }

    /// Matrix dimensions as ``(nrows, ncols)``.
    ///
    /// Returns
    /// -------
    /// tuple[int, int]
    ///     ``(nrows, ncols)`` extent tuple.
    #[getter]
    fn shape(&self) -> (usize, usize) {
        let (r, c, _, _) = self.meta();
        (r, c)
    }

    /// Ratio of stored padded slots to true nonzero entries (``stored_slots / nnz ≥ 1.0``).
    ///
    /// Values close to ``1.0`` indicate minimal padding overhead; increasing
    /// ``sigma`` generally brings ``fill_ratio`` closer to ``1.0``.
    ///
    /// Returns
    /// -------
    /// float
    ///     Padding ratio ``≥ 1.0``.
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

    /// Element scalar precision string (``"float32"`` or ``"float64"``).
    ///
    /// Returns
    /// -------
    /// str
    ///     ``"float32"`` or ``"float64"``.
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

/// GPU-resident Blocked-ELLPACK (``CUSPARSE_FORMAT_BLOCKED_ELL``) sparse matrix.
///
/// ``BlockedEllMatrix`` stores sparse matrices composed of dense ``b × b``
/// square blocks using a fixed number of block-columns per block-row (padded
/// with sentinel block-column indices). This layout amortizes index bandwidth
/// by ``b²``, enables dense register/shared-memory blocking, and matches the
/// ``cuSPARSE`` Blocked-ELL format for high-throughput SpMV and SpMM.
///
/// Common Usage
/// ------------
/// Ideal for coupled multi-DOF finite element (FEM), finite volume (CFD),
/// structural mechanics (e.g., 3-DOF elasticity ``b = 3`` or 6-DOF shells
/// ``b = 6``), and block-sparse deep learning workloads. Construct directly
/// from a ``scipy.sparse.bsr_matrix`` via ``BlockedEllMatrix.from_scipy_bsr``
/// or from a ``CsrMatrix`` via ``BlockedEllMatrix.from_csr``.
///
/// References
/// ----------
/// - NVIDIA cuSPARSE Documentation — *Blocked-ELL Storage Format*
///   (``CUSPARSE_FORMAT_BLOCKED_ELL``).
#[pyclass(name = "BlockedEllMatrix")]
pub struct PyBlockedEllMatrix {
    ctx: PyContext,
    inner: BlockedEllInner,
}

#[pymethods]
impl PyBlockedEllMatrix {
    /// Convert a GPU ``CsrMatrix`` into Blocked-ELLPACK format with square ``block_size × block_size`` blocks.
    ///
    /// Parameters
    /// ----------
    /// csr : CsrMatrix
    ///     Source GPU CSR sparse matrix.
    /// block_size : int
    ///     Square block dimension ``b > 0``.
    ///
    /// Returns
    /// -------
    /// BlockedEllMatrix
    ///     GPU Blocked-ELLPACK matrix with the same backend and dtype as ``csr``.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If ``block_size`` is zero or incompatible with ``csr.shape``, or if
    ///     format conversion fails.
    #[staticmethod]
    fn from_csr(csr: &PyCsrMatrix, block_size: usize) -> PyResult<Self> {
        let inner = match (&csr.inner, csr.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF32(a), ClientHandle::Cuda { client, .. }) => BlockedEllInner::CudaF32(
                csr_to_blocked_ell(client, a, block_size).map_err(map_err)?,
            ),
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF64(a), ClientHandle::Cuda { client, .. }) => BlockedEllInner::CudaF64(
                csr_to_blocked_ell(client, a, block_size).map_err(map_err)?,
            ),
            #[cfg(feature = "wgpu")]
            (CsrInner::WgpuF32(a), ClientHandle::Wgpu { client, .. }) => BlockedEllInner::WgpuF32(
                csr_to_blocked_ell(client, a, block_size).map_err(map_err)?,
            ),
            #[cfg(feature = "wgpu-spirv")]
            (CsrInner::WgpuF64(a), ClientHandle::Wgpu { client, .. }) => BlockedEllInner::WgpuF64(
                csr_to_blocked_ell(client, a, block_size).map_err(map_err)?,
            ),
            _ => unreachable!(),
        };
        Ok(Self {
            ctx: csr.ctx.clone(),
            inner,
        })
    }

    /// Ingest a ``scipy.sparse.bsr_matrix`` (or any SciPy sparse matrix via ``.tobsr()``) directly.
    ///
    /// Preserves the block structure of ``mat`` without unpacking to scalar CSR.
    /// The matrix must have square blocks (``blocksize[0] == blocksize[1] > 0``).
    ///
    /// Parameters
    /// ----------
    /// ctx : Context
    ///     Target GPU execution context.
    /// mat : scipy.sparse.bsr_matrix or scipy.sparse.spmatrix
    ///     SciPy BSR matrix (or any sparse matrix implementing ``.tobsr()``)
    ///     with square blocks and ``float32`` or ``float64`` data.
    ///
    /// Returns
    /// -------
    /// BlockedEllMatrix
    ///     GPU Blocked-ELLPACK matrix matching ``mat``'s block size and dtype.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``mat.tobsr().blocksize`` is non-square or zero.
    /// TypeError
    ///     If the BSR data array is not ``float32`` or ``float64``.
    /// RuntimeError
    ///     If ``float64`` is unsupported on ``ctx`` or BSR-to-Blocked-ELL
    ///     conversion fails.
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
        Err(PyTypeError::new_err("BSR data must be float32 or float64"))
    }

    /// Convert this Blocked-ELLPACK matrix back into canonical GPU ``CsrMatrix`` format.
    ///
    /// Returns
    /// -------
    /// CsrMatrix
    ///     Equivalent scalar GPU CSR matrix.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If format conversion fails.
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

    /// Compute the sparse matrix-vector product ``y = α A x`` (Blocked-ELL SpMV) on GPU.
    ///
    /// Parameters
    /// ----------
    /// x : DeviceVec
    ///     Input GPU vector of length ``self.shape[1]`` with matching backend
    ///     and dtype.
    /// alpha : float, default=1.0
    ///     Scalar multiplier ``α``.
    ///
    /// Returns
    /// -------
    /// DeviceVec
    ///     Output GPU vector ``y`` of length ``self.shape[0]``.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``self`` and ``x`` have mismatched backends or dtypes.
    /// RuntimeError
    ///     If dimensions do not match or kernel execution fails.
    #[pyo3(signature = (x, alpha=1.0))]
    fn spmv(&self, x: &PyDeviceVec, alpha: f64) -> PyResult<PyDeviceVec> {
        let (nrows, _, _, dt) = self.meta();
        let mut y = PyDeviceVec::zeros_typed(&self.ctx, nrows, dt)?;
        match (
            &self.inner,
            &x.inner,
            &mut y.inner,
            self.ctx.handle.as_ref(),
        ) {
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
            _ => {
                return Err(PyTypeError::new_err(
                    "backend or dtype mismatch in blocked_ell_spmv",
                ));
            }
        }
        Ok(y)
    }

    /// Compute the sparse-dense matrix product ``C = α A B`` (Blocked-ELL SpMM) on GPU.
    ///
    /// Parameters
    /// ----------
    /// b : DenseMatrix
    ///     Dense GPU matrix of shape ``(ncols, k)`` with matching backend and dtype.
    /// alpha : float, default=1.0
    ///     Scalar multiplier ``α``.
    ///
    /// Returns
    /// -------
    /// DenseMatrix
    ///     Dense GPU matrix ``C`` of shape ``(nrows, k)``.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``self`` and ``b`` have mismatched backends or dtypes.
    /// RuntimeError
    ///     If inner dimensions do not match or kernel execution fails.
    #[pyo3(signature = (b, alpha=1.0))]
    fn spmm(&self, b: &PyDenseMatrix, alpha: f64) -> PyResult<PyDenseMatrix> {
        let (nrows, _, _, dt) = self.meta();
        let (_, k) = b.dims();
        let mut c = PyDenseMatrix::zeros(&self.ctx, nrows, k, dt.as_str())?;
        match (
            &self.inner,
            &b.inner,
            &mut c.inner,
            self.ctx.handle.as_ref(),
        ) {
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
            _ => {
                return Err(PyTypeError::new_err(
                    "backend or dtype mismatch in blocked_ell_spmm",
                ));
            }
        }
        Ok(c)
    }

    /// Scalar matrix dimensions as ``(nrows, ncols)``.
    ///
    /// Returns
    /// -------
    /// tuple[int, int]
    ///     ``(nrows, ncols)`` scalar extent tuple.
    #[getter]
    fn shape(&self) -> (usize, usize) {
        let (r, c, _, _) = self.meta();
        (r, c)
    }

    /// Square dense block dimension ``b`` (each stored block is ``b × b``).
    ///
    /// Returns
    /// -------
    /// int
    ///     Block size ``b``.
    #[getter]
    fn block_size(&self) -> usize {
        self.meta().2
    }

    /// Element scalar precision string (``"float32"`` or ``"float64"``).
    ///
    /// Returns
    /// -------
    /// str
    ///     ``"float32"`` or ``"float64"``.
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

        /// GPU sparse direct solver supporting analyze-once, refactorize-many workflows.
        ///
        /// Direct sparse solvers compute an exact matrix factorization on GPU after
        /// fill-reducing symbolic analysis (elimination tree, supernodal/multifrontal
        /// amalgamation). Once constructed via ``factorize(A, ordering=...)``, the
        /// symbolic analysis can be reused across any number of numerical updates with
        /// identical sparsity pattern via ``refactorize(A_new)`` — ideal for Newton
        /// iterations, interior-point KKT systems, implicit time integration, and
        /// parameter sweeps — and solved for arbitrarily many right-hand sides via
        /// ``solve(b)``.
        ///
        /// Matrix Class Requirements (Direct Solver Family)
        /// ------------------------------------------------
        /// - ``SparseCholesky``: Symmetric Positive Definite (SPD) square ``A``.
        ///   Computes ``P A Pᵀ = L Lᵀ`` via multifrontal/supernodal Cholesky.
        ///   Supports optional Tensor Core low-precision frontal Schur updates via
        ///   ``set_low_precision``.
        /// - ``SparseLdlt``: Symmetric Indefinite (e.g., saddle-point / KKT) square
        ///   ``A``. Computes ``P A Pᵀ = L D Lᵀ`` with Bunch–Kaufman 1×1 and 2×2
        ///   block-diagonal pivoting in ``D``.
        /// - ``SparseLu``: General nonsymmetric nonsingular square ``A``. Computes
        ///   ``P A Q = L U`` with partial pivoting and fill-reducing column/symmetric
        ///   ordering. Supports optional Tensor Core low-precision frontal updates via
        ///   ``set_low_precision``.
        /// - ``SparseQr``: General rectangular (``m ≥ n``, full column rank) or square
        ///   ``A``. Computes ``A P = Q R`` via multifrontal Householder QR and solves
        ///   linear least-squares problems ``min_x ‖A x - b‖₂`` in ``solve(b)``.
        ///
        /// References
        /// ----------
        /// - Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*. SIAM.
        /// - Liu, J. W. H. (1992). *The multifrontal method for sparse matrix
        ///   solution: theory and practice*. SIAM Review, 34(1), 82–109.
        /// - Duff, I. S. & Reid, J. K. (1983). *The multifrontal solution of
        ///   indefinite sparse symmetric linear equations*. ACM Trans. Math. Softw.,
        ///   9(3), 302–325.
        /// - Davis, T. A. (2011). *Algorithm 915, SuiteSparseQR: Multifrontal
        ///   multithreaded rank-revealing sparse QR factorization*. ACM Trans. Math.
        ///   Softw., 38(1).
        /// - Golub, G. H. & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.).
        ///   Johns Hopkins University Press.
        #[pyclass(name = $py_str)]
        pub struct $py_name {
            ctx: PyContext,
            n_out: usize,
            dtype: Dtype,
            pub(crate) inner: $enum_name,
        }

        #[pymethods]
        impl $py_name {
            /// Perform fill-reducing symbolic analysis and numerical factorization of a GPU ``CsrMatrix``.
            ///
            /// Parameters
            /// ----------
            /// a : CsrMatrix
            ///     GPU sparse coefficient matrix satisfying the solver's structural
            ///     and definiteness requirements (SPD for ``SparseCholesky``,
            ///     symmetric indefinite for ``SparseLdlt``, square nonsingular for
            ///     ``SparseLu``, or ``m ≥ n`` full-column-rank for ``SparseQr``).
            /// ordering : str, default="amd"
            ///     Fill-reducing permutation algorithm (case-insensitive):
            ///     - ``"amd"``: Approximate Minimum Degree (recommended default for
            ///       symmetric/general sparse matrices).
            ///     - ``"colamd"``: Column Approximate Minimum Degree (well-suited
            ///       for nonsymmetric ``SparseLu`` and rectangular ``SparseQr``).
            ///     - ``"nd"`` / ``"nested_dissection"`` / ``"nesteddissection"``:
            ///       Nested Dissection (recommended for large 2D/3D PDE meshes).
            ///     - ``"natural"`` / ``"none"``: Identity permutation (no reordering).
            ///
            /// Returns
            /// -------
            /// SparseCholesky or SparseLdlt or SparseLu or SparseQr
            ///     Factorized direct solver handle ready for ``solve`` and
            ///     ``refactorize``.
            ///
            /// Raises
            /// ------
            /// ValueError
            ///     If ``ordering`` is not one of ``"amd"``, ``"colamd"``, ``"nd"``,
            ///     or ``"natural"`` (and accepted aliases).
            /// RuntimeError
            ///     If matrix dimensions are invalid, the matrix is numerically
            ///     singular (or not SPD for ``SparseCholesky``), or GPU factorization
            ///     fails.
            ///
            /// References
            /// ----------
            /// - Amestoy, P. R., Davis, T. A., & Duff, I. S. (1996). *An approximate
            ///   minimum degree ordering algorithm*. SIAM J. Matrix Anal. Appl.,
            ///   17(4), 886–905.
            /// - Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*. SIAM.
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

            /// Numerically refactorize with updated matrix values sharing the exact same sparsity pattern.
            ///
            /// Reuses the fill-reducing ordering, elimination tree, and symbolic
            /// factor structure computed during ``factorize``, avoiding repeated
            /// symbolic analysis overhead in nonlinear or time-stepping loops.
            ///
            /// Parameters
            /// ----------
            /// a : CsrMatrix
            ///     Updated GPU CSR matrix with the same shape, sparsity pattern,
            ///     backend, and dtype as the matrix originally passed to
            ///     ``factorize``.
            ///
            /// Returns
            /// -------
            /// None
            ///     Updates the stored numerical factors in place.
            ///
            /// Raises
            /// ------
            /// TypeError
            ///     If ``a`` has a different backend or dtype than ``self``.
            /// RuntimeError
            ///     If the sparsity pattern/dimensions changed, the updated matrix
            ///     is singular (or not SPD for ``SparseCholesky``), or numerical
            ///     factorization fails.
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

            /// Solve ``A x = b`` (or least-squares ``min_x ‖A x - b‖₂`` for ``SparseQr``) on GPU.
            ///
            /// Applies the precomputed permutation and forward/backward triangular
            /// (or Householder ``Qᵀ`` + triangular ``R``) solves using the stored
            /// numerical factorization.
            ///
            /// Parameters
            /// ----------
            /// b : DeviceVec
            ///     Right-hand-side GPU vector of length ``nrows`` with matching
            ///     backend and dtype.
            ///
            /// Returns
            /// -------
            /// DeviceVec
            ///     Solution vector ``x`` of length ``ncols`` on GPU.
            ///
            /// Raises
            /// ------
            /// TypeError
            ///     If ``b`` has a different backend or dtype than ``self``.
            /// RuntimeError
            ///     If ``len(b) != nrows`` or the triangular solve fails.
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
                /// Configure optional Tensor Core low-precision arithmetic for frontal Schur updates.
                ///
                /// Available on ``SparseCholesky`` and ``SparseLu``. Enables
                /// hardware Tensor Core (``f16``, ``bf16``, or ``tf32``) GEMM/SYRK
                /// updates on large frontal matrices during subsequent
                /// ``refactorize`` calls on ``float32`` factorizations, typically
                /// paired with iterative refinement
                /// (``mixed_precision_sparse_*_lowp_solve``) to recover full
                /// working accuracy.
                ///
                /// Parameters
                /// ----------
                /// precision : str or None, default=None
                ///     Low-precision Tensor Core mode (case-insensitive):
                ///     - ``"f16"`` / ``"fp16"`` / ``"float16"`` / ``"half"``: IEEE FP16.
                ///     - ``"bf16"`` / ``"bfloat16"``: Brain Floating Point 16.
                ///     - ``"tf32"`` / ``"tensorfloat32"``: NVIDIA TensorFloat-32.
                ///     - ``None``: Disable low-precision updates and use full
                ///       working precision.
                ///
                /// Returns
                /// -------
                /// None
                ///
                /// Raises
                /// ------
                /// ValueError
                ///     If ``precision`` is not ``None`` or one of the supported
                ///     low-precision strings.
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

/// GPU preconditioner approximating ``M⁻¹ ≈ A⁻¹`` for Krylov solvers and eigensolvers.
///
/// ``Preconditioner`` wraps a GPU-resident preconditioning operator created
/// through one of its static factory constructors and can be passed directly to
/// ``pcg``, ``gmres``, ``bicgstab``, ``minres``, and ``lobpcg``, or applied
/// manually via ``M.apply(r)``.
///
/// Choosing a Preconditioner & Solver Pairing
/// ------------------------------------------
/// - ``Preconditioner.amg(A)`` (Smoothed-Aggregation Algebraic Multigrid):
///   Optimal O(n) scalability for elliptic PDEs (Poisson, elasticity, diffusion).
///   Pairs with ``pcg`` (SPD) or ``gmres``/``bicgstab`` (general).
/// - ``Preconditioner.schwarz(A, ...)`` (1- or 2-Level Overlapping Schwarz DDM):
///   Strong domain-decomposition preconditioner with optional coarse spaces
///   (Nicolaides, GenEO/spectral, Schur-interface). Use ``variant="additive"``
///   with ``pcg`` (symmetric) or ``variant="restricted"`` (RAS) with ``gmres`` /
///   ``bicgstab`` (nonsymmetric, faster convergence).
/// - ``Preconditioner.ic0(A)`` (Zero-fill Incomplete Cholesky):
///   Symmetric positive definite preconditioner; pairs with ``pcg`` and
///   ``minres``/``lobpcg``.
/// - ``Preconditioner.ilu0(A)`` (Zero-fill Incomplete LU):
///   General-purpose nonsymmetric preconditioner; pairs with ``gmres`` and
///   ``bicgstab``.
/// - ``Preconditioner.jacobi(A)`` (Diagonal scaling ``M = diag(A)``):
///   O(n) setup and application; useful for diagonally dominant systems or as a
///   baseline with ``pcg``, ``minres``, ``gmres``, ``bicgstab``, or ``lobpcg``.
/// - ``Preconditioner.nystrom(A, mu=..., rank=...)`` (Randomized Nyström):
///   Spectrally adaptive SPD preconditioner for regularized kernel / ridge /
///   SPSD systems ``(A + μ I) x = b`` with rapid eigenvalue decay; pairs with
///   ``pcg``.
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
    /// Build a GPU Algebraic Multigrid (``AmgPreconditioner``) V-cycle preconditioner.
    ///
    /// Constructs a smoothed-aggregation AMG hierarchy directly from the CSR
    /// graph using default strength-of-connection, Galerkin coarse operators
    /// ``A_c = Pᵀ A P``, and GPU smoothers. Ideal for elliptic PDE discretizations
    /// paired with ``pcg`` (for SPD ``A``) or ``gmres`` / ``bicgstab``.
    ///
    /// Parameters
    /// ----------
    /// a : CsrMatrix
    ///     Square GPU CSR matrix ``A``.
    ///
    /// Returns
    /// -------
    /// Preconditioner
    ///     AMG preconditioner with ``kind == "amg"``.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If ``a`` is non-square or hierarchy construction fails.
    ///
    /// References
    /// ----------
    /// - Vaněk, P., Mandel, J., & Brezina, M. (1996). *Algebraic multigrid by
    ///   smoothed aggregation for second and fourth order elliptic problems*.
    ///   Computing, 56(3), 179–196.
    /// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
    ///   SIAM.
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

    /// Build a 1-level or 2-level Overlapping Schwarz Domain Decomposition preconditioner.
    ///
    /// Partitions the adjacency graph of ``A`` into ``num_subdomains`` subdomains,
    /// extends each by ``overlap`` graph hops, solves local subdomain problems
    /// (in batched GPU mode when enabled), and optionally adds a global coarse
    /// correction for mesh-independent convergence.
    ///
    /// Note that Restricted Additive Schwarz (``variant="restricted"`` / ``"ras"``)
    /// is nonsymmetric and should be paired with ``gmres`` or ``bicgstab``; use
    /// ``variant="additive"`` (``"as"``) with symmetric local/coarse solvers when
    /// pairing with ``pcg``.
    ///
    /// Parameters
    /// ----------
    /// a : CsrMatrix
    ///     Square GPU CSR matrix ``A``.
    /// num_subdomains : int, default=0
    ///     Number of graph subdomains. ``0`` selects an automatic count based on
    ///     matrix size.
    /// overlap : int, default=1
    ///     Algebraic graph overlap distance ``δ ≥ 0`` (number of adjacency hops
    ///     added around each non-overlapping subdomain).
    /// variant : str, default="restricted"
    ///     Schwarz prolongation/restriction variant (case-insensitive):
    ///     - ``"restricted"`` / ``"ras"``: Restricted Additive Schwarz (RAS;
    ///       typically fewest iterations with ``gmres`` / ``bicgstab``).
    ///     - ``"additive"`` / ``"as"``: Classical Additive Schwarz (symmetric for
    ///       SPD ``A``; compatible with ``pcg``).
    ///     - ``"scaled_additive"`` / ``"scaled"`` / ``"scaledadditive"``:
    ///       Partition-of-unity scaled Additive Schwarz.
    /// local_solver : str, default="auto"
    ///     Subdomain factorization method (case-insensitive): ``"auto"``,
    ///     ``"cholesky"`` / ``"chol"``, or ``"lu"``.
    /// coarse_space : str, default="nicolaides"
    ///     Second-level coarse space (case-insensitive):
    ///     - ``"none"``: 1-level Schwarz only (no coarse correction).
    ///     - ``"nicolaides"``: Piecewise-constant Nicolaides coarse space (1 DOF
    ///       per subdomain).
    ///     - ``"spectral"`` / ``"geneo"``: GenEO spectral coarse space capturing
    ///       low-energy subdomain modes (robust for high-contrast coefficients).
    ///     - ``"schur_interface"`` / ``"schur"`` / ``"schurinterface"``:
    ///       Interface Schur-complement coarse space.
    /// coarse_modes : int, default=2
    ///     Number of coarse modes extracted per subdomain (used by spectral /
    ///     GenEO coarse spaces).
    /// multiplicative_coarse : bool, default=False
    ///     If ``True``, applies the coarse correction multiplicatively (hybrid
    ///     Schwarz); if ``False``, adds it additively.
    /// use_gpu_batched : bool, default=True
    ///     If ``True``, executes local subdomain solves using GPU batched kernels.
    ///
    /// Returns
    /// -------
    /// Preconditioner
    ///     Overlapping Schwarz preconditioner with ``kind == "schwarz"``.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``variant``, ``local_solver``, or ``coarse_space`` is unrecognized.
    /// RuntimeError
    ///     If ``a`` is non-square or subdomain/coarse setup fails.
    ///
    /// References
    /// ----------
    /// - Cai, X.-C. & Sarkis, M. (1999). *A restricted additive Schwarz
    ///   preconditioner for general sparse linear systems*. SIAM J. Sci. Comput.,
    ///   21(2), 792–797.
    /// - Toselli, A. & Widlund, O. (2005). *Domain Decomposition Methods —
    ///   Algorithms and Theory*. Springer.
    /// - Spillane, N. et al. (2014). *Abstract robust coarse spaces for systems
    ///   of PDEs via generalized eigenproblems in the overlaps (GenEO)*. Numer.
    ///   Math., 126(4), 741–770.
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

    /// Build a GPU zero-fill Incomplete LU (``ILU(0)``) preconditioner.
    ///
    /// Computes an approximate factorization ``M = L U ≈ A`` retaining the exact
    /// sparsity pattern of ``A`` (no fill-in). Intended for general nonsymmetric
    /// systems solved with ``gmres`` or ``bicgstab``.
    ///
    /// Parameters
    /// ----------
    /// a : CsrMatrix
    ///     Square GPU CSR matrix ``A`` with nonzero diagonal entries.
    ///
    /// Returns
    /// -------
    /// Preconditioner
    ///     ILU(0) preconditioner with ``kind == "ilu0"``.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If ``a`` is non-square, encounters a zero pivot, or setup fails.
    ///
    /// References
    /// ----------
    /// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.),
    ///   Chapter 10. SIAM.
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

    /// Build a GPU zero-fill Incomplete Cholesky (``IC(0)``) preconditioner for SPD matrices.
    ///
    /// Computes an approximate symmetric factorization ``M = L Lᵀ ≈ A`` preserving
    /// the lower-triangular sparsity pattern of ``A``. Ideal for Symmetric Positive
    /// Definite systems paired with ``pcg``, ``minres``, or ``lobpcg``.
    ///
    /// Parameters
    /// ----------
    /// a : CsrMatrix
    ///     Square Symmetric Positive Definite GPU CSR matrix ``A``.
    ///
    /// Returns
    /// -------
    /// Preconditioner
    ///     IC(0) preconditioner with ``kind == "ic0"``.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If ``a`` is non-square, encounters a non-positive pivot during
    ///     factorization, or setup fails.
    ///
    /// References
    /// ----------
    /// - Meijerink, J. A. & van der Vorst, H. A. (1977). *An iterative solution
    ///   method for linear systems of which the coefficient matrix is a symmetric
    ///   M-matrix*. Math. Comp., 31(137), 148–162.
    /// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.),
    ///   Section 10.3. SIAM.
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

    /// Build a GPU diagonal Jacobi preconditioner ``M = diag(A)``.
    ///
    /// Applies element-wise scaling ``z_i = r_i / A_{ii}`` in O(n) work and
    /// memory. Symmetric when ``A`` has positive diagonal entries; compatible
    /// with ``pcg``, ``minres``, ``gmres``, ``bicgstab``, and ``lobpcg``.
    ///
    /// Parameters
    /// ----------
    /// a : CsrMatrix
    ///     Square GPU CSR matrix ``A``.
    ///
    /// Returns
    /// -------
    /// Preconditioner
    ///     Jacobi preconditioner with ``kind == "jacobi"``.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If ``a`` is non-square or diagonal extraction fails.
    ///
    /// References
    /// ----------
    /// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.),
    ///   Section 4.1. SIAM.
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

    /// Build a GPU Frangella–Tropp–Udell Randomized Nyström preconditioner for ``(A + μ I)``.
    ///
    /// Forms a low-rank Nyström approximation ``A_nys = U Λ Uᵀ ≈ A`` of an SPSD
    /// matrix ``A`` via randomized sketching and builds the Sherman–Morrison–Woodbury
    /// inverse preconditioner:
    ///
    ///     M⁻¹ = (λ_min + μ) U (Λ + μ I)⁻¹ Uᵀ + (I - U Uᵀ)
    ///
    /// Designed to pair with ``pcg`` (or directly via ``nystrom_pcg``) for kernel
    /// ridge regression, Gaussian processes, and regularized inverse problems with
    /// decaying spectra.
    ///
    /// Parameters
    /// ----------
    /// a : CsrMatrix or DenseMatrix
    ///     Symmetric Positive Semi-Definite (SPSD) GPU matrix ``A``. (For
    ///     matrix-free Python callables, call
    ///     ``nystrom_approx(...).to_preconditioner(mu)``.)
    /// mu : float, default=0.0
    ///     Regularization shift ``μ ≥ 0`` in ``(A + μ I) x = b``.
    /// rank : int, default=16
    ///     Target Nyström sketch rank ``ℓ``.
    /// oversampling : int, default=0
    ///     Additional oversampling columns ``p ≥ 0`` beyond ``rank``.
    /// shift : float or None, default=None
    ///     Optional numerical stabilization shift applied before Cholesky of
    ///     the sketch Gram matrix (``None`` chooses an automatic machine-epsilon
    ///     shift).
    /// power_iters : int, default=0
    ///     Number of subspace power iterations ``q ≥ 0`` to sharpen slowly
    ///     decaying spectra.
    /// sketch : str, default="gaussian"
    ///     Test-matrix distribution (case-insensitive): ``"gaussian"`` /
    ///     ``"gauss"`` or ``"srht"`` / ``"hadamard"`` (Subsampled Randomized
    ///     Hadamard Transform).
    /// seed : int or None, default=None
    ///     Optional 64-bit RNG seed for reproducible sketches.
    ///
    /// Returns
    /// -------
    /// Preconditioner
    ///     Nyström preconditioner with ``kind == "nystrom"``.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``a`` is neither a ``CsrMatrix`` nor a ``DenseMatrix``.
    /// ValueError
    ///     If ``sketch`` is not ``"gaussian"`` or ``"srht"`` (or accepted aliases).
    /// RuntimeError
    ///     If ``a`` is non-square, ``mu``/``rank`` is invalid, or sketching fails.
    ///
    /// References
    /// ----------
    /// - Frangella, Z., Tropp, J. A., & Udell, M. (2023). *Randomized Nyström
    ///   preconditioning*. SIAM J. Matrix Anal. Appl., 44(2), 718–752.
    /// - Tropp, J. A., Yurtsever, A., Udell, M., & Cevher, V. (2017). *Fixed-rank
    ///   approximation of a positive-semidefinite matrix from streaming data*.
    ///   NeurIPS 2017.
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

    /// Apply the preconditioner ``z = M⁻¹ r`` to a GPU vector.
    ///
    /// Parameters
    /// ----------
    /// r : DeviceVec
    ///     Input residual vector of length ``n`` with matching backend and dtype.
    ///
    /// Returns
    /// -------
    /// DeviceVec
    ///     Preconditioned vector ``z = M⁻¹ r`` of length ``n`` on GPU.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``self`` and ``r`` have mismatched backends or dtypes.
    /// RuntimeError
    ///     If ``len(r) != n`` or preconditioner application fails.
    fn apply(&self, r: &PyDeviceVec) -> PyResult<PyDeviceVec> {
        let mut z = PyDeviceVec::zeros_typed(&self.ctx, self.n, self.dtype)?;
        match (
            &self.inner,
            &r.inner,
            &mut z.inner,
            self.ctx.handle.as_ref(),
        ) {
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
            _ => {
                return Err(PyTypeError::new_err(
                    "backend or dtype mismatch in Preconditioner.apply",
                ));
            }
        }
        Ok(z)
    }

    /// Preconditioner algorithm identifier.
    ///
    /// Returns
    /// -------
    /// str
    ///     One of ``"amg"``, ``"schwarz"``, ``"ilu0"``, ``"ic0"``, ``"jacobi"``,
    ///     or ``"nystrom"``.
    #[getter]
    fn kind(&self) -> &'static str {
        self.kind
    }

    /// Return a human-readable string representation of the preconditioner.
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

/// Convergence summary returned by iterative Krylov linear solvers.
///
/// Returned as the second element of the ``(x, report)`` tuple produced by
/// ``pcg``, ``gmres``, ``bicgstab``, and ``minres``.
///
/// Attributes
/// ----------
/// converged : bool
///     ``True`` if the stopping criterion ``‖r‖₂ ≤ rtol · ‖b‖₂`` was satisfied
///     within ``max_iters`` iterations, ``False`` otherwise.
/// iterations : int
///     Number of Krylov iterations performed before termination.
/// residual_norm : float
///     Final residual 2-norm ``‖b - A x‖₂`` (reported in ``float64``).
/// initial_residual_norm : float
///     Initial residual 2-norm ``‖b - A x₀‖₂`` (equal to ``‖b‖₂`` when starting
///     from the zero initial guess ``x₀ = 0``).
#[pyclass(name = "SolveReport")]
#[derive(Clone)]
pub struct PySolveReport {
    /// Whether the iterative solver satisfied the convergence tolerance.
    #[pyo3(get)]
    pub converged: bool,
    /// Total number of Krylov iterations executed.
    #[pyo3(get)]
    pub iterations: usize,
    /// Final Euclidean residual norm ``‖b - A x‖₂``.
    #[pyo3(get)]
    pub residual_norm: f64,
    /// Initial Euclidean residual norm ``‖b - A x₀‖₂``.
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
    /// Return a human-readable summary of convergence status, iteration count,
    /// and final residual norm.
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
                    PrecondInner::CudaF32(bx) => {
                        Some(bx.as_ref() as &dyn Preconditioner<CudaRuntime, f32>)
                    }
                    _ => {
                        return Err(PyTypeError::new_err(
                            "preconditioner backend/dtype mismatch",
                        ));
                    }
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
                    PrecondInner::CudaF64(bx) => {
                        Some(bx.as_ref() as &dyn Preconditioner<CudaRuntime, f64>)
                    }
                    _ => {
                        return Err(PyTypeError::new_err(
                            "preconditioner backend/dtype mismatch",
                        ));
                    }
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
                    PrecondInner::WgpuF32(bx) => {
                        Some(bx.as_ref() as &dyn Preconditioner<WgpuRuntime, f32>)
                    }
                    _ => {
                        return Err(PyTypeError::new_err(
                            "preconditioner backend/dtype mismatch",
                        ));
                    }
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
                    PrecondInner::WgpuF64(bx) => {
                        Some(bx.as_ref() as &dyn Preconditioner<WgpuRuntime, f64>)
                    }
                    _ => {
                        return Err(PyTypeError::new_err(
                            "preconditioner backend/dtype mismatch",
                        ));
                    }
                },
                None => None,
            };
            run_krylov_typed(client, am, p, bv, xv, kind, rtol, max_iters)?
        }
        _ => {
            return Err(PyTypeError::new_err(
                "backend or dtype mismatch between A and b",
            ));
        }
    };
    Ok((x, report.into()))
}

/// Solve a symmetric positive definite (SPD) linear system ``A x = b`` on GPU
/// using Preconditioned Conjugate Gradient (PCG).
///
/// Starting from the zero initial guess ``x₀ = 0``, iterates until the relative
/// residual satisfies ``‖b - A x‖₂ ≤ rtol · ‖b‖₂`` (with ``atol = 0``) or
/// ``max_iters`` is reached. Requires ``A`` to be symmetric positive definite
/// and ``precond`` (when supplied) to be an SPD approximation ``M ≈ A`` (e.g.,
/// ``Preconditioner.amg``, ``Preconditioner.ic0``, ``Preconditioner.jacobi``,
/// ``Preconditioner.schwarz``, or ``Preconditioner.nystrom``).
///
/// Parameters
/// ----------
/// a : CsrMatrix
///     Square ``(n, n)`` symmetric positive definite GPU CSR matrix ``A``.
/// b : DeviceVec
///     Right-hand side vector ``b`` of length ``n`` on the same backend and
///     dtype as ``a``.
/// precond : Preconditioner, optional
///     Optional SPD preconditioner ``M⁻¹`` matching ``a``'s backend and dtype.
///     If ``None``, the identity preconditioner is used.
/// rtol : float, optional
///     Relative residual tolerance ``‖r‖₂ / ‖b‖₂``. Default is ``1e-8``.
/// max_iters : int, optional
///     Maximum number of PCG iterations. Default is ``500``.
///
/// Returns
/// -------
/// tuple[DeviceVec, SolveReport]
///     ``(x, report)`` where ``x`` is the approximate solution vector on the
///     GPU and ``report`` summarizes convergence status, iteration count, and
///     residual norms.
///
/// Raises
/// ------
/// TypeError
///     If ``a``, ``b``, and ``precond`` do not share the same backend and
///     floating-point dtype.
/// RuntimeError
///     If matrix/vector dimensions are incompatible or the solver encounters
///     a numerical breakdown (e.g., non-SPD operator or preconditioner).
///
/// References
/// ----------
/// - Hestenes, M. R., & Stiefel, E. (1952). *Methods of conjugate gradients for
///   solving linear systems*. Journal of Research of the National Bureau of
///   Standards, 49(6), 409–436.
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
///   SIAM.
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

/// Solve a general nonsymmetric linear system ``A x = b`` on GPU using
/// restarted Generalized Minimal Residual (GMRES(``m``)).
///
/// Builds an Arnoldi orthonormal basis of dimension up to ``restart`` per
/// cycle and minimizes ``‖b - A x‖₂`` over the Krylov subspace starting from
/// ``x₀ = 0`` until ``‖b - A x‖₂ ≤ rtol · ‖b‖₂`` or ``max_iters`` total
/// iterations are reached. Pairs naturally with ``Preconditioner.ilu0``,
/// ``Preconditioner.schwarz``, ``Preconditioner.amg``, or
/// ``Preconditioner.jacobi``.
///
/// Parameters
/// ----------
/// a : CsrMatrix
///     Square ``(n, n)`` GPU CSR matrix ``A`` (may be nonsymmetric and
///     indefinite).
/// b : DeviceVec
///     Right-hand side vector ``b`` of length ``n`` on the same backend and
///     dtype as ``a``.
/// precond : Preconditioner, optional
///     Optional preconditioner ``M⁻¹`` matching ``a``'s backend and dtype.
///     If ``None``, the identity preconditioner is used.
/// restart : int, optional
///     Krylov subspace dimension ``m`` between GMRES restarts. Larger values
///     improve convergence robustness at the cost of ``O(m · n)`` device memory
///     and ``O(m² · n)`` orthogonalization work per cycle. Default is ``30``.
/// rtol : float, optional
///     Relative residual tolerance ``‖r‖₂ / ‖b‖₂``. Default is ``1e-8``.
/// max_iters : int, optional
///     Maximum total number of inner GMRES iterations across all restart
///     cycles. Default is ``500``.
///
/// Returns
/// -------
/// tuple[DeviceVec, SolveReport]
///     ``(x, report)`` where ``x`` is the approximate solution vector on the
///     GPU and ``report`` summarizes convergence status, iteration count, and
///     residual norms.
///
/// Raises
/// ------
/// TypeError
///     If ``a``, ``b``, and ``precond`` do not share the same backend and
///     floating-point dtype.
/// RuntimeError
///     If matrix/vector dimensions are incompatible, ``restart == 0``, or the
///     solver fails.
///
/// References
/// ----------
/// - Saad, Y., & Schultz, M. H. (1986). *GMRES: A generalized minimal residual
///   algorithm for solving nonsymmetric linear systems*. SIAM Journal on
///   Scientific and Statistical Computing, 7(3), 856–869.
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
///   SIAM.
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
    dispatch_krylov(
        a,
        b,
        precond,
        KrylovKind::Gmres { restart },
        rtol,
        max_iters,
    )
}

/// Solve a general nonsymmetric linear system ``A x = b`` on GPU using
/// Preconditioned Bi-Conjugate Gradient Stabilized (BiCGSTAB).
///
/// Uses short-term recurrences with ``O(n)`` workspace (no Arnoldi basis
/// storage, unlike ``gmres``) and performs two SpMV operations and two
/// preconditioner applications per iteration. Starts from ``x₀ = 0`` and stops
/// when ``‖b - A x‖₂ ≤ rtol · ‖b‖₂`` or ``max_iters`` is reached. Pairs well
/// with ``Preconditioner.ilu0``, ``Preconditioner.schwarz``, or
/// ``Preconditioner.jacobi`` when memory is tight; prefer ``gmres`` if
/// BiCGSTAB exhibits irregular residual oscillations or breakdown.
///
/// Parameters
/// ----------
/// a : CsrMatrix
///     Square ``(n, n)`` GPU CSR matrix ``A`` (may be nonsymmetric and
///     indefinite).
/// b : DeviceVec
///     Right-hand side vector ``b`` of length ``n`` on the same backend and
///     dtype as ``a``.
/// precond : Preconditioner, optional
///     Optional preconditioner ``M⁻¹`` matching ``a``'s backend and dtype.
///     If ``None``, the identity preconditioner is used.
/// rtol : float, optional
///     Relative residual tolerance ``‖r‖₂ / ‖b‖₂``. Default is ``1e-8``.
/// max_iters : int, optional
///     Maximum number of BiCGSTAB iterations. Default is ``500``.
///
/// Returns
/// -------
/// tuple[DeviceVec, SolveReport]
///     ``(x, report)`` where ``x`` is the approximate solution vector on the
///     GPU and ``report`` summarizes convergence status, iteration count, and
///     residual norms.
///
/// Raises
/// ------
/// TypeError
///     If ``a``, ``b``, and ``precond`` do not share the same backend and
///     floating-point dtype.
/// RuntimeError
///     If matrix/vector dimensions are incompatible or the method encounters
///     a breakdown.
///
/// References
/// ----------
/// - van der Vorst, H. A. (1992). *Bi-CGSTAB: A fast and smoothly converging
///   variant of Bi-CG for the solution of nonsymmetric linear systems*. SIAM
///   Journal on Scientific and Statistical Computing, 13(2), 631–644.
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
///   SIAM.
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

/// Solve a symmetric (possibly indefinite) linear system ``A x = b`` on GPU
/// using Preconditioned Minimal Residual (MINRES).
///
/// Uses the symmetric Lanczos three-term recurrence with ``O(n)`` memory to
/// minimize the preconditioned residual norm monotonically at every step.
/// Ideal for symmetric indefinite saddle-point, Helmholtz, or KKT systems
/// where ``pcg`` cannot be used. When a preconditioner is supplied, it must be
/// symmetric positive definite (SPD) so that the ``M⁻¹``-inner product remains
/// valid.
///
/// Parameters
/// ----------
/// a : CsrMatrix
///     Square ``(n, n)`` symmetric GPU CSR matrix ``A`` (may be indefinite).
/// b : DeviceVec
///     Right-hand side vector ``b`` of length ``n`` on the same backend and
///     dtype as ``a``.
/// precond : Preconditioner, optional
///     Optional SPD preconditioner ``M⁻¹`` matching ``a``'s backend and dtype.
///     If ``None``, the identity preconditioner is used.
/// rtol : float, optional
///     Relative residual tolerance ``‖r‖₂ / ‖b‖₂``. Default is ``1e-8``.
/// max_iters : int, optional
///     Maximum number of MINRES iterations. Default is ``500``.
///
/// Returns
/// -------
/// tuple[DeviceVec, SolveReport]
///     ``(x, report)`` where ``x`` is the approximate solution vector on the
///     GPU and ``report`` summarizes convergence status, iteration count, and
///     residual norms.
///
/// Raises
/// ------
/// TypeError
///     If ``a``, ``b``, and ``precond`` do not share the same backend and
///     floating-point dtype.
/// RuntimeError
///     If matrix/vector dimensions are incompatible or the solver fails.
///
/// References
/// ----------
/// - Paige, C. C., & Saunders, M. A. (1975). *Solution of sparse indefinite
///   systems of linear equations*. SIAM Journal on Numerical Analysis, 12(4),
///   617–629.
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
///   SIAM.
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

/// Compute ``k`` extreme eigenpairs ``A v = λ v`` of a symmetric GPU
/// ``CsrMatrix`` via Locally Optimal Block Preconditioned Conjugate Gradient
/// (LOBPCG).
///
/// Simultaneously iterates on a block of ``k`` trial vectors using
/// Rayleigh-Ritz projection over the subspace ``span{X, W, P}`` (current
/// iterates, preconditioned residuals, and previous search directions).
/// Supplying a strong SPD preconditioner (such as ``Preconditioner.amg`` or
/// ``Preconditioner.ic0``) dramatically accelerates convergence for interior
/// or smallest-algebraic eigenvalues of PDE and graph-Laplacian operators.
///
/// Parameters
/// ----------
/// a : CsrMatrix
///     Square ``(n, n)`` symmetric GPU CSR matrix ``A``.
/// k : int, optional
///     Number of extreme eigenpairs to compute. Default is ``4``.
/// largest : bool, optional
///     If ``False`` (default), compute the ``k`` algebraically smallest
///     eigenvalues (``EigenTarget.SmallestAlgebraic``). If ``True``, compute
///     the ``k`` algebraically largest eigenvalues
///     (``EigenTarget.LargestAlgebraic``).
/// precond : Preconditioner, optional
///     Optional SPD preconditioner ``M⁻¹`` matching ``a``'s backend and dtype.
///     If ``None``, the identity preconditioner is used.
/// tol : float, optional
///     Residual convergence tolerance on each eigenpair ``‖A vᵢ - λᵢ vᵢ‖₂``.
///     Default is ``1e-6``.
/// max_iter : int, optional
///     Maximum number of LOBPCG block iterations. Default is ``300``.
///
/// Returns
/// -------
/// tuple[numpy.ndarray, DenseMatrix, int]
///     ``(eigenvalues, eigenvectors, num_converged)`` where:
///
///     - ``eigenvalues`` is a 1-D ``float64`` NumPy array of length ``k``.
///     - ``eigenvectors`` is a GPU ``DenseMatrix`` of shape ``(n, k)`` in
///       ``a.dtype`` whose columns are the corresponding approximate
///       eigenvectors.
///     - ``num_converged`` is the number of eigenpairs that met ``tol``.
///
/// Raises
/// ------
/// TypeError
///     If ``precond`` does not match ``a``'s backend and floating-point dtype.
/// RuntimeError
///     If ``a`` is non-square, ``k`` is invalid, or the eigensolver fails.
///
/// References
/// ----------
/// - Knyazev, A. V. (2001). *Toward the optimal preconditioned eigensolver:
///   Locally optimal block preconditioned conjugate gradient method*. SIAM
///   Journal on Scientific Computing, 23(2), 517–541.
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
                    _ => {
                        return Err(PyTypeError::new_err(
                            "preconditioner backend/dtype mismatch",
                        ));
                    }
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
                    _ => {
                        return Err(PyTypeError::new_err(
                            "preconditioner backend/dtype mismatch",
                        ));
                    }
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
                    _ => {
                        return Err(PyTypeError::new_err(
                            "preconditioner backend/dtype mismatch",
                        ));
                    }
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
                    _ => {
                        return Err(PyTypeError::new_err(
                            "preconditioner backend/dtype mismatch",
                        ));
                    }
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

/// Compute a rank-``rank`` randomized truncated singular value decomposition
/// ``A ≈ U diag(s) Vᵀ`` of a sparse GPU ``CsrMatrix``.
///
/// Implements the Halko–Martinsson–Tropp randomized range finder with
/// ``oversampling`` extra Gaussian sketch columns and ``power_iters`` subspace
/// power iterations ``(A Aᵀ)^q A Ω`` to sharpen singular-value decay before
/// projecting onto a small dense matrix and extracting the leading ``rank``
/// singular triplets on the GPU.
///
/// Parameters
/// ----------
/// a : CsrMatrix
///     Sparse ``(m, n)`` GPU CSR matrix ``A``.
/// rank : int, optional
///     Target truncation rank ``k ≤ min(m, n)``. Default is ``8``.
/// oversampling : int, optional
///     Number of additional sketch columns ``p`` beyond ``rank`` (sketch width
///     ``ℓ = rank + p``). Increasing ``oversampling`` reduces tail-spectrum
///     approximation error. Default is ``6``.
/// power_iters : int, optional
///     Number of subspace power iterations ``q``. Use ``q = 1`` or ``2``
///     (default ``2``) when singular values decay slowly; ``q = 0`` suffices
///     for rapidly decaying spectra.
///
/// Returns
/// -------
/// tuple[DenseMatrix, DeviceVec, DenseMatrix]
///     ``(u, s, vt)`` on the same GPU backend and dtype as ``a`` where:
///
///     - ``u`` is a ``DenseMatrix`` of shape ``(m, rank)`` with orthonormal
///       left singular vectors.
///     - ``s`` is a ``DeviceVec`` of length ``rank`` containing singular
///       values in descending order.
///     - ``vt`` is a ``DenseMatrix`` of shape ``(rank, n)`` whose rows are
///       orthonormal right singular vectors.
///
/// Raises
/// ------
/// RuntimeError
///     If ``rank`` is zero, exceeds matrix dimensions, or the SVD computation
///     fails.
///
/// References
/// ----------
/// - Halko, N., Martinsson, P. G., & Tropp, J. A. (2011). *Finding structure
///   with randomness: Probabilistic algorithms for constructing approximate
///   matrix decompositions*. SIAM Review, 53(2), 217–288.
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

/// Native PyO3 extension module ``_libresparse``.
///
/// Registers the core GPU runtime context, dense and sparse container classes,
/// sparse direct solvers, GPU preconditioners, iterative Krylov solvers,
/// spectral/randomized SVD routines, and all specialized submodules
/// (low-rank/Nyström, tensor decompositions, tensor-core mixed precision,
/// ID/CUR, stochastic trace estimation, and distributed multi-GPU solvers).
/// Users should normally import from the top-level ``libresparse`` package,
/// which re-exports these symbols together with pure-Python helpers such as
/// ``from_dlpack``.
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
