//! Python `PyO3` bindings for Multi-GPU & Distributed Sparse Linear Algebra
//! (`cuDSS MG` & `cuSPARSE Mg` parity).
//!
//! Provides single-node multi-GPU execution contexts (`MultiGpuContext`), Nested Dissection
//! domain-decomposition direct solvers (`MultiGpuSparseCholesky`, `MultiGpuSparseLdlt`,
//! `MultiGpuSparseLu`), distributed SpMV/SpMM (`mg_csr_spmv`, `mg_csr_spmm`), and distributed
//! preconditioned Krylov solvers (`mg_pcg_solve`, `mg_gmres_solve`, `mg_bicgstab_solve`),
//! plus CUDA topology and MPI runtime discovery helpers.

use std::sync::Arc;

use libresparse::{
    Backend, BlockJacobiLocalSolver, DistBlockJacobiPreconditioner, DistIdentityPreconditioner,
    DistJacobiPreconditioner, DistRasPreconditioner, DistributedCsrMatrix, DistributedDenseMatrix,
    DistributedVec, GmresConfig, IterativeConfig, LdltConfig, MpiComm, MultiGpuContext,
    MultiGpuSparseCholesky, MultiGpuSparseLdlt, MultiGpuSparseLu, RowPartition, Scalar,
    SparseLuConfig, Transpose, dist_bicgstab_solve, dist_csr_spmm, dist_csr_spmv, dist_gmres_solve,
    dist_pcg_solve,
};
#[cfg(feature = "cuda")]
use libresparse::{CudaRuntime, cuda_device_count, cuda_peer_matrix};
#[cfg(feature = "wgpu")]
use libresparse::{WgpuDevice, WgpuRuntime};

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::{Dtype, PySolveReport, map_err, parse_ordering};

// ============================================================================
// Internal Helpers (SciPy CSR & NumPy 1D/2D Extraction)
// ============================================================================

enum HostCsr {
    F32 {
        n: usize,
        row_ptr: Vec<i32>,
        col_ind: Vec<i32>,
        values: Vec<f32>,
    },
    F64 {
        n: usize,
        row_ptr: Vec<i32>,
        col_ind: Vec<i32>,
        values: Vec<f64>,
    },
}

fn extract_i32_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<i32>> {
    if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(a.as_array().iter().copied().collect());
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(a.as_array().iter().map(|&v| v as i32).collect());
    }
    let coerced = obj.call_method1("astype", ("int32",))?;
    let a = coerced.extract::<PyReadonlyArray1<'_, i32>>()?;
    Ok(a.as_array().iter().copied().collect())
}

fn extract_f32_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(a.as_array().iter().copied().collect());
    }
    let coerced = obj.call_method1("astype", ("float32",))?;
    let a = coerced.extract::<PyReadonlyArray1<'_, f32>>()?;
    Ok(a.as_array().iter().copied().collect())
}

fn extract_f64_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(a.as_array().iter().copied().collect());
    }
    let coerced = obj.call_method1("astype", ("float64",))?;
    let a = coerced.extract::<PyReadonlyArray1<'_, f64>>()?;
    Ok(a.as_array().iter().copied().collect())
}

fn extract_scipy_csr(
    mat: &Bound<'_, PyAny>,
    dtype: Option<&str>,
    supports_f64: bool,
) -> PyResult<HostCsr> {
    let csr = mat.call_method0("tocsr")?;
    csr.call_method0("sort_indices")?;
    let shape: (usize, usize) = csr.getattr("shape")?.extract()?;
    if shape.0 != shape.1 {
        return Err(PyValueError::new_err(format!(
            "distributed solver/op requires a square matrix, got shape {shape:?}"
        )));
    }
    let n = shape.0;
    let row_ptr = extract_i32_vec(&csr.getattr("indptr")?)?;
    let col_ind = extract_i32_vec(&csr.getattr("indices")?)?;
    let data = csr.getattr("data")?;
    let target_dtype = match dtype {
        Some(s) => Dtype::parse(s)?,
        None => {
            if data.extract::<PyReadonlyArray1<'_, f32>>().is_ok() {
                Dtype::F32
            } else if supports_f64 {
                Dtype::F64
            } else {
                Dtype::F32
            }
        }
    };
    if target_dtype == Dtype::F64 && !supports_f64 {
        return Err(PyRuntimeError::new_err(
            "float64 requires CUDA or wgpu-spirv backend",
        ));
    }
    match target_dtype {
        Dtype::F32 => Ok(HostCsr::F32 {
            n,
            row_ptr,
            col_ind,
            values: extract_f32_vec(&data)?,
        }),
        Dtype::F64 => Ok(HostCsr::F64 {
            n,
            row_ptr,
            col_ind,
            values: extract_f64_vec(&data)?,
        }),
    }
}

fn extract_values_f32(a_or_values: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    if a_or_values.hasattr("tocsr")? {
        let csr = a_or_values.call_method0("tocsr")?;
        csr.call_method0("sort_indices")?;
        return extract_f32_vec(&csr.getattr("data")?);
    }
    extract_f32_vec(a_or_values)
}

fn extract_values_f64(a_or_values: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if a_or_values.hasattr("tocsr")? {
        let csr = a_or_values.call_method0("tocsr")?;
        csr.call_method0("sort_indices")?;
        return extract_f64_vec(&csr.getattr("data")?);
    }
    extract_f64_vec(a_or_values)
}

fn extract_col_major_f32(arr: &Bound<'_, PyAny>) -> PyResult<(usize, usize, Vec<f32>)> {
    let coerced = arr.call_method1("astype", ("float32",))?;
    let a = coerced.extract::<PyReadonlyArray2<'_, f32>>()?;
    let shape = a.shape();
    let (nrows, ncols) = (shape[0], shape[1]);
    let view = a.as_array();
    let mut cm = Vec::with_capacity(nrows * ncols);
    for c in 0..ncols {
        for r in 0..nrows {
            cm.push(view[(r, c)]);
        }
    }
    Ok((nrows, ncols, cm))
}

fn extract_col_major_f64(arr: &Bound<'_, PyAny>) -> PyResult<(usize, usize, Vec<f64>)> {
    let coerced = arr.call_method1("astype", ("float64",))?;
    let a = coerced.extract::<PyReadonlyArray2<'_, f64>>()?;
    let shape = a.shape();
    let (nrows, ncols) = (shape[0], shape[1]);
    let view = a.as_array();
    let mut cm = Vec::with_capacity(nrows * ncols);
    for c in 0..ncols {
        for r in 0..nrows {
            cm.push(view[(r, c)]);
        }
    }
    Ok((nrows, ncols, cm))
}

fn col_major_to_pyarray2<'py, T: numpy::Element + Copy>(
    py: Python<'py>,
    nrows: usize,
    ncols: usize,
    cm: &[T],
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let mut rows = Vec::with_capacity(nrows);
    for r in 0..nrows {
        let mut row = Vec::with_capacity(ncols);
        for c in 0..ncols {
            row.push(cm[c * nrows + r]);
        }
        rows.push(row);
    }
    PyArray2::from_vec2(py, &rows).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

fn parse_transpose(s: &str) -> PyResult<Transpose> {
    match s.to_ascii_lowercase().as_str() {
        "n" | "no" | "notrans" | "no_trans" => Ok(Transpose::NoTrans),
        "t" | "trans" | "transpose" => Ok(Transpose::Trans),
        other => Err(PyValueError::new_err(format!(
            "unknown transpose `{other}` (expected 'N' or 'T')"
        ))),
    }
}

#[derive(Clone, Copy)]
enum PrecondChoice {
    Identity,
    Jacobi,
    BlockJacobi(BlockJacobiLocalSolver),
    Ras,
}

fn parse_dist_precond(s: &str) -> PyResult<PrecondChoice> {
    match s.to_ascii_lowercase().as_str() {
        "none" | "identity" => Ok(PrecondChoice::Identity),
        "jacobi" | "diag" => Ok(PrecondChoice::Jacobi),
        "block_jacobi_ic0" | "bj_ic0" | "ic0" => {
            Ok(PrecondChoice::BlockJacobi(BlockJacobiLocalSolver::Ic0))
        }
        "block_jacobi_ilu0" | "bj_ilu0" | "ilu0" => {
            Ok(PrecondChoice::BlockJacobi(BlockJacobiLocalSolver::Ilu0))
        }
        "block_jacobi_cholesky" | "bj_cholesky" | "cholesky" => {
            Ok(PrecondChoice::BlockJacobi(BlockJacobiLocalSolver::Cholesky))
        }
        "block_jacobi_lu" | "bj_lu" | "lu" => {
            Ok(PrecondChoice::BlockJacobi(BlockJacobiLocalSolver::Lu))
        }
        "ras" | "schwarz" => Ok(PrecondChoice::Ras),
        other => Err(PyValueError::new_err(format!(
            "unknown distributed preconditioner `{other}` (expected 'none', 'jacobi', 'block_jacobi_ic0', 'block_jacobi_ilu0', 'block_jacobi_cholesky', 'block_jacobi_lu', or 'ras')"
        ))),
    }
}

// ============================================================================
// Topology & MPI Discovery
// ============================================================================

/// Return the number of visible CUDA GPUs on this host.
///
/// Useful for discovering available NVIDIA GPUs before constructing a
/// `MultiGpuContext` via `MultiGpuContext.from_cuda_ordinals` or
/// `MultiGpuContext.all_cuda_gpus`.
///
/// Returns
/// -------
/// int
///     Number of CUDA devices visible to the process, or ``0`` if `libresparse`
///     was compiled without CUDA support.
///
/// Raises
/// ------
/// RuntimeError
///     If the CUDA driver query fails at runtime.
#[pyfunction]
#[pyo3(name = "cuda_device_count")]
fn py_cuda_device_count() -> PyResult<usize> {
    #[cfg(feature = "cuda")]
    {
        cuda_device_count().map_err(map_err)
    }
    #[cfg(not(feature = "cuda"))]
    {
        Ok(0)
    }
}

/// Return the ``n × n`` CUDA peer-to-peer (NVLink / PCIe P2P) accessibility matrix.
///
/// Entry ``matrix[i][j]`` is ``True`` if CUDA device ``i`` can directly access
/// memory on CUDA device ``j`` over NVLink or PCIe peer-to-peer transfers,
/// which enables the zero-host-staging P2P communication fast path inside
/// `MultiGpuContext`.
///
/// Returns
/// -------
/// list[list[bool]]
///     Boolean ``n × n`` peer accessibility matrix where ``n = cuda_device_count()``,
///     or an empty list if `libresparse` was compiled without CUDA support.
///
/// Raises
/// ------
/// RuntimeError
///     If querying CUDA peer capabilities fails at runtime.
#[pyfunction]
#[pyo3(name = "cuda_peer_matrix")]
fn py_cuda_peer_matrix() -> PyResult<Vec<Vec<bool>>> {
    #[cfg(feature = "cuda")]
    {
        cuda_peer_matrix().map_err(map_err)
    }
    #[cfg(not(feature = "cuda"))]
    {
        Ok(Vec::new())
    }
}

/// Check whether a system MPI runtime (`libmpi.so`) can be dynamically loaded.
///
/// Returns
/// -------
/// bool
///     `True` if `libmpi.so` is discoverable and loadable at runtime; `False`
///     otherwise.
#[pyfunction]
#[pyo3(name = "mpi_is_available")]
fn py_mpi_is_available() -> bool {
    MpiComm::is_available()
}

// ============================================================================
// MultiGpuContext
// ============================================================================

enum MgCtxInner {
    #[cfg(feature = "cuda")]
    Cuda(Arc<MultiGpuContext<CudaRuntime>>),
    #[cfg(feature = "wgpu")]
    Wgpu {
        ctx: Arc<MultiGpuContext<WgpuRuntime>>,
        spirv: bool,
    },
}

/// Single-node multi-GPU execution context for distributed sparse linear algebra.
///
/// Manages ``P >= 1`` GPU devices and an in-process SPMD communicator with an
/// automatic CUDA NVLink / PCIe peer-to-peer (P2P) fast path whenever multiple
/// distinct CUDA GPUs support direct peer memory access.
///
/// Commonly used to construct and run Nested Dissection multi-GPU direct
/// solvers (`MultiGpuSparseCholesky`, `MultiGpuSparseLdlt`, `MultiGpuSparseLu`),
/// 1D row-partitioned sparse matrix operations (`mg_csr_spmv`, `mg_csr_spmm`),
/// and distributed preconditioned Krylov solvers (`mg_pcg_solve`,
/// `mg_gmres_solve`, `mg_bicgstab_solve`).
///
/// Attributes
/// ----------
/// num_devices : int
///     Number of logical GPU ranks ``P`` in this context.
/// backend : str
///     Active GPU backend: ``'cuda'``, ``'wgpu-spirv'``, or ``'wgpu'``.
/// supports_f64 : bool
///     `True` if native double-precision (``float64``) kernels are supported.
/// cuda_p2p_enabled : bool
///     `True` if direct CUDA NVLink / PCIe peer-to-peer transfers are enabled
///     between participating GPUs.
#[pyclass(name = "MultiGpuContext")]
#[derive(Clone)]
pub struct PyMultiGpuContext {
    inner: Arc<MgCtxInner>,
}

#[pymethods]
impl PyMultiGpuContext {
    /// Create a CUDA multi-GPU context over explicit CUDA device ordinals.
    ///
    /// Enables NVLink / PCIe peer-to-peer access automatically between pairs
    /// of distinct GPUs that support P2P. Repeating an ordinal (e.g.,
    /// ``[0, 0]``) creates multiple logical ranks on the same physical GPU for
    /// testing or oversubscription.
    ///
    /// Parameters
    /// ----------
    /// ordinals : Sequence[int]
    ///     Non-empty list of 0-based CUDA device ordinals (e.g., ``[0, 1]``).
    ///
    /// Returns
    /// -------
    /// MultiGpuContext
    ///     Initialized CUDA multi-GPU context.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If `libresparse` was compiled without CUDA support, if `ordinals`
    ///     is empty or out of range, or if CUDA initialization fails.
    #[staticmethod]
    fn from_cuda_ordinals(ordinals: Vec<usize>) -> PyResult<Self> {
        #[cfg(feature = "cuda")]
        {
            let ctx = MultiGpuContext::from_cuda_ordinals(&ordinals).map_err(map_err)?;
            Ok(Self {
                inner: Arc::new(MgCtxInner::Cuda(Arc::new(ctx))),
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = ordinals;
            Err(PyRuntimeError::new_err(
                "libresparse was compiled without CUDA support",
            ))
        }
    }

    /// Create a CUDA multi-GPU context spanning all visible NVIDIA GPUs.
    ///
    /// Equivalent to ``MultiGpuContext.from_cuda_ordinals(list(range(cuda_device_count())))``.
    ///
    /// Returns
    /// -------
    /// MultiGpuContext
    ///     Initialized CUDA context covering all visible GPUs.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If `libresparse` was compiled without CUDA support or no CUDA
    ///     devices are available.
    #[staticmethod]
    fn all_cuda_gpus() -> PyResult<Self> {
        #[cfg(feature = "cuda")]
        {
            let ctx = MultiGpuContext::all_cuda_gpus().map_err(map_err)?;
            Ok(Self {
                inner: Arc::new(MgCtxInner::Cuda(Arc::new(ctx))),
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(PyRuntimeError::new_err(
                "libresparse was compiled without CUDA support",
            ))
        }
    }

    /// Create a WGPU multi-rank context with `num_devices` ranks on `DefaultDevice`.
    ///
    /// Useful for portable Vulkan / Metal / DX12 multi-rank domain
    /// decomposition or testing multi-GPU algorithms on single-GPU hosts.
    ///
    /// Parameters
    /// ----------
    /// num_devices : int
    ///     Number of logical WGPU ranks ``P >= 1``.
    ///
    /// Returns
    /// -------
    /// MultiGpuContext
    ///     Initialized WGPU multi-rank context.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If `libresparse` was compiled without WGPU support or device
    ///     initialization fails.
    #[staticmethod]
    fn from_wgpu(num_devices: usize) -> PyResult<Self> {
        #[cfg(feature = "wgpu")]
        {
            let devices = vec![WgpuDevice::DefaultDevice; num_devices];
            let ctx = MultiGpuContext::from_wgpu_devices(&devices).map_err(map_err)?;
            let spirv = cfg!(feature = "wgpu-spirv");
            Ok(Self {
                inner: Arc::new(MgCtxInner::Wgpu {
                    ctx: Arc::new(ctx),
                    spirv,
                }),
            })
        }
        #[cfg(not(feature = "wgpu"))]
        {
            let _ = num_devices;
            Err(PyRuntimeError::new_err(
                "libresparse was compiled without WGPU support",
            ))
        }
    }

    /// Automatically create a multi-GPU context using the best available backend.
    ///
    /// Prefers CUDA (round-robin assigning `num_devices` ranks across all
    /// visible NVIDIA GPUs), falling back to WGPU if CUDA is unavailable.
    ///
    /// Parameters
    /// ----------
    /// num_devices : int, default=2
    ///     Number of logical GPU ranks ``P >= 1``.
    ///
    /// Returns
    /// -------
    /// MultiGpuContext
    ///     Initialized multi-GPU context.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``num_devices == 0``.
    /// RuntimeError
    ///     If no supported GPU backend is available or initialization fails.
    #[staticmethod]
    #[pyo3(signature = (num_devices = 2))]
    fn auto(num_devices: usize) -> PyResult<Self> {
        if num_devices == 0 {
            return Err(PyValueError::new_err("num_devices must be >= 1"));
        }
        #[cfg(feature = "cuda")]
        {
            let n_gpus = cuda_device_count().unwrap_or(1).max(1);
            let ords: Vec<usize> = (0..num_devices).map(|i| i % n_gpus).collect();
            if let Ok(ctx) = MultiGpuContext::from_cuda_ordinals(&ords) {
                return Ok(Self {
                    inner: Arc::new(MgCtxInner::Cuda(Arc::new(ctx))),
                });
            }
        }
        #[cfg(feature = "wgpu")]
        {
            Self::from_wgpu(num_devices)
        }
        #[cfg(not(feature = "wgpu"))]
        {
            Err(PyRuntimeError::new_err(
                "no GPU backend available for MultiGpuContext",
            ))
        }
    }

    /// Number of logical GPU ranks ``P`` managed by this context.
    ///
    /// Returns
    /// -------
    /// int
    ///     Active rank count (``>= 1``).
    #[getter]
    fn num_devices(&self) -> usize {
        match self.inner.as_ref() {
            #[cfg(feature = "cuda")]
            MgCtxInner::Cuda(c) => c.num_devices(),
            #[cfg(feature = "wgpu")]
            MgCtxInner::Wgpu { ctx, .. } => ctx.num_devices(),
        }
    }

    /// Name of the active GPU backend.
    ///
    /// Returns
    /// -------
    /// str
    ///     One of ``'cuda'``, ``'wgpu-spirv'``, or ``'wgpu'``.
    #[getter]
    fn backend(&self) -> &'static str {
        match self.inner.as_ref() {
            #[cfg(feature = "cuda")]
            MgCtxInner::Cuda(_) => "cuda",
            #[cfg(feature = "wgpu")]
            MgCtxInner::Wgpu { spirv: true, .. } => "wgpu-spirv",
            #[cfg(feature = "wgpu")]
            MgCtxInner::Wgpu { spirv: false, .. } => "wgpu",
        }
    }

    /// Whether double-precision (``float64``) operations are supported on this context.
    ///
    /// Returns
    /// -------
    /// bool
    ///     `True` for CUDA and `wgpu-spirv`; `False` for plain `wgpu`.
    #[getter]
    fn supports_f64(&self) -> bool {
        match self.inner.as_ref() {
            #[cfg(feature = "cuda")]
            MgCtxInner::Cuda(_) => true,
            #[cfg(feature = "wgpu")]
            MgCtxInner::Wgpu { spirv, .. } => *spirv,
        }
    }

    /// Whether direct CUDA NVLink / PCIe peer-to-peer memory transfers are active.
    ///
    /// Returns
    /// -------
    /// bool
    ///     `True` if P2P access is enabled across participating CUDA GPUs;
    ///     `False` for single-GPU or WGPU contexts.
    #[getter]
    fn cuda_p2p_enabled(&self) -> bool {
        match self.inner.as_ref() {
            #[cfg(feature = "cuda")]
            MgCtxInner::Cuda(c) => c.cuda_p2p_enabled(),
            #[cfg(feature = "wgpu")]
            MgCtxInner::Wgpu { .. } => false,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "MultiGpuContext(backend='{}', num_devices={}, cuda_p2p={})",
            self.backend(),
            self.num_devices(),
            self.cuda_p2p_enabled()
        )
    }
}

// ============================================================================
// MultiGpuSparseCholesky
// ============================================================================

enum MgCholInner {
    #[cfg(feature = "cuda")]
    CudaF32(MultiGpuSparseCholesky<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(MultiGpuSparseCholesky<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(MultiGpuSparseCholesky<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(MultiGpuSparseCholesky<WgpuRuntime, f64>),
}

/// Multi-GPU multifrontal sparse Cholesky direct solver (`cuDSS MG` parity).
///
/// Solves large symmetric positive definite (SPD) sparse linear systems
/// ``A X = B`` across all GPUs in a `MultiGpuContext` using non-overlapping
/// Nested Dissection / Schur-complement domain decomposition: interior
/// subdomain blocks are factored concurrently on independent GPUs while the
/// global separator Schur complement is assembled and factored across devices.
///
/// Commonly used for 3D finite-element elasticity, structural mechanics,
/// thermal/diffusion PDEs, and SPD Hessian systems that exceed single-GPU
/// memory or benefit from multi-GPU factorization throughput. The symbolic
/// analysis (`analyze`) can be reused across many numerical `factorize` calls
/// with the same sparsity pattern.
///
/// Attributes
/// ----------
/// dim : int
///     Matrix dimension ``n`` (for an ``n × n`` system).
/// dtype : str
///     Factorization scalar dtype: ``'float32'`` or ``'float64'``.
/// separator_size : int
///     Number of global Nested Dissection interface (separator) DOFs.
///
/// References
/// ----------
/// Smith, B., Bjørstad, P., & Gropp, W. (1996). *Domain Decomposition:
/// Parallel Multilevel Methods for Elliptic Partial Differential Equations*.
/// Cambridge University Press.
///
/// Toselli, A., & Widlund, O. (2005). *Domain Decomposition Methods —
/// Algorithms and Theory*. Springer.
#[pyclass(name = "MultiGpuSparseCholesky")]
pub struct PyMultiGpuSparseCholesky {
    inner: MgCholInner,
    n: usize,
    dtype: Dtype,
}

#[pymethods]
impl PyMultiGpuSparseCholesky {
    /// Perform multi-GPU Nested Dissection symbolic analysis for an SPD matrix.
    ///
    /// Partitions the adjacency graph of `a` across the ranks of `ctx` into
    /// interior subdomains and a global separator, computes local fill-reducing
    /// orderings, and allocates distributed factor structures. Only the sparsity
    /// pattern of `a` is inspected during `analyze`.
    ///
    /// Parameters
    /// ----------
    /// ctx : MultiGpuContext
    ///     Multi-GPU execution context defining the participating devices.
    /// a : scipy.sparse.spmatrix or sparray
    ///     Square ``n × n`` symmetric positive definite SciPy sparse matrix
    ///     (converted via ``a.tocsr()`` with sorted indices).
    /// ordering : str, default='amd'
    ///     Subdomain fill-reducing ordering: ``'amd'``, ``'colamd'``,
    ///     ``'nd'`` (aliases ``'nested_dissection'``, ``'nesteddissection'``),
    ///     or ``'natural'`` (alias ``'none'``).
    /// dtype : str, optional
    ///     Target scalar precision (``'float32'``/``'f32'`` or
    ///     ``'float64'``/``'f64'``). If ``None``, inferred from ``a.data``
    ///     (using ``float64`` when supported by `ctx`, else ``float32``).
    ///
    /// Returns
    /// -------
    /// MultiGpuSparseCholesky
    ///     Symbolically analyzed solver ready for `factorize`.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `a` is not square, `ordering` is unknown, or `dtype` is invalid.
    /// RuntimeError
    ///     If ``float64`` is requested on a backend without FP64 support, or
    ///     if symbolic analysis fails.
    #[staticmethod]
    #[pyo3(signature = (ctx, a, ordering = "amd", dtype = None))]
    fn analyze(
        ctx: &PyMultiGpuContext,
        a: &Bound<'_, PyAny>,
        ordering: &str,
        dtype: Option<&str>,
    ) -> PyResult<Self> {
        let ord = parse_ordering(ordering)?;
        let csr = extract_scipy_csr(a, dtype, ctx.supports_f64())?;
        match (ctx.inner.as_ref(), csr) {
            #[cfg(feature = "cuda")]
            (
                MgCtxInner::Cuda(mg),
                HostCsr::F32 {
                    n,
                    row_ptr,
                    col_ind,
                    ..
                },
            ) => {
                let s = MultiGpuSparseCholesky::<CudaRuntime, f32>::analyze(
                    mg, n, &row_ptr, &col_ind, ord,
                )
                .map_err(map_err)?;
                Ok(Self {
                    inner: MgCholInner::CudaF32(s),
                    n,
                    dtype: Dtype::F32,
                })
            }
            #[cfg(feature = "cuda")]
            (
                MgCtxInner::Cuda(mg),
                HostCsr::F64 {
                    n,
                    row_ptr,
                    col_ind,
                    ..
                },
            ) => {
                let s = MultiGpuSparseCholesky::<CudaRuntime, f64>::analyze(
                    mg, n, &row_ptr, &col_ind, ord,
                )
                .map_err(map_err)?;
                Ok(Self {
                    inner: MgCholInner::CudaF64(s),
                    n,
                    dtype: Dtype::F64,
                })
            }
            #[cfg(feature = "wgpu")]
            (
                MgCtxInner::Wgpu { ctx: mg, .. },
                HostCsr::F32 {
                    n,
                    row_ptr,
                    col_ind,
                    ..
                },
            ) => {
                let s = MultiGpuSparseCholesky::<WgpuRuntime, f32>::analyze(
                    mg, n, &row_ptr, &col_ind, ord,
                )
                .map_err(map_err)?;
                Ok(Self {
                    inner: MgCholInner::WgpuF32(s),
                    n,
                    dtype: Dtype::F32,
                })
            }
            #[cfg(feature = "wgpu-spirv")]
            (
                MgCtxInner::Wgpu {
                    ctx: mg,
                    spirv: true,
                },
                HostCsr::F64 {
                    n,
                    row_ptr,
                    col_ind,
                    ..
                },
            ) => {
                let s = MultiGpuSparseCholesky::<WgpuRuntime, f64>::analyze(
                    mg, n, &row_ptr, &col_ind, ord,
                )
                .map_err(map_err)?;
                Ok(Self {
                    inner: MgCholInner::WgpuF64(s),
                    n,
                    dtype: Dtype::F64,
                })
            }
            #[allow(unreachable_patterns)]
            _ => Err(PyRuntimeError::new_err(
                "backend/dtype combination not supported",
            )),
        }
    }

    /// Numerically factorize (or refactorize) the SPD matrix across all GPUs.
    ///
    /// Reuses the symbolic Nested Dissection tree from `analyze`, performing
    /// parallel local Cholesky factorizations on each subdomain GPU followed by
    /// distributed Schur-complement assembly and factorization on the separator.
    ///
    /// Parameters
    /// ----------
    /// ctx : MultiGpuContext
    ///     Multi-GPU execution context matching the backend used in `analyze`.
    /// a_or_values : scipy.sparse.spmatrix or sparray or numpy.ndarray
    ///     Either a SciPy sparse matrix with the same sparsity pattern as passed
    ///     to `analyze` (converted via ``tocsr()`` with sorted indices), or a 1D
    ///     NumPy array of CSR nonzero values matching the sorted CSR pattern.
    ///
    /// Returns
    /// -------
    /// None
    ///     Stores the distributed Cholesky factors internally for `solve`.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `ctx` has a different GPU backend than the solver.
    /// RuntimeError
    ///     If the matrix is not symmetric positive definite (non-positive pivot)
    ///     or if GPU factorization fails.
    fn factorize(
        &mut self,
        ctx: &PyMultiGpuContext,
        a_or_values: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        match (&mut self.inner, ctx.inner.as_ref()) {
            #[cfg(feature = "cuda")]
            (MgCholInner::CudaF32(s), MgCtxInner::Cuda(mg)) => {
                let vals = extract_values_f32(a_or_values)?;
                s.factorize(mg, &vals).map_err(map_err)
            }
            #[cfg(feature = "cuda")]
            (MgCholInner::CudaF64(s), MgCtxInner::Cuda(mg)) => {
                let vals = extract_values_f64(a_or_values)?;
                s.factorize(mg, &vals).map_err(map_err)
            }
            #[cfg(feature = "wgpu")]
            (MgCholInner::WgpuF32(s), MgCtxInner::Wgpu { ctx: mg, .. }) => {
                let vals = extract_values_f32(a_or_values)?;
                s.factorize(mg, &vals).map_err(map_err)
            }
            #[cfg(feature = "wgpu-spirv")]
            (MgCholInner::WgpuF64(s), MgCtxInner::Wgpu { ctx: mg, .. }) => {
                let vals = extract_values_f64(a_or_values)?;
                s.factorize(mg, &vals).map_err(map_err)
            }
            #[allow(unreachable_patterns)]
            _ => Err(PyValueError::new_err(
                "MultiGpuContext backend does not match solver backend",
            )),
        }
    }

    /// Solve ``A X = B`` across all GPUs using the distributed Cholesky factors.
    ///
    /// Performs parallel local forward solves on each subdomain GPU, gathers
    /// and solves the separator Schur-complement system, and scatters back to
    /// execute parallel local backward solves. Supports both single right-hand
    /// side vectors ``(n,)`` and multi-RHS dense matrices ``(n, nrhs)``.
    ///
    /// Parameters
    /// ----------
    /// ctx : MultiGpuContext
    ///     Multi-GPU execution context matching this solver's backend.
    /// b : numpy.ndarray
    ///     Right-hand side 1D array of shape ``(n,)`` or 2D array of shape
    ///     ``(n, nrhs)`` (automatically cast to the solver's `dtype`).
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     Solution vector of shape ``(n,)`` or matrix of shape ``(n, nrhs)``
    ///     matching `b`'s dimensionality and the solver's `dtype`.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `b` is not 1D or 2D, or `ctx` does not match the solver backend.
    /// RuntimeError
    ///     If `factorize` has not been called, `b` has wrong row dimension, or
    ///     GPU execution fails.
    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        ctx: &PyMultiGpuContext,
        b: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let ndim: usize = b.getattr("ndim")?.extract()?;
        match (&mut self.inner, ctx.inner.as_ref(), ndim) {
            #[cfg(feature = "cuda")]
            (MgCholInner::CudaF32(s), MgCtxInner::Cuda(mg), 1) => {
                let bv = extract_f32_vec(b)?;
                let x = s.solve(mg, &bv).map_err(map_err)?;
                Ok(x.into_pyarray(py).into_any().unbind())
            }
            #[cfg(feature = "cuda")]
            (MgCholInner::CudaF64(s), MgCtxInner::Cuda(mg), 1) => {
                let bv = extract_f64_vec(b)?;
                let x = s.solve(mg, &bv).map_err(map_err)?;
                Ok(x.into_pyarray(py).into_any().unbind())
            }
            #[cfg(feature = "cuda")]
            (MgCholInner::CudaF32(s), MgCtxInner::Cuda(mg), 2) => {
                let (nrows, nrhs, bcm) = extract_col_major_f32(b)?;
                let xcm = s.solve_mat(mg, nrhs, &bcm).map_err(map_err)?;
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?
                    .into_any()
                    .unbind())
            }
            #[cfg(feature = "cuda")]
            (MgCholInner::CudaF64(s), MgCtxInner::Cuda(mg), 2) => {
                let (nrows, nrhs, bcm) = extract_col_major_f64(b)?;
                let xcm = s.solve_mat(mg, nrhs, &bcm).map_err(map_err)?;
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?
                    .into_any()
                    .unbind())
            }
            #[cfg(feature = "wgpu")]
            (MgCholInner::WgpuF32(s), MgCtxInner::Wgpu { ctx: mg, .. }, 1) => {
                let bv = extract_f32_vec(b)?;
                let x = s.solve(mg, &bv).map_err(map_err)?;
                Ok(x.into_pyarray(py).into_any().unbind())
            }
            #[cfg(feature = "wgpu")]
            (MgCholInner::WgpuF32(s), MgCtxInner::Wgpu { ctx: mg, .. }, 2) => {
                let (nrows, nrhs, bcm) = extract_col_major_f32(b)?;
                let xcm = s.solve_mat(mg, nrhs, &bcm).map_err(map_err)?;
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?
                    .into_any()
                    .unbind())
            }
            #[cfg(feature = "wgpu-spirv")]
            (MgCholInner::WgpuF64(s), MgCtxInner::Wgpu { ctx: mg, .. }, 1) => {
                let bv = extract_f64_vec(b)?;
                let x = s.solve(mg, &bv).map_err(map_err)?;
                Ok(x.into_pyarray(py).into_any().unbind())
            }
            #[cfg(feature = "wgpu-spirv")]
            (MgCholInner::WgpuF64(s), MgCtxInner::Wgpu { ctx: mg, .. }, 2) => {
                let (nrows, nrhs, bcm) = extract_col_major_f64(b)?;
                let xcm = s.solve_mat(mg, nrhs, &bcm).map_err(map_err)?;
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?
                    .into_any()
                    .unbind())
            }
            _ => Err(PyValueError::new_err(
                "b must be a 1D or 2D NumPy array matching the solver backend",
            )),
        }
    }

    /// Matrix dimension ``n`` of the ``n × n`` SPD system.
    ///
    /// Returns
    /// -------
    /// int
    ///     Number of rows/columns.
    #[getter]
    fn dim(&self) -> usize {
        self.n
    }

    /// Scalar data type of the factorization.
    ///
    /// Returns
    /// -------
    /// str
    ///     Either ``'float32'`` or ``'float64'``.
    #[getter]
    fn dtype(&self) -> &'static str {
        self.dtype.as_str()
    }

    /// Number of global Nested Dissection separator (interface) DOFs.
    ///
    /// Returns
    /// -------
    /// int
    ///     Dimension of the global Schur complement.
    #[getter]
    fn separator_size(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            MgCholInner::CudaF32(s) => s.separator_size(),
            #[cfg(feature = "cuda")]
            MgCholInner::CudaF64(s) => s.separator_size(),
            #[cfg(feature = "wgpu")]
            MgCholInner::WgpuF32(s) => s.separator_size(),
            #[cfg(feature = "wgpu-spirv")]
            MgCholInner::WgpuF64(s) => s.separator_size(),
        }
    }
}

// ============================================================================
// MultiGpuSparseLdlt
// ============================================================================

enum MgLdltInner {
    #[cfg(feature = "cuda")]
    CudaF32(MultiGpuSparseLdlt<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(MultiGpuSparseLdlt<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(MultiGpuSparseLdlt<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(MultiGpuSparseLdlt<WgpuRuntime, f64>),
}

/// Multi-GPU symmetric indefinite sparse ``L D Lᵀ`` direct solver with exact inertia.
///
/// Factorizes large symmetric indefinite sparse matrices ``P A Pᵀ = L D Lᵀ``
/// (with 1×1 and 2×2 Bunch–Kaufman pivots in ``D``) across all GPUs in a
/// `MultiGpuContext` using Nested Dissection domain decomposition, and reports
/// the exact global Sylvester inertia ``(positive, negative, zero)`` summed
/// across subdomains and the separator Schur complement.
///
/// Commonly used for KKT / saddle-point systems in interior-point optimization,
/// incompressible Stokes/Navier–Stokes mixed finite elements, shifted
/// Helmholtz/eigenvalue problems, and structural buckling analysis.
///
/// Attributes
/// ----------
/// inertia : tuple[int, int, int]
///     Global Sylvester inertia ``(n_pos, n_neg, n_zero)`` from the last
///     `factorize` call.
/// dim : int
///     Matrix dimension ``n``.
/// dtype : str
///     Factorization scalar dtype: ``'float32'`` or ``'float64'``.
/// separator_size : int
///     Number of global Nested Dissection separator (interface) DOFs.
///
/// References
/// ----------
/// Smith, B., Bjørstad, P., & Gropp, W. (1996). *Domain Decomposition:
/// Parallel Multilevel Methods for Elliptic Partial Differential Equations*.
/// Cambridge University Press.
///
/// Toselli, A., & Widlund, O. (2005). *Domain Decomposition Methods —
/// Algorithms and Theory*. Springer.
#[pyclass(name = "MultiGpuSparseLdlt")]
pub struct PyMultiGpuSparseLdlt {
    inner: MgLdltInner,
    n: usize,
    dtype: Dtype,
}

#[pymethods]
impl PyMultiGpuSparseLdlt {
    /// Perform multi-GPU Nested Dissection symbolic analysis for a symmetric indefinite matrix.
    ///
    /// Computes the distributed elimination hierarchy and local fill-reducing
    /// orderings from the sparsity pattern of `a`. The resulting symbolic
    /// structure can be reused across repeated `factorize` calls with updated
    /// numeric values (e.g., interior-point KKT iterations).
    ///
    /// Parameters
    /// ----------
    /// ctx : MultiGpuContext
    ///     Multi-GPU execution context defining participating devices.
    /// a : scipy.sparse.spmatrix or sparray
    ///     Square ``n × n`` symmetric SciPy sparse matrix (converted via
    ///     ``a.tocsr()`` with sorted indices).
    /// ordering : str, default='amd'
    ///     Subdomain fill-reducing ordering: ``'amd'``, ``'colamd'``,
    ///     ``'nd'`` (alias ``'nested_dissection'``), or ``'natural'`` (alias
    ///     ``'none'``).
    /// pivot_threshold : float, default=0.01
    ///     Bunch–Kaufman threshold pivoting parameter ``u ∈ (0, 0.5]`` trading
    ///     numerical stability against fill-in.
    /// static_reg : float, default=0.0
    ///     Optional static diagonal regularization added to near-zero pivots
    ///     (useful for rank-deficient KKT systems).
    /// dtype : str, optional
    ///     Target scalar precision (``'float32'``/``'f32'`` or
    ///     ``'float64'``/``'f64'``). If ``None``, inferred from ``a.data`` and
    ///     `ctx.supports_f64`.
    ///
    /// Returns
    /// -------
    /// MultiGpuSparseLdlt
    ///     Symbolically analyzed symmetric indefinite solver ready for
    ///     `factorize`.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `a` is not square, `ordering` is unknown, or `dtype` is invalid.
    /// RuntimeError
    ///     If ``float64`` is requested on a backend without FP64 support, or
    ///     if symbolic analysis fails.
    #[staticmethod]
    #[pyo3(signature = (ctx, a, ordering = "amd", pivot_threshold = 0.01, static_reg = 0.0, dtype = None))]
    fn analyze(
        ctx: &PyMultiGpuContext,
        a: &Bound<'_, PyAny>,
        ordering: &str,
        pivot_threshold: f64,
        static_reg: f64,
        dtype: Option<&str>,
    ) -> PyResult<Self> {
        let ord = parse_ordering(ordering)?;
        let cfg = LdltConfig {
            pivot_threshold,
            static_reg,
            ..LdltConfig::default()
        };
        let csr = extract_scipy_csr(a, dtype, ctx.supports_f64())?;
        match (ctx.inner.as_ref(), csr) {
            #[cfg(feature = "cuda")]
            (
                MgCtxInner::Cuda(mg),
                HostCsr::F32 {
                    n,
                    row_ptr,
                    col_ind,
                    ..
                },
            ) => {
                let s = MultiGpuSparseLdlt::<CudaRuntime, f32>::analyze(
                    mg, n, &row_ptr, &col_ind, ord, cfg,
                )
                .map_err(map_err)?;
                Ok(Self {
                    inner: MgLdltInner::CudaF32(s),
                    n,
                    dtype: Dtype::F32,
                })
            }
            #[cfg(feature = "cuda")]
            (
                MgCtxInner::Cuda(mg),
                HostCsr::F64 {
                    n,
                    row_ptr,
                    col_ind,
                    ..
                },
            ) => {
                let s = MultiGpuSparseLdlt::<CudaRuntime, f64>::analyze(
                    mg, n, &row_ptr, &col_ind, ord, cfg,
                )
                .map_err(map_err)?;
                Ok(Self {
                    inner: MgLdltInner::CudaF64(s),
                    n,
                    dtype: Dtype::F64,
                })
            }
            #[cfg(feature = "wgpu")]
            (
                MgCtxInner::Wgpu { ctx: mg, .. },
                HostCsr::F32 {
                    n,
                    row_ptr,
                    col_ind,
                    ..
                },
            ) => {
                let s = MultiGpuSparseLdlt::<WgpuRuntime, f32>::analyze(
                    mg, n, &row_ptr, &col_ind, ord, cfg,
                )
                .map_err(map_err)?;
                Ok(Self {
                    inner: MgLdltInner::WgpuF32(s),
                    n,
                    dtype: Dtype::F32,
                })
            }
            #[cfg(feature = "wgpu-spirv")]
            (
                MgCtxInner::Wgpu {
                    ctx: mg,
                    spirv: true,
                },
                HostCsr::F64 {
                    n,
                    row_ptr,
                    col_ind,
                    ..
                },
            ) => {
                let s = MultiGpuSparseLdlt::<WgpuRuntime, f64>::analyze(
                    mg, n, &row_ptr, &col_ind, ord, cfg,
                )
                .map_err(map_err)?;
                Ok(Self {
                    inner: MgLdltInner::WgpuF64(s),
                    n,
                    dtype: Dtype::F64,
                })
            }
            #[allow(unreachable_patterns)]
            _ => Err(PyRuntimeError::new_err(
                "backend/dtype combination not supported",
            )),
        }
    }

    /// Numerically factorize (or refactorize) the symmetric indefinite matrix across GPUs.
    ///
    /// Computes the distributed ``P A Pᵀ = L D Lᵀ`` factorization with
    /// Bunch–Kaufman 1×1 / 2×2 pivoting on subdomain interiors and the Schur
    /// complement separator, and returns the exact global Sylvester inertia.
    /// May be called repeatedly with updated numeric values that share the
    /// analyzed sparsity pattern.
    ///
    /// Parameters
    /// ----------
    /// ctx : MultiGpuContext
    ///     Multi-GPU context matching the backend used in `analyze`.
    /// a_or_values : scipy.sparse.spmatrix, sparray, or numpy.ndarray
    ///     Either a SciPy sparse matrix with the same sorted CSR pattern as
    ///     passed to `analyze`, or a 1D NumPy array of CSR nonzero values.
    ///
    /// Returns
    /// -------
    /// tuple of (int, int, int)
    ///     Exact global Sylvester inertia ``(positive, negative, zero)``
    ///     eigenvalue counts of ``A``.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `ctx` backend does not match the solver backend or value array
    ///     extraction fails.
    /// RuntimeError
    ///     If numeric factorization fails on GPU.
    fn factorize(
        &mut self,
        ctx: &PyMultiGpuContext,
        a_or_values: &Bound<'_, PyAny>,
    ) -> PyResult<(usize, usize, usize)> {
        let inertia = match (&mut self.inner, ctx.inner.as_ref()) {
            #[cfg(feature = "cuda")]
            (MgLdltInner::CudaF32(s), MgCtxInner::Cuda(mg)) => {
                let vals = extract_values_f32(a_or_values)?;
                s.factorize(mg, &vals).map_err(map_err)?;
                s.inertia()
            }
            #[cfg(feature = "cuda")]
            (MgLdltInner::CudaF64(s), MgCtxInner::Cuda(mg)) => {
                let vals = extract_values_f64(a_or_values)?;
                s.factorize(mg, &vals).map_err(map_err)?;
                s.inertia()
            }
            #[cfg(feature = "wgpu")]
            (MgLdltInner::WgpuF32(s), MgCtxInner::Wgpu { ctx: mg, .. }) => {
                let vals = extract_values_f32(a_or_values)?;
                s.factorize(mg, &vals).map_err(map_err)?;
                s.inertia()
            }
            #[cfg(feature = "wgpu-spirv")]
            (MgLdltInner::WgpuF64(s), MgCtxInner::Wgpu { ctx: mg, .. }) => {
                let vals = extract_values_f64(a_or_values)?;
                s.factorize(mg, &vals).map_err(map_err)?;
                s.inertia()
            }
            #[allow(unreachable_patterns)]
            _ => {
                return Err(PyValueError::new_err(
                    "MultiGpuContext backend does not match solver backend",
                ));
            }
        };
        Ok((inertia.positive, inertia.negative, inertia.zero))
    }

    /// Solve ``A X = B`` for a single RHS vector or multiple RHS columns across GPUs.
    ///
    /// Applies the distributed forward/diagonal/backward substitutions using
    /// the cached ``L D Lᵀ`` factorization from the most recent `factorize`
    /// call.
    ///
    /// Parameters
    /// ----------
    /// ctx : MultiGpuContext
    ///     Multi-GPU context matching the solver backend.
    /// b : numpy.ndarray
    ///     Right-hand side as a 1D array of shape ``(n,)`` or 2D array of
    ///     shape ``(n, nrhs)`` (cast to the solver's working dtype).
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     Solution vector of shape ``(n,)`` or matrix of shape ``(n, nrhs)``
    ///     in the solver's working dtype.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `b` is not 1D or 2D, or if `ctx` backend does not match the
    ///     solver backend.
    /// RuntimeError
    ///     If `factorize` has not been called, dimensions do not match `dim`,
    ///     or GPU solve fails.
    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        ctx: &PyMultiGpuContext,
        b: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let ndim: usize = b.getattr("ndim")?.extract()?;
        match (&mut self.inner, ctx.inner.as_ref(), ndim) {
            #[cfg(feature = "cuda")]
            (MgLdltInner::CudaF32(s), MgCtxInner::Cuda(mg), 1) => {
                let bv = extract_f32_vec(b)?;
                let x = s.solve(mg, &bv).map_err(map_err)?;
                Ok(x.into_pyarray(py).into_any().unbind())
            }
            #[cfg(feature = "cuda")]
            (MgLdltInner::CudaF64(s), MgCtxInner::Cuda(mg), 1) => {
                let bv = extract_f64_vec(b)?;
                let x = s.solve(mg, &bv).map_err(map_err)?;
                Ok(x.into_pyarray(py).into_any().unbind())
            }
            #[cfg(feature = "cuda")]
            (MgLdltInner::CudaF32(s), MgCtxInner::Cuda(mg), 2) => {
                let (nrows, nrhs, bcm) = extract_col_major_f32(b)?;
                let xcm = s.solve_mat(mg, nrhs, &bcm).map_err(map_err)?;
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?
                    .into_any()
                    .unbind())
            }
            #[cfg(feature = "cuda")]
            (MgLdltInner::CudaF64(s), MgCtxInner::Cuda(mg), 2) => {
                let (nrows, nrhs, bcm) = extract_col_major_f64(b)?;
                let xcm = s.solve_mat(mg, nrhs, &bcm).map_err(map_err)?;
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?
                    .into_any()
                    .unbind())
            }
            #[cfg(feature = "wgpu")]
            (MgLdltInner::WgpuF32(s), MgCtxInner::Wgpu { ctx: mg, .. }, 1) => {
                let bv = extract_f32_vec(b)?;
                let x = s.solve(mg, &bv).map_err(map_err)?;
                Ok(x.into_pyarray(py).into_any().unbind())
            }
            #[cfg(feature = "wgpu")]
            (MgLdltInner::WgpuF32(s), MgCtxInner::Wgpu { ctx: mg, .. }, 2) => {
                let (nrows, nrhs, bcm) = extract_col_major_f32(b)?;
                let xcm = s.solve_mat(mg, nrhs, &bcm).map_err(map_err)?;
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?
                    .into_any()
                    .unbind())
            }
            #[cfg(feature = "wgpu-spirv")]
            (MgLdltInner::WgpuF64(s), MgCtxInner::Wgpu { ctx: mg, .. }, 1) => {
                let bv = extract_f64_vec(b)?;
                let x = s.solve(mg, &bv).map_err(map_err)?;
                Ok(x.into_pyarray(py).into_any().unbind())
            }
            #[cfg(feature = "wgpu-spirv")]
            (MgLdltInner::WgpuF64(s), MgCtxInner::Wgpu { ctx: mg, .. }, 2) => {
                let (nrows, nrhs, bcm) = extract_col_major_f64(b)?;
                let xcm = s.solve_mat(mg, nrhs, &bcm).map_err(map_err)?;
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?
                    .into_any()
                    .unbind())
            }
            _ => Err(PyValueError::new_err(
                "b must be a 1D or 2D NumPy array matching the solver backend",
            )),
        }
    }

    /// Global Sylvester inertia ``(positive, negative, zero)`` from the last `factorize` call.
    #[getter]
    fn inertia(&self) -> (usize, usize, usize) {
        let i = match &self.inner {
            #[cfg(feature = "cuda")]
            MgLdltInner::CudaF32(s) => s.inertia(),
            #[cfg(feature = "cuda")]
            MgLdltInner::CudaF64(s) => s.inertia(),
            #[cfg(feature = "wgpu")]
            MgLdltInner::WgpuF32(s) => s.inertia(),
            #[cfg(feature = "wgpu-spirv")]
            MgLdltInner::WgpuF64(s) => s.inertia(),
        };
        (i.positive, i.negative, i.zero)
    }

    /// Matrix order ``n`` (number of rows and columns).
    #[getter]
    fn dim(&self) -> usize {
        self.n
    }

    /// Working scalar precision (``'float32'`` or ``'float64'``).
    #[getter]
    fn dtype(&self) -> &'static str {
        self.dtype.as_str()
    }

    /// Number of degrees of freedom in the top-level Nested Dissection Schur separator.
    #[getter]
    fn separator_size(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            MgLdltInner::CudaF32(s) => s.separator_size(),
            #[cfg(feature = "cuda")]
            MgLdltInner::CudaF64(s) => s.separator_size(),
            #[cfg(feature = "wgpu")]
            MgLdltInner::WgpuF32(s) => s.separator_size(),
            #[cfg(feature = "wgpu-spirv")]
            MgLdltInner::WgpuF64(s) => s.separator_size(),
        }
    }
}

// ============================================================================
// MultiGpuSparseLu
// ============================================================================

enum MgLuInner {
    #[cfg(feature = "cuda")]
    CudaF32(MultiGpuSparseLu<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(MultiGpuSparseLu<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(MultiGpuSparseLu<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(MultiGpuSparseLu<WgpuRuntime, f64>),
}

/// Multi-GPU direct sparse LU solver for general non-symmetric linear systems.
///
/// Solves ``A X = B`` and ``Aᵀ X = B`` for general non-symmetric sparse
/// matrices ``A`` distributed across multiple GPUs using Nested Dissection
/// domain decomposition on the symmetrized graph ``|A| + |Aᵀ|``, global
/// Hopcroft–Karp maximum-cardinality matching (to place large nonzeros onto
/// the diagonal), parallel subdomain sparse LU factorizations, and a
/// dense/batched Schur complement solve on the top-level separator.
///
/// Workflow: call `MultiGpuSparseLu.analyze` once for a sparsity pattern,
/// then `factorize` for each numeric matrix sharing that pattern, and `solve`
/// for one or more right-hand sides (with ``trans='N'`` or ``trans='T'``).
///
/// Attributes
/// ----------
/// dim : int
///     Matrix order ``n`` (number of rows and columns).
/// dtype : str
///     Working scalar precision (``'float32'`` or ``'float64'``).
/// separator_size : int
///     Number of degrees of freedom in the top-level Nested Dissection Schur
///     separator.
///
/// References
/// ----------
/// Smith, B., Bjørstad, P., & Gropp, W. (1996). *Domain Decomposition:
/// Parallel Multilevel Methods for Elliptic Partial Differential Equations*.
/// Cambridge University Press.
///
/// Toselli, A., & Widlund, O. (2005). *Domain Decomposition Methods —
/// Algorithms and Theory*. Springer.
#[pyclass(name = "MultiGpuSparseLu")]
pub struct PyMultiGpuSparseLu {
    inner: MgLuInner,
    n: usize,
    dtype: Dtype,
}

#[pymethods]
impl PyMultiGpuSparseLu {
    /// Perform multi-GPU Nested Dissection symbolic analysis for a general sparse matrix.
    ///
    /// Computes the optional global Hopcroft–Karp structural matching, builds
    /// the multi-GPU Nested Dissection separator tree, and analyzes each
    /// subdomain's local LU sparsity structure. Reusable across repeated
    /// `factorize` calls sharing the same sparsity pattern.
    ///
    /// Parameters
    /// ----------
    /// ctx : MultiGpuContext
    ///     Multi-GPU execution context defining participating devices.
    /// a : scipy.sparse.spmatrix or sparray
    ///     Square ``n × n`` general SciPy sparse matrix (converted via
    ///     ``a.tocsr()`` with sorted indices).
    /// ordering : str, default='amd'
    ///     Subdomain fill-reducing ordering: ``'amd'``, ``'colamd'``,
    ///     ``'nd'`` (aliases ``'nested_dissection'``, ``'nesteddissection'``),
    ///     or ``'natural'`` (alias ``'none'``).
    /// use_matching : bool, default=True
    ///     Whether to apply global Hopcroft–Karp bipartite matching to permute
    ///     nonzeros onto the diagonal before factorization.
    /// pivot_perturbation : float, default=0.0
    ///     Optional diagonal pivot perturbation threshold for guarding against
    ///     tiny or zero pivots during static pivoting.
    /// dtype : str, optional
    ///     Target scalar precision (``'float32'``/``'f32'`` or
    ///     ``'float64'``/``'f64'``). If ``None``, inferred from ``a.data`` and
    ///     `ctx.supports_f64`.
    ///
    /// Returns
    /// -------
    /// MultiGpuSparseLu
    ///     Symbolically analyzed non-symmetric solver ready for `factorize`.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `a` is not square, `ordering` is unknown, or `dtype` is invalid.
    /// RuntimeError
    ///     If ``float64`` is requested on a backend without FP64 support, or
    ///     if symbolic analysis fails.
    #[staticmethod]
    #[pyo3(signature = (ctx, a, ordering = "amd", use_matching = true, pivot_perturbation = 0.0, dtype = None))]
    fn analyze(
        ctx: &PyMultiGpuContext,
        a: &Bound<'_, PyAny>,
        ordering: &str,
        use_matching: bool,
        pivot_perturbation: f64,
        dtype: Option<&str>,
    ) -> PyResult<Self> {
        let ord = parse_ordering(ordering)?;
        let cfg = SparseLuConfig {
            use_matching,
            pivot_perturbation,
            ..SparseLuConfig::default()
        };
        let csr = extract_scipy_csr(a, dtype, ctx.supports_f64())?;
        match (ctx.inner.as_ref(), csr) {
            #[cfg(feature = "cuda")]
            (
                MgCtxInner::Cuda(mg),
                HostCsr::F32 {
                    n,
                    row_ptr,
                    col_ind,
                    ..
                },
            ) => {
                let s = MultiGpuSparseLu::<CudaRuntime, f32>::analyze(
                    mg, n, &row_ptr, &col_ind, ord, cfg,
                )
                .map_err(map_err)?;
                Ok(Self {
                    inner: MgLuInner::CudaF32(s),
                    n,
                    dtype: Dtype::F32,
                })
            }
            #[cfg(feature = "cuda")]
            (
                MgCtxInner::Cuda(mg),
                HostCsr::F64 {
                    n,
                    row_ptr,
                    col_ind,
                    ..
                },
            ) => {
                let s = MultiGpuSparseLu::<CudaRuntime, f64>::analyze(
                    mg, n, &row_ptr, &col_ind, ord, cfg,
                )
                .map_err(map_err)?;
                Ok(Self {
                    inner: MgLuInner::CudaF64(s),
                    n,
                    dtype: Dtype::F64,
                })
            }
            #[cfg(feature = "wgpu")]
            (
                MgCtxInner::Wgpu { ctx: mg, .. },
                HostCsr::F32 {
                    n,
                    row_ptr,
                    col_ind,
                    ..
                },
            ) => {
                let s = MultiGpuSparseLu::<WgpuRuntime, f32>::analyze(
                    mg, n, &row_ptr, &col_ind, ord, cfg,
                )
                .map_err(map_err)?;
                Ok(Self {
                    inner: MgLuInner::WgpuF32(s),
                    n,
                    dtype: Dtype::F32,
                })
            }
            #[cfg(feature = "wgpu-spirv")]
            (
                MgCtxInner::Wgpu {
                    ctx: mg,
                    spirv: true,
                },
                HostCsr::F64 {
                    n,
                    row_ptr,
                    col_ind,
                    ..
                },
            ) => {
                let s = MultiGpuSparseLu::<WgpuRuntime, f64>::analyze(
                    mg, n, &row_ptr, &col_ind, ord, cfg,
                )
                .map_err(map_err)?;
                Ok(Self {
                    inner: MgLuInner::WgpuF64(s),
                    n,
                    dtype: Dtype::F64,
                })
            }
            #[allow(unreachable_patterns)]
            _ => Err(PyRuntimeError::new_err(
                "backend/dtype combination not supported",
            )),
        }
    }

    /// Numerically factorize (or refactorize) the general sparse matrix across GPUs.
    ///
    /// Computes subdomain LU factorizations in parallel across the GPUs in
    /// `ctx`, assembles and factorizes the Schur complement on the top-level
    /// Nested Dissection separator, and caches the distributed factors for
    /// repeated `solve` calls.
    ///
    /// Parameters
    /// ----------
    /// ctx : MultiGpuContext
    ///     Multi-GPU context matching the backend used in `analyze`.
    /// a_or_values : scipy.sparse.spmatrix, sparray, or numpy.ndarray
    ///     Either a SciPy sparse matrix with the same sorted CSR pattern as
    ///     passed to `analyze`, or a 1D NumPy array of CSR nonzero values.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `ctx` backend does not match the solver backend or value array
    ///     extraction fails.
    /// RuntimeError
    ///     If the matrix is structurally or numerically singular or GPU
    ///     factorization fails.
    fn factorize(
        &mut self,
        ctx: &PyMultiGpuContext,
        a_or_values: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        match (&mut self.inner, ctx.inner.as_ref()) {
            #[cfg(feature = "cuda")]
            (MgLuInner::CudaF32(s), MgCtxInner::Cuda(mg)) => {
                let vals = extract_values_f32(a_or_values)?;
                s.factorize(mg, &vals).map_err(map_err)
            }
            #[cfg(feature = "cuda")]
            (MgLuInner::CudaF64(s), MgCtxInner::Cuda(mg)) => {
                let vals = extract_values_f64(a_or_values)?;
                s.factorize(mg, &vals).map_err(map_err)
            }
            #[cfg(feature = "wgpu")]
            (MgLuInner::WgpuF32(s), MgCtxInner::Wgpu { ctx: mg, .. }) => {
                let vals = extract_values_f32(a_or_values)?;
                s.factorize(mg, &vals).map_err(map_err)
            }
            #[cfg(feature = "wgpu-spirv")]
            (MgLuInner::WgpuF64(s), MgCtxInner::Wgpu { ctx: mg, .. }) => {
                let vals = extract_values_f64(a_or_values)?;
                s.factorize(mg, &vals).map_err(map_err)
            }
            #[allow(unreachable_patterns)]
            _ => Err(PyValueError::new_err(
                "MultiGpuContext backend does not match solver backend",
            )),
        }
    }

    /// Solve ``A X = B`` or ``Aᵀ X = B`` for 1D or 2D right-hand sides across GPUs.
    ///
    /// Uses the distributed LU factorization cached by the most recent
    /// `factorize` call. Supports both forward (``trans='N'``) and adjoint /
    /// transpose (``trans='T'``) solves for sensitivity analysis and adjoint
    /// PDE problems.
    ///
    /// Parameters
    /// ----------
    /// ctx : MultiGpuContext
    ///     Multi-GPU context matching the solver backend.
    /// b : numpy.ndarray
    ///     Right-hand side as a 1D array of shape ``(n,)`` or 2D array of
    ///     shape ``(n, nrhs)`` (cast to the solver's working dtype).
    /// trans : str, default='N'
    ///     Linear operator transpose mode: ``'N'`` (aliases ``'no'``,
    ///     ``'notrans'``, ``'no_trans'``) to solve ``A X = B``, or ``'T'``
    ///     (aliases ``'trans'``, ``'transpose'``) to solve ``Aᵀ X = B``
    ///     (case-insensitive).
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     Solution vector of shape ``(n,)`` or matrix of shape ``(n, nrhs)``
    ///     in the solver's working dtype.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `trans` is invalid, `b` is not 1D or 2D, or `ctx` backend does
    ///     not match the solver backend.
    /// RuntimeError
    ///     If `factorize` has not been called, dimensions do not match `dim`,
    ///     or GPU solve fails.
    #[pyo3(signature = (ctx, b, trans = "N"))]
    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        ctx: &PyMultiGpuContext,
        b: &Bound<'py, PyAny>,
        trans: &str,
    ) -> PyResult<Py<PyAny>> {
        let tr = parse_transpose(trans)?;
        let ndim: usize = b.getattr("ndim")?.extract()?;
        match (&mut self.inner, ctx.inner.as_ref(), ndim) {
            #[cfg(feature = "cuda")]
            (MgLuInner::CudaF32(s), MgCtxInner::Cuda(mg), 1) => {
                let bv = extract_f32_vec(b)?;
                let x = s.solve_op(mg, tr, &bv).map_err(map_err)?;
                Ok(x.into_pyarray(py).into_any().unbind())
            }
            #[cfg(feature = "cuda")]
            (MgLuInner::CudaF64(s), MgCtxInner::Cuda(mg), 1) => {
                let bv = extract_f64_vec(b)?;
                let x = s.solve_op(mg, tr, &bv).map_err(map_err)?;
                Ok(x.into_pyarray(py).into_any().unbind())
            }
            #[cfg(feature = "cuda")]
            (MgLuInner::CudaF32(s), MgCtxInner::Cuda(mg), 2) => {
                let (nrows, nrhs, bcm) = extract_col_major_f32(b)?;
                let xcm = s.solve_mat_op(mg, tr, nrhs, &bcm).map_err(map_err)?;
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?
                    .into_any()
                    .unbind())
            }
            #[cfg(feature = "cuda")]
            (MgLuInner::CudaF64(s), MgCtxInner::Cuda(mg), 2) => {
                let (nrows, nrhs, bcm) = extract_col_major_f64(b)?;
                let xcm = s.solve_mat_op(mg, tr, nrhs, &bcm).map_err(map_err)?;
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?
                    .into_any()
                    .unbind())
            }
            #[cfg(feature = "wgpu")]
            (MgLuInner::WgpuF32(s), MgCtxInner::Wgpu { ctx: mg, .. }, 1) => {
                let bv = extract_f32_vec(b)?;
                let x = s.solve_op(mg, tr, &bv).map_err(map_err)?;
                Ok(x.into_pyarray(py).into_any().unbind())
            }
            #[cfg(feature = "wgpu")]
            (MgLuInner::WgpuF32(s), MgCtxInner::Wgpu { ctx: mg, .. }, 2) => {
                let (nrows, nrhs, bcm) = extract_col_major_f32(b)?;
                let xcm = s.solve_mat_op(mg, tr, nrhs, &bcm).map_err(map_err)?;
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?
                    .into_any()
                    .unbind())
            }
            #[cfg(feature = "wgpu-spirv")]
            (MgLuInner::WgpuF64(s), MgCtxInner::Wgpu { ctx: mg, .. }, 1) => {
                let bv = extract_f64_vec(b)?;
                let x = s.solve_op(mg, tr, &bv).map_err(map_err)?;
                Ok(x.into_pyarray(py).into_any().unbind())
            }
            #[cfg(feature = "wgpu-spirv")]
            (MgLuInner::WgpuF64(s), MgCtxInner::Wgpu { ctx: mg, .. }, 2) => {
                let (nrows, nrhs, bcm) = extract_col_major_f64(b)?;
                let xcm = s.solve_mat_op(mg, tr, nrhs, &bcm).map_err(map_err)?;
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?
                    .into_any()
                    .unbind())
            }
            _ => Err(PyValueError::new_err(
                "b must be a 1D or 2D NumPy array matching the solver backend",
            )),
        }
    }

    /// Matrix order ``n`` (number of rows and columns).
    #[getter]
    fn dim(&self) -> usize {
        self.n
    }

    /// Working scalar precision (``'float32'`` or ``'float64'``).
    #[getter]
    fn dtype(&self) -> &'static str {
        self.dtype.as_str()
    }

    /// Number of degrees of freedom in the top-level Nested Dissection Schur separator.
    #[getter]
    fn separator_size(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            MgLuInner::CudaF32(s) => s.separator_size(),
            #[cfg(feature = "cuda")]
            MgLuInner::CudaF64(s) => s.separator_size(),
            #[cfg(feature = "wgpu")]
            MgLuInner::WgpuF32(s) => s.separator_size(),
            #[cfg(feature = "wgpu-spirv")]
            MgLuInner::WgpuF64(s) => s.separator_size(),
        }
    }
}

// ============================================================================
// Multi-GPU Distributed SpMV, SpMM & Krylov (cuSPARSE Mg Parity)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn run_spmv_typed<R: Backend, F: Scalar>(
    mg: &MultiGpuContext<R>,
    n: usize,
    rp: &[i32],
    ci: &[i32],
    vals: &[F],
    alpha: F,
    x: &[F],
    beta: F,
    y_init: &[F],
) -> PyResult<Vec<F>> {
    let p = mg.num_devices();
    let outs = mg
        .run_spmd(|rank, client, comm| {
            let part = RowPartition::uniform(n, rank, p)?;
            let a_dist =
                DistributedCsrMatrix::from_global_csr_host(client, comm, n, n, rp, ci, vals)?;
            let x_dist = DistributedVec::from_global_host(client, part.clone(), x)?;
            let mut y_dist = DistributedVec::from_global_host(client, part, y_init)?;
            dist_csr_spmv(client, comm, alpha, &a_dist, &x_dist, beta, &mut y_dist)?;
            let g = y_dist.gather_global(client, comm)?;
            Ok(if rank == 0 { Some(g) } else { None })
        })
        .map_err(map_err)?;
    Ok(outs.into_iter().next().flatten().unwrap_or_default())
}

#[allow(clippy::too_many_arguments)]
fn run_spmm_typed<R: Backend, F: Scalar>(
    mg: &MultiGpuContext<R>,
    n: usize,
    nrhs: usize,
    rp: &[i32],
    ci: &[i32],
    vals: &[F],
    alpha: F,
    b_cm: &[F],
    beta: F,
    c_cm: &[F],
) -> PyResult<Vec<F>> {
    let p = mg.num_devices();
    let outs = mg
        .run_spmd(|rank, client, comm| {
            let part = RowPartition::uniform(n, rank, p)?;
            let a_dist =
                DistributedCsrMatrix::from_global_csr_host(client, comm, n, n, rp, ci, vals)?;
            let b_dist =
                DistributedDenseMatrix::from_global_col_major(client, part.clone(), nrhs, b_cm)?;
            let mut c_dist =
                DistributedDenseMatrix::from_global_col_major(client, part, nrhs, c_cm)?;
            dist_csr_spmm(client, comm, alpha, &a_dist, &b_dist, beta, &mut c_dist)?;
            let g = c_dist.gather_global_col_major(client, comm)?;
            Ok(if rank == 0 { Some(g) } else { None })
        })
        .map_err(map_err)?;
    Ok(outs.into_iter().next().flatten().unwrap_or_default())
}

#[allow(clippy::too_many_arguments)]
fn run_krylov_typed<R: Backend, F: Scalar>(
    mg: &MultiGpuContext<R>,
    solver_kind: u8, // 0=PCG, 1=GMRES, 2=BiCGSTAB
    precond: PrecondChoice,
    n: usize,
    rp: &[i32],
    ci: &[i32],
    vals: &[F],
    b: &[F],
    x0: &[F],
    icfg: IterativeConfig,
    gcfg: GmresConfig,
) -> PyResult<(Vec<F>, PySolveReport)> {
    let p = mg.num_devices();
    let outs = mg
        .run_spmd(|rank, client, comm| {
            let part = RowPartition::uniform(n, rank, p)?;
            let a_dist =
                DistributedCsrMatrix::from_global_csr_host(client, comm, n, n, rp, ci, vals)?;
            let b_dist = DistributedVec::from_global_host(client, part.clone(), b)?;
            let mut x_dist = DistributedVec::from_global_host(client, part, x0)?;

            let rep = match precond {
                PrecondChoice::Identity => {
                    let m = DistIdentityPreconditioner;
                    match solver_kind {
                        0 => dist_pcg_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, icfg)?,
                        1 => {
                            dist_gmres_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, gcfg)?
                        }
                        _ => dist_bicgstab_solve(
                            client,
                            comm,
                            &a_dist,
                            &m,
                            &b_dist,
                            &mut x_dist,
                            icfg,
                        )?,
                    }
                }
                PrecondChoice::Jacobi => {
                    let m = DistJacobiPreconditioner::from_distributed_csr(client, &a_dist)?;
                    match solver_kind {
                        0 => dist_pcg_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, icfg)?,
                        1 => {
                            dist_gmres_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, gcfg)?
                        }
                        _ => dist_bicgstab_solve(
                            client,
                            comm,
                            &a_dist,
                            &m,
                            &b_dist,
                            &mut x_dist,
                            icfg,
                        )?,
                    }
                }
                PrecondChoice::BlockJacobi(bj) => {
                    let m =
                        DistBlockJacobiPreconditioner::from_distributed_csr(client, &a_dist, bj)?;
                    match solver_kind {
                        0 => dist_pcg_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, icfg)?,
                        1 => {
                            dist_gmres_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, gcfg)?
                        }
                        _ => dist_bicgstab_solve(
                            client,
                            comm,
                            &a_dist,
                            &m,
                            &b_dist,
                            &mut x_dist,
                            icfg,
                        )?,
                    }
                }
                PrecondChoice::Ras => {
                    let m = DistRasPreconditioner::from_distributed_csr(client, comm, &a_dist)?;
                    match solver_kind {
                        0 => dist_pcg_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, icfg)?,
                        1 => {
                            dist_gmres_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, gcfg)?
                        }
                        _ => dist_bicgstab_solve(
                            client,
                            comm,
                            &a_dist,
                            &m,
                            &b_dist,
                            &mut x_dist,
                            icfg,
                        )?,
                    }
                }
            };
            let xg = x_dist.gather_global(client, comm)?;
            Ok(if rank == 0 { Some((xg, rep)) } else { None })
        })
        .map_err(map_err)?;
    let (xg, rep) = outs.into_iter().next().flatten().unwrap();
    Ok((xg, PySolveReport::from(rep)))
}

/// Multi-GPU 1D row-partitioned sparse matrix-vector multiply: ``y = α A x + β y``.
///
/// Uniformly partitions the rows of sparse matrix ``A`` and vectors ``x, y``
/// across all GPUs in `ctx`, performs halo exchange of off-rank entries of
/// ``x``, executes local CSR SpMV concurrently on each GPU, and gathers the
/// global result vector back to host memory.
///
/// Parameters
/// ----------
/// ctx : MultiGpuContext
///     Multi-GPU execution context defining participating devices.
/// a : scipy.sparse.spmatrix or sparray
///     Square ``n × n`` SciPy sparse matrix (converted via ``a.tocsr()`` with
///     sorted indices).
/// x : numpy.ndarray
///     1D input vector of length ``n``.
/// alpha : float, default=1.0
///     Scalar multiplier ``α`` applied to ``A x``.
/// beta : float, default=0.0
///     Scalar multiplier ``β`` applied to initial vector `y`.
/// y : numpy.ndarray, optional
///     Optional 1D initial vector of length ``n`` (defaults to zeros when
///     ``None``).
/// dtype : str, optional
///     Target scalar precision (``'float32'``/``'f32'`` or
///     ``'float64'``/``'f64'``). If ``None``, inferred from ``a.data`` and
///     `ctx.supports_f64`.
///
/// Returns
/// -------
/// numpy.ndarray
///     1D NumPy array of shape ``(n,)`` containing ``α A x + β y`` in the
///     chosen working precision.
///
/// Raises
/// ------
/// ValueError
///     If `a` is not square, `dtype` is invalid, or vector extraction fails.
/// RuntimeError
///     If ``float64`` is requested on a backend without FP64 support, vector
///     lengths do not match ``n``, or distributed GPU execution fails.
///
/// References
/// ----------
/// Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
/// SIAM.
#[pyfunction]
#[pyo3(signature = (ctx, a, x, alpha = 1.0, beta = 0.0, y = None, dtype = None))]
#[allow(clippy::too_many_arguments)]
fn mg_csr_spmv<'py>(
    py: Python<'py>,
    ctx: &PyMultiGpuContext,
    a: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    alpha: f64,
    beta: f64,
    y: Option<&Bound<'py, PyAny>>,
    dtype: Option<&str>,
) -> PyResult<Py<PyAny>> {
    let csr = extract_scipy_csr(a, dtype, ctx.supports_f64())?;
    match (ctx.inner.as_ref(), csr) {
        #[cfg(feature = "cuda")]
        (
            MgCtxInner::Cuda(mg),
            HostCsr::F32 {
                n,
                row_ptr,
                col_ind,
                values,
            },
        ) => {
            let xv = extract_f32_vec(x)?;
            let yv = match y {
                Some(arr) => extract_f32_vec(arr)?,
                None => vec![0.0f32; n],
            };
            let out = run_spmv_typed(
                mg,
                n,
                &row_ptr,
                &col_ind,
                &values,
                alpha as f32,
                &xv,
                beta as f32,
                &yv,
            )?;
            Ok(PyArray1::from_vec(py, out).into_any().unbind())
        }
        #[cfg(feature = "cuda")]
        (
            MgCtxInner::Cuda(mg),
            HostCsr::F64 {
                n,
                row_ptr,
                col_ind,
                values,
            },
        ) => {
            let xv = extract_f64_vec(x)?;
            let yv = match y {
                Some(arr) => extract_f64_vec(arr)?,
                None => vec![0.0f64; n],
            };
            let out = run_spmv_typed(mg, n, &row_ptr, &col_ind, &values, alpha, &xv, beta, &yv)?;
            Ok(PyArray1::from_vec(py, out).into_any().unbind())
        }
        #[cfg(feature = "wgpu")]
        (
            MgCtxInner::Wgpu { ctx: mg, .. },
            HostCsr::F32 {
                n,
                row_ptr,
                col_ind,
                values,
            },
        ) => {
            let xv = extract_f32_vec(x)?;
            let yv = match y {
                Some(arr) => extract_f32_vec(arr)?,
                None => vec![0.0f32; n],
            };
            let out = run_spmv_typed(
                mg,
                n,
                &row_ptr,
                &col_ind,
                &values,
                alpha as f32,
                &xv,
                beta as f32,
                &yv,
            )?;
            Ok(PyArray1::from_vec(py, out).into_any().unbind())
        }
        #[cfg(feature = "wgpu-spirv")]
        (
            MgCtxInner::Wgpu {
                ctx: mg,
                spirv: true,
            },
            HostCsr::F64 {
                n,
                row_ptr,
                col_ind,
                values,
            },
        ) => {
            let xv = extract_f64_vec(x)?;
            let yv = match y {
                Some(arr) => extract_f64_vec(arr)?,
                None => vec![0.0f64; n],
            };
            let out = run_spmv_typed(mg, n, &row_ptr, &col_ind, &values, alpha, &xv, beta, &yv)?;
            Ok(PyArray1::from_vec(py, out).into_any().unbind())
        }
        #[allow(unreachable_patterns)]
        _ => Err(PyRuntimeError::new_err(
            "backend/dtype combination not supported",
        )),
    }
}

/// Multi-GPU 1D row-partitioned sparse matrix–dense matrix multiply: ``C = α A B + β C``.
///
/// Uniformly partitions the rows of sparse matrix ``A`` and dense matrices
/// ``B, C`` across all GPUs in `ctx`, performs halo exchange of off-rank rows
/// of ``B``, runs local CSR SpMM concurrently on each GPU, and gathers the
/// global dense matrix result back to host memory. Useful for block Krylov
/// solvers, subspace iteration, and graph neural network message passing.
///
/// Parameters
/// ----------
/// ctx : MultiGpuContext
///     Multi-GPU execution context defining participating devices.
/// a : scipy.sparse.spmatrix or sparray
///     Square ``n × n`` SciPy sparse matrix (converted via ``a.tocsr()`` with
///     sorted indices).
/// b : numpy.ndarray
///     2D input dense matrix of shape ``(n, nrhs)``.
/// alpha : float, default=1.0
///     Scalar multiplier ``α`` applied to ``A B``.
/// beta : float, default=0.0
///     Scalar multiplier ``β`` applied to initial matrix `c`.
/// c : numpy.ndarray, optional
///     Optional 2D initial matrix of shape ``(n, nrhs)`` (defaults to zeros
///     when ``None``).
/// dtype : str, optional
///     Target scalar precision (``'float32'``/``'f32'`` or
///     ``'float64'``/``'f64'``). If ``None``, inferred from ``a.data`` and
///     `ctx.supports_f64`.
///
/// Returns
/// -------
/// numpy.ndarray
///     2D NumPy array of shape ``(n, nrhs)`` containing ``α A B + β C`` in the
///     chosen working precision.
///
/// Raises
/// ------
/// ValueError
///     If `a` is not square, `dtype` is invalid, or dense matrix extraction
///     fails.
/// RuntimeError
///     If ``float64`` is requested on a backend without FP64 support, matrix
///     dimensions mismatch, or distributed GPU execution fails.
///
/// References
/// ----------
/// Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
/// SIAM.
#[pyfunction]
#[pyo3(signature = (ctx, a, b, alpha = 1.0, beta = 0.0, c = None, dtype = None))]
#[allow(clippy::too_many_arguments)]
fn mg_csr_spmm<'py>(
    py: Python<'py>,
    ctx: &PyMultiGpuContext,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    alpha: f64,
    beta: f64,
    c: Option<&Bound<'py, PyAny>>,
    dtype: Option<&str>,
) -> PyResult<Py<PyAny>> {
    let csr = extract_scipy_csr(a, dtype, ctx.supports_f64())?;
    match (ctx.inner.as_ref(), csr) {
        #[cfg(feature = "cuda")]
        (
            MgCtxInner::Cuda(mg),
            HostCsr::F32 {
                n,
                row_ptr,
                col_ind,
                values,
            },
        ) => {
            let (nrows, nrhs, bcm) = extract_col_major_f32(b)?;
            let ccm = match c {
                Some(arr) => extract_col_major_f32(arr)?.2,
                None => vec![0.0f32; nrows * nrhs],
            };
            let out = run_spmm_typed(
                mg,
                n,
                nrhs,
                &row_ptr,
                &col_ind,
                &values,
                alpha as f32,
                &bcm,
                beta as f32,
                &ccm,
            )?;
            Ok(col_major_to_pyarray2(py, nrows, nrhs, &out)?
                .into_any()
                .unbind())
        }
        #[cfg(feature = "cuda")]
        (
            MgCtxInner::Cuda(mg),
            HostCsr::F64 {
                n,
                row_ptr,
                col_ind,
                values,
            },
        ) => {
            let (nrows, nrhs, bcm) = extract_col_major_f64(b)?;
            let ccm = match c {
                Some(arr) => extract_col_major_f64(arr)?.2,
                None => vec![0.0f64; nrows * nrhs],
            };
            let out = run_spmm_typed(
                mg, n, nrhs, &row_ptr, &col_ind, &values, alpha, &bcm, beta, &ccm,
            )?;
            Ok(col_major_to_pyarray2(py, nrows, nrhs, &out)?
                .into_any()
                .unbind())
        }
        #[cfg(feature = "wgpu")]
        (
            MgCtxInner::Wgpu { ctx: mg, .. },
            HostCsr::F32 {
                n,
                row_ptr,
                col_ind,
                values,
            },
        ) => {
            let (nrows, nrhs, bcm) = extract_col_major_f32(b)?;
            let ccm = match c {
                Some(arr) => extract_col_major_f32(arr)?.2,
                None => vec![0.0f32; nrows * nrhs],
            };
            let out = run_spmm_typed(
                mg,
                n,
                nrhs,
                &row_ptr,
                &col_ind,
                &values,
                alpha as f32,
                &bcm,
                beta as f32,
                &ccm,
            )?;
            Ok(col_major_to_pyarray2(py, nrows, nrhs, &out)?
                .into_any()
                .unbind())
        }
        #[cfg(feature = "wgpu-spirv")]
        (
            MgCtxInner::Wgpu {
                ctx: mg,
                spirv: true,
            },
            HostCsr::F64 {
                n,
                row_ptr,
                col_ind,
                values,
            },
        ) => {
            let (nrows, nrhs, bcm) = extract_col_major_f64(b)?;
            let ccm = match c {
                Some(arr) => extract_col_major_f64(arr)?.2,
                None => vec![0.0f64; nrows * nrhs],
            };
            let out = run_spmm_typed(
                mg, n, nrhs, &row_ptr, &col_ind, &values, alpha, &bcm, beta, &ccm,
            )?;
            Ok(col_major_to_pyarray2(py, nrows, nrhs, &out)?
                .into_any()
                .unbind())
        }
        #[allow(unreachable_patterns)]
        _ => Err(PyRuntimeError::new_err(
            "backend/dtype combination not supported",
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_krylov<'py>(
    py: Python<'py>,
    solver_kind: u8,
    ctx: &PyMultiGpuContext,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    precond: &str,
    x0: Option<&Bound<'py, PyAny>>,
    icfg: IterativeConfig,
    gcfg: GmresConfig,
    dtype: Option<&str>,
) -> PyResult<(Py<PyAny>, PySolveReport)> {
    let pk = parse_dist_precond(precond)?;
    let csr = extract_scipy_csr(a, dtype, ctx.supports_f64())?;
    match (ctx.inner.as_ref(), csr) {
        #[cfg(feature = "cuda")]
        (
            MgCtxInner::Cuda(mg),
            HostCsr::F32 {
                n,
                row_ptr,
                col_ind,
                values,
            },
        ) => {
            let bv = extract_f32_vec(b)?;
            let xv = match x0 {
                Some(arr) => extract_f32_vec(arr)?,
                None => vec![0.0f32; n],
            };
            let (out, rep) = run_krylov_typed(
                mg,
                solver_kind,
                pk,
                n,
                &row_ptr,
                &col_ind,
                &values,
                &bv,
                &xv,
                icfg,
                gcfg,
            )?;
            Ok((PyArray1::from_vec(py, out).into_any().unbind(), rep))
        }
        #[cfg(feature = "cuda")]
        (
            MgCtxInner::Cuda(mg),
            HostCsr::F64 {
                n,
                row_ptr,
                col_ind,
                values,
            },
        ) => {
            let bv = extract_f64_vec(b)?;
            let xv = match x0 {
                Some(arr) => extract_f64_vec(arr)?,
                None => vec![0.0f64; n],
            };
            let (out, rep) = run_krylov_typed(
                mg,
                solver_kind,
                pk,
                n,
                &row_ptr,
                &col_ind,
                &values,
                &bv,
                &xv,
                icfg,
                gcfg,
            )?;
            Ok((PyArray1::from_vec(py, out).into_any().unbind(), rep))
        }
        #[cfg(feature = "wgpu")]
        (
            MgCtxInner::Wgpu { ctx: mg, .. },
            HostCsr::F32 {
                n,
                row_ptr,
                col_ind,
                values,
            },
        ) => {
            let bv = extract_f32_vec(b)?;
            let xv = match x0 {
                Some(arr) => extract_f32_vec(arr)?,
                None => vec![0.0f32; n],
            };
            let (out, rep) = run_krylov_typed(
                mg,
                solver_kind,
                pk,
                n,
                &row_ptr,
                &col_ind,
                &values,
                &bv,
                &xv,
                icfg,
                gcfg,
            )?;
            Ok((PyArray1::from_vec(py, out).into_any().unbind(), rep))
        }
        #[cfg(feature = "wgpu-spirv")]
        (
            MgCtxInner::Wgpu {
                ctx: mg,
                spirv: true,
            },
            HostCsr::F64 {
                n,
                row_ptr,
                col_ind,
                values,
            },
        ) => {
            let bv = extract_f64_vec(b)?;
            let xv = match x0 {
                Some(arr) => extract_f64_vec(arr)?,
                None => vec![0.0f64; n],
            };
            let (out, rep) = run_krylov_typed(
                mg,
                solver_kind,
                pk,
                n,
                &row_ptr,
                &col_ind,
                &values,
                &bv,
                &xv,
                icfg,
                gcfg,
            )?;
            Ok((PyArray1::from_vec(py, out).into_any().unbind(), rep))
        }
        #[allow(unreachable_patterns)]
        _ => Err(PyRuntimeError::new_err(
            "backend/dtype combination not supported",
        )),
    }
}

/// Solve a sparse SPD linear system ``A x = b`` via multi-GPU distributed PCG.
///
/// Runs Preconditioned Conjugate Gradient across all GPUs in `ctx` using a 1D
/// uniform row partition of ``A``, halo-exchanged distributed SpMV, all-reduce
/// inner products, and a distributed domain-decomposition preconditioner.
///
/// Parameters
/// ----------
/// ctx : MultiGpuContext
///     Multi-GPU execution context defining participating devices.
/// a : scipy.sparse.spmatrix or sparray
///     Square ``n × n`` symmetric positive definite SciPy sparse matrix
///     (converted via ``a.tocsr()`` with sorted indices).
/// b : numpy.ndarray
///     1D right-hand-side vector of length ``n``.
/// precond : str, default='block_jacobi_cholesky'
///     Distributed preconditioner (case-insensitive):
///     - ``'none'`` (alias ``'identity'``): unpreconditioned CG.
///     - ``'jacobi'`` (alias ``'diag'``): diagonal Jacobi scaling.
///     - ``'block_jacobi_ic0'`` (aliases ``'bj_ic0'``, ``'ic0'``): subdomain
///       incomplete Cholesky IC(0).
///     - ``'block_jacobi_ilu0'`` (aliases ``'bj_ilu0'``, ``'ilu0'``):
///       subdomain ILU(0).
///     - ``'block_jacobi_cholesky'`` (aliases ``'bj_cholesky'``,
///       ``'cholesky'``): exact subdomain sparse Cholesky (recommended SPD
///       default).
///     - ``'block_jacobi_lu'`` (aliases ``'bj_lu'``, ``'lu'``): exact
///       subdomain sparse LU.
///     - ``'ras'`` (alias ``'schwarz'``): 1-layer Restricted Additive Schwarz
///       (note: RAS is non-symmetric; prefer symmetric preconditioners for
///       PCG).
/// x0 : numpy.ndarray, optional
///     Optional 1D initial guess of length ``n`` (defaults to zeros).
/// max_iters : int, default=1000
///     Maximum number of PCG iterations.
/// rtol : float, default=1e-8
///     Relative residual convergence tolerance ``‖b - A x‖₂ / ‖b‖₂``.
/// atol : float, default=0.0
///     Absolute residual convergence tolerance ``‖b - A x‖₂``.
/// dtype : str, optional
///     Target scalar precision (``'float32'``/``'f32'`` or
///     ``'float64'``/``'f64'``). If ``None``, inferred from ``a.data`` and
///     `ctx.supports_f64`.
///
/// Returns
/// -------
/// tuple of (numpy.ndarray, SolveReport)
///     ``(x, report)`` where `x` is the 1D NumPy solution array of shape
///     ``(n,)`` and `report` contains convergence status, iteration count, and
///     final residual norms.
///
/// Raises
/// ------
/// ValueError
///     If `precond` or `dtype` is invalid, `a` is not square, or vector
///     extraction fails.
/// RuntimeError
///     If ``float64`` is requested on a backend without FP64 support,
///     preconditioner setup fails, or distributed GPU execution fails.
///
/// References
/// ----------
/// Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
/// SIAM.
///
/// Smith, B., Bjørstad, P., & Gropp, W. (1996). *Domain Decomposition:
/// Parallel Multilevel Methods for Elliptic Partial Differential Equations*.
/// Cambridge University Press.
#[pyfunction]
#[pyo3(signature = (ctx, a, b, precond = "block_jacobi_cholesky", x0 = None, max_iters = 1000, rtol = 1e-8, atol = 0.0, dtype = None))]
#[allow(clippy::too_many_arguments)]
fn mg_pcg_solve<'py>(
    py: Python<'py>,
    ctx: &PyMultiGpuContext,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    precond: &str,
    x0: Option<&Bound<'py, PyAny>>,
    max_iters: usize,
    rtol: f64,
    atol: f64,
    dtype: Option<&str>,
) -> PyResult<(Py<PyAny>, PySolveReport)> {
    let icfg = IterativeConfig {
        max_iters,
        rtol,
        atol,
        check_interval: 1,
    };
    dispatch_krylov(
        py,
        0,
        ctx,
        a,
        b,
        precond,
        x0,
        icfg,
        GmresConfig::default(),
        dtype,
    )
}

/// Solve a general non-symmetric sparse linear system ``A x = b`` via
/// multi-GPU distributed Restarted GMRES(m).
///
/// Uses a 1D row-partitioned sparse matrix across all GPUs in `ctx`,
/// communication-avoiding single-collective CGS2 Arnoldi orthogonalization,
/// and a distributed domain-decomposition preconditioner (defaulting to
/// 1-layer Restricted Additive Schwarz, Cai & Sarkis 1999).
///
/// Parameters
/// ----------
/// ctx : MultiGpuContext
///     Multi-GPU execution context defining participating devices.
/// a : scipy.sparse.spmatrix or sparray
///     Square ``n × n`` general SciPy sparse matrix (converted via
///     ``a.tocsr()`` with sorted indices).
/// b : numpy.ndarray
///     1D right-hand-side vector of length ``n``.
/// precond : str, default='ras'
///     Distributed preconditioner (case-insensitive): ``'ras'`` (alias
///     ``'schwarz'``), ``'none'`` (alias ``'identity'``), ``'jacobi'`` (alias
///     ``'diag'``), ``'block_jacobi_ic0'`` (``'bj_ic0'``, ``'ic0'``),
///     ``'block_jacobi_ilu0'`` (``'bj_ilu0'``, ``'ilu0'``),
///     ``'block_jacobi_cholesky'`` (``'bj_cholesky'``, ``'cholesky'``), or
///     ``'block_jacobi_lu'`` (``'bj_lu'``, ``'lu'``).
/// x0 : numpy.ndarray, optional
///     Optional 1D initial guess of length ``n`` (defaults to zeros).
/// max_iters : int, default=1000
///     Maximum total Arnoldi iterations across all restarts.
/// restart : int, default=30
///     Krylov subspace restart dimension ``m >= 1``.
/// rtol : float, default=1e-8
///     Relative residual convergence tolerance ``‖b - A x‖₂ / ‖b‖₂``.
/// atol : float, default=0.0
///     Absolute residual convergence tolerance ``‖b - A x‖₂``.
/// reorthogonalize : bool, default=True
///     Whether to perform a second Classical Gram–Schmidt pass (CGS2) for
///     near-machine-precision orthogonality of the Arnoldi basis.
/// dtype : str, optional
///     Target scalar precision (``'float32'``/``'f32'`` or
///     ``'float64'``/``'f64'``). If ``None``, inferred from ``a.data`` and
///     `ctx.supports_f64`.
///
/// Returns
/// -------
/// tuple of (numpy.ndarray, SolveReport)
///     ``(x, report)`` where `x` is the 1D NumPy solution array of shape
///     ``(n,)`` and `report` contains convergence diagnostics.
///
/// Raises
/// ------
/// ValueError
///     If `precond` or `dtype` is invalid, `a` is not square, or vector
///     extraction fails.
/// RuntimeError
///     If ``float64`` is requested on a backend without FP64 support,
///     preconditioner setup fails, or distributed GPU execution fails.
///
/// References
/// ----------
/// Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
/// SIAM.
///
/// Cai, X.-C., & Sarkis, M. (1999). "A restricted additive Schwarz
/// preconditioner for general sparse linear systems." *SIAM Journal on
/// Scientific Computing*, 21(2), 792–797.
///
/// Toselli, A., & Widlund, O. (2005). *Domain Decomposition Methods —
/// Algorithms and Theory*. Springer.
#[pyfunction]
#[pyo3(signature = (ctx, a, b, precond = "ras", x0 = None, max_iters = 1000, restart = 30, rtol = 1e-8, atol = 0.0, reorthogonalize = true, dtype = None))]
#[allow(clippy::too_many_arguments)]
fn mg_gmres_solve<'py>(
    py: Python<'py>,
    ctx: &PyMultiGpuContext,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    precond: &str,
    x0: Option<&Bound<'py, PyAny>>,
    max_iters: usize,
    restart: usize,
    rtol: f64,
    atol: f64,
    reorthogonalize: bool,
    dtype: Option<&str>,
) -> PyResult<(Py<PyAny>, PySolveReport)> {
    let gcfg = GmresConfig {
        max_iters,
        restart: restart.max(1),
        rtol,
        atol,
        reorthogonalize,
    };
    dispatch_krylov(
        py,
        1,
        ctx,
        a,
        b,
        precond,
        x0,
        IterativeConfig::default(),
        gcfg,
        dtype,
    )
}

/// Solve a general non-symmetric sparse linear system ``A x = b`` via
/// multi-GPU distributed Preconditioned BiCGSTAB.
///
/// Runs short-recurrence Bi-Conjugate Gradient Stabilized iterations across
/// all GPUs in `ctx` with constant memory overhead per iteration (unlike
/// restarted GMRES), using halo-exchanged distributed SpMV and a distributed
/// domain-decomposition preconditioner.
///
/// Parameters
/// ----------
/// ctx : MultiGpuContext
///     Multi-GPU execution context defining participating devices.
/// a : scipy.sparse.spmatrix or sparray
///     Square ``n × n`` general SciPy sparse matrix (converted via
///     ``a.tocsr()`` with sorted indices).
/// b : numpy.ndarray
///     1D right-hand-side vector of length ``n``.
/// precond : str, default='block_jacobi_ilu0'
///     Distributed preconditioner (case-insensitive):
///     ``'block_jacobi_ilu0'`` (aliases ``'bj_ilu0'``, ``'ilu0'``),
///     ``'block_jacobi_lu'`` (``'bj_lu'``, ``'lu'``), ``'ras'``
///     (``'schwarz'``), ``'block_jacobi_ic0'`` (``'bj_ic0'``, ``'ic0'``),
///     ``'block_jacobi_cholesky'`` (``'bj_cholesky'``, ``'cholesky'``),
///     ``'jacobi'`` (``'diag'``), or ``'none'`` (``'identity'``).
/// x0 : numpy.ndarray, optional
///     Optional 1D initial guess of length ``n`` (defaults to zeros).
/// max_iters : int, default=1000
///     Maximum number of BiCGSTAB iterations.
/// rtol : float, default=1e-8
///     Relative residual convergence tolerance ``‖b - A x‖₂ / ‖b‖₂``.
/// atol : float, default=0.0
///     Absolute residual convergence tolerance ``‖b - A x‖₂``.
/// dtype : str, optional
///     Target scalar precision (``'float32'``/``'f32'`` or
///     ``'float64'``/``'f64'``). If ``None``, inferred from ``a.data`` and
///     `ctx.supports_f64`.
///
/// Returns
/// -------
/// tuple of (numpy.ndarray, SolveReport)
///     ``(x, report)`` where `x` is the 1D NumPy solution array of shape
///     ``(n,)`` and `report` contains convergence diagnostics.
///
/// Raises
/// ------
/// ValueError
///     If `precond` or `dtype` is invalid, `a` is not square, or vector
///     extraction fails.
/// RuntimeError
///     If ``float64`` is requested on a backend without FP64 support,
///     preconditioner setup fails, or distributed GPU execution fails.
///
/// References
/// ----------
/// Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
/// SIAM.
///
/// Cai, X.-C., & Sarkis, M. (1999). "A restricted additive Schwarz
/// preconditioner for general sparse linear systems." *SIAM Journal on
/// Scientific Computing*, 21(2), 792–797.
#[pyfunction]
#[pyo3(signature = (ctx, a, b, precond = "block_jacobi_ilu0", x0 = None, max_iters = 1000, rtol = 1e-8, atol = 0.0, dtype = None))]
#[allow(clippy::too_many_arguments)]
fn mg_bicgstab_solve<'py>(
    py: Python<'py>,
    ctx: &PyMultiGpuContext,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    precond: &str,
    x0: Option<&Bound<'py, PyAny>>,
    max_iters: usize,
    rtol: f64,
    atol: f64,
    dtype: Option<&str>,
) -> PyResult<(Py<PyAny>, PySolveReport)> {
    let icfg = IterativeConfig {
        max_iters,
        rtol,
        atol,
        check_interval: 1,
    };
    dispatch_krylov(
        py,
        2,
        ctx,
        a,
        b,
        precond,
        x0,
        icfg,
        GmresConfig::default(),
        dtype,
    )
}

/// Register all Multi-GPU & distributed symbols into the `_libresparse` Python module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMultiGpuContext>()?;
    m.add_class::<PyMultiGpuSparseCholesky>()?;
    m.add_class::<PyMultiGpuSparseLdlt>()?;
    m.add_class::<PyMultiGpuSparseLu>()?;
    m.add_function(wrap_pyfunction!(py_cuda_device_count, m)?)?;
    m.add_function(wrap_pyfunction!(py_cuda_peer_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(py_mpi_is_available, m)?)?;
    m.add_function(wrap_pyfunction!(mg_csr_spmv, m)?)?;
    m.add_function(wrap_pyfunction!(mg_csr_spmm, m)?)?;
    m.add_function(wrap_pyfunction!(mg_pcg_solve, m)?)?;
    m.add_function(wrap_pyfunction!(mg_gmres_solve, m)?)?;
    m.add_function(wrap_pyfunction!(mg_bicgstab_solve, m)?)?;
    Ok(())
}
