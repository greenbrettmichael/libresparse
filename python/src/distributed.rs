//! PyO3 Python bindings for Multi-GPU & Distributed Linear Algebra
//! (`cuDSS MG` & `cuSPARSE Mg` parity).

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

/// Return the number of visible CUDA GPUs on this host (or 0 if CUDA is unavailable).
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

/// Return the `n x n` CUDA peer-to-peer (NVLink / PCIe P2P) accessibility matrix.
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

/// Return `True` if a system `libmpi.so` library can be dynamically loaded at runtime.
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

/// Multi-GPU execution context managing `P >= 1` devices and an in-process communicator
/// (with automatic CUDA NVLink/PCIe P2P fast path when multiple distinct CUDA GPUs are present).
#[pyclass(name = "MultiGpuContext")]
#[derive(Clone)]
pub struct PyMultiGpuContext {
    inner: Arc<MgCtxInner>,
}

#[pymethods]
impl PyMultiGpuContext {
    /// Create a CUDA multi-GPU context over the given device ordinals (e.g. `[0, 1]`).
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

    /// Create a CUDA multi-GPU context using all visible NVIDIA GPUs on this host.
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

    /// Create a WGPU multi-rank context with `num_devices` ranks on `DiscreteGpu(0)`.
    #[staticmethod]
    fn from_wgpu(num_devices: usize) -> PyResult<Self> {
        #[cfg(feature = "wgpu")]
        {
            let devices = vec![WgpuDevice::DiscreteGpu(0); num_devices];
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

    /// Automatically pick the best available backend (CUDA preferred, else WGPU) with `num_devices` ranks.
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

    #[getter]
    fn num_devices(&self) -> usize {
        match self.inner.as_ref() {
            #[cfg(feature = "cuda")]
            MgCtxInner::Cuda(c) => c.num_devices(),
            #[cfg(feature = "wgpu")]
            MgCtxInner::Wgpu { ctx, .. } => ctx.num_devices(),
        }
    }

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

    #[getter]
    fn supports_f64(&self) -> bool {
        match self.inner.as_ref() {
            #[cfg(feature = "cuda")]
            MgCtxInner::Cuda(_) => true,
            #[cfg(feature = "wgpu")]
            MgCtxInner::Wgpu { spirv, .. } => *spirv,
        }
    }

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
#[pyclass(name = "MultiGpuSparseCholesky")]
pub struct PyMultiGpuSparseCholesky {
    inner: MgCholInner,
    n: usize,
    dtype: Dtype,
}

#[pymethods]
impl PyMultiGpuSparseCholesky {
    /// Perform Nested Dissection symbolic analysis across all GPUs in `ctx`.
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

    /// Numerically factorize (or refactorize) the SPD matrix from a SciPy sparse matrix or 1D `values` array.
    fn factorize(&mut self, ctx: &PyMultiGpuContext, a_or_values: &Bound<'_, PyAny>) -> PyResult<()> {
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

    /// Solve `A X = B` for a 1D vector `(n,)` or 2D matrix `(n, nrhs)`.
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
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?.into_any().unbind())
            }
            #[cfg(feature = "cuda")]
            (MgCholInner::CudaF64(s), MgCtxInner::Cuda(mg), 2) => {
                let (nrows, nrhs, bcm) = extract_col_major_f64(b)?;
                let xcm = s.solve_mat(mg, nrhs, &bcm).map_err(map_err)?;
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?.into_any().unbind())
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
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?.into_any().unbind())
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
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?.into_any().unbind())
            }
            _ => Err(PyValueError::new_err(
                "b must be a 1D or 2D NumPy array matching the solver backend",
            )),
        }
    }

    #[getter]
    fn dim(&self) -> usize {
        self.n
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.dtype.as_str()
    }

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

/// Multi-GPU symmetric indefinite sparse LDL^T solver with exact global Sylvester inertia.
#[pyclass(name = "MultiGpuSparseLdlt")]
pub struct PyMultiGpuSparseLdlt {
    inner: MgLdltInner,
    n: usize,
    dtype: Dtype,
}

#[pymethods]
impl PyMultiGpuSparseLdlt {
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

    /// Factorize the symmetric indefinite matrix and return exact global Sylvester inertia `(pos, neg, zero)`.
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

    /// Solve `A X = B` for a 1D vector `(n,)` or 2D matrix `(n, nrhs)`.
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
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?.into_any().unbind())
            }
            #[cfg(feature = "cuda")]
            (MgLdltInner::CudaF64(s), MgCtxInner::Cuda(mg), 2) => {
                let (nrows, nrhs, bcm) = extract_col_major_f64(b)?;
                let xcm = s.solve_mat(mg, nrhs, &bcm).map_err(map_err)?;
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?.into_any().unbind())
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
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?.into_any().unbind())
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
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?.into_any().unbind())
            }
            _ => Err(PyValueError::new_err(
                "b must be a 1D or 2D NumPy array matching the solver backend",
            )),
        }
    }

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

    #[getter]
    fn dim(&self) -> usize {
        self.n
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.dtype.as_str()
    }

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

/// Multi-GPU general non-symmetric sparse LU direct solver with global Hopcroft–Karp matching.
#[pyclass(name = "MultiGpuSparseLu")]
pub struct PyMultiGpuSparseLu {
    inner: MgLuInner,
    n: usize,
    dtype: Dtype,
}

#[pymethods]
impl PyMultiGpuSparseLu {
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

    /// Numerically factorize (or refactorize) the non-symmetric sparse matrix.
    fn factorize(&mut self, ctx: &PyMultiGpuContext, a_or_values: &Bound<'_, PyAny>) -> PyResult<()> {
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

    /// Solve `A X = B` (`trans='N'`) or `A^T X = B` (`trans='T'`) for 1D or 2D `b`.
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
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?.into_any().unbind())
            }
            #[cfg(feature = "cuda")]
            (MgLuInner::CudaF64(s), MgCtxInner::Cuda(mg), 2) => {
                let (nrows, nrhs, bcm) = extract_col_major_f64(b)?;
                let xcm = s.solve_mat_op(mg, tr, nrhs, &bcm).map_err(map_err)?;
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?.into_any().unbind())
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
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?.into_any().unbind())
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
                Ok(col_major_to_pyarray2(py, nrows, nrhs, &xcm)?.into_any().unbind())
            }
            _ => Err(PyValueError::new_err(
                "b must be a 1D or 2D NumPy array matching the solver backend",
            )),
        }
    }

    #[getter]
    fn dim(&self) -> usize {
        self.n
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.dtype.as_str()
    }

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
                        1 => dist_gmres_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, gcfg)?,
                        _ => dist_bicgstab_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, icfg)?,
                    }
                }
                PrecondChoice::Jacobi => {
                    let m = DistJacobiPreconditioner::from_distributed_csr(client, &a_dist)?;
                    match solver_kind {
                        0 => dist_pcg_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, icfg)?,
                        1 => dist_gmres_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, gcfg)?,
                        _ => dist_bicgstab_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, icfg)?,
                    }
                }
                PrecondChoice::BlockJacobi(bj) => {
                    let m = DistBlockJacobiPreconditioner::from_distributed_csr(client, &a_dist, bj)?;
                    match solver_kind {
                        0 => dist_pcg_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, icfg)?,
                        1 => dist_gmres_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, gcfg)?,
                        _ => dist_bicgstab_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, icfg)?,
                    }
                }
                PrecondChoice::Ras => {
                    let m = DistRasPreconditioner::from_distributed_csr(client, comm, &a_dist)?;
                    match solver_kind {
                        0 => dist_pcg_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, icfg)?,
                        1 => dist_gmres_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, gcfg)?,
                        _ => dist_bicgstab_solve(client, comm, &a_dist, &m, &b_dist, &mut x_dist, icfg)?,
                    }
                }
            };
            let xg = x_dist.gather_global(client, comm)?;
            Ok(if rank == 0 {
                Some((xg, rep))
            } else {
                None
            })
        })
        .map_err(map_err)?;
    let (xg, rep) = outs.into_iter().next().flatten().unwrap();
    Ok((xg, PySolveReport::from(rep)))
}

/// Multi-GPU 1D row-partitioned sparse matrix-vector multiply: `y = alpha * A * x + beta * y`.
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

/// Multi-GPU 1D row-partitioned sparse matrix-dense matrix multiply: `C = alpha * A * B + beta * C`.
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
            Ok(col_major_to_pyarray2(py, nrows, nrhs, &out)?.into_any().unbind())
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
            let out =
                run_spmm_typed(mg, n, nrhs, &row_ptr, &col_ind, &values, alpha, &bcm, beta, &ccm)?;
            Ok(col_major_to_pyarray2(py, nrows, nrhs, &out)?.into_any().unbind())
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
            Ok(col_major_to_pyarray2(py, nrows, nrhs, &out)?.into_any().unbind())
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
            let out =
                run_spmm_typed(mg, n, nrhs, &row_ptr, &col_ind, &values, alpha, &bcm, beta, &ccm)?;
            Ok(col_major_to_pyarray2(py, nrows, nrhs, &out)?.into_any().unbind())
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
                mg, solver_kind, pk, n, &row_ptr, &col_ind, &values, &bv, &xv, icfg, gcfg,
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
                mg, solver_kind, pk, n, &row_ptr, &col_ind, &values, &bv, &xv, icfg, gcfg,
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
                mg, solver_kind, pk, n, &row_ptr, &col_ind, &values, &bv, &xv, icfg, gcfg,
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
                mg, solver_kind, pk, n, &row_ptr, &col_ind, &values, &bv, &xv, icfg, gcfg,
            )?;
            Ok((PyArray1::from_vec(py, out).into_any().unbind(), rep))
        }
        #[allow(unreachable_patterns)]
        _ => Err(PyRuntimeError::new_err(
            "backend/dtype combination not supported",
        )),
    }
}

/// Multi-GPU distributed Preconditioned Conjugate Gradient (`PCG`).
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
    dispatch_krylov(py, 0, ctx, a, b, precond, x0, icfg, GmresConfig::default(), dtype)
}

/// Multi-GPU distributed Restarted GMRES(m) with single-collective CGS2 orthogonalization.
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
    dispatch_krylov(py, 1, ctx, a, b, precond, x0, IterativeConfig::default(), gcfg, dtype)
}

/// Multi-GPU distributed Preconditioned BiCGSTAB.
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
    dispatch_krylov(py, 2, ctx, a, b, precond, x0, icfg, GmresConfig::default(), dtype)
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
