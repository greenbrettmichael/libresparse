//! PyO3 Python bindings for hardware Tensor Core & low-precision mixed-precision
//! (`f16` / `bf16` / `tf32`) GEMM, CSR SpMM, CSR SDDMM, and iterative refinement.

use libresparse::{
    LowPrecision, LowPrecisionRefinementConfig, RefinementReport, RefinementStrategy,
    SparseCholesky, SparseLu, SparseLuConfig, TensorCoreCapabilities, Transpose, csr_cast_values,
    csr_sddmm_mixed, csr_spmm_mixed, gemm_mixed, mixed_precision_dense_cholesky_lowp_solve,
    mixed_precision_dense_lu_lowp_solve, mixed_precision_sparse_cholesky_lowp_solve,
    mixed_precision_sparse_lu_lowp_solve, supports_tensor_core, tensor_core_capabilities,
};

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::{
    CholInner, ClientHandle, CsrInner, DenseInner, Dtype, LuInner, PyContext, PyCsrMatrix,
    PyDenseMatrix, PyDeviceVec, PySparseCholesky, PySparseLu, VecInner, map_err, parse_ordering,
};

pub(crate) fn parse_low_precision(s: &str) -> PyResult<LowPrecision> {
    match s.to_ascii_lowercase().as_str() {
        "f16" | "fp16" | "float16" | "half" => Ok(LowPrecision::F16),
        "bf16" | "bfloat16" => Ok(LowPrecision::Bf16),
        "tf32" | "tensorfloat32" => Ok(LowPrecision::Tf32),
        other => Err(PyValueError::new_err(format!(
            "unknown low precision `{other}` (expected 'f16', 'bf16', or 'tf32')"
        ))),
    }
}

fn parse_strategy(s: &str) -> PyResult<RefinementStrategy> {
    match s.to_ascii_lowercase().as_str() {
        "classical" | "ir" => Ok(RefinementStrategy::Classical),
        "gmres_ir" | "gmres-ir" | "gmres" => Ok(RefinementStrategy::GmresIr),
        other => Err(PyValueError::new_err(format!(
            "unknown refinement strategy `{other}` (expected 'gmres_ir' or 'classical')"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_lowp_config(
    working_dtype: Dtype,
    precision: &str,
    strategy: &str,
    equilibrate: bool,
    max_iters: Option<usize>,
    gmres_restart: usize,
    rtol: Option<f64>,
    atol: f64,
) -> PyResult<LowPrecisionRefinementConfig> {
    let prec = parse_low_precision(precision)?;
    let mut cfg = match working_dtype {
        Dtype::F32 => LowPrecisionRefinementConfig::for_f32(prec),
        Dtype::F64 => LowPrecisionRefinementConfig::for_f64(prec),
    };
    cfg.strategy = parse_strategy(strategy)?;
    cfg.equilibrate = equilibrate;
    if let Some(m) = max_iters {
        cfg.max_iters = m;
    }
    cfg.gmres_restart = gmres_restart.max(1);
    if let Some(r) = rtol {
        cfg.rtol = r;
    }
    cfg.atol = atol;
    Ok(cfg)
}

// ============================================================================
// Python Data Classes
// ============================================================================

/// Hardware Tensor Core / cooperative matrix capabilities of a GPU [`Context`].
#[pyclass(name = "TensorCoreCapabilities")]
#[derive(Clone, Copy, Debug)]
pub struct PyTensorCoreCapabilities {
    #[pyo3(get)]
    pub f16_f32: bool,
    #[pyo3(get)]
    pub bf16_f32: bool,
    #[pyo3(get)]
    pub tf32_f32: bool,
    #[pyo3(get)]
    pub f16_f16: bool,
}

impl From<TensorCoreCapabilities> for PyTensorCoreCapabilities {
    fn from(c: TensorCoreCapabilities) -> Self {
        Self {
            f16_f32: c.f16_f32,
            bf16_f32: c.bf16_f32,
            tf32_f32: c.tf32_f32,
            f16_f16: c.f16_f16,
        }
    }
}

#[pymethods]
impl PyTensorCoreCapabilities {
    /// Return `True` if any hardware Tensor Core / cooperative matrix format is available.
    fn any(&self) -> bool {
        self.f16_f32 || self.bf16_f32 || self.tf32_f32 || self.f16_f16
    }

    fn __repr__(&self) -> String {
        format!(
            "TensorCoreCapabilities(f16_f32={}, bf16_f32={}, tf32_f32={}, f16_f16={})",
            self.f16_f32, self.bf16_f32, self.tf32_f32, self.f16_f16
        )
    }
}

/// Convergence report for mixed-precision iterative refinement solvers.
#[pyclass(name = "RefinementReport")]
#[derive(Clone, Copy, Debug)]
pub struct PyRefinementReport {
    #[pyo3(get)]
    pub iterations: usize,
    #[pyo3(get)]
    pub residual_norm: f64,
    #[pyo3(get)]
    pub relative_residual: f64,
    #[pyo3(get)]
    pub converged: bool,
}

impl From<RefinementReport> for PyRefinementReport {
    fn from(r: RefinementReport) -> Self {
        Self {
            iterations: r.iterations,
            residual_norm: r.residual_norm,
            relative_residual: r.relative_residual,
            converged: r.converged,
        }
    }
}

#[pymethods]
impl PyRefinementReport {
    fn __repr__(&self) -> String {
        format!(
            "RefinementReport(converged={}, iterations={}, relative_residual={:.3e})",
            self.converged, self.iterations, self.relative_residual
        )
    }
}

// ============================================================================
// Capability Queries
// ============================================================================

/// Query hardware Tensor Core / cooperative matrix capabilities of `ctx`.
#[pyfunction]
#[pyo3(name = "tensor_core_capabilities")]
fn py_tensor_core_capabilities(ctx: &PyContext) -> PyTensorCoreCapabilities {
    let caps = match ctx.handle.as_ref() {
        #[cfg(feature = "cuda")]
        ClientHandle::Cuda { client, .. } => tensor_core_capabilities(client),
        #[cfg(feature = "wgpu")]
        ClientHandle::Wgpu { client, .. } => tensor_core_capabilities(client),
    };
    caps.into()
}

/// Return `True` if `ctx` supports hardware Tensor Core (`f32`-accumulating) MMA for `precision`
/// (`'f16'`, `'bf16'`, or `'tf32'`).
#[pyfunction]
#[pyo3(name = "supports_tensor_core")]
fn py_supports_tensor_core(ctx: &PyContext, precision: &str) -> PyResult<bool> {
    let prec = parse_low_precision(precision)?;
    Ok(match ctx.handle.as_ref() {
        #[cfg(feature = "cuda")]
        ClientHandle::Cuda { client, .. } => supports_tensor_core(client, prec),
        #[cfg(feature = "wgpu")]
        ClientHandle::Wgpu { client, .. } => supports_tensor_core(client, prec),
    })
}

// ============================================================================
// Mixed-Precision Tensor Core GEMM / SpMM / SDDMM
// ============================================================================

/// Mixed-precision Tensor Core GEMM on `float32` [`DenseMatrix`] inputs:
/// `C <- alpha * op(A) @ op(B) + beta * C`, casting tiles on the fly to `precision`
/// (`'f16'`, `'bf16'`, or `'tf32'`). Allocates `C` if `out` is `None`.
#[pyfunction]
#[pyo3(name = "gemm_mixed", signature = (a, b, precision="tf32", trans_a=false, trans_b=false, alpha=1.0, beta=0.0, out=None))]
#[allow(clippy::too_many_arguments)]
fn py_gemm_mixed(
    py: Python<'_>,
    a: &PyDenseMatrix,
    b: &PyDenseMatrix,
    precision: &str,
    trans_a: bool,
    trans_b: bool,
    alpha: f32,
    beta: f32,
    out: Option<Py<PyDenseMatrix>>,
) -> PyResult<Py<PyDenseMatrix>> {
    let prec = parse_low_precision(precision)?;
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

    let (am_rows, am_cols) = a.shape_tuple();
    let (bm_rows, bm_cols) = b.shape_tuple();
    let m = if trans_a { am_cols } else { am_rows };
    let n = if trans_b { bm_rows } else { bm_cols };

    let c_py = match out {
        Some(c_existing) => c_existing,
        None => {
            let new_c = PyDenseMatrix::zeros_typed(&a.ctx, m, n, Dtype::F32)?;
            Py::new(py, new_c)?
        }
    };

    {
        let mut c_ref = c_py.borrow_mut(py);
        match (&a.inner, &b.inner, &mut c_ref.inner, a.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (
                DenseInner::CudaF32(am),
                DenseInner::CudaF32(bm),
                DenseInner::CudaF32(cm),
                ClientHandle::Cuda { client, .. },
            ) => gemm_mixed(client, prec, ta, tb, alpha, am, bm, beta, cm).map_err(map_err)?,
            #[cfg(feature = "wgpu")]
            (
                DenseInner::WgpuF32(am),
                DenseInner::WgpuF32(bm),
                DenseInner::WgpuF32(cm),
                ClientHandle::Wgpu { client, .. },
            ) => gemm_mixed(client, prec, ta, tb, alpha, am, bm, beta, cm).map_err(map_err)?,
            _ => {
                return Err(PyTypeError::new_err(
                    "gemm_mixed requires float32 DenseMatrix inputs on the same backend",
                ));
            }
        }
    }
    Ok(c_py)
}

/// Mixed-precision Tensor Core CSR SpMM on `float32` matrices:
/// `C <- alpha * op(A) @ B + beta * C`, quantizing tiles to `precision` (`'f16'`, `'bf16'`, `'tf32'`).
#[pyfunction]
#[pyo3(name = "csr_spmm_mixed", signature = (a, b, precision="tf32", trans_a=false, alpha=1.0, beta=0.0, out=None))]
#[allow(clippy::too_many_arguments)]
fn py_csr_spmm_mixed(
    py: Python<'_>,
    a: &PyCsrMatrix,
    b: &PyDenseMatrix,
    precision: &str,
    trans_a: bool,
    alpha: f32,
    beta: f32,
    out: Option<Py<PyDenseMatrix>>,
) -> PyResult<Py<PyDenseMatrix>> {
    let prec = parse_low_precision(precision)?;
    let ta = if trans_a {
        Transpose::Trans
    } else {
        Transpose::NoTrans
    };

    let (ar, ac) = match &a.inner {
        #[cfg(feature = "cuda")]
        CsrInner::CudaF32(m) => (m.nrows(), m.ncols()),
        #[cfg(feature = "cuda")]
        CsrInner::CudaF64(m) => (m.nrows(), m.ncols()),
        #[cfg(feature = "wgpu")]
        CsrInner::WgpuF32(m) => (m.nrows(), m.ncols()),
        #[cfg(feature = "wgpu-spirv")]
        CsrInner::WgpuF64(m) => (m.nrows(), m.ncols()),
    };
    let m = if trans_a { ac } else { ar };
    let (_, n) = b.shape_tuple();

    let c_py = match out {
        Some(c_existing) => c_existing,
        None => {
            let new_c = PyDenseMatrix::zeros_typed(&a.ctx, m, n, Dtype::F32)?;
            Py::new(py, new_c)?
        }
    };

    {
        let mut c_ref = c_py.borrow_mut(py);
        match (&a.inner, &b.inner, &mut c_ref.inner, a.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (
                CsrInner::CudaF32(am),
                DenseInner::CudaF32(bm),
                DenseInner::CudaF32(cm),
                ClientHandle::Cuda { client, .. },
            ) => csr_spmm_mixed(client, prec, ta, alpha, am, bm, beta, cm).map_err(map_err)?,
            #[cfg(feature = "wgpu")]
            (
                CsrInner::WgpuF32(am),
                DenseInner::WgpuF32(bm),
                DenseInner::WgpuF32(cm),
                ClientHandle::Wgpu { client, .. },
            ) => csr_spmm_mixed(client, prec, ta, alpha, am, bm, beta, cm).map_err(map_err)?,
            _ => {
                return Err(PyTypeError::new_err(
                    "csr_spmm_mixed requires float32 CsrMatrix and DenseMatrix inputs on the same backend",
                ));
            }
        }
    }
    Ok(c_py)
}

/// In-place mixed-precision Tensor Core CSR SDDMM on `float32` matrices:
/// `C <- alpha * (op(A) @ op(B)) ⊙ pattern(C) + beta * C`.
#[pyfunction]
#[pyo3(name = "csr_sddmm_mixed", signature = (a, b, c, precision="tf32", trans_a=false, trans_b=false, alpha=1.0, beta=0.0))]
#[allow(clippy::too_many_arguments)]
fn py_csr_sddmm_mixed(
    a: &PyDenseMatrix,
    b: &PyDenseMatrix,
    c: &mut PyCsrMatrix,
    precision: &str,
    trans_a: bool,
    trans_b: bool,
    alpha: f32,
    beta: f32,
) -> PyResult<()> {
    let prec = parse_low_precision(precision)?;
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

    match (&a.inner, &b.inner, &mut c.inner, a.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (
            DenseInner::CudaF32(am),
            DenseInner::CudaF32(bm),
            CsrInner::CudaF32(cm),
            ClientHandle::Cuda { client, .. },
        ) => csr_sddmm_mixed(client, prec, ta, tb, alpha, am, bm, beta, cm).map_err(map_err),
        #[cfg(feature = "wgpu")]
        (
            DenseInner::WgpuF32(am),
            DenseInner::WgpuF32(bm),
            CsrInner::WgpuF32(cm),
            ClientHandle::Wgpu { client, .. },
        ) => csr_sddmm_mixed(client, prec, ta, tb, alpha, am, bm, beta, cm).map_err(map_err),
        _ => Err(PyTypeError::new_err(
            "csr_sddmm_mixed requires float32 DenseMatrix and CsrMatrix inputs on the same backend",
        )),
    }
}

// ============================================================================
// Low-Precision Mixed-Precision Iterative Refinement
// ============================================================================

/// Solve dense SPD `A x = b` (`float32` or `float64`) via low-precision (`f16`/`bf16`/`tf32`)
/// Tensor Core Cholesky + GMRES-IR (or classical IR). Returns `(x, report)`.
#[pyfunction]
#[pyo3(name = "mixed_precision_dense_cholesky_lowp_solve", signature = (a, b, precision="tf32", strategy="gmres_ir", equilibrate=true, max_iters=None, gmres_restart=20, rtol=None, atol=0.0))]
#[allow(clippy::too_many_arguments)]
fn py_mp_dense_chol_lowp(
    a: &PyDenseMatrix,
    b: &PyDeviceVec,
    precision: &str,
    strategy: &str,
    equilibrate: bool,
    max_iters: Option<usize>,
    gmres_restart: usize,
    rtol: Option<f64>,
    atol: f64,
) -> PyResult<(PyDeviceVec, PyRefinementReport)> {
    let dt = a.dtype_enum();
    let (n, _) = a.shape_tuple();
    let cfg = build_lowp_config(
        dt,
        precision,
        strategy,
        equilibrate,
        max_iters,
        gmres_restart,
        rtol,
        atol,
    )?;
    let mut x = PyDeviceVec::zeros_typed(&a.ctx, n, dt)?;
    let rep = match (&a.inner, &b.inner, &mut x.inner, a.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (
            DenseInner::CudaF32(am),
            VecInner::CudaF32(bv),
            VecInner::CudaF32(xv),
            ClientHandle::Cuda { client, .. },
        ) => mixed_precision_dense_cholesky_lowp_solve(client, am, bv, xv, &cfg)
            .map_err(map_err)?,
        #[cfg(feature = "cuda")]
        (
            DenseInner::CudaF64(am),
            VecInner::CudaF64(bv),
            VecInner::CudaF64(xv),
            ClientHandle::Cuda { client, .. },
        ) => mixed_precision_dense_cholesky_lowp_solve(client, am, bv, xv, &cfg)
            .map_err(map_err)?,
        #[cfg(feature = "wgpu")]
        (
            DenseInner::WgpuF32(am),
            VecInner::WgpuF32(bv),
            VecInner::WgpuF32(xv),
            ClientHandle::Wgpu { client, .. },
        ) => mixed_precision_dense_cholesky_lowp_solve(client, am, bv, xv, &cfg)
            .map_err(map_err)?,
        #[cfg(feature = "wgpu-spirv")]
        (
            DenseInner::WgpuF64(am),
            VecInner::WgpuF64(bv),
            VecInner::WgpuF64(xv),
            ClientHandle::Wgpu { client, .. },
        ) => mixed_precision_dense_cholesky_lowp_solve(client, am, bv, xv, &cfg)
            .map_err(map_err)?,
        _ => {
            return Err(PyTypeError::new_err(
                "backend or dtype mismatch between A and b",
            ));
        }
    };
    Ok((x, rep.into()))
}

/// Solve general dense `A x = b` (`float32` or `float64`) via low-precision (`f16`/`bf16`/`tf32`)
/// Tensor Core LU + GMRES-IR (or classical IR). Returns `(x, report)`.
#[pyfunction]
#[pyo3(name = "mixed_precision_dense_lu_lowp_solve", signature = (a, b, precision="tf32", strategy="gmres_ir", equilibrate=true, max_iters=None, gmres_restart=20, rtol=None, atol=0.0))]
#[allow(clippy::too_many_arguments)]
fn py_mp_dense_lu_lowp(
    a: &PyDenseMatrix,
    b: &PyDeviceVec,
    precision: &str,
    strategy: &str,
    equilibrate: bool,
    max_iters: Option<usize>,
    gmres_restart: usize,
    rtol: Option<f64>,
    atol: f64,
) -> PyResult<(PyDeviceVec, PyRefinementReport)> {
    let dt = a.dtype_enum();
    let (n, _) = a.shape_tuple();
    let cfg = build_lowp_config(
        dt,
        precision,
        strategy,
        equilibrate,
        max_iters,
        gmres_restart,
        rtol,
        atol,
    )?;
    let mut x = PyDeviceVec::zeros_typed(&a.ctx, n, dt)?;
    let rep = match (&a.inner, &b.inner, &mut x.inner, a.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (
            DenseInner::CudaF32(am),
            VecInner::CudaF32(bv),
            VecInner::CudaF32(xv),
            ClientHandle::Cuda { client, .. },
        ) => mixed_precision_dense_lu_lowp_solve(client, am, bv, xv, &cfg).map_err(map_err)?,
        #[cfg(feature = "cuda")]
        (
            DenseInner::CudaF64(am),
            VecInner::CudaF64(bv),
            VecInner::CudaF64(xv),
            ClientHandle::Cuda { client, .. },
        ) => mixed_precision_dense_lu_lowp_solve(client, am, bv, xv, &cfg).map_err(map_err)?,
        #[cfg(feature = "wgpu")]
        (
            DenseInner::WgpuF32(am),
            VecInner::WgpuF32(bv),
            VecInner::WgpuF32(xv),
            ClientHandle::Wgpu { client, .. },
        ) => mixed_precision_dense_lu_lowp_solve(client, am, bv, xv, &cfg).map_err(map_err)?,
        #[cfg(feature = "wgpu-spirv")]
        (
            DenseInner::WgpuF64(am),
            VecInner::WgpuF64(bv),
            VecInner::WgpuF64(xv),
            ClientHandle::Wgpu { client, .. },
        ) => mixed_precision_dense_lu_lowp_solve(client, am, bv, xv, &cfg).map_err(map_err)?,
        _ => {
            return Err(PyTypeError::new_err(
                "backend or dtype mismatch between A and b",
            ));
        }
    };
    Ok((x, rep.into()))
}

/// Solve sparse SPD `A x = b` (`float32` or `float64`) via low-precision (`f16`/`bf16`/`tf32`)
/// Tensor Core supernodal Cholesky + GMRES-IR (or classical IR).
/// If `solver` (a `float32` [`SparseCholesky`]) is provided, its symbolic analysis is reused.
#[pyfunction]
#[pyo3(name = "mixed_precision_sparse_cholesky_lowp_solve", signature = (a, b, precision="tf32", ordering="amd", strategy="gmres_ir", equilibrate=true, max_iters=None, gmres_restart=20, rtol=None, atol=0.0, solver=None))]
#[allow(clippy::too_many_arguments)]
fn py_mp_sparse_chol_lowp(
    a: &PyCsrMatrix,
    b: &PyDeviceVec,
    precision: &str,
    ordering: &str,
    strategy: &str,
    equilibrate: bool,
    max_iters: Option<usize>,
    gmres_restart: usize,
    rtol: Option<f64>,
    atol: f64,
    mut solver: Option<PyRefMut<'_, PySparseCholesky>>,
) -> PyResult<(PyDeviceVec, PyRefinementReport)> {
    let ord = parse_ordering(ordering)?;
    let (n, dt) = match &a.inner {
        #[cfg(feature = "cuda")]
        CsrInner::CudaF32(m) => (m.nrows(), Dtype::F32),
        #[cfg(feature = "cuda")]
        CsrInner::CudaF64(m) => (m.nrows(), Dtype::F64),
        #[cfg(feature = "wgpu")]
        CsrInner::WgpuF32(m) => (m.nrows(), Dtype::F32),
        #[cfg(feature = "wgpu-spirv")]
        CsrInner::WgpuF64(m) => (m.nrows(), Dtype::F64),
    };
    let cfg = build_lowp_config(
        dt,
        precision,
        strategy,
        equilibrate,
        max_iters,
        gmres_restart,
        rtol,
        atol,
    )?;
    let mut x = PyDeviceVec::zeros_typed(&a.ctx, n, dt)?;

    let rep = match (&a.inner, &b.inner, &mut x.inner, a.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (
            CsrInner::CudaF32(am),
            VecInner::CudaF32(bv),
            VecInner::CudaF32(xv),
            ClientHandle::Cuda { client, .. },
        ) => {
            if let Some(ref mut s) = solver {
                match &mut s.inner {
                    CholInner::CudaF32(sf) => {
                        mixed_precision_sparse_cholesky_lowp_solve(client, am, sf, bv, xv, &cfg)
                            .map_err(map_err)?
                    }
                    _ => {
                        return Err(PyTypeError::new_err(
                            "solver must be a float32 SparseCholesky on the same backend",
                        ));
                    }
                }
            } else {
                let mut sf = SparseCholesky::<_, f32>::analyze_csr(client, am, ord)
                    .map_err(map_err)?;
                mixed_precision_sparse_cholesky_lowp_solve(client, am, &mut sf, bv, xv, &cfg)
                    .map_err(map_err)?
            }
        }
        #[cfg(feature = "cuda")]
        (
            CsrInner::CudaF64(am),
            VecInner::CudaF64(bv),
            VecInner::CudaF64(xv),
            ClientHandle::Cuda { client, .. },
        ) => {
            if let Some(ref mut s) = solver {
                match &mut s.inner {
                    CholInner::CudaF32(sf) => {
                        mixed_precision_sparse_cholesky_lowp_solve(client, am, sf, bv, xv, &cfg)
                            .map_err(map_err)?
                    }
                    _ => {
                        return Err(PyTypeError::new_err(
                            "solver must be a float32 SparseCholesky on the same backend",
                        ));
                    }
                }
            } else {
                let mut sf = SparseCholesky::<_, f32>::analyze_csr(client, am, ord)
                    .map_err(map_err)?;
                mixed_precision_sparse_cholesky_lowp_solve(client, am, &mut sf, bv, xv, &cfg)
                    .map_err(map_err)?
            }
        }
        #[cfg(feature = "wgpu")]
        (
            CsrInner::WgpuF32(am),
            VecInner::WgpuF32(bv),
            VecInner::WgpuF32(xv),
            ClientHandle::Wgpu { client, .. },
        ) => {
            if let Some(ref mut s) = solver {
                match &mut s.inner {
                    CholInner::WgpuF32(sf) => {
                        mixed_precision_sparse_cholesky_lowp_solve(client, am, sf, bv, xv, &cfg)
                            .map_err(map_err)?
                    }
                    _ => {
                        return Err(PyTypeError::new_err(
                            "solver must be a float32 SparseCholesky on the same backend",
                        ));
                    }
                }
            } else {
                let mut sf = SparseCholesky::<_, f32>::analyze_csr(client, am, ord)
                    .map_err(map_err)?;
                mixed_precision_sparse_cholesky_lowp_solve(client, am, &mut sf, bv, xv, &cfg)
                    .map_err(map_err)?
            }
        }
        #[cfg(feature = "wgpu-spirv")]
        (
            CsrInner::WgpuF64(am),
            VecInner::WgpuF64(bv),
            VecInner::WgpuF64(xv),
            ClientHandle::Wgpu { client, .. },
        ) => {
            if let Some(ref mut s) = solver {
                match &mut s.inner {
                    CholInner::WgpuF32(sf) => {
                        mixed_precision_sparse_cholesky_lowp_solve(client, am, sf, bv, xv, &cfg)
                            .map_err(map_err)?
                    }
                    _ => {
                        return Err(PyTypeError::new_err(
                            "solver must be a float32 SparseCholesky on the same backend",
                        ));
                    }
                }
            } else {
                let mut sf = SparseCholesky::<_, f32>::analyze_csr(client, am, ord)
                    .map_err(map_err)?;
                mixed_precision_sparse_cholesky_lowp_solve(client, am, &mut sf, bv, xv, &cfg)
                    .map_err(map_err)?
            }
        }
        _ => {
            return Err(PyTypeError::new_err(
                "backend or dtype mismatch between A and b",
            ));
        }
    };
    Ok((x, rep.into()))
}

/// Solve general sparse `A x = b` (`float32` or `float64`) via low-precision (`f16`/`bf16`/`tf32`)
/// Tensor Core supernodal LU + GMRES-IR (or classical IR).
/// If `solver` (a `float32` [`SparseLu`]) is provided, its symbolic analysis is reused.
#[pyfunction]
#[pyo3(name = "mixed_precision_sparse_lu_lowp_solve", signature = (a, b, precision="tf32", ordering="colamd", strategy="gmres_ir", equilibrate=true, max_iters=None, gmres_restart=20, rtol=None, atol=0.0, solver=None))]
#[allow(clippy::too_many_arguments)]
fn py_mp_sparse_lu_lowp(
    a: &PyCsrMatrix,
    b: &PyDeviceVec,
    precision: &str,
    ordering: &str,
    strategy: &str,
    equilibrate: bool,
    max_iters: Option<usize>,
    gmres_restart: usize,
    rtol: Option<f64>,
    atol: f64,
    mut solver: Option<PyRefMut<'_, PySparseLu>>,
) -> PyResult<(PyDeviceVec, PyRefinementReport)> {
    let ord = parse_ordering(ordering)?;
    let (n, dt) = match &a.inner {
        #[cfg(feature = "cuda")]
        CsrInner::CudaF32(m) => (m.nrows(), Dtype::F32),
        #[cfg(feature = "cuda")]
        CsrInner::CudaF64(m) => (m.nrows(), Dtype::F64),
        #[cfg(feature = "wgpu")]
        CsrInner::WgpuF32(m) => (m.nrows(), Dtype::F32),
        #[cfg(feature = "wgpu-spirv")]
        CsrInner::WgpuF64(m) => (m.nrows(), Dtype::F64),
    };
    let cfg = build_lowp_config(
        dt,
        precision,
        strategy,
        equilibrate,
        max_iters,
        gmres_restart,
        rtol,
        atol,
    )?;
    let lu_cfg = SparseLuConfig {
        ordering: ord,
        ..SparseLuConfig::default()
    };
    let mut x = PyDeviceVec::zeros_typed(&a.ctx, n, dt)?;

    let rep = match (&a.inner, &b.inner, &mut x.inner, a.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (
            CsrInner::CudaF32(am),
            VecInner::CudaF32(bv),
            VecInner::CudaF32(xv),
            ClientHandle::Cuda { client, .. },
        ) => {
            if let Some(ref mut s) = solver {
                match &mut s.inner {
                    LuInner::CudaF32(sf) => {
                        mixed_precision_sparse_lu_lowp_solve(client, am, sf, bv, xv, &cfg)
                            .map_err(map_err)?
                    }
                    _ => {
                        return Err(PyTypeError::new_err(
                            "solver must be a float32 SparseLu on the same backend",
                        ));
                    }
                }
            } else {
                let mut sf = SparseLu::<_, f32>::analyze_csr_with_config(client, am, &lu_cfg)
                    .map_err(map_err)?;
                mixed_precision_sparse_lu_lowp_solve(client, am, &mut sf, bv, xv, &cfg)
                    .map_err(map_err)?
            }
        }
        #[cfg(feature = "cuda")]
        (
            CsrInner::CudaF64(am),
            VecInner::CudaF64(bv),
            VecInner::CudaF64(xv),
            ClientHandle::Cuda { client, .. },
        ) => {
            if let Some(ref mut s) = solver {
                match &mut s.inner {
                    LuInner::CudaF32(sf) => {
                        mixed_precision_sparse_lu_lowp_solve(client, am, sf, bv, xv, &cfg)
                            .map_err(map_err)?
                    }
                    _ => {
                        return Err(PyTypeError::new_err(
                            "solver must be a float32 SparseLu on the same backend",
                        ));
                    }
                }
            } else {
                let am32 = csr_cast_values::<_, f64, f32>(client, am);
                let mut sf = SparseLu::<_, f32>::analyze_csr_with_config(client, &am32, &lu_cfg)
                    .map_err(map_err)?;
                mixed_precision_sparse_lu_lowp_solve(client, am, &mut sf, bv, xv, &cfg)
                    .map_err(map_err)?
            }
        }
        #[cfg(feature = "wgpu")]
        (
            CsrInner::WgpuF32(am),
            VecInner::WgpuF32(bv),
            VecInner::WgpuF32(xv),
            ClientHandle::Wgpu { client, .. },
        ) => {
            if let Some(ref mut s) = solver {
                match &mut s.inner {
                    LuInner::WgpuF32(sf) => {
                        mixed_precision_sparse_lu_lowp_solve(client, am, sf, bv, xv, &cfg)
                            .map_err(map_err)?
                    }
                    _ => {
                        return Err(PyTypeError::new_err(
                            "solver must be a float32 SparseLu on the same backend",
                        ));
                    }
                }
            } else {
                let mut sf = SparseLu::<_, f32>::analyze_csr_with_config(client, am, &lu_cfg)
                    .map_err(map_err)?;
                mixed_precision_sparse_lu_lowp_solve(client, am, &mut sf, bv, xv, &cfg)
                    .map_err(map_err)?
            }
        }
        #[cfg(feature = "wgpu-spirv")]
        (
            CsrInner::WgpuF64(am),
            VecInner::WgpuF64(bv),
            VecInner::WgpuF64(xv),
            ClientHandle::Wgpu { client, .. },
        ) => {
            if let Some(ref mut s) = solver {
                match &mut s.inner {
                    LuInner::WgpuF32(sf) => {
                        mixed_precision_sparse_lu_lowp_solve(client, am, sf, bv, xv, &cfg)
                            .map_err(map_err)?
                    }
                    _ => {
                        return Err(PyTypeError::new_err(
                            "solver must be a float32 SparseLu on the same backend",
                        ));
                    }
                }
            } else {
                let am32 = csr_cast_values::<_, f64, f32>(client, am);
                let mut sf = SparseLu::<_, f32>::analyze_csr_with_config(client, &am32, &lu_cfg)
                    .map_err(map_err)?;
                mixed_precision_sparse_lu_lowp_solve(client, am, &mut sf, bv, xv, &cfg)
                    .map_err(map_err)?
            }
        }
        _ => {
            return Err(PyTypeError::new_err(
                "backend or dtype mismatch between A and b",
            ));
        }
    };
    Ok((x, rep.into()))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTensorCoreCapabilities>()?;
    m.add_class::<PyRefinementReport>()?;
    m.add_function(wrap_pyfunction!(py_tensor_core_capabilities, m)?)?;
    m.add_function(wrap_pyfunction!(py_supports_tensor_core, m)?)?;
    m.add_function(wrap_pyfunction!(py_gemm_mixed, m)?)?;
    m.add_function(wrap_pyfunction!(py_csr_spmm_mixed, m)?)?;
    m.add_function(wrap_pyfunction!(py_csr_sddmm_mixed, m)?)?;
    m.add_function(wrap_pyfunction!(py_mp_dense_chol_lowp, m)?)?;
    m.add_function(wrap_pyfunction!(py_mp_dense_lu_lowp, m)?)?;
    m.add_function(wrap_pyfunction!(py_mp_sparse_chol_lowp, m)?)?;
    m.add_function(wrap_pyfunction!(py_mp_sparse_lu_lowp, m)?)?;
    Ok(())
}
