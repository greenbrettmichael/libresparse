//! Python `PyO3` bindings for GPU stochastic trace & diagonal estimation:
//! `Hutch++` (`hutchpp_trace`, `hutchpp_trace_fun`, `hutchpp_trace_expmv`),
//! `XTrace` (`xtrace`), and `XDiag` (`xtrace_diag`).

use libresparse::{
    Backend, ComputeClient, CsrTransposePair, DeviceVec, ExpmvConfig, HutchppConfig,
    LibreSparseError, LinearOperator, MatrixFunTraceConfig, MatrixFunction, ProbeDistribution,
    Result as CoreResult, Scalar, TraceResult, XTraceConfig, XTraceDiagResult,
    hutchpp_trace as core_hutchpp_trace, hutchpp_trace_expmv as core_hutchpp_trace_expmv,
    hutchpp_trace_fun as core_hutchpp_trace_fun,
    hutchpp_trace_fun_with as core_hutchpp_trace_fun_with, xtrace as core_xtrace,
    xtrace_diag as core_xtrace_diag, xtrace_diag_nonsym as core_xtrace_diag_nonsym,
};
#[cfg(feature = "cuda")]
use libresparse::CudaRuntime;
#[cfg(feature = "wgpu")]
use libresparse::WgpuRuntime;

use numpy::PyReadonlyArray1;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::{
    ClientHandle, CsrInner, DenseInner, Dtype, PyContext, PyCsrMatrix, PyDenseMatrix, PyDeviceVec,
    VecInner, map_err,
};

fn parse_probe_distribution(s: &str) -> PyResult<ProbeDistribution> {
    match s.to_ascii_lowercase().as_str() {
        "rademacher" | "rad" => Ok(ProbeDistribution::Rademacher),
        "gaussian" | "gauss" | "normal" => Ok(ProbeDistribution::Gaussian),
        "sphere" | "spherical" => Ok(ProbeDistribution::Sphere),
        other => Err(PyValueError::new_err(format!(
            "unknown probe distribution `{other}` (expected 'rademacher', 'gaussian', or 'sphere')"
        ))),
    }
}

fn parse_matfun(name: &str, param: f64) -> PyResult<MatrixFunction> {
    match name.to_ascii_lowercase().as_str() {
        "log" | "logdet" => Ok(MatrixFunction::Log),
        "exp" => Ok(MatrixFunction::Exp(param)),
        "inv" | "inverse" => Ok(MatrixFunction::Inv),
        "sqrt" => Ok(MatrixFunction::Sqrt),
        "pow" | "power" => Ok(MatrixFunction::Pow(param)),
        "entropy" | "von_neumann" => Ok(MatrixFunction::Entropy),
        other => Err(PyValueError::new_err(format!(
            "unknown matrix function `{other}` (expected 'log', 'exp', 'inv', 'sqrt', 'pow', 'entropy', or a callable)"
        ))),
    }
}

fn build_hutchpp_config(
    sketch_dim: Option<usize>,
    num_probes: Option<usize>,
    total_matvecs: Option<usize>,
    power_iters: usize,
    distribution: &str,
    seed: Option<u64>,
) -> PyResult<HutchppConfig> {
    let mut cfg = if let Some(budget) = total_matvecs {
        let mut c = HutchppConfig::from_budget(budget);
        if let Some(s) = sketch_dim {
            c.sketch_dim = s;
        }
        if let Some(g) = num_probes {
            c.num_probes = g;
        }
        c
    } else {
        HutchppConfig::new(sketch_dim.unwrap_or(16), num_probes.unwrap_or(16))
    };
    cfg = cfg
        .with_power_iters(power_iters)
        .with_distribution(parse_probe_distribution(distribution)?);
    if let Some(s) = seed {
        cfg = cfg.with_seed(s);
    }
    Ok(cfg)
}

fn build_xtrace_config(
    num_samples: Option<usize>,
    total_matvecs: Option<usize>,
    distribution: &str,
    default_dist: ProbeDistribution,
    seed: Option<u64>,
) -> PyResult<XTraceConfig> {
    let dist = if distribution.is_empty() {
        default_dist
    } else {
        parse_probe_distribution(distribution)?
    };
    let mut cfg = if let Some(budget) = total_matvecs {
        XTraceConfig::from_budget(budget)
    } else {
        XTraceConfig::new(num_samples.unwrap_or(24))
    };
    cfg = cfg.with_distribution(dist);
    if let Some(s) = seed {
        cfg = cfg.with_seed(s);
    }
    Ok(cfg)
}

// ============================================================================
// Python Result Classes
// ============================================================================

/// Result of a GPU stochastic trace estimate (`Hutch++`, `Hutch++ SLQ/expmv`, or `XTrace`).
#[pyclass(name = "TraceResult")]
#[derive(Clone, Debug)]
pub struct PyTraceResult {
    #[pyo3(get)]
    pub trace: f64,
    #[pyo3(get)]
    pub std_error: f64,
    #[pyo3(get)]
    pub low_rank_trace: f64,
    #[pyo3(get)]
    pub residual_trace: f64,
    #[pyo3(get)]
    pub matvecs: usize,
    #[pyo3(get)]
    pub sketch_rank: usize,
}

impl From<TraceResult> for PyTraceResult {
    fn from(r: TraceResult) -> Self {
        Self {
            trace: r.trace,
            std_error: r.std_error,
            low_rank_trace: r.low_rank_trace,
            residual_trace: r.residual_trace,
            matvecs: r.matvecs,
            sketch_rank: r.sketch_rank,
        }
    }
}

#[pymethods]
impl PyTraceResult {
    fn __repr__(&self) -> String {
        format!(
            "TraceResult(trace={:.6e}, std_error={:.3e}, matvecs={}, sketch_rank={})",
            self.trace, self.std_error, self.matvecs, self.sketch_rank
        )
    }
}

/// Result of GPU `XTrace` + `XDiag` joint trace and diagonal estimation.
#[pyclass(name = "XTraceDiagResult")]
pub struct PyXTraceDiagResult {
    #[pyo3(get)]
    pub trace: f64,
    #[pyo3(get)]
    pub trace_std_error: f64,
    #[pyo3(get)]
    pub matvecs: usize,
    #[pyo3(get)]
    pub sketch_rank: usize,
    diag_vec: Py<PyDeviceVec>,
    diag_se_vec: Py<PyDeviceVec>,
}

#[pymethods]
impl PyXTraceDiagResult {
    /// Estimated diagonal vector on the GPU (`DeviceVec`).
    #[getter]
    fn diag(&self, py: Python<'_>) -> Py<PyDeviceVec> {
        self.diag_vec.clone_ref(py)
    }

    /// Entrywise standard error vector on the GPU (`DeviceVec`).
    #[getter]
    fn diag_std_error(&self, py: Python<'_>) -> Py<PyDeviceVec> {
        self.diag_se_vec.clone_ref(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "XTraceDiagResult(trace={:.6e}, trace_std_error={:.3e}, matvecs={}, sketch_rank={})",
            self.trace, self.trace_std_error, self.matvecs, self.sketch_rank
        )
    }
}

fn wrap_xtrace_diag<R: Backend, F: PyTraceScalar<R>>(
    py: Python<'_>,
    ctx: PyContext,
    res: XTraceDiagResult<R, F>,
) -> PyResult<PyXTraceDiagResult> {
    let diag_vec = Py::new(py, F::wrap_vec(ctx.clone(), res.diag))?;
    let diag_se_vec = Py::new(py, F::wrap_vec(ctx, res.diag_std_error))?;
    Ok(PyXTraceDiagResult {
        trace: res.trace,
        trace_std_error: res.trace_std_error,
        matvecs: res.matvecs,
        sketch_rank: res.sketch_rank,
        diag_vec,
        diag_se_vec,
    })
}

// ============================================================================
// Python Matrix-Free Callback Operator Adapter
// ============================================================================

trait PyTraceScalar<R: Backend>: Scalar {
    fn wrap_vec(ctx: PyContext, v: DeviceVec<R, Self>) -> PyDeviceVec;
    fn copy_py_vec_into(
        client: &ComputeClient<R>,
        obj: &Bound<'_, PyAny>,
        out: &mut DeviceVec<R, Self>,
    ) -> CoreResult<()>;
}

#[cfg(feature = "cuda")]
impl PyTraceScalar<CudaRuntime> for f32 {
    fn wrap_vec(ctx: PyContext, v: DeviceVec<CudaRuntime, f32>) -> PyDeviceVec {
        PyDeviceVec {
            ctx,
            inner: VecInner::CudaF32(v),
        }
    }
    fn copy_py_vec_into(
        client: &ComputeClient<CudaRuntime>,
        obj: &Bound<'_, PyAny>,
        out: &mut DeviceVec<CudaRuntime, f32>,
    ) -> CoreResult<()> {
        if let Ok(v) = obj.extract::<PyRef<'_, PyDeviceVec>>() {
            if let VecInner::CudaF32(dv) = &v.inner {
                return out.copy_from(client, dv);
            }
            return Err(LibreSparseError::DeviceError(
                "callback returned DeviceVec with mismatched backend/dtype (expected cuda f32)"
                    .into(),
            ));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
            let s = arr
                .as_slice()
                .map_err(|e| LibreSparseError::DeviceError(e.to_string()))?;
            return out.write_slice(client, s);
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
            let s = arr
                .as_slice()
                .map_err(|e| LibreSparseError::DeviceError(e.to_string()))?;
            let cast: Vec<f32> = s.iter().map(|&v| v as f32).collect();
            return out.write_slice(client, &cast);
        }
        Err(LibreSparseError::DeviceError(
            "matvec callback must return a DeviceVec or 1D NumPy array".into(),
        ))
    }
}

#[cfg(feature = "cuda")]
impl PyTraceScalar<CudaRuntime> for f64 {
    fn wrap_vec(ctx: PyContext, v: DeviceVec<CudaRuntime, f64>) -> PyDeviceVec {
        PyDeviceVec {
            ctx,
            inner: VecInner::CudaF64(v),
        }
    }
    fn copy_py_vec_into(
        client: &ComputeClient<CudaRuntime>,
        obj: &Bound<'_, PyAny>,
        out: &mut DeviceVec<CudaRuntime, f64>,
    ) -> CoreResult<()> {
        if let Ok(v) = obj.extract::<PyRef<'_, PyDeviceVec>>() {
            if let VecInner::CudaF64(dv) = &v.inner {
                return out.copy_from(client, dv);
            }
            return Err(LibreSparseError::DeviceError(
                "callback returned DeviceVec with mismatched backend/dtype (expected cuda f64)"
                    .into(),
            ));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
            let s = arr
                .as_slice()
                .map_err(|e| LibreSparseError::DeviceError(e.to_string()))?;
            return out.write_slice(client, s);
        }
        Err(LibreSparseError::DeviceError(
            "matvec callback must return a DeviceVec or 1D float64 NumPy array".into(),
        ))
    }
}

#[cfg(feature = "wgpu")]
impl PyTraceScalar<WgpuRuntime> for f32 {
    fn wrap_vec(ctx: PyContext, v: DeviceVec<WgpuRuntime, f32>) -> PyDeviceVec {
        PyDeviceVec {
            ctx,
            inner: VecInner::WgpuF32(v),
        }
    }
    fn copy_py_vec_into(
        client: &ComputeClient<WgpuRuntime>,
        obj: &Bound<'_, PyAny>,
        out: &mut DeviceVec<WgpuRuntime, f32>,
    ) -> CoreResult<()> {
        if let Ok(v) = obj.extract::<PyRef<'_, PyDeviceVec>>() {
            if let VecInner::WgpuF32(dv) = &v.inner {
                return out.copy_from(client, dv);
            }
            return Err(LibreSparseError::DeviceError(
                "callback returned DeviceVec with mismatched backend/dtype (expected wgpu f32)"
                    .into(),
            ));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
            let s = arr
                .as_slice()
                .map_err(|e| LibreSparseError::DeviceError(e.to_string()))?;
            return out.write_slice(client, s);
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
            let s = arr
                .as_slice()
                .map_err(|e| LibreSparseError::DeviceError(e.to_string()))?;
            let cast: Vec<f32> = s.iter().map(|&v| v as f32).collect();
            return out.write_slice(client, &cast);
        }
        Err(LibreSparseError::DeviceError(
            "matvec callback must return a DeviceVec or 1D NumPy array".into(),
        ))
    }
}

#[cfg(feature = "wgpu-spirv")]
impl PyTraceScalar<WgpuRuntime> for f64 {
    fn wrap_vec(ctx: PyContext, v: DeviceVec<WgpuRuntime, f64>) -> PyDeviceVec {
        PyDeviceVec {
            ctx,
            inner: VecInner::WgpuF64(v),
        }
    }
    fn copy_py_vec_into(
        client: &ComputeClient<WgpuRuntime>,
        obj: &Bound<'_, PyAny>,
        out: &mut DeviceVec<WgpuRuntime, f64>,
    ) -> CoreResult<()> {
        if let Ok(v) = obj.extract::<PyRef<'_, PyDeviceVec>>() {
            if let VecInner::WgpuF64(dv) = &v.inner {
                return out.copy_from(client, dv);
            }
            return Err(LibreSparseError::DeviceError(
                "callback returned DeviceVec with mismatched backend/dtype (expected wgpu f64)"
                    .into(),
            ));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
            let s = arr
                .as_slice()
                .map_err(|e| LibreSparseError::DeviceError(e.to_string()))?;
            return out.write_slice(client, s);
        }
        Err(LibreSparseError::DeviceError(
            "matvec callback must return a DeviceVec or 1D float64 NumPy array".into(),
        ))
    }
}

struct PyCallbackTraceOp {
    ctx: PyContext,
    dim: usize,
    matvec: Py<PyAny>,
}

impl<R: Backend, F: PyTraceScalar<R>> LinearOperator<R, F> for PyCallbackTraceOp {
    fn nrows(&self) -> usize {
        self.dim
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> CoreResult<()> {
        Python::with_gil(|py| {
            let x_py = F::wrap_vec(self.ctx.clone(), x.clone_device(client));
            let py_x = Py::new(py, x_py)
                .map_err(|e| LibreSparseError::DeviceError(format!("Python error: {e}")))?;
            let res = self
                .matvec
                .bind(py)
                .call1((py_x,))
                .map_err(|e| LibreSparseError::DeviceError(format!("Python matvec error: {e}")))?;
            F::copy_py_vec_into(client, &res, y)
        })
    }
}

// ============================================================================
// Python Functions
// ============================================================================

/// GPU `Hutch++` variance-reduced stochastic trace estimator for a `CsrMatrix`,
/// `DenseMatrix`, or matrix-free Python callable `matvec(x: DeviceVec) -> DeviceVec | ndarray`.
#[pyfunction]
#[pyo3(signature = (
    a,
    *,
    sketch_dim=None,
    num_probes=None,
    total_matvecs=None,
    power_iters=0,
    distribution="rademacher",
    seed=None,
    ctx=None,
    n=None,
    dtype="float64"
))]
#[allow(clippy::too_many_arguments)]
fn hutchpp_trace(
    a: &Bound<'_, PyAny>,
    sketch_dim: Option<usize>,
    num_probes: Option<usize>,
    total_matvecs: Option<usize>,
    power_iters: usize,
    distribution: &str,
    seed: Option<u64>,
    ctx: Option<PyContext>,
    n: Option<usize>,
    dtype: &str,
) -> PyResult<PyTraceResult> {
    let cfg = build_hutchpp_config(
        sketch_dim,
        num_probes,
        total_matvecs,
        power_iters,
        distribution,
        seed,
    )?;

    if let Ok(csr) = a.extract::<PyRef<'_, PyCsrMatrix>>() {
        return match (&csr.inner, csr.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => {
                Ok(core_hutchpp_trace(client, am, &cfg).map_err(map_err)?.into())
            }
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
                Ok(core_hutchpp_trace(client, am, &cfg).map_err(map_err)?.into())
            }
            #[cfg(feature = "wgpu")]
            (CsrInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
                Ok(core_hutchpp_trace(client, am, &cfg).map_err(map_err)?.into())
            }
            #[cfg(feature = "wgpu-spirv")]
            (CsrInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
                Ok(core_hutchpp_trace(client, am, &cfg).map_err(map_err)?.into())
            }
            _ => unreachable!(),
        };
    }

    if let Ok(dense) = a.extract::<PyRef<'_, PyDenseMatrix>>() {
        return match (&dense.inner, dense.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => {
                Ok(core_hutchpp_trace(client, am, &cfg).map_err(map_err)?.into())
            }
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
                Ok(core_hutchpp_trace(client, am, &cfg).map_err(map_err)?.into())
            }
            #[cfg(feature = "wgpu")]
            (DenseInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
                Ok(core_hutchpp_trace(client, am, &cfg).map_err(map_err)?.into())
            }
            #[cfg(feature = "wgpu-spirv")]
            (DenseInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
                Ok(core_hutchpp_trace(client, am, &cfg).map_err(map_err)?.into())
            }
            _ => unreachable!(),
        };
    }

    if a.is_callable() {
        let ctx = ctx.ok_or_else(|| {
            PyValueError::new_err("matrix-free callable requires `ctx=Context(...)`")
        })?;
        let dim = n.ok_or_else(|| {
            PyValueError::new_err("matrix-free callable requires operator dimension `n=...`")
        })?;
        let dt = Dtype::parse(dtype)?;
        if dt == Dtype::F64 && !ctx.handle.supports_f64() {
            return Err(PyRuntimeError::new_err(
                "float64 is not supported on this backend",
            ));
        }
        let op = PyCallbackTraceOp {
            ctx: ctx.clone(),
            dim,
            matvec: a.clone().unbind(),
        };
        return match (ctx.handle.as_ref(), dt) {
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F32) => Ok(
                core_hutchpp_trace::<CudaRuntime, f32, _>(client, &op, &cfg)
                    .map_err(map_err)?
                    .into(),
            ),
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F64) => Ok(
                core_hutchpp_trace::<CudaRuntime, f64, _>(client, &op, &cfg)
                    .map_err(map_err)?
                    .into(),
            ),
            #[cfg(feature = "wgpu")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F32) => Ok(
                core_hutchpp_trace::<WgpuRuntime, f32, _>(client, &op, &cfg)
                    .map_err(map_err)?
                    .into(),
            ),
            #[cfg(feature = "wgpu-spirv")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F64) => Ok(
                core_hutchpp_trace::<WgpuRuntime, f64, _>(client, &op, &cfg)
                    .map_err(map_err)?
                    .into(),
            ),
            #[allow(unreachable_patterns)]
            _ => unreachable!(),
        };
    }

    Err(PyTypeError::new_err(
        "hutchpp_trace expects a CsrMatrix, DenseMatrix, or callable(DeviceVec) -> DeviceVec",
    ))
}

/// GPU implicit matrix-function trace estimator `tr(f(A))` combining `Hutch++` deflation with
/// batched GPU Lanczos quadrature (SLQ) for symmetric matrices.
///
/// `func` may be a string (`'log'`, `'exp'`, `'inv'`, `'sqrt'`, `'pow'`, `'entropy'`) or a
/// Python scalar callable `f(x: float) -> float`.
#[pyfunction]
#[pyo3(signature = (
    a,
    func,
    *,
    param=0.0,
    sketch_dim=16,
    num_probes=16,
    lanczos_steps=25,
    power_iters=0,
    distribution="rademacher",
    sketch_function=None,
    seed=None
))]
#[allow(clippy::too_many_arguments)]
fn hutchpp_trace_fun(
    a: &Bound<'_, PyAny>,
    func: &Bound<'_, PyAny>,
    param: f64,
    sketch_dim: usize,
    num_probes: usize,
    lanczos_steps: usize,
    power_iters: usize,
    distribution: &str,
    sketch_function: Option<bool>,
    seed: Option<u64>,
) -> PyResult<PyTraceResult> {
    let hcfg = build_hutchpp_config(
        Some(sketch_dim),
        Some(num_probes),
        None,
        power_iters,
        distribution,
        seed,
    )?;
    let cfg = MatrixFunTraceConfig {
        hutchpp: hcfg,
        lanczos_steps,
        sketch_function,
    };

    if let Ok(name) = func.extract::<String>() {
        let mf = parse_matfun(&name, param)?;
        if let Ok(csr) = a.extract::<PyRef<'_, PyCsrMatrix>>() {
            return match (&csr.inner, csr.ctx.handle.as_ref()) {
                #[cfg(feature = "cuda")]
                (CsrInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => {
                    Ok(core_hutchpp_trace_fun(client, am, mf, &cfg).map_err(map_err)?.into())
                }
                #[cfg(feature = "cuda")]
                (CsrInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
                    Ok(core_hutchpp_trace_fun(client, am, mf, &cfg).map_err(map_err)?.into())
                }
                #[cfg(feature = "wgpu")]
                (CsrInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
                    Ok(core_hutchpp_trace_fun(client, am, mf, &cfg).map_err(map_err)?.into())
                }
                #[cfg(feature = "wgpu-spirv")]
                (CsrInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
                    Ok(core_hutchpp_trace_fun(client, am, mf, &cfg).map_err(map_err)?.into())
                }
                _ => unreachable!(),
            };
        }
        if let Ok(dense) = a.extract::<PyRef<'_, PyDenseMatrix>>() {
            return match (&dense.inner, dense.ctx.handle.as_ref()) {
                #[cfg(feature = "cuda")]
                (DenseInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => {
                    Ok(core_hutchpp_trace_fun(client, am, mf, &cfg).map_err(map_err)?.into())
                }
                #[cfg(feature = "cuda")]
                (DenseInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
                    Ok(core_hutchpp_trace_fun(client, am, mf, &cfg).map_err(map_err)?.into())
                }
                #[cfg(feature = "wgpu")]
                (DenseInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
                    Ok(core_hutchpp_trace_fun(client, am, mf, &cfg).map_err(map_err)?.into())
                }
                #[cfg(feature = "wgpu-spirv")]
                (DenseInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
                    Ok(core_hutchpp_trace_fun(client, am, mf, &cfg).map_err(map_err)?.into())
                }
                _ => unreachable!(),
            };
        }
        return Err(PyTypeError::new_err(
            "hutchpp_trace_fun expects a CsrMatrix or DenseMatrix",
        ));
    }

    if func.is_callable() {
        let py_fn = func.clone().unbind();
        let eval_fn = |x: f64| -> f64 {
            Python::with_gil(|py| {
                py_fn
                    .bind(py)
                    .call1((x,))
                    .and_then(|v| v.extract::<f64>())
                    .unwrap_or(f64::NAN)
            })
        };
        if let Ok(csr) = a.extract::<PyRef<'_, PyCsrMatrix>>() {
            return match (&csr.inner, csr.ctx.handle.as_ref()) {
                #[cfg(feature = "cuda")]
                (CsrInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => Ok(
                    core_hutchpp_trace_fun_with(client, am, eval_fn, &cfg)
                        .map_err(map_err)?
                        .into(),
                ),
                #[cfg(feature = "cuda")]
                (CsrInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => Ok(
                    core_hutchpp_trace_fun_with(client, am, eval_fn, &cfg)
                        .map_err(map_err)?
                        .into(),
                ),
                #[cfg(feature = "wgpu")]
                (CsrInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => Ok(
                    core_hutchpp_trace_fun_with(client, am, eval_fn, &cfg)
                        .map_err(map_err)?
                        .into(),
                ),
                #[cfg(feature = "wgpu-spirv")]
                (CsrInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => Ok(
                    core_hutchpp_trace_fun_with(client, am, eval_fn, &cfg)
                        .map_err(map_err)?
                        .into(),
                ),
                _ => unreachable!(),
            };
        }
        if let Ok(dense) = a.extract::<PyRef<'_, PyDenseMatrix>>() {
            return match (&dense.inner, dense.ctx.handle.as_ref()) {
                #[cfg(feature = "cuda")]
                (DenseInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => Ok(
                    core_hutchpp_trace_fun_with(client, am, eval_fn, &cfg)
                        .map_err(map_err)?
                        .into(),
                ),
                #[cfg(feature = "cuda")]
                (DenseInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => Ok(
                    core_hutchpp_trace_fun_with(client, am, eval_fn, &cfg)
                        .map_err(map_err)?
                        .into(),
                ),
                #[cfg(feature = "wgpu")]
                (DenseInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => Ok(
                    core_hutchpp_trace_fun_with(client, am, eval_fn, &cfg)
                        .map_err(map_err)?
                        .into(),
                ),
                #[cfg(feature = "wgpu-spirv")]
                (DenseInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => Ok(
                    core_hutchpp_trace_fun_with(client, am, eval_fn, &cfg)
                        .map_err(map_err)?
                        .into(),
                ),
                _ => unreachable!(),
            };
        }
        return Err(PyTypeError::new_err(
            "hutchpp_trace_fun expects a CsrMatrix or DenseMatrix",
        ));
    }

    Err(PyTypeError::new_err(
        "func must be a string ('log', 'exp', 'inv', 'sqrt', 'pow', 'entropy') or a Python callable",
    ))
}

/// GPU `Hutch++` trace estimator for the matrix exponential `tr(exp(t * A))` using Expokit
/// `expmv` (non-symmetric Arnoldi) or `expmv_symmetric` (symmetric Lanczos).
#[pyfunction]
#[pyo3(signature = (
    a,
    t,
    *,
    symmetric=true,
    krylov_dim=30,
    tol=1e-7,
    sketch_dim=None,
    num_probes=None,
    total_matvecs=None,
    power_iters=0,
    distribution="rademacher",
    seed=None
))]
#[allow(clippy::too_many_arguments)]
fn hutchpp_trace_expmv(
    a: &Bound<'_, PyAny>,
    t: f64,
    symmetric: bool,
    krylov_dim: usize,
    tol: f64,
    sketch_dim: Option<usize>,
    num_probes: Option<usize>,
    total_matvecs: Option<usize>,
    power_iters: usize,
    distribution: &str,
    seed: Option<u64>,
) -> PyResult<PyTraceResult> {
    let hcfg = build_hutchpp_config(
        sketch_dim,
        num_probes,
        total_matvecs,
        power_iters,
        distribution,
        seed,
    )?;
    let ecfg = ExpmvConfig {
        krylov_dim,
        tol,
        ..Default::default()
    };

    if let Ok(csr) = a.extract::<PyRef<'_, PyCsrMatrix>>() {
        return match (&csr.inner, csr.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => Ok(
                core_hutchpp_trace_expmv(client, am, t, symmetric, &ecfg, &hcfg)
                    .map_err(map_err)?
                    .into(),
            ),
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => Ok(
                core_hutchpp_trace_expmv(client, am, t, symmetric, &ecfg, &hcfg)
                    .map_err(map_err)?
                    .into(),
            ),
            #[cfg(feature = "wgpu")]
            (CsrInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => Ok(
                core_hutchpp_trace_expmv(client, am, t, symmetric, &ecfg, &hcfg)
                    .map_err(map_err)?
                    .into(),
            ),
            #[cfg(feature = "wgpu-spirv")]
            (CsrInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => Ok(
                core_hutchpp_trace_expmv(client, am, t, symmetric, &ecfg, &hcfg)
                    .map_err(map_err)?
                    .into(),
            ),
            _ => unreachable!(),
        };
    }

    if let Ok(dense) = a.extract::<PyRef<'_, PyDenseMatrix>>() {
        return match (&dense.inner, dense.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => Ok(
                core_hutchpp_trace_expmv(client, am, t, symmetric, &ecfg, &hcfg)
                    .map_err(map_err)?
                    .into(),
            ),
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => Ok(
                core_hutchpp_trace_expmv(client, am, t, symmetric, &ecfg, &hcfg)
                    .map_err(map_err)?
                    .into(),
            ),
            #[cfg(feature = "wgpu")]
            (DenseInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => Ok(
                core_hutchpp_trace_expmv(client, am, t, symmetric, &ecfg, &hcfg)
                    .map_err(map_err)?
                    .into(),
            ),
            #[cfg(feature = "wgpu-spirv")]
            (DenseInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => Ok(
                core_hutchpp_trace_expmv(client, am, t, symmetric, &ecfg, &hcfg)
                    .map_err(map_err)?
                    .into(),
            ),
            _ => unreachable!(),
        };
    }

    Err(PyTypeError::new_err(
        "hutchpp_trace_expmv expects a CsrMatrix or DenseMatrix",
    ))
}

/// GPU `XTrace` exchangeability-based variance-reduced trace estimator (Epperly–Tropp–Webber 2024).
#[pyfunction]
#[pyo3(signature = (
    a,
    *,
    num_samples=None,
    total_matvecs=None,
    distribution="sphere",
    seed=None,
    ctx=None,
    n=None,
    dtype="float64"
))]
#[allow(clippy::too_many_arguments)]
fn xtrace(
    a: &Bound<'_, PyAny>,
    num_samples: Option<usize>,
    total_matvecs: Option<usize>,
    distribution: &str,
    seed: Option<u64>,
    ctx: Option<PyContext>,
    n: Option<usize>,
    dtype: &str,
) -> PyResult<PyTraceResult> {
    let cfg = build_xtrace_config(
        num_samples,
        total_matvecs,
        distribution,
        ProbeDistribution::Sphere,
        seed,
    )?;

    if let Ok(csr) = a.extract::<PyRef<'_, PyCsrMatrix>>() {
        return match (&csr.inner, csr.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => {
                Ok(core_xtrace(client, am, &cfg).map_err(map_err)?.into())
            }
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
                Ok(core_xtrace(client, am, &cfg).map_err(map_err)?.into())
            }
            #[cfg(feature = "wgpu")]
            (CsrInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
                Ok(core_xtrace(client, am, &cfg).map_err(map_err)?.into())
            }
            #[cfg(feature = "wgpu-spirv")]
            (CsrInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
                Ok(core_xtrace(client, am, &cfg).map_err(map_err)?.into())
            }
            _ => unreachable!(),
        };
    }

    if let Ok(dense) = a.extract::<PyRef<'_, PyDenseMatrix>>() {
        return match (&dense.inner, dense.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => {
                Ok(core_xtrace(client, am, &cfg).map_err(map_err)?.into())
            }
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
                Ok(core_xtrace(client, am, &cfg).map_err(map_err)?.into())
            }
            #[cfg(feature = "wgpu")]
            (DenseInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
                Ok(core_xtrace(client, am, &cfg).map_err(map_err)?.into())
            }
            #[cfg(feature = "wgpu-spirv")]
            (DenseInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
                Ok(core_xtrace(client, am, &cfg).map_err(map_err)?.into())
            }
            _ => unreachable!(),
        };
    }

    if a.is_callable() {
        let ctx = ctx.ok_or_else(|| {
            PyValueError::new_err("matrix-free callable requires `ctx=Context(...)`")
        })?;
        let dim = n.ok_or_else(|| {
            PyValueError::new_err("matrix-free callable requires operator dimension `n=...`")
        })?;
        let dt = Dtype::parse(dtype)?;
        if dt == Dtype::F64 && !ctx.handle.supports_f64() {
            return Err(PyRuntimeError::new_err(
                "float64 is not supported on this backend",
            ));
        }
        let op = PyCallbackTraceOp {
            ctx: ctx.clone(),
            dim,
            matvec: a.clone().unbind(),
        };
        return match (ctx.handle.as_ref(), dt) {
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F32) => Ok(
                core_xtrace::<CudaRuntime, f32, _>(client, &op, &cfg)
                    .map_err(map_err)?
                    .into(),
            ),
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F64) => Ok(
                core_xtrace::<CudaRuntime, f64, _>(client, &op, &cfg)
                    .map_err(map_err)?
                    .into(),
            ),
            #[cfg(feature = "wgpu")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F32) => Ok(
                core_xtrace::<WgpuRuntime, f32, _>(client, &op, &cfg)
                    .map_err(map_err)?
                    .into(),
            ),
            #[cfg(feature = "wgpu-spirv")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F64) => Ok(
                core_xtrace::<WgpuRuntime, f64, _>(client, &op, &cfg)
                    .map_err(map_err)?
                    .into(),
            ),
            #[allow(unreachable_patterns)]
            _ => unreachable!(),
        };
    }

    Err(PyTypeError::new_err(
        "xtrace expects a CsrMatrix, DenseMatrix, or callable(DeviceVec) -> DeviceVec",
    ))
}

/// GPU joint `XTrace` + `XDiag` trace and diagonal estimator (Epperly–Tropp–Webber 2024).
///
/// Set `symmetric=False` for general non-symmetric matrices (computes `A^T * Q` automatically).
#[pyfunction]
#[pyo3(signature = (
    a,
    *,
    num_samples=None,
    total_matvecs=None,
    distribution="rademacher",
    symmetric=true,
    seed=None,
    ctx=None,
    n=None,
    dtype="float64"
))]
#[allow(clippy::too_many_arguments)]
fn xtrace_diag(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    num_samples: Option<usize>,
    total_matvecs: Option<usize>,
    distribution: &str,
    symmetric: bool,
    seed: Option<u64>,
    ctx: Option<PyContext>,
    n: Option<usize>,
    dtype: &str,
) -> PyResult<PyXTraceDiagResult> {
    let cfg = build_xtrace_config(
        num_samples,
        total_matvecs,
        distribution,
        ProbeDistribution::Rademacher,
        seed,
    )?;

    if let Ok(csr) = a.extract::<PyRef<'_, PyCsrMatrix>>() {
        return match (&csr.inner, csr.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => {
                let res = if symmetric {
                    core_xtrace_diag(client, am, &cfg)
                } else {
                    let pair = CsrTransposePair::new(client, am.clone_device(client))
                        .map_err(map_err)?;
                    core_xtrace_diag_nonsym(client, &pair, &cfg)
                }
                .map_err(map_err)?;
                wrap_xtrace_diag(py, csr.ctx.clone(), res)
            }
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
                let res = if symmetric {
                    core_xtrace_diag(client, am, &cfg)
                } else {
                    let pair = CsrTransposePair::new(client, am.clone_device(client))
                        .map_err(map_err)?;
                    core_xtrace_diag_nonsym(client, &pair, &cfg)
                }
                .map_err(map_err)?;
                wrap_xtrace_diag(py, csr.ctx.clone(), res)
            }
            #[cfg(feature = "wgpu")]
            (CsrInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
                let res = if symmetric {
                    core_xtrace_diag(client, am, &cfg)
                } else {
                    let pair = CsrTransposePair::new(client, am.clone_device(client))
                        .map_err(map_err)?;
                    core_xtrace_diag_nonsym(client, &pair, &cfg)
                }
                .map_err(map_err)?;
                wrap_xtrace_diag(py, csr.ctx.clone(), res)
            }
            #[cfg(feature = "wgpu-spirv")]
            (CsrInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
                let res = if symmetric {
                    core_xtrace_diag(client, am, &cfg)
                } else {
                    let pair = CsrTransposePair::new(client, am.clone_device(client))
                        .map_err(map_err)?;
                    core_xtrace_diag_nonsym(client, &pair, &cfg)
                }
                .map_err(map_err)?;
                wrap_xtrace_diag(py, csr.ctx.clone(), res)
            }
            _ => unreachable!(),
        };
    }

    if let Ok(dense) = a.extract::<PyRef<'_, PyDenseMatrix>>() {
        return match (&dense.inner, dense.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => {
                let res = if symmetric {
                    core_xtrace_diag(client, am, &cfg)
                } else {
                    core_xtrace_diag_nonsym(client, am, &cfg)
                }
                .map_err(map_err)?;
                wrap_xtrace_diag(py, dense.ctx.clone(), res)
            }
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
                let res = if symmetric {
                    core_xtrace_diag(client, am, &cfg)
                } else {
                    core_xtrace_diag_nonsym(client, am, &cfg)
                }
                .map_err(map_err)?;
                wrap_xtrace_diag(py, dense.ctx.clone(), res)
            }
            #[cfg(feature = "wgpu")]
            (DenseInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
                let res = if symmetric {
                    core_xtrace_diag(client, am, &cfg)
                } else {
                    core_xtrace_diag_nonsym(client, am, &cfg)
                }
                .map_err(map_err)?;
                wrap_xtrace_diag(py, dense.ctx.clone(), res)
            }
            #[cfg(feature = "wgpu-spirv")]
            (DenseInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
                let res = if symmetric {
                    core_xtrace_diag(client, am, &cfg)
                } else {
                    core_xtrace_diag_nonsym(client, am, &cfg)
                }
                .map_err(map_err)?;
                wrap_xtrace_diag(py, dense.ctx.clone(), res)
            }
            _ => unreachable!(),
        };
    }

    if a.is_callable() {
        if !symmetric {
            return Err(PyValueError::new_err(
                "matrix-free callable xtrace_diag currently supports symmetric=True",
            ));
        }
        let ctx = ctx.ok_or_else(|| {
            PyValueError::new_err("matrix-free callable requires `ctx=Context(...)`")
        })?;
        let dim = n.ok_or_else(|| {
            PyValueError::new_err("matrix-free callable requires operator dimension `n=...`")
        })?;
        let dt = Dtype::parse(dtype)?;
        if dt == Dtype::F64 && !ctx.handle.supports_f64() {
            return Err(PyRuntimeError::new_err(
                "float64 is not supported on this backend",
            ));
        }
        let op = PyCallbackTraceOp {
            ctx: ctx.clone(),
            dim,
            matvec: a.clone().unbind(),
        };
        return match (ctx.handle.as_ref(), dt) {
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F32) => {
                let res = core_xtrace_diag::<CudaRuntime, f32, _>(client, &op, &cfg)
                    .map_err(map_err)?;
                wrap_xtrace_diag(py, ctx, res)
            }
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F64) => {
                let res = core_xtrace_diag::<CudaRuntime, f64, _>(client, &op, &cfg)
                    .map_err(map_err)?;
                wrap_xtrace_diag(py, ctx, res)
            }
            #[cfg(feature = "wgpu")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F32) => {
                let res = core_xtrace_diag::<WgpuRuntime, f32, _>(client, &op, &cfg)
                    .map_err(map_err)?;
                wrap_xtrace_diag(py, ctx, res)
            }
            #[cfg(feature = "wgpu-spirv")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F64) => {
                let res = core_xtrace_diag::<WgpuRuntime, f64, _>(client, &op, &cfg)
                    .map_err(map_err)?;
                wrap_xtrace_diag(py, ctx, res)
            }
            #[allow(unreachable_patterns)]
            _ => unreachable!(),
        };
    }

    Err(PyTypeError::new_err(
        "xtrace_diag expects a CsrMatrix, DenseMatrix, or callable(DeviceVec) -> DeviceVec",
    ))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTraceResult>()?;
    m.add_class::<PyXTraceDiagResult>()?;
    m.add_function(wrap_pyfunction!(hutchpp_trace, m)?)?;
    m.add_function(wrap_pyfunction!(hutchpp_trace_fun, m)?)?;
    m.add_function(wrap_pyfunction!(hutchpp_trace_expmv, m)?)?;
    m.add_function(wrap_pyfunction!(xtrace, m)?)?;
    m.add_function(wrap_pyfunction!(xtrace_diag, m)?)?;
    Ok(())
}
