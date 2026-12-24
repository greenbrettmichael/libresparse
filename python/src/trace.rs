//! Python `PyO3` bindings for GPU stochastic trace and diagonal estimation:
//! `Hutch++` (`hutchpp_trace`, `hutchpp_trace_fun`, `hutchpp_trace_expmv`),
//! `XTrace` (`xtrace`), and `XDiag` (`xtrace_diag`), along with result containers
//! `TraceResult` and `XTraceDiagResult`.
//!
//! Enables matrix-free estimation of `tr(A)`, `tr(f(A))` (e.g., log-determinant,
//! von Neumann entropy, Schatten norms, Estrada index), and `diag(A)` on GPU.

#[cfg(feature = "cuda")]
use libresparse::CudaRuntime;
#[cfg(feature = "wgpu")]
use libresparse::WgpuRuntime;
use libresparse::{
    Backend, ComputeClient, CsrTransposePair, DeviceVec, ExpmvConfig, HutchppConfig,
    LibreSparseError, LinearOperator, MatrixFunTraceConfig, MatrixFunction, ProbeDistribution,
    Result as CoreResult, Scalar, TraceResult, XTraceConfig, XTraceDiagResult,
    hutchpp_trace as core_hutchpp_trace, hutchpp_trace_expmv as core_hutchpp_trace_expmv,
    hutchpp_trace_fun as core_hutchpp_trace_fun,
    hutchpp_trace_fun_with as core_hutchpp_trace_fun_with, xtrace as core_xtrace,
    xtrace_diag as core_xtrace_diag, xtrace_diag_nonsym as core_xtrace_diag_nonsym,
};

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
///
/// Returned by `hutchpp_trace`, `hutchpp_trace_fun`, `hutchpp_trace_expmv`,
/// and `xtrace`. Commonly used for matrix-free log-determinant computation
/// (`log det(A) = tr(log(A))`), Gaussian process marginal likelihoods,
/// partition functions (`tr(exp(-β H))`), Estrada indices, von Neumann
/// entropy, and Hessian/Fisher trace diagnostics in scientific computing and
/// machine learning.
///
/// Attributes
/// ----------
/// trace : float
///     Total estimated trace ``tr(A)`` or ``tr(f(A))`` equal to
///     ``low_rank_trace + residual_trace``.
/// std_error : float
///     Estimated standard error of the stochastic trace estimate.
/// low_rank_trace : float
///     Exact trace contribution from the deflated low-rank subspace.
/// residual_trace : float
///     Stochastic Hutchinson / leave-one-out trace estimate of the deflated
///     residual operator.
/// matvecs : int
///     Total number of matrix-vector products with ``A`` (or ``f(A)``)
///     consumed during estimation.
/// sketch_rank : int
///     Rank of the orthonormal sketch subspace used for variance reduction.
#[pyclass(name = "TraceResult")]
#[derive(Clone, Debug)]
pub struct PyTraceResult {
    /// Total estimated trace ``tr(A)`` or ``tr(f(A))``.
    #[pyo3(get)]
    pub trace: f64,
    /// Estimated standard error of `trace`.
    #[pyo3(get)]
    pub std_error: f64,
    /// Exact trace contribution from the deflated low-rank subspace.
    #[pyo3(get)]
    pub low_rank_trace: f64,
    /// Stochastic residual trace estimate on the orthogonal complement.
    #[pyo3(get)]
    pub residual_trace: f64,
    /// Total number of matrix-vector products consumed.
    #[pyo3(get)]
    pub matvecs: usize,
    /// Rank of the orthonormal deflation subspace.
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

/// Result of GPU joint `XTrace` + `XDiag` trace and diagonal estimation.
///
/// Returned by `xtrace_diag`. Simultaneously provides an unbiased,
/// exchangeability-based variance-reduced estimate of both ``tr(A)`` and the
/// full diagonal ``diag(A)`` from a single set of randomized matrix-vector
/// products. Commonly used for inverse-diagonal / marginal-variance
/// estimation, diagonal preconditioning of matrix-free operators, and graph
/// centrality / subgraph-counting metrics.
///
/// Attributes
/// ----------
/// trace : float
///     Estimated matrix trace ``tr(A)``.
/// trace_std_error : float
///     Estimated standard error of `trace`.
/// matvecs : int
///     Total number of matrix-vector products consumed.
/// sketch_rank : int
///     Rank of the leave-one-out orthonormal sketch basis.
/// diag : DeviceVec
///     GPU-resident vector of length ``n`` containing the estimated diagonal
///     entries of ``A``.
/// diag_std_error : DeviceVec
///     GPU-resident vector of length ``n`` containing entrywise standard
///     errors for `diag`.
#[pyclass(name = "XTraceDiagResult")]
pub struct PyXTraceDiagResult {
    /// Estimated matrix trace ``tr(A)``.
    #[pyo3(get)]
    pub trace: f64,
    /// Estimated standard error of `trace`.
    #[pyo3(get)]
    pub trace_std_error: f64,
    /// Total number of matrix-vector products consumed.
    #[pyo3(get)]
    pub matvecs: usize,
    /// Rank of the orthonormal sketch basis.
    #[pyo3(get)]
    pub sketch_rank: usize,
    diag_vec: Py<PyDeviceVec>,
    diag_se_vec: Py<PyDeviceVec>,
}

#[pymethods]
impl PyXTraceDiagResult {
    /// Estimated diagonal vector ``diag(A)`` on the GPU.
    ///
    /// Returns
    /// -------
    /// DeviceVec
    ///     1D GPU vector of length ``n`` with the same backend and dtype as
    ///     the input operator.
    #[getter]
    fn diag(&self, py: Python<'_>) -> Py<PyDeviceVec> {
        self.diag_vec.clone_ref(py)
    }

    /// Entrywise standard error vector for `diag` on the GPU.
    ///
    /// Returns
    /// -------
    /// DeviceVec
    ///     1D GPU vector of length ``n`` holding the estimated standard error
    ///     of each diagonal entry.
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
            let res =
                self.matvec.bind(py).call1((py_x,)).map_err(|e| {
                    LibreSparseError::DeviceError(format!("Python matvec error: {e}"))
                })?;
            F::copy_py_vec_into(client, &res, y)
        })
    }
}

// ============================================================================
// Python Functions
// ============================================================================

/// Estimate ``tr(A)`` on GPU using the variance-reduced `Hutch++` algorithm.
///
/// Combines a randomized range finder (computing an orthonormal basis ``Q``
/// capturing the dominant eigenspace of ``A``) with an exact projected trace
/// ``tr(Qᵀ A Q)`` and a classical Hutchinson estimate on the deflated residual
/// ``(I - Q Qᵀ) A (I - Q Qᵀ)``. Achieves ``O(1/m)`` convergence in the number
/// of matrix-vector products ``m``, improving quadratically over standard
/// Hutchinson's ``O(1/√m)`` rate for matrices with decaying spectra.
///
/// Parameters
/// ----------
/// a : CsrMatrix or DenseMatrix or callable
///     Square ``n × n`` linear operator. May be a GPU `CsrMatrix`, a GPU
///     `DenseMatrix`, or a matrix-free Python callable ``matvec(x: DeviceVec) -> DeviceVec | ndarray``
///     (in which case `ctx` and `n` must be provided).
/// sketch_dim : int, optional
///     Number of sketching vectors used to construct the deflation subspace
///     ``Q``. Defaults to ``16`` when `total_matvecs` is ``None``, or
///     automatically budgeted from `total_matvecs`.
/// num_probes : int, optional
///     Number of Hutchinson probe vectors used for the deflated residual.
///     Defaults to ``16`` when `total_matvecs` is ``None``, or automatically
///     budgeted from `total_matvecs`.
/// total_matvecs : int, optional
///     Optional total matvec budget ``m`` automatically partitioned between
///     sketching and residual probing (roughly ``m/3`` each for ``A S``,
///     ``A Q``, and residual probes). Explicit `sketch_dim` or `num_probes`
///     override the corresponding split.
/// power_iters : int, default=0
///     Number of subspace power iterations applied to sharpen the deflation
///     basis ``Q`` for matrices with slowly decaying singular values.
/// distribution : str, default='rademacher'
///     Random probe distribution: ``'rademacher'`` (alias ``'rad'``; entries
///     ±1), ``'gaussian'`` (aliases ``'gauss'``, ``'normal'``), or
///     ``'sphere'`` (alias ``'spherical'``; uniform on √n · S^(n-1)).
/// seed : int, optional
///     Optional 64-bit RNG seed for reproducible probe generation.
/// ctx : Context, optional
///     GPU execution context. Required when `a` is a matrix-free callable;
///     ignored for `CsrMatrix` / `DenseMatrix`.
/// n : int, optional
///     Operator dimension ``n``. Required when `a` is a matrix-free callable;
///     ignored for `CsrMatrix` / `DenseMatrix`.
/// dtype : str, default='float64'
///     Scalar dtype (``'float32'``/``'f32'`` or ``'float64'``/``'f64'``) used
///     when `a` is a matrix-free callable.
///
/// Returns
/// -------
/// TraceResult
///     Trace estimate, standard error, low-rank/residual breakdown, matvec
///     count, and effective sketch rank.
///
/// Raises
/// ------
/// ValueError
///     If `distribution` or `dtype` is invalid, or if `a` is callable and
///     `ctx` or `n` is omitted.
/// TypeError
///     If `a` is not a `CsrMatrix`, `DenseMatrix`, or callable.
/// RuntimeError
///     If `dtype='float64'` is requested on a backend without FP64 support,
///     or if the GPU computation or callback fails.
///
/// References
/// ----------
/// Hutchinson, M. F. (1990). "A stochastic estimator of the trace of the
/// influence matrix for Laplacian smoothing splines." *Communications in
/// Statistics - Simulation and Computation*, 19(2), 433–450.
///
/// Meyer, R. A., Musco, C., Musco, C., & Woodruff, D. P. (2021). "Hutch++:
/// Optimal stochastic trace estimation." *Symposium on Simplicity in
/// Algorithms (SOSA)*, 142–155.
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
                Ok(core_hutchpp_trace(client, am, &cfg)
                    .map_err(map_err)?
                    .into())
            }
            #[cfg(feature = "cuda")]
            (CsrInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
                Ok(core_hutchpp_trace(client, am, &cfg)
                    .map_err(map_err)?
                    .into())
            }
            #[cfg(feature = "wgpu")]
            (CsrInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
                Ok(core_hutchpp_trace(client, am, &cfg)
                    .map_err(map_err)?
                    .into())
            }
            #[cfg(feature = "wgpu-spirv")]
            (CsrInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
                Ok(core_hutchpp_trace(client, am, &cfg)
                    .map_err(map_err)?
                    .into())
            }
            _ => unreachable!(),
        };
    }

    if let Ok(dense) = a.extract::<PyRef<'_, PyDenseMatrix>>() {
        return match (&dense.inner, dense.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => {
                Ok(core_hutchpp_trace(client, am, &cfg)
                    .map_err(map_err)?
                    .into())
            }
            #[cfg(feature = "cuda")]
            (DenseInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
                Ok(core_hutchpp_trace(client, am, &cfg)
                    .map_err(map_err)?
                    .into())
            }
            #[cfg(feature = "wgpu")]
            (DenseInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
                Ok(core_hutchpp_trace(client, am, &cfg)
                    .map_err(map_err)?
                    .into())
            }
            #[cfg(feature = "wgpu-spirv")]
            (DenseInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
                Ok(core_hutchpp_trace(client, am, &cfg)
                    .map_err(map_err)?
                    .into())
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
            (ClientHandle::Cuda { client, .. }, Dtype::F32) => {
                Ok(core_hutchpp_trace::<CudaRuntime, f32, _>(client, &op, &cfg)
                    .map_err(map_err)?
                    .into())
            }
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F64) => {
                Ok(core_hutchpp_trace::<CudaRuntime, f64, _>(client, &op, &cfg)
                    .map_err(map_err)?
                    .into())
            }
            #[cfg(feature = "wgpu")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F32) => {
                Ok(core_hutchpp_trace::<WgpuRuntime, f32, _>(client, &op, &cfg)
                    .map_err(map_err)?
                    .into())
            }
            #[cfg(feature = "wgpu-spirv")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F64) => {
                Ok(core_hutchpp_trace::<WgpuRuntime, f64, _>(client, &op, &cfg)
                    .map_err(map_err)?
                    .into())
            }
            #[allow(unreachable_patterns)]
            _ => unreachable!(),
        };
    }

    Err(PyTypeError::new_err(
        "hutchpp_trace expects a CsrMatrix, DenseMatrix, or callable(DeviceVec) -> DeviceVec",
    ))
}

/// Estimate ``tr(f(A))`` for a symmetric matrix on GPU via `Hutch++` + SLQ.
///
/// Combines `Hutch++` low-rank subspace deflation with batched GPU Stochastic
/// Lanczos Quadrature (SLQ, Ubaru–Chen–Saad 2017) to estimate the trace of an
/// implicit matrix function ``f(A)`` without forming ``f(A)`` explicitly.
/// Commonly used for log-determinants (``log det(A) = tr(log(A))``),
/// matrix square-root/power traces (Schatten norms), von Neumann entropy
/// (``-tr(A log A)``), matrix inverse traces, and partition functions
/// (``tr(exp(t A))``).
///
/// Parameters
/// ----------
/// a : CsrMatrix or DenseMatrix
///     Square symmetric ``n × n`` GPU matrix (must be SPD for ``'log'``,
///     ``'sqrt'``, ``'entropy'``, or fractional ``'pow'``).
/// func : str or callable
///     Scalar function ``f`` applied to the spectrum of ``A``. May be a
///     built-in name:
///
///     - ``'log'`` (alias ``'logdet'``): ``f(x) = ln(x)``
///     - ``'exp'``: ``f(x) = exp(param * x)``
///     - ``'inv'`` (alias ``'inverse'``): ``f(x) = 1 / x``
///     - ``'sqrt'``: ``f(x) = √x``
///     - ``'pow'`` (alias ``'power'``): ``f(x) = x^param``
///     - ``'entropy'`` (alias ``'von_neumann'``): ``f(x) = -x ln(x)``
///
///     Or any Python scalar callable ``f(x: float) -> float``.
/// param : float, default=0.0
///     Scalar parameter used by ``'exp'`` (exponent scale ``t``) and
///     ``'pow'`` (exponent ``p``). Ignored by other functions.
/// sketch_dim : int, default=16
///     Number of sketch vectors for the `Hutch++` deflation subspace ``Q``.
/// num_probes : int, default=16
///     Number of deflated SLQ random probe vectors.
/// lanczos_steps : int, default=25
///     Number of Lanczos tridiagonalization steps per quadrature probe
///     (determines Gauss quadrature order).
/// power_iters : int, default=0
///     Number of subspace power iterations applied to the deflation basis.
/// distribution : str, default='rademacher'
///     Random probe distribution: ``'rademacher'`` (alias ``'rad'``),
///     ``'gaussian'`` (aliases ``'gauss'``, ``'normal'``), or ``'sphere'``
///     (alias ``'spherical'``).
/// sketch_function : bool, optional
///     If `True`, build the deflation sketch using ``f(A) S`` (via Lanczos)
///     instead of ``A S``; if `False`, sketch ``A`` directly; if ``None``,
///     choose automatically based on `func` (e.g., sketches ``f(A)`` when
///     small eigenvalues dominate such as ``'inv'`` or ``'log'``).
/// seed : int, optional
///     Optional 64-bit RNG seed for reproducible probe generation.
///
/// Returns
/// -------
/// TraceResult
///     Estimated ``tr(f(A))``, standard error, low-rank/residual breakdown,
///     total matvecs, and sketch rank.
///
/// Raises
/// ------
/// ValueError
///     If `func` is an unknown string or `distribution` is invalid.
/// TypeError
///     If `a` is not a `CsrMatrix` or `DenseMatrix`, or `func` is neither a
///     string nor a callable.
/// RuntimeError
///     If ``a`` is non-square, `f(x)` evaluates to NaN/infinity on the
///     spectrum, or GPU execution fails.
///
/// References
/// ----------
/// Ubaru, S., Chen, J., & Saad, Y. (2017). "Fast estimation of tr(f(A)) via
/// stochastic Lanczos quadrature." *SIAM Journal on Matrix Analysis and
/// Applications*, 38(4), 1075–1099.
///
/// Meyer, R. A., Musco, C., Musco, C., & Woodruff, D. P. (2021). "Hutch++:
/// Optimal stochastic trace estimation." *Symposium on Simplicity in
/// Algorithms (SOSA)*, 142–155.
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
                    Ok(core_hutchpp_trace_fun(client, am, mf, &cfg)
                        .map_err(map_err)?
                        .into())
                }
                #[cfg(feature = "cuda")]
                (CsrInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
                    Ok(core_hutchpp_trace_fun(client, am, mf, &cfg)
                        .map_err(map_err)?
                        .into())
                }
                #[cfg(feature = "wgpu")]
                (CsrInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
                    Ok(core_hutchpp_trace_fun(client, am, mf, &cfg)
                        .map_err(map_err)?
                        .into())
                }
                #[cfg(feature = "wgpu-spirv")]
                (CsrInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
                    Ok(core_hutchpp_trace_fun(client, am, mf, &cfg)
                        .map_err(map_err)?
                        .into())
                }
                _ => unreachable!(),
            };
        }
        if let Ok(dense) = a.extract::<PyRef<'_, PyDenseMatrix>>() {
            return match (&dense.inner, dense.ctx.handle.as_ref()) {
                #[cfg(feature = "cuda")]
                (DenseInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => {
                    Ok(core_hutchpp_trace_fun(client, am, mf, &cfg)
                        .map_err(map_err)?
                        .into())
                }
                #[cfg(feature = "cuda")]
                (DenseInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
                    Ok(core_hutchpp_trace_fun(client, am, mf, &cfg)
                        .map_err(map_err)?
                        .into())
                }
                #[cfg(feature = "wgpu")]
                (DenseInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
                    Ok(core_hutchpp_trace_fun(client, am, mf, &cfg)
                        .map_err(map_err)?
                        .into())
                }
                #[cfg(feature = "wgpu-spirv")]
                (DenseInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
                    Ok(core_hutchpp_trace_fun(client, am, mf, &cfg)
                        .map_err(map_err)?
                        .into())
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
                (CsrInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => {
                    Ok(core_hutchpp_trace_fun_with(client, am, eval_fn, &cfg)
                        .map_err(map_err)?
                        .into())
                }
                #[cfg(feature = "cuda")]
                (CsrInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
                    Ok(core_hutchpp_trace_fun_with(client, am, eval_fn, &cfg)
                        .map_err(map_err)?
                        .into())
                }
                #[cfg(feature = "wgpu")]
                (CsrInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
                    Ok(core_hutchpp_trace_fun_with(client, am, eval_fn, &cfg)
                        .map_err(map_err)?
                        .into())
                }
                #[cfg(feature = "wgpu-spirv")]
                (CsrInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
                    Ok(core_hutchpp_trace_fun_with(client, am, eval_fn, &cfg)
                        .map_err(map_err)?
                        .into())
                }
                _ => unreachable!(),
            };
        }
        if let Ok(dense) = a.extract::<PyRef<'_, PyDenseMatrix>>() {
            return match (&dense.inner, dense.ctx.handle.as_ref()) {
                #[cfg(feature = "cuda")]
                (DenseInner::CudaF32(am), ClientHandle::Cuda { client, .. }) => {
                    Ok(core_hutchpp_trace_fun_with(client, am, eval_fn, &cfg)
                        .map_err(map_err)?
                        .into())
                }
                #[cfg(feature = "cuda")]
                (DenseInner::CudaF64(am), ClientHandle::Cuda { client, .. }) => {
                    Ok(core_hutchpp_trace_fun_with(client, am, eval_fn, &cfg)
                        .map_err(map_err)?
                        .into())
                }
                #[cfg(feature = "wgpu")]
                (DenseInner::WgpuF32(am), ClientHandle::Wgpu { client, .. }) => {
                    Ok(core_hutchpp_trace_fun_with(client, am, eval_fn, &cfg)
                        .map_err(map_err)?
                        .into())
                }
                #[cfg(feature = "wgpu-spirv")]
                (DenseInner::WgpuF64(am), ClientHandle::Wgpu { client, .. }) => {
                    Ok(core_hutchpp_trace_fun_with(client, am, eval_fn, &cfg)
                        .map_err(map_err)?
                        .into())
                }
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

/// Estimate ``tr(exp(t A))`` on GPU via `Hutch++` + Krylov `expmv`.
///
/// Evaluates the trace of the matrix exponential ``tr(exp(t A))`` (such as
/// quantum/statistical partition functions ``Z(β) = tr(exp(-β H))``, heat
/// kernels, and graph Estrada indices ``EE(G) = tr(exp(A))``) by applying
/// `Hutch++` deflation around GPU Expokit `expmv` (non-symmetric Arnoldi) or
/// `expmv_symmetric` (symmetric Lanczos) action evaluations.
///
/// Parameters
/// ----------
/// a : CsrMatrix or DenseMatrix
///     Square ``n × n`` GPU matrix (symmetric or general non-symmetric).
/// t : float
///     Scalar time / inverse-temperature multiplier in ``exp(t A)``.
/// symmetric : bool, default=True
///     If `True`, use symmetric Lanczos `expmv_symmetric`; if `False`, use
///     general Arnoldi `expmv` for non-symmetric matrices.
/// krylov_dim : int, default=30
///     Maximum Krylov subspace dimension per adaptive `expmv` substep.
/// tol : float, default=1e-7
///     Stopping tolerance for each Krylov `expmv` evaluation.
/// sketch_dim : int, optional
///     Number of `Hutch++` sketch vectors (defaults to ``16`` when
///     `total_matvecs` is ``None``).
/// num_probes : int, optional
///     Number of deflated Hutchinson probe vectors (defaults to ``16`` when
///     `total_matvecs` is ``None``).
/// total_matvecs : int, optional
///     Optional total budget of `expmv` evaluations automatically split across
///     sketching and residual probing.
/// power_iters : int, default=0
///     Number of subspace power iterations applied to sharpen the deflation
///     basis ``Q``.
/// distribution : str, default='rademacher'
///     Random probe distribution: ``'rademacher'`` (alias ``'rad'``),
///     ``'gaussian'`` (aliases ``'gauss'``, ``'normal'``), or ``'sphere'``
///     (alias ``'spherical'``).
/// seed : int, optional
///     Optional 64-bit RNG seed for reproducible probe generation.
///
/// Returns
/// -------
/// TraceResult
///     Estimated ``tr(exp(t A))``, standard error, low-rank/residual
///     breakdown, evaluation count, and sketch rank.
///
/// Raises
/// ------
/// ValueError
///     If `distribution` is invalid.
/// TypeError
///     If `a` is not a `CsrMatrix` or `DenseMatrix`.
/// RuntimeError
///     If `a` is non-square or GPU `expmv` execution fails.
///
/// References
/// ----------
/// Meyer, R. A., Musco, C., Musco, C., & Woodruff, D. P. (2021). "Hutch++:
/// Optimal stochastic trace estimation." *Symposium on Simplicity in
/// Algorithms (SOSA)*, 142–155.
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

/// Estimate ``tr(A)`` on GPU via the exchangeability-based `XTrace` algorithm.
///
/// Implements the `XTrace` estimator of Epperly, Tropp & Webber (2024), which
/// achieves near-optimal variance reduction by reusing every test vector via
/// leave-one-out low-rank deflation (exploiting exchangeability of the test
/// matrix columns) rather than splitting the matvec budget between separate
/// sketching and probing phases as in `Hutch++`. Typically reduces estimation
/// error by an order of magnitude relative to `Hutch++` at the same matvec
/// budget and produces an accurate empirical standard error estimate.
///
/// Parameters
/// ----------
/// a : CsrMatrix or DenseMatrix or callable
///     Square ``n × n`` linear operator. May be a GPU `CsrMatrix`, a GPU
///     `DenseMatrix`, or a matrix-free Python callable
///     ``matvec(x: DeviceVec) -> DeviceVec | ndarray`` (requires `ctx` and `n`).
/// num_samples : int, optional
///     Number of test vectors ``m`` (consuming ``2 m`` matvecs total: ``m``
///     for ``Y = A Ω`` and ``m`` for ``A Q``). Defaults to ``24`` when
///     `total_matvecs` is ``None``.
/// total_matvecs : int, optional
///     Total matvec budget (automatically sets ``num_samples ≈ total_matvecs // 2``).
///     Overrides `num_samples` if specified.
/// distribution : str, default='sphere'
///     Test vector distribution: ``'sphere'`` (alias ``'spherical'``; uniform
///     on √n · S^(n-1), recommended by Epperly–Tropp–Webber),
///     ``'rademacher'`` (alias ``'rad'``), or ``'gaussian'`` (aliases
///     ``'gauss'``, ``'normal'``).
/// seed : int, optional
///     Optional 64-bit RNG seed for reproducible probe generation.
/// ctx : Context, optional
///     GPU execution context. Required when `a` is a matrix-free callable.
/// n : int, optional
///     Operator dimension ``n``. Required when `a` is a matrix-free callable.
/// dtype : str, default='float64'
///     Scalar dtype (``'float32'``/``'f32'`` or ``'float64'``/``'f64'``) used
///     when `a` is a matrix-free callable.
///
/// Returns
/// -------
/// TraceResult
///     Unbiased trace estimate, empirical standard error, low-rank/residual
///     components, matvec count, and sketch rank.
///
/// Raises
/// ------
/// ValueError
///     If `distribution` or `dtype` is invalid, or if `a` is callable without
///     `ctx` or `n`.
/// TypeError
///     If `a` is not a `CsrMatrix`, `DenseMatrix`, or callable.
/// RuntimeError
///     If `dtype='float64'` is requested on a backend without FP64 support, or
///     if GPU execution or callback fails.
///
/// References
/// ----------
/// Epperly, E. N., Tropp, J. A., & Webber, R. J. (2024). "XTrace: Making the
/// most of every sample in stochastic trace estimation." *SIAM Journal on
/// Matrix Analysis and Applications*, 45(1), 1–23.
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
            (ClientHandle::Cuda { client, .. }, Dtype::F32) => {
                Ok(core_xtrace::<CudaRuntime, f32, _>(client, &op, &cfg)
                    .map_err(map_err)?
                    .into())
            }
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F64) => {
                Ok(core_xtrace::<CudaRuntime, f64, _>(client, &op, &cfg)
                    .map_err(map_err)?
                    .into())
            }
            #[cfg(feature = "wgpu")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F32) => {
                Ok(core_xtrace::<WgpuRuntime, f32, _>(client, &op, &cfg)
                    .map_err(map_err)?
                    .into())
            }
            #[cfg(feature = "wgpu-spirv")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F64) => {
                Ok(core_xtrace::<WgpuRuntime, f64, _>(client, &op, &cfg)
                    .map_err(map_err)?
                    .into())
            }
            #[allow(unreachable_patterns)]
            _ => unreachable!(),
        };
    }

    Err(PyTypeError::new_err(
        "xtrace expects a CsrMatrix, DenseMatrix, or callable(DeviceVec) -> DeviceVec",
    ))
}

/// Jointly estimate ``tr(A)`` and ``diag(A)`` on GPU via `XTrace` + `XDiag`.
///
/// Implements the exchangeability-based `XDiag` and `XTrace` estimators of
/// Epperly, Tropp & Webber (2024) on the GPU, reusing a single shared set of
/// randomized matvecs to produce both a variance-reduced trace estimate and
/// the full diagonal vector ``diag(A)`` with entrywise standard errors.
///
/// For non-symmetric matrices, set ``symmetric=False`` so the estimator
/// automatically forms ``Aᵀ Q`` (for `CsrMatrix` or `DenseMatrix`).
///
/// Parameters
/// ----------
/// a : CsrMatrix or DenseMatrix or callable
///     Square ``n × n`` linear operator. May be a GPU `CsrMatrix`, a GPU
///     `DenseMatrix`, or a symmetric matrix-free Python callable
///     ``matvec(x: DeviceVec) -> DeviceVec | ndarray`` (requires `ctx` and `n`).
/// num_samples : int, optional
///     Number of test vectors ``m`` (defaults to ``24`` when `total_matvecs`
///     is ``None``).
/// total_matvecs : int, optional
///     Total matvec budget (overrides `num_samples` when provided).
/// distribution : str, default='rademacher'
///     Test vector distribution: ``'rademacher'`` (alias ``'rad'``; optimal
///     zero-diagonal-variance choice for `XDiag`), ``'gaussian'`` (aliases
///     ``'gauss'``, ``'normal'``), or ``'sphere'`` (alias ``'spherical'``).
/// symmetric : bool, default=True
///     If `True`, assumes ``A = Aᵀ``. If `False`, computes ``Aᵀ Q`` for
///     general non-symmetric `CsrMatrix` or `DenseMatrix` inputs.
/// seed : int, optional
///     Optional 64-bit RNG seed for reproducible probe generation.
/// ctx : Context, optional
///     GPU execution context. Required when `a` is a matrix-free callable.
/// n : int, optional
///     Operator dimension ``n``. Required when `a` is a matrix-free callable.
/// dtype : str, default='float64'
///     Scalar dtype (``'float32'``/``'f32'`` or ``'float64'``/``'f64'``) used
///     when `a` is a matrix-free callable.
///
/// Returns
/// -------
/// XTraceDiagResult
///     Joint trace estimate (`trace`, `trace_std_error`) and GPU-resident
///     diagonal vectors (`diag`, `diag_std_error`), plus `matvecs` and
///     `sketch_rank`.
///
/// Raises
/// ------
/// ValueError
///     If `distribution` or `dtype` is invalid, if `a` is callable with
///     ``symmetric=False``, or if `a` is callable without `ctx` or `n`.
/// TypeError
///     If `a` is not a `CsrMatrix`, `DenseMatrix`, or callable.
/// RuntimeError
///     If `dtype='float64'` is requested on a backend without FP64 support, or
///     if GPU execution or callback fails.
///
/// References
/// ----------
/// Epperly, E. N., Tropp, J. A., & Webber, R. J. (2024). "XTrace: Making the
/// most of every sample in stochastic trace estimation." *SIAM Journal on
/// Matrix Analysis and Applications*, 45(1), 1–23.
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
                    let pair =
                        CsrTransposePair::new(client, am.clone_device(client)).map_err(map_err)?;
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
                    let pair =
                        CsrTransposePair::new(client, am.clone_device(client)).map_err(map_err)?;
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
                    let pair =
                        CsrTransposePair::new(client, am.clone_device(client)).map_err(map_err)?;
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
                    let pair =
                        CsrTransposePair::new(client, am.clone_device(client)).map_err(map_err)?;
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
                let res =
                    core_xtrace_diag::<CudaRuntime, f32, _>(client, &op, &cfg).map_err(map_err)?;
                wrap_xtrace_diag(py, ctx, res)
            }
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F64) => {
                let res =
                    core_xtrace_diag::<CudaRuntime, f64, _>(client, &op, &cfg).map_err(map_err)?;
                wrap_xtrace_diag(py, ctx, res)
            }
            #[cfg(feature = "wgpu")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F32) => {
                let res =
                    core_xtrace_diag::<WgpuRuntime, f32, _>(client, &op, &cfg).map_err(map_err)?;
                wrap_xtrace_diag(py, ctx, res)
            }
            #[cfg(feature = "wgpu-spirv")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F64) => {
                let res =
                    core_xtrace_diag::<WgpuRuntime, f64, _>(client, &op, &cfg).map_err(map_err)?;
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
