//! Python bindings for GPU Optimization & Nonlinear Solvers: Nonlinear Least-Squares (`nlls_lm_solve`, `nlls_dogleg_solve`,
//! `eval_robust_loss_and_weights`), Jacobian-Free Newton–Krylov (`jfnk_solve`), GPU Anderson
//! Acceleration (`AndersonAccelerator`), and GPU ADMM QP (`AdmmQpSolver`).

use libresparse::{
    AdmmQpConfig, AdmmQpReport, AdmmQpSolver, AndersonAccelerator, AndersonConfig, AndersonReport,
    Backend, ComputeClient, DenseMatrix, DeviceVec, DoglegConfig, DoglegSolver, FiniteDiffScheme,
    ForcingStrategy, JfnkConfig, JfnkKrylovMethod, JfnkReport, JfnkSolver,
    LevenbergMarquardtSolver, LibreSparseError, LmConfig, NllsJacobian, NllsLinearSolver,
    NllsProblem, NllsReport, NllsTermination, NonlinearSystem, Preconditioner, QpStatus,
    Result as CoreResult, RobustLoss, Scalar, eval_robust_loss_and_weights,
};
#[cfg(feature = "cuda")]
use libresparse::CudaRuntime;
#[cfg(feature = "wgpu")]
use libresparse::WgpuRuntime;

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::{
    ClientHandle, CsrInner, DenseInner, Dtype, PrecondInner, PyContext, PyCsrMatrix, PyDenseMatrix,
    PyDeviceVec, PyPreconditioner, VecInner, map_err, parse_ordering,
};

// ============================================================================
// Parsing Helpers
// ============================================================================

fn parse_robust_loss(kind: &str, delta: f64) -> PyResult<RobustLoss> {
    match kind.to_ascii_lowercase().as_str() {
        "trivial" | "none" | "l2" => Ok(RobustLoss::Trivial),
        "huber" => Ok(RobustLoss::Huber(delta)),
        "cauchy" => Ok(RobustLoss::Cauchy(delta)),
        "soft_l1" | "softl1" => Ok(RobustLoss::SoftL1(delta)),
        "arctan" => Ok(RobustLoss::Arctan(delta)),
        "tukey" => Ok(RobustLoss::Tukey(delta)),
        other => Err(PyValueError::new_err(format!(
            "unknown robust loss `{other}` (expected 'trivial', 'huber', 'cauchy', 'soft_l1', 'arctan', or 'tukey')"
        ))),
    }
}

fn parse_nlls_linear_solver(kind: &str) -> PyResult<NllsLinearSolver> {
    match kind.to_ascii_lowercase().as_str() {
        "auto" => Ok(NllsLinearSolver::Auto),
        "dense_cholesky" | "dense_chol" => Ok(NllsLinearSolver::DenseCholesky),
        "dense_qr" => Ok(NllsLinearSolver::DenseQr),
        "sparse_cholesky" | "sparse_chol" => Ok(NllsLinearSolver::SparseCholesky),
        "sparse_qr" => Ok(NllsLinearSolver::SparseQr),
        "lsqr" => Ok(NllsLinearSolver::Lsqr),
        "lsmr" => Ok(NllsLinearSolver::Lsmr),
        other => Err(PyValueError::new_err(format!(
            "unknown linear_solver `{other}` (expected 'auto', 'dense_cholesky', 'dense_qr', 'sparse_cholesky', 'sparse_qr', 'lsqr', or 'lsmr')"
        ))),
    }
}

fn parse_jfnk_krylov(kind: &str, restart: usize) -> PyResult<JfnkKrylovMethod> {
    match kind.to_ascii_lowercase().as_str() {
        "gmres" => Ok(JfnkKrylovMethod::Gmres {
            restart: restart.max(1),
        }),
        "fgmres" => Ok(JfnkKrylovMethod::Fgmres {
            restart: restart.max(1),
        }),
        "bicgstab" => Ok(JfnkKrylovMethod::BiCgStab),
        other => Err(PyValueError::new_err(format!(
            "unknown krylov method `{other}` (expected 'gmres', 'fgmres', or 'bicgstab')"
        ))),
    }
}

fn parse_fd_scheme(kind: &str) -> PyResult<FiniteDiffScheme> {
    match kind.to_ascii_lowercase().as_str() {
        "forward" => Ok(FiniteDiffScheme::Forward),
        "central" => Ok(FiniteDiffScheme::Central),
        other => Err(PyValueError::new_err(format!(
            "unknown fd_scheme `{other}` (expected 'forward' or 'central')"
        ))),
    }
}

fn parse_forcing(kind: &str, eta_0: f64, eta_max: f64) -> PyResult<ForcingStrategy> {
    match kind.to_ascii_lowercase().as_str() {
        "fixed" => Ok(ForcingStrategy::Fixed(eta_0)),
        "choice1" => Ok(ForcingStrategy::Choice1 { eta_max, eta_0 }),
        "choice2" => Ok(ForcingStrategy::Choice2 {
            gamma: 0.9,
            alpha: 2.0,
            eta_max,
            eta_0,
        }),
        other => Err(PyValueError::new_err(format!(
            "unknown forcing strategy `{other}` (expected 'fixed', 'choice1', or 'choice2')"
        ))),
    }
}

// ============================================================================
// Typed Conversion Trait for Python Callbacks (Zero-Boilerplate Dispatch)
// ============================================================================

trait PyScalarConv<R: Backend>: Scalar {
    fn wrap_vec(ctx: PyContext, v: DeviceVec<R, Self>) -> PyDeviceVec;
    fn copy_py_vec_into(
        client: &ComputeClient<R>,
        obj: &Bound<'_, PyAny>,
        out: &mut DeviceVec<R, Self>,
    ) -> CoreResult<()>;
    fn extract_py_jac(
        client: &ComputeClient<R>,
        obj: &Bound<'_, PyAny>,
    ) -> CoreResult<NllsJacobian<R, Self>>;
}

fn py_err_to_core(e: PyErr) -> LibreSparseError {
    LibreSparseError::DeviceError(format!("Python callback error: {e}"))
}

macro_rules! impl_py_scalar_conv {
    ($rt:ty, $f:ty, $vec_var:ident, $dense_var:ident, $csr_var:ident) => {
        impl PyScalarConv<$rt> for $f {
            fn wrap_vec(ctx: PyContext, v: DeviceVec<$rt, $f>) -> PyDeviceVec {
                PyDeviceVec {
                    ctx,
                    inner: VecInner::$vec_var(v),
                }
            }

            fn copy_py_vec_into(
                client: &ComputeClient<$rt>,
                obj: &Bound<'_, PyAny>,
                out: &mut DeviceVec<$rt, $f>,
            ) -> CoreResult<()> {
                if let Ok(pv) = obj.extract::<PyRef<'_, PyDeviceVec>>() {
                    return match &pv.inner {
                        VecInner::$vec_var(src) => out.copy_from(client, src),
                        _ => Err(LibreSparseError::InvalidConfig(
                            "Python callback returned DeviceVec with mismatched backend/dtype"
                                .into(),
                        )),
                    };
                }
                if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, $f>>() {
                    let data: Vec<$f> = arr.as_array().iter().copied().collect();
                    let tmp = DeviceVec::<$rt, $f>::from_slice(client, &data);
                    return out.copy_from(client, &tmp);
                }
                if let Ok(arr64) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
                    let data: Vec<$f> = arr64.as_array().iter().map(|&v| v as $f).collect();
                    let tmp = DeviceVec::<$rt, $f>::from_slice(client, &data);
                    return out.copy_from(client, &tmp);
                }
                if let Ok(arr32) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
                    let data: Vec<$f> = arr32.as_array().iter().map(|&v| v as $f).collect();
                    let tmp = DeviceVec::<$rt, $f>::from_slice(client, &data);
                    return out.copy_from(client, &tmp);
                }
                Err(LibreSparseError::InvalidConfig(
                    "Python callback must return a DeviceVec or 1D float numpy.ndarray".into(),
                ))
            }

            fn extract_py_jac(
                client: &ComputeClient<$rt>,
                obj: &Bound<'_, PyAny>,
            ) -> CoreResult<NllsJacobian<$rt, $f>> {
                if let Ok(pd) = obj.extract::<PyRef<'_, PyDenseMatrix>>() {
                    return match &pd.inner {
                        DenseInner::$dense_var(d) => Ok(NllsJacobian::Dense(d.clone_device(client))),
                        _ => Err(LibreSparseError::InvalidConfig(
                            "Python Jacobian callback returned DenseMatrix with mismatched backend/dtype"
                                .into(),
                        )),
                    };
                }
                if let Ok(pc) = obj.extract::<PyRef<'_, PyCsrMatrix>>() {
                    return match &pc.inner {
                        CsrInner::$csr_var(c) => Ok(NllsJacobian::Sparse(c.clone_device(client))),
                        _ => Err(LibreSparseError::InvalidConfig(
                            "Python Jacobian callback returned CsrMatrix with mismatched backend/dtype"
                                .into(),
                        )),
                    };
                }
                if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, $f>>() {
                    let view = arr.as_array();
                    let (m, n) = (view.nrows(), view.ncols());
                    let mut col_major = Vec::with_capacity(m * n);
                    for j in 0..n {
                        for i in 0..m {
                            col_major.push(view[[i, j]]);
                        }
                    }
                    let d = DenseMatrix::<$rt, $f>::from_col_major(client, m, n, &col_major)?;
                    return Ok(NllsJacobian::Dense(d));
                }
                if let Ok(arr64) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
                    let view = arr64.as_array();
                    let (m, n) = (view.nrows(), view.ncols());
                    let mut col_major = Vec::with_capacity(m * n);
                    for j in 0..n {
                        for i in 0..m {
                            col_major.push(view[[i, j]] as $f);
                        }
                    }
                    let d = DenseMatrix::<$rt, $f>::from_col_major(client, m, n, &col_major)?;
                    return Ok(NllsJacobian::Dense(d));
                }
                Err(LibreSparseError::InvalidConfig(
                    "Python Jacobian callback must return DenseMatrix, CsrMatrix, or 2D numpy.ndarray"
                        .into(),
                ))
            }
        }
    };
}

#[cfg(feature = "cuda")]
impl_py_scalar_conv!(CudaRuntime, f32, CudaF32, CudaF32, CudaF32);
#[cfg(feature = "cuda")]
impl_py_scalar_conv!(CudaRuntime, f64, CudaF64, CudaF64, CudaF64);
#[cfg(feature = "wgpu")]
impl_py_scalar_conv!(WgpuRuntime, f32, WgpuF32, WgpuF32, WgpuF32);
#[cfg(feature = "wgpu-spirv")]
impl_py_scalar_conv!(WgpuRuntime, f64, WgpuF64, WgpuF64, WgpuF64);

// ============================================================================
// Reports
// ============================================================================

/// Convergence report for GPU nonlinear least-squares solvers (`nlls_lm_solve`, `nlls_dogleg_solve`).
#[pyclass(name = "NllsReport")]
#[derive(Clone)]
pub struct PyNllsReport {
    #[pyo3(get)]
    pub converged: bool,
    #[pyo3(get)]
    pub termination: String,
    #[pyo3(get)]
    pub iterations: usize,
    #[pyo3(get)]
    pub residual_evals: usize,
    #[pyo3(get)]
    pub jacobian_evals: usize,
    #[pyo3(get)]
    pub linear_solves: usize,
    #[pyo3(get)]
    pub initial_cost: f64,
    #[pyo3(get)]
    pub final_cost: f64,
    #[pyo3(get)]
    pub grad_norm: f64,
    #[pyo3(get)]
    pub final_trust_param: f64,
}

impl From<NllsReport> for PyNllsReport {
    fn from(r: NllsReport) -> Self {
        let termination = match r.termination {
            NllsTermination::GradientTol => "gradient_tol",
            NllsTermination::StepTol => "step_tol",
            NllsTermination::CostTol => "cost_tol",
            NllsTermination::MaxIters => "max_iters",
            NllsTermination::NumericalFailure => "numerical_failure",
        }
        .to_string();
        Self {
            converged: r.converged,
            termination,
            iterations: r.iterations,
            residual_evals: r.residual_evals,
            jacobian_evals: r.jacobian_evals,
            linear_solves: r.linear_solves,
            initial_cost: r.initial_cost,
            final_cost: r.final_cost,
            grad_norm: r.grad_norm,
            final_trust_param: r.final_trust_param,
        }
    }
}

#[pymethods]
impl PyNllsReport {
    fn __repr__(&self) -> String {
        format!(
            "NllsReport(converged={}, termination='{}', iterations={}, cost={:.3e}->{:.3e}, grad_norm={:.3e})",
            self.converged,
            self.termination,
            self.iterations,
            self.initial_cost,
            self.final_cost,
            self.grad_norm,
        )
    }
}

/// Convergence report for GPU JFNK nonlinear root-finding (`jfnk_solve`).
#[pyclass(name = "JfnkReport")]
#[derive(Clone)]
pub struct PyJfnkReport {
    #[pyo3(get)]
    pub converged: bool,
    #[pyo3(get)]
    pub iterations: usize,
    #[pyo3(get)]
    pub function_evals: usize,
    #[pyo3(get)]
    pub jvp_evals: usize,
    #[pyo3(get)]
    pub linear_iters: usize,
    #[pyo3(get)]
    pub initial_residual: f64,
    #[pyo3(get)]
    pub final_residual: f64,
    #[pyo3(get)]
    pub final_step_norm: f64,
}

impl From<JfnkReport> for PyJfnkReport {
    fn from(r: JfnkReport) -> Self {
        Self {
            converged: r.converged,
            iterations: r.iterations,
            function_evals: r.function_evals,
            jvp_evals: r.jvp_evals,
            linear_iters: r.linear_iters,
            initial_residual: r.initial_residual,
            final_residual: r.final_residual,
            final_step_norm: r.final_step_norm,
        }
    }
}

#[pymethods]
impl PyJfnkReport {
    fn __repr__(&self) -> String {
        format!(
            "JfnkReport(converged={}, iterations={}, linear_iters={}, residual={:.3e}->{:.3e})",
            self.converged,
            self.iterations,
            self.linear_iters,
            self.initial_residual,
            self.final_residual,
        )
    }
}

/// Convergence report for GPU Anderson Acceleration (`AndersonAccelerator.solve`).
#[pyclass(name = "AndersonReport")]
#[derive(Clone)]
pub struct PyAndersonReport {
    #[pyo3(get)]
    pub converged: bool,
    #[pyo3(get)]
    pub iterations: usize,
    #[pyo3(get)]
    pub initial_residual: f64,
    #[pyo3(get)]
    pub final_residual: f64,
    #[pyo3(get)]
    pub restarts: usize,
    #[pyo3(get)]
    pub safeguard_fallbacks: usize,
}

impl From<AndersonReport> for PyAndersonReport {
    fn from(r: AndersonReport) -> Self {
        Self {
            converged: r.converged,
            iterations: r.iterations,
            initial_residual: r.initial_residual,
            final_residual: r.final_residual,
            restarts: r.restarts,
            safeguard_fallbacks: r.safeguard_fallbacks,
        }
    }
}

#[pymethods]
impl PyAndersonReport {
    fn __repr__(&self) -> String {
        format!(
            "AndersonReport(converged={}, iterations={}, residual={:.3e}->{:.3e}, restarts={})",
            self.converged,
            self.iterations,
            self.initial_residual,
            self.final_residual,
            self.restarts,
        )
    }
}

/// Diagnostic report for GPU ADMM QP solver (`AdmmQpSolver.solve`).
#[pyclass(name = "AdmmQpReport")]
#[derive(Clone)]
pub struct PyAdmmQpReport {
    #[pyo3(get)]
    pub status: String,
    #[pyo3(get)]
    pub iterations: usize,
    #[pyo3(get)]
    pub rho_updates: usize,
    #[pyo3(get)]
    pub obj_val: f64,
    #[pyo3(get)]
    pub prim_res: f64,
    #[pyo3(get)]
    pub dual_res: f64,
    #[pyo3(get)]
    pub polished: bool,
}

impl From<AdmmQpReport> for PyAdmmQpReport {
    fn from(r: AdmmQpReport) -> Self {
        let status = match r.status {
            QpStatus::Solved => "solved",
            QpStatus::SolvedInaccurate => "solved_inaccurate",
            QpStatus::PrimalInfeasible => "primal_infeasible",
            QpStatus::DualInfeasible => "dual_infeasible",
            QpStatus::MaxItersReached => "max_iters_reached",
        }
        .to_string();
        Self {
            status,
            iterations: r.iterations,
            rho_updates: r.rho_updates,
            obj_val: r.obj_val,
            prim_res: r.prim_res,
            dual_res: r.dual_res,
            polished: r.polished,
        }
    }
}

#[pymethods]
impl PyAdmmQpReport {
    fn __repr__(&self) -> String {
        format!(
            "AdmmQpReport(status='{}', iterations={}, obj_val={:.6e}, prim_res={:.3e}, dual_res={:.3e}, polished={})",
            self.status,
            self.iterations,
            self.obj_val,
            self.prim_res,
            self.dual_res,
            self.polished,
        )
    }
}

// ============================================================================
// Pillar 1: Robust Loss + NLLS (Levenberg–Marquardt & Dogleg)
// ============================================================================

/// Evaluate per-block robust IRLS loss cost and per-element $\sqrt{\rho'(s_b)}$ weights on GPU.
#[pyfunction]
#[pyo3(name = "eval_robust_loss_and_weights", signature = (residual, block_size=1, loss="trivial", delta=1.0))]
pub fn py_eval_robust_loss_and_weights(
    residual: &PyDeviceVec,
    block_size: usize,
    loss: &str,
    delta: f64,
) -> PyResult<(f64, PyDeviceVec)> {
    let loss_cfg = parse_robust_loss(loss, delta)?;
    match (&residual.inner, residual.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (VecInner::CudaF32(r), ClientHandle::Cuda { client, .. }) => {
            let mut w = DeviceVec::<CudaRuntime, f32>::zeros(client, r.len());
            let cost =
                eval_robust_loss_and_weights(client, r, block_size, loss_cfg, &mut w).map_err(map_err)?;
            Ok((cost, PyDeviceVec { ctx: residual.ctx.clone(), inner: VecInner::CudaF32(w) }))
        }
        #[cfg(feature = "cuda")]
        (VecInner::CudaF64(r), ClientHandle::Cuda { client, .. }) => {
            let mut w = DeviceVec::<CudaRuntime, f64>::zeros(client, r.len());
            let cost =
                eval_robust_loss_and_weights(client, r, block_size, loss_cfg, &mut w).map_err(map_err)?;
            Ok((cost, PyDeviceVec { ctx: residual.ctx.clone(), inner: VecInner::CudaF64(w) }))
        }
        #[cfg(feature = "wgpu")]
        (VecInner::WgpuF32(r), ClientHandle::Wgpu { client, .. }) => {
            let mut w = DeviceVec::<WgpuRuntime, f32>::zeros(client, r.len());
            let cost =
                eval_robust_loss_and_weights(client, r, block_size, loss_cfg, &mut w).map_err(map_err)?;
            Ok((cost, PyDeviceVec { ctx: residual.ctx.clone(), inner: VecInner::WgpuF32(w) }))
        }
        #[cfg(feature = "wgpu-spirv")]
        (VecInner::WgpuF64(r), ClientHandle::Wgpu { client, .. }) => {
            let mut w = DeviceVec::<WgpuRuntime, f64>::zeros(client, r.len());
            let cost =
                eval_robust_loss_and_weights(client, r, block_size, loss_cfg, &mut w).map_err(map_err)?;
            Ok((cost, PyDeviceVec { ctx: residual.ctx.clone(), inner: VecInner::WgpuF64(w) }))
        }
        _ => unreachable!(),
    }
}

struct PyNllsProblem<'py> {
    py: Python<'py>,
    ctx: PyContext,
    num_residuals: usize,
    num_params: usize,
    block_size: usize,
    eval_residual_fn: Bound<'py, PyAny>,
    eval_jacobian_fn: Bound<'py, PyAny>,
}

impl<'py, R, F> NllsProblem<R, F> for PyNllsProblem<'py>
where
    R: Backend,
    F: PyScalarConv<R>,
{
    fn num_residuals(&self) -> usize {
        self.num_residuals
    }
    fn num_params(&self) -> usize {
        self.num_params
    }
    fn residual_block_size(&self) -> usize {
        self.block_size
    }

    fn eval_residual(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        r: &mut DeviceVec<R, F>,
    ) -> CoreResult<()> {
        let py_x = F::wrap_vec(self.ctx.clone(), x.clone_device(client));
        let py_obj = Py::new(self.py, py_x).map_err(py_err_to_core)?;
        let res = self.eval_residual_fn.call1((py_obj,)).map_err(py_err_to_core)?;
        F::copy_py_vec_into(client, &res, r)
    }

    fn eval_jacobian(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
    ) -> CoreResult<NllsJacobian<R, F>> {
        let py_x = F::wrap_vec(self.ctx.clone(), x.clone_device(client));
        let py_obj = Py::new(self.py, py_x).map_err(py_err_to_core)?;
        let jac = self.eval_jacobian_fn.call1((py_obj,)).map_err(py_err_to_core)?;
        F::extract_py_jac(client, &jac)
    }
}

fn infer_num_residuals<'py>(
    py: Python<'py>,
    x0: &PyDeviceVec,
    eval_residual: &Bound<'py, PyAny>,
) -> PyResult<usize> {
    let x_clone = match (&x0.inner, x0.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (VecInner::CudaF32(v), ClientHandle::Cuda { client, .. }) => PyDeviceVec {
            ctx: x0.ctx.clone(),
            inner: VecInner::CudaF32(v.clone_device(client)),
        },
        #[cfg(feature = "cuda")]
        (VecInner::CudaF64(v), ClientHandle::Cuda { client, .. }) => PyDeviceVec {
            ctx: x0.ctx.clone(),
            inner: VecInner::CudaF64(v.clone_device(client)),
        },
        #[cfg(feature = "wgpu")]
        (VecInner::WgpuF32(v), ClientHandle::Wgpu { client, .. }) => PyDeviceVec {
            ctx: x0.ctx.clone(),
            inner: VecInner::WgpuF32(v.clone_device(client)),
        },
        #[cfg(feature = "wgpu-spirv")]
        (VecInner::WgpuF64(v), ClientHandle::Wgpu { client, .. }) => PyDeviceVec {
            ctx: x0.ctx.clone(),
            inner: VecInner::WgpuF64(v.clone_device(client)),
        },
        _ => unreachable!(),
    };
    let py_obj = Py::new(py, x_clone)?;
    let r = eval_residual.call1((py_obj,))?;
    r.len()
}

/// Solve a nonlinear least-squares problem on GPU using Levenberg–Marquardt.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    x0,
    eval_residual,
    eval_jacobian,
    num_residuals=None,
    residual_block_size=1,
    max_iters=100,
    grad_tol=1e-10,
    step_tol=1e-10,
    cost_tol=1e-10,
    initial_lambda=1e-3,
    jacobi_scaling=true,
    loss="trivial",
    loss_delta=1.0,
    linear_solver="auto",
    ordering="amd"
))]
pub fn nlls_lm_solve(
    py: Python<'_>,
    x0: &PyDeviceVec,
    eval_residual: Bound<'_, PyAny>,
    eval_jacobian: Bound<'_, PyAny>,
    num_residuals: Option<usize>,
    residual_block_size: usize,
    max_iters: usize,
    grad_tol: f64,
    step_tol: f64,
    cost_tol: f64,
    initial_lambda: f64,
    jacobi_scaling: bool,
    loss: &str,
    loss_delta: f64,
    linear_solver: &str,
    ordering: &str,
) -> PyResult<(PyDeviceVec, PyNllsReport)> {
    let m = match num_residuals {
        Some(m) => m,
        None => infer_num_residuals(py, x0, &eval_residual)?,
    };
    let cfg = LmConfig {
        max_iters,
        grad_tol,
        step_tol,
        cost_tol,
        initial_lambda,
        jacobi_scaling,
        loss: parse_robust_loss(loss, loss_delta)?,
        linear_solver: parse_nlls_linear_solver(linear_solver)?,
        ordering: parse_ordering(ordering)?,
        ..LmConfig::default()
    };
    let solver = LevenbergMarquardtSolver::new(cfg);

    macro_rules! run_lm {
        ($client:expr, $x_src:expr, $rt:ty, $f:ty) => {{
            let mut x = $x_src.clone_device($client);
            let mut prob = PyNllsProblem {
                py,
                ctx: x0.ctx.clone(),
                num_residuals: m,
                num_params: x.len(),
                block_size: residual_block_size.max(1),
                eval_residual_fn: eval_residual,
                eval_jacobian_fn: eval_jacobian,
            };
            let rep = solver.solve::<$rt, $f, _>($client, &mut prob, &mut x).map_err(map_err)?;
            Ok((<$f as PyScalarConv<$rt>>::wrap_vec(x0.ctx.clone(), x), rep.into()))
        }};
    }

    match (&x0.inner, x0.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (VecInner::CudaF32(xv), ClientHandle::Cuda { client, .. }) => {
            run_lm!(client, xv, CudaRuntime, f32)
        }
        #[cfg(feature = "cuda")]
        (VecInner::CudaF64(xv), ClientHandle::Cuda { client, .. }) => {
            run_lm!(client, xv, CudaRuntime, f64)
        }
        #[cfg(feature = "wgpu")]
        (VecInner::WgpuF32(xv), ClientHandle::Wgpu { client, .. }) => {
            run_lm!(client, xv, WgpuRuntime, f32)
        }
        #[cfg(feature = "wgpu-spirv")]
        (VecInner::WgpuF64(xv), ClientHandle::Wgpu { client, .. }) => {
            run_lm!(client, xv, WgpuRuntime, f64)
        }
        _ => unreachable!(),
    }
}

/// Solve a nonlinear least-squares problem on GPU using Powell's Trust-Region Dogleg.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    x0,
    eval_residual,
    eval_jacobian,
    num_residuals=None,
    residual_block_size=1,
    max_iters=100,
    grad_tol=1e-10,
    step_tol=1e-10,
    cost_tol=1e-10,
    initial_radius=100.0,
    jacobi_scaling=true,
    loss="trivial",
    loss_delta=1.0,
    linear_solver="auto",
    ordering="amd"
))]
pub fn nlls_dogleg_solve(
    py: Python<'_>,
    x0: &PyDeviceVec,
    eval_residual: Bound<'_, PyAny>,
    eval_jacobian: Bound<'_, PyAny>,
    num_residuals: Option<usize>,
    residual_block_size: usize,
    max_iters: usize,
    grad_tol: f64,
    step_tol: f64,
    cost_tol: f64,
    initial_radius: f64,
    jacobi_scaling: bool,
    loss: &str,
    loss_delta: f64,
    linear_solver: &str,
    ordering: &str,
) -> PyResult<(PyDeviceVec, PyNllsReport)> {
    let m = match num_residuals {
        Some(m) => m,
        None => infer_num_residuals(py, x0, &eval_residual)?,
    };
    let cfg = DoglegConfig {
        max_iters,
        grad_tol,
        step_tol,
        cost_tol,
        initial_radius,
        jacobi_scaling,
        loss: parse_robust_loss(loss, loss_delta)?,
        linear_solver: parse_nlls_linear_solver(linear_solver)?,
        ordering: parse_ordering(ordering)?,
        ..DoglegConfig::default()
    };
    let solver = DoglegSolver::new(cfg);

    macro_rules! run_dl {
        ($client:expr, $x_src:expr, $rt:ty, $f:ty) => {{
            let mut x = $x_src.clone_device($client);
            let mut prob = PyNllsProblem {
                py,
                ctx: x0.ctx.clone(),
                num_residuals: m,
                num_params: x.len(),
                block_size: residual_block_size.max(1),
                eval_residual_fn: eval_residual,
                eval_jacobian_fn: eval_jacobian,
            };
            let rep = solver.solve::<$rt, $f, _>($client, &mut prob, &mut x).map_err(map_err)?;
            Ok((<$f as PyScalarConv<$rt>>::wrap_vec(x0.ctx.clone(), x), rep.into()))
        }};
    }

    match (&x0.inner, x0.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (VecInner::CudaF32(xv), ClientHandle::Cuda { client, .. }) => {
            run_dl!(client, xv, CudaRuntime, f32)
        }
        #[cfg(feature = "cuda")]
        (VecInner::CudaF64(xv), ClientHandle::Cuda { client, .. }) => {
            run_dl!(client, xv, CudaRuntime, f64)
        }
        #[cfg(feature = "wgpu")]
        (VecInner::WgpuF32(xv), ClientHandle::Wgpu { client, .. }) => {
            run_dl!(client, xv, WgpuRuntime, f32)
        }
        #[cfg(feature = "wgpu-spirv")]
        (VecInner::WgpuF64(xv), ClientHandle::Wgpu { client, .. }) => {
            run_dl!(client, xv, WgpuRuntime, f64)
        }
        _ => unreachable!(),
    }
}

// ============================================================================
// Pillar 2: JFNK & GPU Anderson Acceleration
// ============================================================================

struct PyNonlinearSystem<'py> {
    py: Python<'py>,
    ctx: PyContext,
    dim: usize,
    eval_residual_fn: Bound<'py, PyAny>,
    eval_jvp_fn: Option<Bound<'py, PyAny>>,
}

impl<'py, R, F> NonlinearSystem<R, F> for PyNonlinearSystem<'py>
where
    R: Backend,
    F: PyScalarConv<R>,
{
    fn dim(&self) -> usize {
        self.dim
    }

    fn eval_residual(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        f_out: &mut DeviceVec<R, F>,
    ) -> CoreResult<()> {
        let py_x = F::wrap_vec(self.ctx.clone(), x.clone_device(client));
        let py_obj = Py::new(self.py, py_x).map_err(py_err_to_core)?;
        let res = self.eval_residual_fn.call1((py_obj,)).map_err(py_err_to_core)?;
        F::copy_py_vec_into(client, &res, f_out)
    }

    fn eval_jvp(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        v: &DeviceVec<R, F>,
        jv_out: &mut DeviceVec<R, F>,
    ) -> CoreResult<bool> {
        let Some(jvp_fn) = &self.eval_jvp_fn else {
            return Ok(false);
        };
        let py_x = Py::new(self.py, F::wrap_vec(self.ctx.clone(), x.clone_device(client)))
            .map_err(py_err_to_core)?;
        let py_v = Py::new(self.py, F::wrap_vec(self.ctx.clone(), v.clone_device(client)))
            .map_err(py_err_to_core)?;
        let res = jvp_fn.call1((py_x, py_v)).map_err(py_err_to_core)?;
        F::copy_py_vec_into(client, &res, jv_out)?;
        Ok(true)
    }
}

/// Solve a nonlinear system $F(x) = 0$ on GPU using Jacobian-Free Newton–Krylov (JFNK).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    x0,
    eval_residual,
    eval_jvp=None,
    precond=None,
    max_iters=50,
    atol=1e-10,
    rtol=1e-8,
    krylov="gmres",
    krylov_restart=30,
    max_krylov_iters=200,
    fd_scheme="forward",
    forcing="choice2",
    forcing_eta_0=0.5,
    forcing_eta_max=0.9
))]
pub fn jfnk_solve(
    py: Python<'_>,
    x0: &PyDeviceVec,
    eval_residual: Bound<'_, PyAny>,
    eval_jvp: Option<Bound<'_, PyAny>>,
    precond: Option<&PyPreconditioner>,
    max_iters: usize,
    atol: f64,
    rtol: f64,
    krylov: &str,
    krylov_restart: usize,
    max_krylov_iters: usize,
    fd_scheme: &str,
    forcing: &str,
    forcing_eta_0: f64,
    forcing_eta_max: f64,
) -> PyResult<(PyDeviceVec, PyJfnkReport)> {
    let cfg = JfnkConfig {
        max_iters,
        atol,
        rtol,
        krylov: parse_jfnk_krylov(krylov, krylov_restart)?,
        max_krylov_iters,
        fd_scheme: parse_fd_scheme(fd_scheme)?,
        forcing: parse_forcing(forcing, forcing_eta_0, forcing_eta_max)?,
        ..JfnkConfig::default()
    };

    macro_rules! run_jfnk {
        ($client:expr, $x_src:expr, $rt:ty, $f:ty, $p_var:ident) => {{
            let mut x = $x_src.clone_device($client);
            let mut sys = PyNonlinearSystem {
                py,
                ctx: x0.ctx.clone(),
                dim: x.len(),
                eval_residual_fn: eval_residual,
                eval_jvp_fn: eval_jvp,
            };
            let rep = if let Some(pr) = precond {
                let p: &dyn Preconditioner<$rt, $f> = match &pr.inner {
                    PrecondInner::$p_var(bx) => bx.as_ref(),
                    _ => return Err(PyTypeError::new_err("preconditioner backend/dtype mismatch")),
                };
                JfnkSolver::solve($client, &mut sys, &DynPrecond(p), &mut x, &cfg).map_err(map_err)?
            } else {
                JfnkSolver::solve_unpreconditioned($client, &mut sys, &mut x, &cfg).map_err(map_err)?
            };
            Ok((<$f as PyScalarConv<$rt>>::wrap_vec(x0.ctx.clone(), x), rep.into()))
        }};
    }

    match (&x0.inner, x0.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (VecInner::CudaF32(xv), ClientHandle::Cuda { client, .. }) => {
            run_jfnk!(client, xv, CudaRuntime, f32, CudaF32)
        }
        #[cfg(feature = "cuda")]
        (VecInner::CudaF64(xv), ClientHandle::Cuda { client, .. }) => {
            run_jfnk!(client, xv, CudaRuntime, f64, CudaF64)
        }
        #[cfg(feature = "wgpu")]
        (VecInner::WgpuF32(xv), ClientHandle::Wgpu { client, .. }) => {
            run_jfnk!(client, xv, WgpuRuntime, f32, WgpuF32)
        }
        #[cfg(feature = "wgpu-spirv")]
        (VecInner::WgpuF64(xv), ClientHandle::Wgpu { client, .. }) => {
            run_jfnk!(client, xv, WgpuRuntime, f64, WgpuF64)
        }
        _ => unreachable!(),
    }
}

struct DynPrecond<'a, R: Backend, F: Scalar>(&'a dyn Preconditioner<R, F>);

impl<R: Backend, F: Scalar> Preconditioner<R, F> for DynPrecond<'_, R, F> {
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> CoreResult<()> {
        self.0.apply(client, r, z)
    }
    fn is_identity(&self) -> bool {
        self.0.is_identity()
    }
    fn jacobi_inv_diag(&self) -> Option<&DeviceVec<R, F>> {
        self.0.jacobi_inv_diag()
    }
}

enum AndersonInner {
    #[cfg(feature = "cuda")]
    CudaF32(AndersonAccelerator<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(AndersonAccelerator<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(AndersonAccelerator<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(AndersonAccelerator<WgpuRuntime, f64>),
}

/// GPU-resident Type-II Anderson Accelerator (`AA(m)`) for fixed-point iteration `x = g(x)`.
#[pyclass(name = "AndersonAccelerator")]
pub struct PyAndersonAccelerator {
    ctx: PyContext,
    inner: AndersonInner,
}

#[pymethods]
impl PyAndersonAccelerator {
    #[allow(clippy::too_many_arguments)]
    #[new]
    #[pyo3(signature = (
        ctx,
        dim,
        dtype="float64",
        history=10,
        beta=1.0,
        reg=1e-10,
        max_cond=1e12,
        safeguard_factor=Some(10.0),
        restart_interval=None,
        max_iters=200,
        atol=1e-10,
        rtol=1e-8
    ))]
    fn new(
        ctx: &PyContext,
        dim: usize,
        dtype: &str,
        history: usize,
        beta: f64,
        reg: f64,
        max_cond: f64,
        safeguard_factor: Option<f64>,
        restart_interval: Option<usize>,
        max_iters: usize,
        atol: f64,
        rtol: f64,
    ) -> PyResult<Self> {
        let dt = Dtype::parse(dtype)?;
        if dt == Dtype::F64 && !ctx.handle.supports_f64() {
            return Err(PyRuntimeError::new_err(
                "float64 requires CUDA or wgpu-spirv backend",
            ));
        }
        let cfg = AndersonConfig {
            history,
            beta,
            reg,
            max_cond,
            safeguard_factor,
            restart_interval,
            max_iters,
            atol,
            rtol,
        };
        let inner = match (ctx.handle.as_ref(), dt) {
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F32) => {
                AndersonInner::CudaF32(AndersonAccelerator::new(client, dim, cfg).map_err(map_err)?)
            }
            #[cfg(feature = "cuda")]
            (ClientHandle::Cuda { client, .. }, Dtype::F64) => {
                AndersonInner::CudaF64(AndersonAccelerator::new(client, dim, cfg).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F32) => {
                AndersonInner::WgpuF32(AndersonAccelerator::new(client, dim, cfg).map_err(map_err)?)
            }
            #[cfg(feature = "wgpu-spirv")]
            (ClientHandle::Wgpu { client, .. }, Dtype::F64) => {
                AndersonInner::WgpuF64(AndersonAccelerator::new(client, dim, cfg).map_err(map_err)?)
            }
            #[allow(unreachable_patterns)]
            _ => unreachable!(),
        };
        Ok(Self {
            ctx: ctx.clone(),
            inner,
        })
    }

    fn reset(&mut self) {
        match &mut self.inner {
            #[cfg(feature = "cuda")]
            AndersonInner::CudaF32(a) => a.reset(),
            #[cfg(feature = "cuda")]
            AndersonInner::CudaF64(a) => a.reset(),
            #[cfg(feature = "wgpu")]
            AndersonInner::WgpuF32(a) => a.reset(),
            #[cfg(feature = "wgpu-spirv")]
            AndersonInner::WgpuF64(a) => a.reset(),
        }
    }

    #[getter]
    fn depth(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            AndersonInner::CudaF32(a) => a.depth(),
            #[cfg(feature = "cuda")]
            AndersonInner::CudaF64(a) => a.depth(),
            #[cfg(feature = "wgpu")]
            AndersonInner::WgpuF32(a) => a.depth(),
            #[cfg(feature = "wgpu-spirv")]
            AndersonInner::WgpuF64(a) => a.depth(),
        }
    }

    #[getter]
    fn dim(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            AndersonInner::CudaF32(a) => a.dim(),
            #[cfg(feature = "cuda")]
            AndersonInner::CudaF64(a) => a.dim(),
            #[cfg(feature = "wgpu")]
            AndersonInner::WgpuF32(a) => a.dim(),
            #[cfg(feature = "wgpu-spirv")]
            AndersonInner::WgpuF64(a) => a.dim(),
        }
    }

    /// Perform one Anderson step given `(x, g_x)` and return `(x_next, residual_norm)`.
    fn step(&mut self, x: &PyDeviceVec, g_x: &PyDeviceVec) -> PyResult<(PyDeviceVec, f64)> {
        match (&mut self.inner, &x.inner, &g_x.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (
                AndersonInner::CudaF32(a),
                VecInner::CudaF32(xv),
                VecInner::CudaF32(gv),
                ClientHandle::Cuda { client, .. },
            ) => {
                let mut xn = DeviceVec::<CudaRuntime, f32>::zeros(client, xv.len());
                let res = a.step(client, xv, gv, &mut xn).map_err(map_err)?;
                Ok((PyDeviceVec { ctx: self.ctx.clone(), inner: VecInner::CudaF32(xn) }, res))
            }
            #[cfg(feature = "cuda")]
            (
                AndersonInner::CudaF64(a),
                VecInner::CudaF64(xv),
                VecInner::CudaF64(gv),
                ClientHandle::Cuda { client, .. },
            ) => {
                let mut xn = DeviceVec::<CudaRuntime, f64>::zeros(client, xv.len());
                let res = a.step(client, xv, gv, &mut xn).map_err(map_err)?;
                Ok((PyDeviceVec { ctx: self.ctx.clone(), inner: VecInner::CudaF64(xn) }, res))
            }
            #[cfg(feature = "wgpu")]
            (
                AndersonInner::WgpuF32(a),
                VecInner::WgpuF32(xv),
                VecInner::WgpuF32(gv),
                ClientHandle::Wgpu { client, .. },
            ) => {
                let mut xn = DeviceVec::<WgpuRuntime, f32>::zeros(client, xv.len());
                let res = a.step(client, xv, gv, &mut xn).map_err(map_err)?;
                Ok((PyDeviceVec { ctx: self.ctx.clone(), inner: VecInner::WgpuF32(xn) }, res))
            }
            #[cfg(feature = "wgpu-spirv")]
            (
                AndersonInner::WgpuF64(a),
                VecInner::WgpuF64(xv),
                VecInner::WgpuF64(gv),
                ClientHandle::Wgpu { client, .. },
            ) => {
                let mut xn = DeviceVec::<WgpuRuntime, f64>::zeros(client, xv.len());
                let res = a.step(client, xv, gv, &mut xn).map_err(map_err)?;
                Ok((PyDeviceVec { ctx: self.ctx.clone(), inner: VecInner::WgpuF64(xn) }, res))
            }
            _ => Err(PyTypeError::new_err("AndersonAccelerator.step backend/dtype mismatch")),
        }
    }

    /// Solve `x = eval_g(x)` from initial guess `x0` and return `(x_star, AndersonReport)`.
    fn solve(
        &mut self,
        py: Python<'_>,
        x0: &PyDeviceVec,
        eval_g: Bound<'_, PyAny>,
    ) -> PyResult<(PyDeviceVec, PyAndersonReport)> {
        macro_rules! run_aa {
            ($client:expr, $aa:expr, $x_src:expr, $rt:ty, $f:ty) => {{
                let mut x = $x_src.clone_device($client);
                let ctx_clone = self.ctx.clone();
                let rep = $aa
                    .solve(
                        $client,
                        |client, x_in, g_out| {
                            let py_x = Py::new(
                                py,
                                <$f as PyScalarConv<$rt>>::wrap_vec(
                                    ctx_clone.clone(),
                                    x_in.clone_device(client),
                                ),
                            )
                            .map_err(py_err_to_core)?;
                            let res = eval_g.call1((py_x,)).map_err(py_err_to_core)?;
                            <$f as PyScalarConv<$rt>>::copy_py_vec_into(client, &res, g_out)
                        },
                        &mut x,
                    )
                    .map_err(map_err)?;
                Ok((<$f as PyScalarConv<$rt>>::wrap_vec(self.ctx.clone(), x), rep.into()))
            }};
        }

        match (&mut self.inner, &x0.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (
                AndersonInner::CudaF32(a),
                VecInner::CudaF32(xv),
                ClientHandle::Cuda { client, .. },
            ) => run_aa!(client, a, xv, CudaRuntime, f32),
            #[cfg(feature = "cuda")]
            (
                AndersonInner::CudaF64(a),
                VecInner::CudaF64(xv),
                ClientHandle::Cuda { client, .. },
            ) => run_aa!(client, a, xv, CudaRuntime, f64),
            #[cfg(feature = "wgpu")]
            (
                AndersonInner::WgpuF32(a),
                VecInner::WgpuF32(xv),
                ClientHandle::Wgpu { client, .. },
            ) => run_aa!(client, a, xv, WgpuRuntime, f32),
            #[cfg(feature = "wgpu-spirv")]
            (
                AndersonInner::WgpuF64(a),
                VecInner::WgpuF64(xv),
                ClientHandle::Wgpu { client, .. },
            ) => run_aa!(client, a, xv, WgpuRuntime, f64),
            _ => Err(PyTypeError::new_err("AndersonAccelerator.solve backend/dtype mismatch")),
        }
    }
}

// ============================================================================
// Pillar 3: GPU ADMM Quadratic Programming Solver (`AdmmQpSolver`)
// ============================================================================

enum AdmmQpInner {
    #[cfg(feature = "cuda")]
    CudaF32(AdmmQpSolver<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(AdmmQpSolver<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(AdmmQpSolver<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(AdmmQpSolver<WgpuRuntime, f64>),
}

/// Reusable GPU ADMM QP solver (`min 0.5 x^T P x + q^T x  s.t.  l <= A x <= u`) with Ruiz
/// equilibration, adaptive rho, Farkas infeasibility detection, polishing, and warm-start.
#[pyclass(name = "AdmmQpSolver")]
pub struct PyAdmmQpSolver {
    ctx: PyContext,
    inner: AdmmQpInner,
}

#[pymethods]
impl PyAdmmQpSolver {
    #[allow(clippy::too_many_arguments)]
    #[staticmethod]
    #[pyo3(signature = (
        p,
        q,
        a,
        l,
        u,
        max_iters=4000,
        eps_abs=1e-5,
        eps_rel=1e-5,
        alpha=1.6,
        rho=0.1,
        adaptive_rho=true,
        check_interval=25,
        scaling_iters=10,
        polish=false,
        ordering="amd"
    ))]
    fn setup(
        p: &PyCsrMatrix,
        q: &PyDeviceVec,
        a: &PyCsrMatrix,
        l: &PyDeviceVec,
        u: &PyDeviceVec,
        max_iters: usize,
        eps_abs: f64,
        eps_rel: f64,
        alpha: f64,
        rho: f64,
        adaptive_rho: bool,
        check_interval: usize,
        scaling_iters: usize,
        polish: bool,
        ordering: &str,
    ) -> PyResult<Self> {
        let cfg = AdmmQpConfig {
            max_iters,
            eps_abs,
            eps_rel,
            alpha,
            rho,
            adaptive_rho,
            check_interval,
            scaling_iters,
            polish,
            ordering: parse_ordering(ordering)?,
            ..AdmmQpConfig::default()
        };
        let inner = match (
            &p.inner,
            &q.inner,
            &a.inner,
            &l.inner,
            &u.inner,
            p.ctx.handle.as_ref(),
        ) {
            #[cfg(feature = "cuda")]
            (
                CsrInner::CudaF32(pm),
                VecInner::CudaF32(qv),
                CsrInner::CudaF32(am),
                VecInner::CudaF32(lv),
                VecInner::CudaF32(uv),
                ClientHandle::Cuda { client, .. },
            ) => AdmmQpInner::CudaF32(
                AdmmQpSolver::setup(client, pm, qv, am, lv, uv, cfg).map_err(map_err)?,
            ),
            #[cfg(feature = "cuda")]
            (
                CsrInner::CudaF64(pm),
                VecInner::CudaF64(qv),
                CsrInner::CudaF64(am),
                VecInner::CudaF64(lv),
                VecInner::CudaF64(uv),
                ClientHandle::Cuda { client, .. },
            ) => AdmmQpInner::CudaF64(
                AdmmQpSolver::setup(client, pm, qv, am, lv, uv, cfg).map_err(map_err)?,
            ),
            #[cfg(feature = "wgpu")]
            (
                CsrInner::WgpuF32(pm),
                VecInner::WgpuF32(qv),
                CsrInner::WgpuF32(am),
                VecInner::WgpuF32(lv),
                VecInner::WgpuF32(uv),
                ClientHandle::Wgpu { client, .. },
            ) => AdmmQpInner::WgpuF32(
                AdmmQpSolver::setup(client, pm, qv, am, lv, uv, cfg).map_err(map_err)?,
            ),
            #[cfg(feature = "wgpu-spirv")]
            (
                CsrInner::WgpuF64(pm),
                VecInner::WgpuF64(qv),
                CsrInner::WgpuF64(am),
                VecInner::WgpuF64(lv),
                VecInner::WgpuF64(uv),
                ClientHandle::Wgpu { client, .. },
            ) => AdmmQpInner::WgpuF64(
                AdmmQpSolver::setup(client, pm, qv, am, lv, uv, cfg).map_err(map_err)?,
            ),
            _ => return Err(PyTypeError::new_err("AdmmQpSolver.setup backend/dtype mismatch")),
        };
        Ok(Self {
            ctx: p.ctx.clone(),
            inner,
        })
    }

    #[getter]
    fn num_vars(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            AdmmQpInner::CudaF32(s) => s.num_vars(),
            #[cfg(feature = "cuda")]
            AdmmQpInner::CudaF64(s) => s.num_vars(),
            #[cfg(feature = "wgpu")]
            AdmmQpInner::WgpuF32(s) => s.num_vars(),
            #[cfg(feature = "wgpu-spirv")]
            AdmmQpInner::WgpuF64(s) => s.num_vars(),
        }
    }

    #[getter]
    fn num_constraints(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            AdmmQpInner::CudaF32(s) => s.num_constraints(),
            #[cfg(feature = "cuda")]
            AdmmQpInner::CudaF64(s) => s.num_constraints(),
            #[cfg(feature = "wgpu")]
            AdmmQpInner::WgpuF32(s) => s.num_constraints(),
            #[cfg(feature = "wgpu-spirv")]
            AdmmQpInner::WgpuF64(s) => s.num_constraints(),
        }
    }

    /// Solve the QP on GPU and return `(x, z, y, AdmmQpReport)`.
    fn solve(&mut self) -> PyResult<(PyDeviceVec, PyDeviceVec, PyDeviceVec, PyAdmmQpReport)> {
        match (&mut self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (AdmmQpInner::CudaF32(s), ClientHandle::Cuda { client, .. }) => {
                let sol = s.solve(client).map_err(map_err)?;
                Ok((
                    PyDeviceVec { ctx: self.ctx.clone(), inner: VecInner::CudaF32(sol.x) },
                    PyDeviceVec { ctx: self.ctx.clone(), inner: VecInner::CudaF32(sol.z) },
                    PyDeviceVec { ctx: self.ctx.clone(), inner: VecInner::CudaF32(sol.y) },
                    sol.report.into(),
                ))
            }
            #[cfg(feature = "cuda")]
            (AdmmQpInner::CudaF64(s), ClientHandle::Cuda { client, .. }) => {
                let sol = s.solve(client).map_err(map_err)?;
                Ok((
                    PyDeviceVec { ctx: self.ctx.clone(), inner: VecInner::CudaF64(sol.x) },
                    PyDeviceVec { ctx: self.ctx.clone(), inner: VecInner::CudaF64(sol.z) },
                    PyDeviceVec { ctx: self.ctx.clone(), inner: VecInner::CudaF64(sol.y) },
                    sol.report.into(),
                ))
            }
            #[cfg(feature = "wgpu")]
            (AdmmQpInner::WgpuF32(s), ClientHandle::Wgpu { client, .. }) => {
                let sol = s.solve(client).map_err(map_err)?;
                Ok((
                    PyDeviceVec { ctx: self.ctx.clone(), inner: VecInner::WgpuF32(sol.x) },
                    PyDeviceVec { ctx: self.ctx.clone(), inner: VecInner::WgpuF32(sol.z) },
                    PyDeviceVec { ctx: self.ctx.clone(), inner: VecInner::WgpuF32(sol.y) },
                    sol.report.into(),
                ))
            }
            #[cfg(feature = "wgpu-spirv")]
            (AdmmQpInner::WgpuF64(s), ClientHandle::Wgpu { client, .. }) => {
                let sol = s.solve(client).map_err(map_err)?;
                Ok((
                    PyDeviceVec { ctx: self.ctx.clone(), inner: VecInner::WgpuF64(sol.x) },
                    PyDeviceVec { ctx: self.ctx.clone(), inner: VecInner::WgpuF64(sol.z) },
                    PyDeviceVec { ctx: self.ctx.clone(), inner: VecInner::WgpuF64(sol.y) },
                    sol.report.into(),
                ))
            }
            _ => unreachable!(),
        }
    }

    /// Warm-start primal `x0` and/or dual `y0` iterates on GPU.
    #[pyo3(signature = (x0=None, y0=None))]
    fn warm_start(&mut self, x0: Option<&PyDeviceVec>, y0: Option<&PyDeviceVec>) -> PyResult<()> {
        macro_rules! do_ws {
            ($client:expr, $s:expr, $v_var:ident) => {{
                let xv = match x0 {
                    Some(v) => match &v.inner {
                        VecInner::$v_var(inner) => Some(inner),
                        _ => return Err(PyTypeError::new_err("warm_start x0 backend/dtype mismatch")),
                    },
                    None => None,
                };
                let yv = match y0 {
                    Some(v) => match &v.inner {
                        VecInner::$v_var(inner) => Some(inner),
                        _ => return Err(PyTypeError::new_err("warm_start y0 backend/dtype mismatch")),
                    },
                    None => None,
                };
                $s.warm_start($client, xv, yv).map_err(map_err)
            }};
        }
        match (&mut self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (AdmmQpInner::CudaF32(s), ClientHandle::Cuda { client, .. }) => {
                do_ws!(client, s, CudaF32)
            }
            #[cfg(feature = "cuda")]
            (AdmmQpInner::CudaF64(s), ClientHandle::Cuda { client, .. }) => {
                do_ws!(client, s, CudaF64)
            }
            #[cfg(feature = "wgpu")]
            (AdmmQpInner::WgpuF32(s), ClientHandle::Wgpu { client, .. }) => {
                do_ws!(client, s, WgpuF32)
            }
            #[cfg(feature = "wgpu-spirv")]
            (AdmmQpInner::WgpuF64(s), ClientHandle::Wgpu { client, .. }) => {
                do_ws!(client, s, WgpuF64)
            }
            _ => unreachable!(),
        }
    }

    /// Reset primal/dual iterates to zero without touching the cached KKT factorization.
    fn reset_state(&mut self) {
        match (&mut self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (AdmmQpInner::CudaF32(s), ClientHandle::Cuda { client, .. }) => s.reset_state(client),
            #[cfg(feature = "cuda")]
            (AdmmQpInner::CudaF64(s), ClientHandle::Cuda { client, .. }) => s.reset_state(client),
            #[cfg(feature = "wgpu")]
            (AdmmQpInner::WgpuF32(s), ClientHandle::Wgpu { client, .. }) => s.reset_state(client),
            #[cfg(feature = "wgpu-spirv")]
            (AdmmQpInner::WgpuF64(s), ClientHandle::Wgpu { client, .. }) => s.reset_state(client),
            _ => unreachable!(),
        }
    }

    /// Update the linear objective vector `q` on GPU with zero KKT refactorization.
    fn update_q(&mut self, new_q: &PyDeviceVec) -> PyResult<()> {
        match (&mut self.inner, &new_q.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (AdmmQpInner::CudaF32(s), VecInner::CudaF32(qv), ClientHandle::Cuda { client, .. }) => {
                s.update_q(client, qv).map_err(map_err)
            }
            #[cfg(feature = "cuda")]
            (AdmmQpInner::CudaF64(s), VecInner::CudaF64(qv), ClientHandle::Cuda { client, .. }) => {
                s.update_q(client, qv).map_err(map_err)
            }
            #[cfg(feature = "wgpu")]
            (AdmmQpInner::WgpuF32(s), VecInner::WgpuF32(qv), ClientHandle::Wgpu { client, .. }) => {
                s.update_q(client, qv).map_err(map_err)
            }
            #[cfg(feature = "wgpu-spirv")]
            (AdmmQpInner::WgpuF64(s), VecInner::WgpuF64(qv), ClientHandle::Wgpu { client, .. }) => {
                s.update_q(client, qv).map_err(map_err)
            }
            _ => Err(PyTypeError::new_err("update_q backend/dtype mismatch")),
        }
    }

    /// Update the constraint bounds `(l, u)` on GPU.
    fn update_bounds(&mut self, new_l: &PyDeviceVec, new_u: &PyDeviceVec) -> PyResult<()> {
        match (
            &mut self.inner,
            &new_l.inner,
            &new_u.inner,
            self.ctx.handle.as_ref(),
        ) {
            #[cfg(feature = "cuda")]
            (
                AdmmQpInner::CudaF32(s),
                VecInner::CudaF32(lv),
                VecInner::CudaF32(uv),
                ClientHandle::Cuda { client, .. },
            ) => s.update_bounds(client, lv, uv).map_err(map_err),
            #[cfg(feature = "cuda")]
            (
                AdmmQpInner::CudaF64(s),
                VecInner::CudaF64(lv),
                VecInner::CudaF64(uv),
                ClientHandle::Cuda { client, .. },
            ) => s.update_bounds(client, lv, uv).map_err(map_err),
            #[cfg(feature = "wgpu")]
            (
                AdmmQpInner::WgpuF32(s),
                VecInner::WgpuF32(lv),
                VecInner::WgpuF32(uv),
                ClientHandle::Wgpu { client, .. },
            ) => s.update_bounds(client, lv, uv).map_err(map_err),
            #[cfg(feature = "wgpu-spirv")]
            (
                AdmmQpInner::WgpuF64(s),
                VecInner::WgpuF64(lv),
                VecInner::WgpuF64(uv),
                ClientHandle::Wgpu { client, .. },
            ) => s.update_bounds(client, lv, uv).map_err(map_err),
            _ => Err(PyTypeError::new_err("update_bounds backend/dtype mismatch")),
        }
    }
}

/// Register all optimization and nonlinear solver classes and functions into the `_libresparse` Python module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNllsReport>()?;
    m.add_class::<PyJfnkReport>()?;
    m.add_class::<PyAndersonReport>()?;
    m.add_class::<PyAdmmQpReport>()?;
    m.add_class::<PyAndersonAccelerator>()?;
    m.add_class::<PyAdmmQpSolver>()?;
    m.add_function(wrap_pyfunction!(py_eval_robust_loss_and_weights, m)?)?;
    m.add_function(wrap_pyfunction!(nlls_lm_solve, m)?)?;
    m.add_function(wrap_pyfunction!(nlls_dogleg_solve, m)?)?;
    m.add_function(wrap_pyfunction!(jfnk_solve, m)?)?;
    Ok(())
}
