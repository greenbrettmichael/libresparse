//! Python `PyO3` bindings for GPU Optimization & Nonlinear Solvers:
//! Nonlinear Least-Squares (`nlls_lm_solve`, `nlls_dogleg_solve`, `eval_robust_loss_and_weights`),
//! Jacobian-Free Newton–Krylov (`jfnk_solve`), GPU Type-II Anderson Acceleration
//! (`AndersonAccelerator`), GPU ADMM Quadratic Programming (`AdmmQpSolver`), and their
//! diagnostic reports (`NllsReport`, `JfnkReport`, `AndersonReport`, `AdmmQpReport`).

use libresparse::{
    AdmmQpConfig, AdmmQpReport, AdmmQpSolver, AndersonAccelerator, AndersonConfig, AndersonReport,
    Client, DenseMatrix, DeviceVec, DoglegConfig, DoglegSolver, FiniteDiffScheme, ForcingStrategy,
    JfnkConfig, JfnkKrylovMethod, JfnkReport, JfnkSolver, LevenbergMarquardtSolver,
    LibreSparseError, LmConfig, NllsJacobian, NllsLinearSolver, NllsProblem, NllsReport,
    NllsTermination, NonlinearSystem, Preconditioner, QpStatus, Result as CoreResult, RobustLoss,
    Scalar, eval_robust_loss_and_weights,
};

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

trait PyScalarConv: Scalar {
    fn wrap_vec(ctx: PyContext, v: DeviceVec<Self>) -> PyDeviceVec;
    fn copy_py_vec_into(
        ctx: &PyContext,
        client: &Client,
        obj: &Bound<'_, PyAny>,
        out: &mut DeviceVec<Self>,
    ) -> CoreResult<()>;
    fn extract_py_jac(
        ctx: &PyContext,
        client: &Client,
        obj: &Bound<'_, PyAny>,
    ) -> CoreResult<NllsJacobian<Self>>;
}

fn py_err_to_core(e: PyErr) -> LibreSparseError {
    LibreSparseError::DeviceError(format!("Python callback error: {e}"))
}

macro_rules! impl_py_scalar_conv {
    ($f:ty, $cuda_var:ident, $wgpu_var:ident, $wgpu_feat:literal) => {
        impl PyScalarConv for $f {
            fn wrap_vec(ctx: PyContext, v: DeviceVec<$f>) -> PyDeviceVec {
                let inner = match *ctx.handle {
                    #[cfg(feature = "cuda")]
                    ClientHandle::Cuda { .. } => VecInner::$cuda_var(v),
                    #[cfg(feature = $wgpu_feat)]
                    ClientHandle::Wgpu { .. } => VecInner::$wgpu_var(v),
                    #[cfg(all(feature = "wgpu", not(feature = $wgpu_feat)))]
                    ClientHandle::Wgpu { .. } => {
                        let _ = v;
                        unreachable!("f64 on WGPU requires the `wgpu-spirv` feature")
                    }
                };
                PyDeviceVec { ctx, inner }
            }

            fn copy_py_vec_into(
                ctx: &PyContext,
                client: &Client,
                obj: &Bound<'_, PyAny>,
                out: &mut DeviceVec<$f>,
            ) -> CoreResult<()> {
                if let Ok(pv) = obj.extract::<PyRef<'_, PyDeviceVec>>() {
                    return match (&*ctx.handle, &pv.inner) {
                        #[cfg(feature = "cuda")]
                        (ClientHandle::Cuda { .. }, VecInner::$cuda_var(src)) => {
                            out.copy_from(client, src)
                        }
                        #[cfg(feature = $wgpu_feat)]
                        (ClientHandle::Wgpu { .. }, VecInner::$wgpu_var(src)) => {
                            out.copy_from(client, src)
                        }
                        _ => Err(LibreSparseError::InvalidConfig(
                            "Python callback returned DeviceVec with mismatched backend/dtype"
                                .into(),
                        )),
                    };
                }
                if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, $f>>() {
                    let data: Vec<$f> = arr.as_array().iter().copied().collect();
                    let tmp = DeviceVec::<$f>::from_slice(client, &data);
                    return out.copy_from(client, &tmp);
                }
                if let Ok(arr64) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
                    let data: Vec<$f> = arr64.as_array().iter().map(|&v| v as $f).collect();
                    let tmp = DeviceVec::<$f>::from_slice(client, &data);
                    return out.copy_from(client, &tmp);
                }
                if let Ok(arr32) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
                    let data: Vec<$f> = arr32.as_array().iter().map(|&v| v as $f).collect();
                    let tmp = DeviceVec::<$f>::from_slice(client, &data);
                    return out.copy_from(client, &tmp);
                }
                Err(LibreSparseError::InvalidConfig(
                    "Python callback must return a DeviceVec or 1D float numpy.ndarray".into(),
                ))
            }

            fn extract_py_jac(
                ctx: &PyContext,
                client: &Client,
                obj: &Bound<'_, PyAny>,
            ) -> CoreResult<NllsJacobian<$f>> {
                if let Ok(pd) = obj.extract::<PyRef<'_, PyDenseMatrix>>() {
                    return match (&*ctx.handle, &pd.inner) {
                        #[cfg(feature = "cuda")]
                        (ClientHandle::Cuda { .. }, DenseInner::$cuda_var(d)) => {
                            Ok(NllsJacobian::Dense(d.clone_device(client)))
                        }
                        #[cfg(feature = $wgpu_feat)]
                        (ClientHandle::Wgpu { .. }, DenseInner::$wgpu_var(d)) => {
                            Ok(NllsJacobian::Dense(d.clone_device(client)))
                        }
                        _ => Err(LibreSparseError::InvalidConfig(
                            "Python Jacobian callback returned DenseMatrix with mismatched backend/dtype"
                                .into(),
                        )),
                    };
                }
                if let Ok(pc) = obj.extract::<PyRef<'_, PyCsrMatrix>>() {
                    return match (&*ctx.handle, &pc.inner) {
                        #[cfg(feature = "cuda")]
                        (ClientHandle::Cuda { .. }, CsrInner::$cuda_var(c)) => {
                            Ok(NllsJacobian::Sparse(c.clone_device(client)))
                        }
                        #[cfg(feature = $wgpu_feat)]
                        (ClientHandle::Wgpu { .. }, CsrInner::$wgpu_var(c)) => {
                            Ok(NllsJacobian::Sparse(c.clone_device(client)))
                        }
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
                    let d = DenseMatrix::<$f>::from_col_major(client, m, n, &col_major)?;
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
                    let d = DenseMatrix::<$f>::from_col_major(client, m, n, &col_major)?;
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

impl_py_scalar_conv!(f32, CudaF32, WgpuF32, "wgpu");
impl_py_scalar_conv!(f64, CudaF64, WgpuF64, "wgpu-spirv");

// ============================================================================
// Reports
// ============================================================================

/// Convergence report for GPU nonlinear least-squares solvers.
///
/// Returned alongside the optimized parameter vector ``x`` by `nlls_lm_solve`
/// (Levenberg–Marquardt) and `nlls_dogleg_solve` (Powell's trust-region
/// dogleg). Commonly used to monitor bundle adjustment, SLAM, curve fitting,
/// and inverse-problem optimization convergence.
///
/// Attributes
/// ----------
/// converged : bool
///     `True` if a gradient, step, or cost stopping criterion was reached.
/// termination : str
///     Stopping reason: one of ``'gradient_tol'``, ``'step_tol'``,
///     ``'cost_tol'``, ``'max_iters'``, or ``'numerical_failure'``.
/// iterations : int
///     Number of outer trust-region / LM iterations executed.
/// residual_evals : int
///     Total calls to the residual callback ``eval_residual``.
/// jacobian_evals : int
///     Total calls to the Jacobian callback ``eval_jacobian``.
/// linear_solves : int
///     Total damped normal-equation or QR/Krylov linear subproblem solves.
/// initial_cost : float
///     Objective value ``½ ∑ ρ(‖r_b(x₀)‖²)`` at the initial guess ``x₀``.
/// final_cost : float
///     Objective value at the returned iterate ``x``.
/// grad_norm : float
///     Final infinity- or Euclidean-norm of the gradient ``Jᵀ W r``.
/// final_trust_param : float
///     Final damping parameter ``λ`` (for Levenberg–Marquardt) or trust-region
///     radius ``Δ`` (for Powell's dogleg).
#[pyclass(name = "NllsReport")]
#[derive(Clone)]
pub struct PyNllsReport {
    /// `True` if convergence tolerance was met before `max_iters`.
    #[pyo3(get)]
    pub converged: bool,
    /// Termination reason (`'gradient_tol'`, `'step_tol'`, `'cost_tol'`, `'max_iters'`, or `'numerical_failure'`).
    #[pyo3(get)]
    pub termination: String,
    /// Number of outer iterations completed.
    #[pyo3(get)]
    pub iterations: usize,
    /// Total residual callback evaluations.
    #[pyo3(get)]
    pub residual_evals: usize,
    /// Total Jacobian callback evaluations.
    #[pyo3(get)]
    pub jacobian_evals: usize,
    /// Total linear subproblem solves executed.
    #[pyo3(get)]
    pub linear_solves: usize,
    /// Initial robust least-squares objective value.
    #[pyo3(get)]
    pub initial_cost: f64,
    /// Final robust least-squares objective value.
    #[pyo3(get)]
    pub final_cost: f64,
    /// Final gradient norm ``‖Jᵀ W r‖``.
    #[pyo3(get)]
    pub grad_norm: f64,
    /// Final damping ``λ`` (LM) or trust-region radius ``Δ`` (Dogleg).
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

/// Convergence report for GPU Jacobian-Free Newton–Krylov (`jfnk_solve`).
///
/// Summarizes outer Newton iterations, inner Krylov iterations, residual and
/// Jacobian-vector product evaluations, and residual reduction when solving
/// nonlinear systems ``F(x) = 0`` (e.g., steady-state or implicit time-stepped
/// nonlinear PDEs).
///
/// Attributes
/// ----------
/// converged : bool
///     `True` if ``‖F(x)‖₂ <= atol + rtol * ‖F(x₀)‖₂`` within `max_iters`.
/// iterations : int
///     Number of outer inexact Newton iterations performed.
/// function_evals : int
///     Total evaluations of ``F(x)`` (including finite-difference JVPs and
///     line-search trials).
/// jvp_evals : int
///     Total Jacobian-vector product evaluations ``J(x) v``.
/// linear_iters : int
///     Cumulative inner Krylov iterations across all Newton steps.
/// initial_residual : float
///     Initial residual Euclidean norm ``‖F(x₀)‖₂``.
/// final_residual : float
///     Final residual Euclidean norm ``‖F(x)‖₂``.
/// final_step_norm : float
///     Euclidean norm ``‖Δx‖₂`` of the last accepted Newton update.
#[pyclass(name = "JfnkReport")]
#[derive(Clone)]
pub struct PyJfnkReport {
    /// `True` if residual tolerance was satisfied within `max_iters`.
    #[pyo3(get)]
    pub converged: bool,
    /// Number of outer Newton iterations executed.
    #[pyo3(get)]
    pub iterations: usize,
    /// Total evaluations of the nonlinear residual ``F(x)``.
    #[pyo3(get)]
    pub function_evals: usize,
    /// Total Jacobian-vector product evaluations ``J(x) v``.
    #[pyo3(get)]
    pub jvp_evals: usize,
    /// Cumulative inner Krylov solver iterations.
    #[pyo3(get)]
    pub linear_iters: usize,
    /// Initial residual norm ``‖F(x₀)‖₂``.
    #[pyo3(get)]
    pub initial_residual: f64,
    /// Final residual norm ``‖F(x)‖₂``.
    #[pyo3(get)]
    pub final_residual: f64,
    /// Norm of the final accepted Newton step ``‖Δx‖₂``.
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

/// Convergence report for GPU Type-II Anderson Acceleration (`AndersonAccelerator.solve`).
///
/// Tracks fixed-point residual norms ``‖g(x) - x‖₂``, restart counts, and
/// safeguard fallbacks to damped Picard steps during accelerated fixed-point
/// iteration (e.g., SCF/DFT mixing, equilibrium solvers, proximal splitting).
///
/// Attributes
/// ----------
/// converged : bool
///     `True` if ``‖g(x) - x‖₂ <= atol + rtol * ‖g(x₀) - x₀‖₂`` within
///     `max_iters`.
/// iterations : int
///     Number of fixed-point iterations completed.
/// initial_residual : float
///     Initial fixed-point residual norm ``‖g(x₀) - x₀‖₂``.
/// final_residual : float
///     Final fixed-point residual norm ``‖g(x) - x‖₂``.
/// restarts : int
///     Number of history resets triggered by periodic `restart_interval` or
///     ill-conditioning (`max_cond`).
/// safeguard_fallbacks : int
///     Number of steps where the safeguard rejected an aggressive Anderson
///     extrapolation and fell back to a damped Picard update.
#[pyclass(name = "AndersonReport")]
#[derive(Clone)]
pub struct PyAndersonReport {
    /// `True` if fixed-point convergence tolerance was achieved.
    #[pyo3(get)]
    pub converged: bool,
    /// Number of fixed-point iterations executed.
    #[pyo3(get)]
    pub iterations: usize,
    /// Initial fixed-point residual norm ``‖g(x₀) - x₀‖₂``.
    #[pyo3(get)]
    pub initial_residual: f64,
    /// Final fixed-point residual norm ``‖g(x) - x‖₂``.
    #[pyo3(get)]
    pub final_residual: f64,
    /// Number of Anderson history restarts triggered.
    #[pyo3(get)]
    pub restarts: usize,
    /// Number of safeguard fallbacks to damped Picard steps.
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

/// Diagnostic report for GPU ADMM Quadratic Programming (`AdmmQpSolver.solve`).
///
/// Reports termination status (including Farkas primal/dual infeasibility
/// certificates), ADMM iteration count, adaptive penalty ``ρ`` updates,
/// primal/dual KKT residuals, objective value, and solution polishing status
/// for convex QPs ``min ½ xᵀ P x + qᵀ x`` subject to ``l <= A x <= u`` (e.g.,
/// Model Predictive Control, portfolio optimization, robotics trajectory
/// optimization, and contact mechanics).
///
/// Attributes
/// ----------
/// status : str
///     Termination status: one of ``'solved'``, ``'solved_inaccurate'``,
///     ``'primal_infeasible'``, ``'dual_infeasible'``, or
///     ``'max_iters_reached'``.
/// iterations : int
///     Total ADMM iterations performed.
/// rho_updates : int
///     Number of adaptive step-size ``ρ`` updates (and KKT refactorizations)
///     performed.
/// obj_val : float
///     Primal objective value ``½ xᵀ P x + qᵀ x`` at the returned solution.
/// prim_res : float
///     Final primal feasibility residual ``‖A x - z‖_∞``.
/// dual_res : float
///     Final dual stationarity residual ``‖P x + q + Aᵀ y‖_∞``.
/// polished : bool
///     `True` if active-set KKT solution polishing succeeded and improved
///     accuracy.
#[pyclass(name = "AdmmQpReport")]
#[derive(Clone)]
pub struct PyAdmmQpReport {
    /// Termination status (`'solved'`, `'solved_inaccurate'`, `'primal_infeasible'`, `'dual_infeasible'`, or `'max_iters_reached'`).
    #[pyo3(get)]
    pub status: String,
    /// Total ADMM iterations executed.
    #[pyo3(get)]
    pub iterations: usize,
    /// Number of adaptive penalty ``ρ`` updates performed.
    #[pyo3(get)]
    pub rho_updates: usize,
    /// Primal objective value ``½ xᵀ P x + qᵀ x`` at the solution.
    #[pyo3(get)]
    pub obj_val: f64,
    /// Final primal residual norm ``‖A x - z‖_∞``.
    #[pyo3(get)]
    pub prim_res: f64,
    /// Final dual residual norm ``‖P x + q + Aᵀ y‖_∞``.
    #[pyo3(get)]
    pub dual_res: f64,
    /// `True` if active-set KKT polishing succeeded.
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
            self.status, self.iterations, self.obj_val, self.prim_res, self.dual_res, self.polished,
        )
    }
}

// ============================================================================
// Pillar 1: Robust Loss + NLLS (Levenberg–Marquardt & Dogleg)
// ============================================================================

/// Evaluate per-block robust IRLS loss cost and √(ρ'(s_b)) weights on GPU.
///
/// Groups the residual vector ``r`` into contiguous blocks ``r_b`` of size
/// `block_size`, computes squared block norms ``s_b = ‖r_b‖₂²``, evaluates the
/// robust M-estimator objective ``½ ∑_b ρ(s_b)``, and writes per-element IRLS
/// square-root weights ``w_i = √(ρ'(s_b))`` for use in iteratively reweighted
/// least squares (Huber 1964).
///
/// Parameters
/// ----------
/// residual : DeviceVec
///     1D GPU residual vector of length ``m`` (must be divisible by
///     `block_size`).
/// block_size : int, default=1
///     Number of consecutive residual components per measurement block (e.g.,
///     ``2`` for 2D pixel reprojection errors, ``3`` for 3D point residuals).
/// loss : str, default='trivial'
///     Robust loss kernel (case-insensitive):
///
///     - ``'trivial'`` (aliases ``'none'``, ``'l2'``): ``ρ(s) = s``
///     - ``'huber'``: linear growth beyond threshold ``δ``
///     - ``'cauchy'``: Lorentzian ``δ² ln(1 + s / δ²)``
///     - ``'soft_l1'`` (alias ``'softl1'``): smooth L1 ``2 δ² (√(1 + s/δ²) - 1)``
///     - ``'arctan'``: bounded ``δ² arctan(s / δ²)``
///     - ``'tukey'``: redescending Tukey biweight with cutoff ``δ``
/// delta : float, default=1.0
///     Scale / outlier threshold parameter ``δ > 0`` for non-trivial losses.
///
/// Returns
/// -------
/// tuple[float, DeviceVec]
///     Tuple ``(cost, weights)`` where ``cost`` is the scalar robust objective
///     ``½ ∑_b ρ(s_b)`` and ``weights`` is a GPU `DeviceVec` of length ``m``
///     with the same backend and dtype as `residual`.
///
/// Raises
/// ------
/// ValueError
///     If `loss` is not a recognized robust loss name.
/// RuntimeError
///     If `block_size == 0`, ``len(residual)`` is not a multiple of
///     `block_size`, `delta <= 0` for non-trivial losses, or GPU execution fails.
///
/// References
/// ----------
/// Huber, P. J. (1964). "Robust estimation of a location parameter." *Annals
/// of Mathematical Statistics*, 35(1), 73–101.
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
            let mut w = DeviceVec::<f32>::zeros(client, r.len());
            let cost = eval_robust_loss_and_weights(client, r, block_size, loss_cfg, &mut w)
                .map_err(map_err)?;
            Ok((
                cost,
                PyDeviceVec {
                    ctx: residual.ctx.clone(),
                    inner: VecInner::CudaF32(w),
                },
            ))
        }
        #[cfg(feature = "cuda")]
        (VecInner::CudaF64(r), ClientHandle::Cuda { client, .. }) => {
            let mut w = DeviceVec::<f64>::zeros(client, r.len());
            let cost = eval_robust_loss_and_weights(client, r, block_size, loss_cfg, &mut w)
                .map_err(map_err)?;
            Ok((
                cost,
                PyDeviceVec {
                    ctx: residual.ctx.clone(),
                    inner: VecInner::CudaF64(w),
                },
            ))
        }
        #[cfg(feature = "wgpu")]
        (VecInner::WgpuF32(r), ClientHandle::Wgpu { client, .. }) => {
            let mut w = DeviceVec::<f32>::zeros(client, r.len());
            let cost = eval_robust_loss_and_weights(client, r, block_size, loss_cfg, &mut w)
                .map_err(map_err)?;
            Ok((
                cost,
                PyDeviceVec {
                    ctx: residual.ctx.clone(),
                    inner: VecInner::WgpuF32(w),
                },
            ))
        }
        #[cfg(feature = "wgpu-spirv")]
        (VecInner::WgpuF64(r), ClientHandle::Wgpu { client, .. }) => {
            let mut w = DeviceVec::<f64>::zeros(client, r.len());
            let cost = eval_robust_loss_and_weights(client, r, block_size, loss_cfg, &mut w)
                .map_err(map_err)?;
            Ok((
                cost,
                PyDeviceVec {
                    ctx: residual.ctx.clone(),
                    inner: VecInner::WgpuF64(w),
                },
            ))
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

impl<'py, F> NllsProblem<F> for PyNllsProblem<'py>
where
    F: PyScalarConv,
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
        client: &Client,
        x: &DeviceVec<F>,
        r: &mut DeviceVec<F>,
    ) -> CoreResult<()> {
        let py_x = F::wrap_vec(self.ctx.clone(), x.clone_device(client));
        let py_obj = Py::new(self.py, py_x).map_err(py_err_to_core)?;
        let res = self
            .eval_residual_fn
            .call1((py_obj,))
            .map_err(py_err_to_core)?;
        F::copy_py_vec_into(&self.ctx, client, &res, r)
    }

    fn eval_jacobian(&mut self, client: &Client, x: &DeviceVec<F>) -> CoreResult<NllsJacobian<F>> {
        let py_x = F::wrap_vec(self.ctx.clone(), x.clone_device(client));
        let py_obj = Py::new(self.py, py_x).map_err(py_err_to_core)?;
        let jac = self
            .eval_jacobian_fn
            .call1((py_obj,))
            .map_err(py_err_to_core)?;
        F::extract_py_jac(&self.ctx, client, &jac)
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
///
/// Minimizes the (optionally robust M-estimated) nonlinear least-squares
/// objective ``min_x ½ ∑_b ρ(‖r_b(x)‖₂²)`` where ``r(x) ∈ ℝ^m`` is partitioned
/// into contiguous residual blocks of size `residual_block_size`. At each step
/// solves the damped Gauss–Newton system
/// ``(Jᵀ W J + λ Dᵀ D) Δx = -Jᵀ W r`` on the GPU with adaptive Nielsen/Moré
/// damping updates, optional Jacobi column scaling, and dense/sparse direct or
/// iterative linear subproblem solvers.
///
/// Commonly used for bundle adjustment, pose-graph SLAM, camera calibration,
/// nonlinear regression, and PDE parameter estimation.
///
/// Parameters
/// ----------
/// x0 : DeviceVec
///     Initial parameter guess of length ``n`` on GPU (``float32`` or
///     ``float64``). Not modified in place.
/// eval_residual : callable
///     Callback ``eval_residual(x: DeviceVec) -> DeviceVec | numpy.ndarray``
///     returning the length-``m`` residual vector ``r(x)``.
/// eval_jacobian : callable
///     Callback ``eval_jacobian(x: DeviceVec) -> DenseMatrix | CsrMatrix | numpy.ndarray``
///     returning the ``m × n`` Jacobian ``J(x) = ∂r/∂x``.
/// num_residuals : int, optional
///     Residual dimension ``m``. If ``None``, inferred automatically via one
///     evaluation of ``eval_residual(x0)``.
/// residual_block_size : int, default=1
///     Size of each residual block for robust loss evaluation (clamped to
///     ``>= 1``).
/// max_iters : int, default=100
///     Maximum number of outer Levenberg–Marquardt iterations.
/// grad_tol : float, default=1e-10
///     Convergence threshold on the gradient norm ``‖Jᵀ W r‖``.
/// step_tol : float, default=1e-10
///     Convergence threshold on the relative parameter step norm.
/// cost_tol : float, default=1e-10
///     Convergence threshold on the relative objective decrease.
/// initial_lambda : float, default=1e-3
///     Initial Levenberg–Marquardt damping factor ``λ₀ > 0``.
/// jacobi_scaling : bool, default=True
///     If `True`, apply diagonal column equilibration ``D = diag(‖J[:, j]‖₂)``
///     to improve conditioning on poorly scaled parameters.
/// loss : str, default='trivial'
///     Robust M-estimator kernel: ``'trivial'`` (aliases ``'none'``, ``'l2'``),
///     ``'huber'``, ``'cauchy'``, ``'soft_l1'`` (alias ``'softl1'``),
///     ``'arctan'``, or ``'tukey'``.
/// loss_delta : float, default=1.0
///     Robust loss scale parameter ``δ > 0``.
/// linear_solver : str, default='auto'
///     Linear solver for the damped normal equations / augmented system:
///     ``'auto'``, ``'dense_cholesky'`` (alias ``'dense_chol'``),
///     ``'dense_qr'``, ``'sparse_cholesky'`` (alias ``'sparse_chol'``),
///     ``'sparse_qr'``, ``'lsqr'``, or ``'lsmr'``.
/// ordering : str, default='amd'
///     Fill-reducing ordering for sparse direct subproblem solvers:
///     ``'amd'``, ``'colamd'``, ``'nd'`` (alias ``'nested_dissection'``), or
///     ``'natural'`` (alias ``'none'``).
///
/// Returns
/// -------
/// tuple[DeviceVec, NllsReport]
///     Optimized parameter vector ``x`` on GPU and convergence diagnostics
///     `NllsReport`.
///
/// Raises
/// ------
/// ValueError
///     If `loss`, `linear_solver`, or `ordering` is unrecognized.
/// RuntimeError
///     If a callback raises an error, returns an unsupported/mismatched type,
///     or the GPU solver fails.
///
/// References
/// ----------
/// Moré, J. J. (1978). "The Levenberg–Marquardt algorithm: Implementation and
/// theory." *Numerical Analysis*, Lecture Notes in Mathematics 630, Springer,
/// 105–116.
///
/// Huber, P. J. (1964). "Robust estimation of a location parameter." *Annals
/// of Mathematical Statistics*, 35(1), 73–101.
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
        ($client:expr, $x_src:expr, $f:ty) => {{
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
            let rep = solver
                .solve::<$f, _>($client, &mut prob, &mut x)
                .map_err(map_err)?;
            Ok((
                <$f as PyScalarConv>::wrap_vec(x0.ctx.clone(), x),
                rep.into(),
            ))
        }};
    }

    match (&x0.inner, x0.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (VecInner::CudaF32(xv), ClientHandle::Cuda { client, .. }) => {
            run_lm!(client, xv, f32)
        }
        #[cfg(feature = "cuda")]
        (VecInner::CudaF64(xv), ClientHandle::Cuda { client, .. }) => {
            run_lm!(client, xv, f64)
        }
        #[cfg(feature = "wgpu")]
        (VecInner::WgpuF32(xv), ClientHandle::Wgpu { client, .. }) => {
            run_lm!(client, xv, f32)
        }
        #[cfg(feature = "wgpu-spirv")]
        (VecInner::WgpuF64(xv), ClientHandle::Wgpu { client, .. }) => {
            run_lm!(client, xv, f64)
        }
        _ => unreachable!(),
    }
}

/// Solve a nonlinear least-squares problem on GPU using Powell's Trust-Region Dogleg.
///
/// Minimizes ``min_x ½ ∑_b ρ(‖r_b(x)‖₂²)`` using a piecewise-linear dogleg
/// path combining the Cauchy steepest-descent step and the full Gauss–Newton
/// step inside a dynamically adapted trust-region ball of radius ``Δ``
/// (Powell 1970). Frequently requires fewer linear solves than
/// Levenberg–Marquardt when a rejected trust-region step only shrinks ``Δ``
/// along the cached dogleg path without re-factorizing ``Jᵀ W J``.
///
/// Parameters
/// ----------
/// x0 : DeviceVec
///     Initial parameter guess of length ``n`` on GPU (``float32`` or
///     ``float64``). Not modified in place.
/// eval_residual : callable
///     Callback ``eval_residual(x: DeviceVec) -> DeviceVec | numpy.ndarray``
///     returning the length-``m`` residual vector ``r(x)``.
/// eval_jacobian : callable
///     Callback ``eval_jacobian(x: DeviceVec) -> DenseMatrix | CsrMatrix | numpy.ndarray``
///     returning the ``m × n`` Jacobian ``J(x) = ∂r/∂x``.
/// num_residuals : int, optional
///     Residual dimension ``m``. If ``None``, inferred automatically via one
///     evaluation of ``eval_residual(x0)``.
/// residual_block_size : int, default=1
///     Size of each residual block for robust loss evaluation (clamped to
///     ``>= 1``).
/// max_iters : int, default=100
///     Maximum number of outer trust-region iterations.
/// grad_tol : float, default=1e-10
///     Convergence threshold on the gradient norm ``‖Jᵀ W r‖``.
/// step_tol : float, default=1e-10
///     Convergence threshold on the relative parameter step norm.
/// cost_tol : float, default=1e-10
///     Convergence threshold on the relative objective decrease.
/// initial_radius : float, default=100.0
///     Initial trust-region radius ``Δ₀ > 0``.
/// jacobi_scaling : bool, default=True
///     If `True`, apply diagonal column equilibration ``D = diag(‖J[:, j]‖₂)``.
/// loss : str, default='trivial'
///     Robust M-estimator kernel: ``'trivial'`` (aliases ``'none'``, ``'l2'``),
///     ``'huber'``, ``'cauchy'``, ``'soft_l1'`` (alias ``'softl1'``),
///     ``'arctan'``, or ``'tukey'``.
/// loss_delta : float, default=1.0
///     Robust loss scale parameter ``δ > 0``.
/// linear_solver : str, default='auto'
///     Linear solver for the Gauss–Newton step: ``'auto'``,
///     ``'dense_cholesky'`` (alias ``'dense_chol'``), ``'dense_qr'``,
///     ``'sparse_cholesky'`` (alias ``'sparse_chol'``), ``'sparse_qr'``,
///     ``'lsqr'``, or ``'lsmr'``.
/// ordering : str, default='amd'
///     Fill-reducing ordering for sparse direct subproblem solvers:
///     ``'amd'``, ``'colamd'``, ``'nd'`` (alias ``'nested_dissection'``), or
///     ``'natural'`` (alias ``'none'``).
///
/// Returns
/// -------
/// tuple[DeviceVec, NllsReport]
///     Optimized parameter vector ``x`` on GPU and convergence diagnostics
///     `NllsReport`.
///
/// Raises
/// ------
/// ValueError
///     If `loss`, `linear_solver`, or `ordering` is unrecognized.
/// RuntimeError
///     If a callback raises an error, returns an unsupported/mismatched type,
///     or the GPU solver fails.
///
/// References
/// ----------
/// Powell, M. J. D. (1970). "A hybrid method for nonlinear equations." In
/// *Numerical Methods for Nonlinear Algebraic Equations*, Gordon and Breach,
/// 87–114.
///
/// Huber, P. J. (1964). "Robust estimation of a location parameter." *Annals
/// of Mathematical Statistics*, 35(1), 73–101.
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
        ($client:expr, $x_src:expr, $f:ty) => {{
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
            let rep = solver
                .solve::<$f, _>($client, &mut prob, &mut x)
                .map_err(map_err)?;
            Ok((
                <$f as PyScalarConv>::wrap_vec(x0.ctx.clone(), x),
                rep.into(),
            ))
        }};
    }

    match (&x0.inner, x0.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (VecInner::CudaF32(xv), ClientHandle::Cuda { client, .. }) => {
            run_dl!(client, xv, f32)
        }
        #[cfg(feature = "cuda")]
        (VecInner::CudaF64(xv), ClientHandle::Cuda { client, .. }) => {
            run_dl!(client, xv, f64)
        }
        #[cfg(feature = "wgpu")]
        (VecInner::WgpuF32(xv), ClientHandle::Wgpu { client, .. }) => {
            run_dl!(client, xv, f32)
        }
        #[cfg(feature = "wgpu-spirv")]
        (VecInner::WgpuF64(xv), ClientHandle::Wgpu { client, .. }) => {
            run_dl!(client, xv, f64)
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

impl<'py, F> NonlinearSystem<F> for PyNonlinearSystem<'py>
where
    F: PyScalarConv,
{
    fn dim(&self) -> usize {
        self.dim
    }

    fn eval_residual(
        &mut self,
        client: &Client,
        x: &DeviceVec<F>,
        f_out: &mut DeviceVec<F>,
    ) -> CoreResult<()> {
        let py_x = F::wrap_vec(self.ctx.clone(), x.clone_device(client));
        let py_obj = Py::new(self.py, py_x).map_err(py_err_to_core)?;
        let res = self
            .eval_residual_fn
            .call1((py_obj,))
            .map_err(py_err_to_core)?;
        F::copy_py_vec_into(&self.ctx, client, &res, f_out)
    }

    fn eval_jvp(
        &mut self,
        client: &Client,
        x: &DeviceVec<F>,
        v: &DeviceVec<F>,
        jv_out: &mut DeviceVec<F>,
    ) -> CoreResult<bool> {
        let Some(jvp_fn) = &self.eval_jvp_fn else {
            return Ok(false);
        };
        let py_x = Py::new(
            self.py,
            F::wrap_vec(self.ctx.clone(), x.clone_device(client)),
        )
        .map_err(py_err_to_core)?;
        let py_v = Py::new(
            self.py,
            F::wrap_vec(self.ctx.clone(), v.clone_device(client)),
        )
        .map_err(py_err_to_core)?;
        let res = jvp_fn.call1((py_x, py_v)).map_err(py_err_to_core)?;
        F::copy_py_vec_into(&self.ctx, client, &res, jv_out)?;
        Ok(true)
    }
}

/// Solve a nonlinear system ``F(x) = 0`` on GPU via Jacobian-Free Newton–Krylov (JFNK).
///
/// Uses an inexact Newton–Raphson outer loop with Eisenstat–Walker adaptive
/// forcing terms and backtracking line search, paired with a matrix-free GPU
/// Krylov solver (`GMRES`, `FGMRES`, or `BiCGSTAB`) that requires only
/// Jacobian-vector products ``J(x) v``. By default, ``J(x) v`` is approximated
/// by finite differences of ``F`` (Knoll & Keyes 2004), or an exact analytic
/// `eval_jvp` callback may be supplied.
///
/// Commonly used for steady-state and implicit time-stepped nonlinear PDEs
/// (CFD, radiation-hydrodynamics, nonlinear elasticity, phase-field models)
/// where forming the full Jacobian matrix is expensive or impractical.
///
/// Parameters
/// ----------
/// x0 : DeviceVec
///     Initial iterate of length ``n`` on GPU (``float32`` or ``float64``).
///     Not modified in place.
/// eval_residual : callable
///     Callback ``eval_residual(x: DeviceVec) -> DeviceVec | numpy.ndarray``
///     evaluating the length-``n`` nonlinear residual ``F(x)``.
/// eval_jvp : callable, optional
///     Optional analytic Jacobian-vector product callback
///     ``eval_jvp(x: DeviceVec, v: DeviceVec) -> DeviceVec | numpy.ndarray``
///     returning ``J(x) v``. If ``None``, finite differences (`fd_scheme`) are
///     used automatically.
/// precond : Preconditioner, optional
///     Optional GPU right preconditioner matching `x0`'s backend and dtype.
/// max_iters : int, default=50
///     Maximum number of outer Newton iterations.
/// atol : float, default=1e-10
///     Absolute residual norm convergence tolerance.
/// rtol : float, default=1e-8
///     Relative residual norm convergence tolerance
///     (``‖F(x)‖₂ <= atol + rtol * ‖F(x₀)‖₂``).
/// krylov : str, default='gmres'
///     Inner Krylov solver: ``'gmres'``, ``'fgmres'`` (recommended for
///     variable/nonlinear preconditioners), or ``'bicgstab'``.
/// krylov_restart : int, default=30
///     Restart subspace size ``m`` for GMRES / FGMRES (clamped to ``>= 1``).
/// max_krylov_iters : int, default=200
///     Maximum inner Krylov iterations per Newton step.
/// fd_scheme : str, default='forward'
///     Finite-difference JVP approximation when ``eval_jvp=None``:
///     ``'forward'`` (1 extra residual evaluation per JVP) or ``'central'``
///     (2 evaluations per JVP, second-order accurate).
/// forcing : str, default='choice2'
///     Eisenstat–Walker (1996) inexact Newton forcing-term schedule:
///     ``'fixed'`` (constant ``η = forcing_eta_0``), ``'choice1'``, or
///     ``'choice2'`` (quadratic convergence near root, ``γ=0.9, α=2.0``).
/// forcing_eta_0 : float, default=0.5
///     Initial (or fixed) inner Krylov relative forcing tolerance ``η₀``.
/// forcing_eta_max : float, default=0.9
///     Upper cap ``η_max`` on adaptive Eisenstat–Walker forcing terms.
///
/// Returns
/// -------
/// tuple[DeviceVec, JfnkReport]
///     Converged solution vector ``x`` on GPU and diagnostic `JfnkReport`.
///
/// Raises
/// ------
/// ValueError
///     If `krylov`, `fd_scheme`, or `forcing` is unrecognized.
/// TypeError
///     If `precond` has a different GPU backend or dtype than `x0`.
/// RuntimeError
///     If a callback raises an error, returns a mismatched/unsupported type,
///     or the GPU solver fails.
///
/// References
/// ----------
/// Knoll, D. A., & Keyes, D. E. (2004). "Jacobian-free Newton–Krylov methods:
/// a survey of approaches and applications." *Journal of Computational
/// Physics*, 193(2), 357–397.
///
/// Eisenstat, S. C., & Walker, H. F. (1996). "Choosing the forcing terms in an
/// inexact Newton method." *SIAM Journal on Scientific Computing*, 17(1),
/// 16–32.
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
        ($client:expr, $x_src:expr, $f:ty, $p_var:ident) => {{
            let mut x = $x_src.clone_device($client);
            let mut sys = PyNonlinearSystem {
                py,
                ctx: x0.ctx.clone(),
                dim: x.len(),
                eval_residual_fn: eval_residual,
                eval_jvp_fn: eval_jvp,
            };
            let rep = if let Some(pr) = precond {
                let p: &dyn Preconditioner<$f> = match &pr.inner {
                    PrecondInner::$p_var(bx) => bx.as_ref(),
                    _ => {
                        return Err(PyTypeError::new_err(
                            "preconditioner backend/dtype mismatch",
                        ));
                    }
                };
                JfnkSolver::solve($client, &mut sys, &DynPrecond(p), &mut x, &cfg)
                    .map_err(map_err)?
            } else {
                JfnkSolver::solve_unpreconditioned($client, &mut sys, &mut x, &cfg)
                    .map_err(map_err)?
            };
            Ok((
                <$f as PyScalarConv>::wrap_vec(x0.ctx.clone(), x),
                rep.into(),
            ))
        }};
    }

    match (&x0.inner, x0.ctx.handle.as_ref()) {
        #[cfg(feature = "cuda")]
        (VecInner::CudaF32(xv), ClientHandle::Cuda { client, .. }) => {
            run_jfnk!(client, xv, f32, CudaF32)
        }
        #[cfg(feature = "cuda")]
        (VecInner::CudaF64(xv), ClientHandle::Cuda { client, .. }) => {
            run_jfnk!(client, xv, f64, CudaF64)
        }
        #[cfg(feature = "wgpu")]
        (VecInner::WgpuF32(xv), ClientHandle::Wgpu { client, .. }) => {
            run_jfnk!(client, xv, f32, WgpuF32)
        }
        #[cfg(feature = "wgpu-spirv")]
        (VecInner::WgpuF64(xv), ClientHandle::Wgpu { client, .. }) => {
            run_jfnk!(client, xv, f64, WgpuF64)
        }
        _ => unreachable!(),
    }
}

struct DynPrecond<'a, F: Scalar>(&'a dyn Preconditioner<F>);

impl<F: Scalar> Preconditioner<F> for DynPrecond<'_, F> {
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> CoreResult<()> {
        self.0.apply(client, r, z)
    }
    fn is_identity(&self) -> bool {
        self.0.is_identity()
    }
    fn jacobi_inv_diag(&self) -> Option<&DeviceVec<F>> {
        self.0.jacobi_inv_diag()
    }
}

enum AndersonInner {
    #[cfg(feature = "cuda")]
    CudaF32(AndersonAccelerator<f32>),
    #[cfg(feature = "cuda")]
    CudaF64(AndersonAccelerator<f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(AndersonAccelerator<f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(AndersonAccelerator<f64>),
}

/// GPU-resident Type-II Anderson Accelerator (`AA(m)`) for fixed-point problems.
///
/// Accelerates fixed-point iterations ``x_{k+1} = g(x_k)`` (equivalently
/// root-finding ``f(x) = g(x) - x = 0``) by maintaining a sliding window of up
/// to `history` past iterates and residuals on the GPU and solving a small
/// regularized least-squares problem ``min_γ ‖ΔF γ - f_k‖₂² + reg · ‖γ‖₂²``
/// to form an extrapolated next iterate (Walker & Ni 2011).
///
/// Includes conditioning monitoring (`max_cond`), residual-growth safeguarding
/// (`safeguard_factor`), and optional periodic restarts (`restart_interval`).
/// Commonly used for self-consistent field (SCF / DFT) mixing, Picard PDE
/// iterations, proximal splitting / ADMM acceleration, and nonlinear
/// equilibrium solvers.
///
/// Supports both single-step manual control (`step`) and a managed fixed-point
/// loop (`solve`).
///
/// Attributes
/// ----------
/// dim : int
///     Vector dimension ``n``.
/// depth : int
///     Current number of stored history pairs ``<= history``.
///
/// References
/// ----------
/// Walker, H. F., & Ni, P. (2011). "Anderson acceleration for fixed-point
/// iterations." *SIAM Journal on Numerical Analysis*, 49(4), 1715–1735.
#[pyclass(name = "AndersonAccelerator")]
pub struct PyAndersonAccelerator {
    ctx: PyContext,
    inner: AndersonInner,
}

#[pymethods]
impl PyAndersonAccelerator {
    /// Allocate a GPU-resident Type-II Anderson Accelerator (`AA(m)`).
    ///
    /// Parameters
    /// ----------
    /// ctx : Context
    ///     GPU execution context on which history buffers are allocated.
    /// dim : int
    ///     Problem vector dimension ``n``.
    /// dtype : str, default='float64'
    ///     Working scalar precision: ``'float64'`` (alias ``'f64'``) or
    ///     ``'float32'`` (alias ``'f32'``).
    /// history : int, default=10
    ///     Maximum Anderson window depth ``m`` (number of previous difference
    ///     vectors retained; ``0`` reduces to damped Picard iteration).
    /// beta : float, default=1.0
    ///     Relaxation / mixing parameter ``β ∈ (0, 1]`` applied to the
    ///     extrapolated residual.
    /// reg : float, default=1e-10
    ///     Tikhonov regularization added to the normal equations of the small
    ///     ``m × m`` least-squares problem.
    /// max_cond : float, default=1e12
    ///     Maximum allowed condition number of the history matrix before
    ///     dropping oldest columns / restarting.
    /// safeguard_factor : float, optional, default=10.0
    ///     If set, reject an Anderson step and fall back to damped Picard
    ///     whenever the residual grows by more than this factor. Set to
    ///     ``None`` to disable safeguarding.
    /// restart_interval : int, optional
    ///     Optional fixed number of iterations between periodic history resets.
    /// max_iters : int, default=200
    ///     Maximum iterations used by `solve`.
    /// atol : float, default=1e-10
    ///     Absolute fixed-point residual tolerance used by `solve`.
    /// rtol : float, default=1e-8
    ///     Relative fixed-point residual tolerance used by `solve`.
    ///
    /// Returns
    /// -------
    /// AndersonAccelerator
    ///     Initialized GPU Anderson accelerator with empty history.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `dtype` is invalid.
    /// RuntimeError
    ///     If ``dtype='float64'`` is requested on a backend without FP64
    ///     support, or if configuration parameters / GPU allocation fail.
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

    /// Clear the stored Anderson acceleration history without reallocating buffers.
    ///
    /// Resets `depth` to ``0`` so the next `step` begins a fresh acceleration
    /// window. Useful when restarting a fixed-point iteration or changing the
    /// underlying problem while reusing GPU workspace.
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

    /// Current number of stored history pairs ``0 <= depth <= history``.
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

    /// Vector dimension ``n`` configured for this accelerator.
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

    /// Perform one Type-II Anderson acceleration step on GPU.
    ///
    /// Given the current iterate `x` and fixed-point evaluation ``g_x = g(x)``,
    /// computes the residual ``f(x) = g(x) - x``, updates the sliding history
    /// window, solves the small regularized least-squares subproblem, and
    /// produces the extrapolated next iterate ``x_next`` (falling back to a
    /// damped Picard step when safeguarding triggers).
    ///
    /// Parameters
    /// ----------
    /// x : DeviceVec
    ///     Current iterate of length `dim` matching this accelerator's backend
    ///     and dtype.
    /// g_x : DeviceVec
    ///     Fixed-point map evaluation ``g(x)`` of length `dim` matching this
    ///     accelerator's backend and dtype.
    ///
    /// Returns
    /// -------
    /// tuple of (DeviceVec, float)
    ///     ``(x_next, residual_norm)`` where `x_next` is the next GPU iterate
    ///     and ``residual_norm = ‖g(x) - x‖₂``.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If `x` or `g_x` does not match this accelerator's backend or dtype.
    /// RuntimeError
    ///     If vector lengths do not equal `dim` or GPU execution fails.
    fn step(&mut self, x: &PyDeviceVec, g_x: &PyDeviceVec) -> PyResult<(PyDeviceVec, f64)> {
        match (
            &mut self.inner,
            &x.inner,
            &g_x.inner,
            self.ctx.handle.as_ref(),
        ) {
            #[cfg(feature = "cuda")]
            (
                AndersonInner::CudaF32(a),
                VecInner::CudaF32(xv),
                VecInner::CudaF32(gv),
                ClientHandle::Cuda { client, .. },
            ) => {
                let mut xn = DeviceVec::<f32>::zeros(client, xv.len());
                let res = a.step(client, xv, gv, &mut xn).map_err(map_err)?;
                Ok((
                    PyDeviceVec {
                        ctx: self.ctx.clone(),
                        inner: VecInner::CudaF32(xn),
                    },
                    res,
                ))
            }
            #[cfg(feature = "cuda")]
            (
                AndersonInner::CudaF64(a),
                VecInner::CudaF64(xv),
                VecInner::CudaF64(gv),
                ClientHandle::Cuda { client, .. },
            ) => {
                let mut xn = DeviceVec::<f64>::zeros(client, xv.len());
                let res = a.step(client, xv, gv, &mut xn).map_err(map_err)?;
                Ok((
                    PyDeviceVec {
                        ctx: self.ctx.clone(),
                        inner: VecInner::CudaF64(xn),
                    },
                    res,
                ))
            }
            #[cfg(feature = "wgpu")]
            (
                AndersonInner::WgpuF32(a),
                VecInner::WgpuF32(xv),
                VecInner::WgpuF32(gv),
                ClientHandle::Wgpu { client, .. },
            ) => {
                let mut xn = DeviceVec::<f32>::zeros(client, xv.len());
                let res = a.step(client, xv, gv, &mut xn).map_err(map_err)?;
                Ok((
                    PyDeviceVec {
                        ctx: self.ctx.clone(),
                        inner: VecInner::WgpuF32(xn),
                    },
                    res,
                ))
            }
            #[cfg(feature = "wgpu-spirv")]
            (
                AndersonInner::WgpuF64(a),
                VecInner::WgpuF64(xv),
                VecInner::WgpuF64(gv),
                ClientHandle::Wgpu { client, .. },
            ) => {
                let mut xn = DeviceVec::<f64>::zeros(client, xv.len());
                let res = a.step(client, xv, gv, &mut xn).map_err(map_err)?;
                Ok((
                    PyDeviceVec {
                        ctx: self.ctx.clone(),
                        inner: VecInner::WgpuF64(xn),
                    },
                    res,
                ))
            }
            _ => Err(PyTypeError::new_err(
                "AndersonAccelerator.step backend/dtype mismatch",
            )),
        }
    }

    /// Solve a fixed-point problem ``x = eval_g(x)`` on GPU using Anderson acceleration.
    ///
    /// Repeatedly invokes `eval_g` and applies Type-II Anderson acceleration
    /// updates from initial iterate `x0` until ``‖g(x) - x‖₂ <= atol + rtol · ‖g(x₀) - x₀‖₂``
    /// or `max_iters` is reached.
    ///
    /// Parameters
    /// ----------
    /// x0 : DeviceVec
    ///     Initial iterate of length `dim` matching this accelerator's backend
    ///     and dtype.
    /// eval_g : callable
    ///     Python callable ``eval_g(x) -> DeviceVec`` (or 1D NumPy array)
    ///     evaluating the fixed-point map ``g(x)`` of length `dim`.
    ///
    /// Returns
    /// -------
    /// tuple of (DeviceVec, AndersonReport)
    ///     ``(x_star, report)`` where `x_star` is the final GPU iterate and
    ///     `report` contains iteration count, residuals, safeguarding fallbacks,
    ///     and restart statistics.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If `x0` does not match this accelerator's backend or dtype, or if
    ///     `eval_g` returns an incompatible type.
    /// RuntimeError
    ///     If `eval_g` raises an exception, vector dimensions mismatch, or GPU
    ///     execution fails.
    fn solve(
        &mut self,
        py: Python<'_>,
        x0: &PyDeviceVec,
        eval_g: Bound<'_, PyAny>,
    ) -> PyResult<(PyDeviceVec, PyAndersonReport)> {
        macro_rules! run_aa {
            ($client:expr, $aa:expr, $x_src:expr, $f:ty) => {{
                let mut x = $x_src.clone_device($client);
                let ctx_clone = self.ctx.clone();
                let rep = $aa
                    .solve(
                        $client,
                        |client, x_in, g_out| {
                            let py_x = Py::new(
                                py,
                                <$f as PyScalarConv>::wrap_vec(
                                    ctx_clone.clone(),
                                    x_in.clone_device(client),
                                ),
                            )
                            .map_err(py_err_to_core)?;
                            let res = eval_g.call1((py_x,)).map_err(py_err_to_core)?;
                            <$f as PyScalarConv>::copy_py_vec_into(&ctx_clone, client, &res, g_out)
                        },
                        &mut x,
                    )
                    .map_err(map_err)?;
                Ok((
                    <$f as PyScalarConv>::wrap_vec(self.ctx.clone(), x),
                    rep.into(),
                ))
            }};
        }

        match (&mut self.inner, &x0.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (
                AndersonInner::CudaF32(a),
                VecInner::CudaF32(xv),
                ClientHandle::Cuda { client, .. },
            ) => run_aa!(client, a, xv, f32),
            #[cfg(feature = "cuda")]
            (
                AndersonInner::CudaF64(a),
                VecInner::CudaF64(xv),
                ClientHandle::Cuda { client, .. },
            ) => run_aa!(client, a, xv, f64),
            #[cfg(feature = "wgpu")]
            (
                AndersonInner::WgpuF32(a),
                VecInner::WgpuF32(xv),
                ClientHandle::Wgpu { client, .. },
            ) => run_aa!(client, a, xv, f32),
            #[cfg(feature = "wgpu-spirv")]
            (
                AndersonInner::WgpuF64(a),
                VecInner::WgpuF64(xv),
                ClientHandle::Wgpu { client, .. },
            ) => run_aa!(client, a, xv, f64),
            _ => Err(PyTypeError::new_err(
                "AndersonAccelerator.solve backend/dtype mismatch",
            )),
        }
    }
}

// ============================================================================
// Pillar 3: GPU ADMM Quadratic Programming Solver (`AdmmQpSolver`)
// ============================================================================

enum AdmmQpInner {
    #[cfg(feature = "cuda")]
    CudaF32(AdmmQpSolver<f32>),
    #[cfg(feature = "cuda")]
    CudaF64(AdmmQpSolver<f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(AdmmQpSolver<f32>),
    #[cfg(feature = "wgpu-spirv")]
    WgpuF64(AdmmQpSolver<f64>),
}

/// Reusable GPU ADMM convex Quadratic Programming (QP) solver (OSQP-style).
///
/// Solves sparse convex quadratic programs of the form:
///
///     min_x  ½ xᵀ P x + qᵀ x
///     s.t.   l <= A x <= u
///
/// where ``P`` is symmetric positive semidefinite (``n × n`` CSR), ``A`` is
/// ``m × n`` CSR, ``q ∈ ℝ^n``, and ``l, u ∈ (ℝ ∪ {±∞})^m``. Equality
/// constraints are represented by ``l_i == u_i``, and one-sided bounds by
/// setting ``l_i = -inf`` or ``u_i = +inf``.
///
/// Uses Ruiz equilibration, a cached sparse LDLᵀ KKT factorization (reused
/// across ADMM iterations and parametric updates), adaptive penalty parameter
/// ``ρ``, over-relaxation ``α``, Farkas primal/dual infeasibility detection,
/// optional active-set solution polishing, and warm-starting. Ideal for model
/// predictive control (MPC), portfolio optimization, and constrained optimal
/// control where ``q``, ``l``, and ``u`` vary across solves.
///
/// Attributes
/// ----------
/// num_vars : int
///     Number of decision variables ``n``.
/// num_constraints : int
///     Number of linear constraints ``m``.
///
/// References
/// ----------
/// Stellato, B., Banjac, G., Goulart, P., Bemporad, A., & Boyd, S. (2020).
/// "OSQP: an operator splitting solver for quadratic programs." *Mathematical
/// Programming Computation*, 12(4), 637–672.
///
/// Boyd, S., Parikh, N., Chu, E., Peleato, B., & Eckstein, J. (2011).
/// "Distributed optimization and statistical learning via the alternating
/// direction method of multipliers." *Foundations and Trends in Machine
/// Learning*, 3(1), 1–122.
#[pyclass(name = "AdmmQpSolver")]
pub struct PyAdmmQpSolver {
    ctx: PyContext,
    inner: AdmmQpInner,
}

#[pymethods]
impl PyAdmmQpSolver {
    /// Set up and factorize a reusable GPU ADMM QP solver instance.
    ///
    /// Performs Ruiz equilibration, constructs the quasi-definite KKT matrix,
    /// and computes its initial sparse LDLᵀ factorization on GPU. Subsequent
    /// calls to `solve`, `warm_start`, `update_q`, and `update_bounds` reuse
    /// this factorization.
    ///
    /// Parameters
    /// ----------
    /// p : CsrMatrix
    ///     Symmetric positive semidefinite quadratic cost matrix ``P`` of
    ///     shape ``(n, n)`` on GPU (``float32`` or ``float64``).
    /// q : DeviceVec
    ///     Linear cost vector ``q`` of length ``n`` matching the backend and
    ///     dtype of `p`.
    /// a : CsrMatrix
    ///     Constraint matrix ``A`` of shape ``(m, n)`` matching the backend
    ///     and dtype of `p`.
    /// l : DeviceVec
    ///     Lower constraint bounds ``l`` of length ``m`` (use ``-inf`` for
    ///     unbounded below).
    /// u : DeviceVec
    ///     Upper constraint bounds ``u`` of length ``m`` (use ``+inf`` for
    ///     unbounded above).
    /// max_iters : int, default=4000
    ///     Maximum number of ADMM iterations per `solve` call.
    /// eps_abs : float, default=1e-5
    ///     Absolute primal and dual residual termination tolerance.
    /// eps_rel : float, default=1e-5
    ///     Relative primal and dual residual termination tolerance.
    /// alpha : float, default=1.6
    ///     ADMM over-relaxation parameter ``α ∈ (0, 2)``.
    /// rho : float, default=0.1
    ///     Initial augmented-Lagrangian penalty parameter ``ρ > 0``.
    /// adaptive_rho : bool, default=True
    ///     Whether to adaptively update ``ρ`` and refactorize the KKT matrix
    ///     when primal and dual residuals become imbalanced.
    /// check_interval : int, default=25
    ///     Frequency (in ADMM iterations) of termination, infeasibility, and
    ///     adaptive-``ρ`` checks.
    /// scaling_iters : int, default=10
    ///     Number of Ruiz equilibration sweeps (``0`` disables scaling).
    /// polish : bool, default=False
    ///     Whether to attempt active-set KKT polishing after ADMM converges to
    ///     obtain a high-accuracy solution.
    /// ordering : str, default='amd'
    ///     Fill-reducing permutation for the sparse KKT LDLᵀ factorization:
    ///     ``'amd'``, ``'colamd'``, ``'nd'`` (aliases ``'nested_dissection'``,
    ///     ``'nesteddissection'``), or ``'natural'`` (alias ``'none'``).
    ///
    /// Returns
    /// -------
    /// AdmmQpSolver
    ///     Initialized GPU ADMM QP solver ready for `solve`.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `ordering` is unrecognized.
    /// TypeError
    ///     If `p`, `q`, `a`, `l`, and `u` do not share the same GPU backend
    ///     and dtype.
    /// RuntimeError
    ///     If matrix/vector dimensions are incompatible, ``l_i > u_i``, or
    ///     initial KKT factorization fails.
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
            _ => {
                return Err(PyTypeError::new_err(
                    "AdmmQpSolver.setup backend/dtype mismatch",
                ));
            }
        };
        Ok(Self {
            ctx: p.ctx.clone(),
            inner,
        })
    }

    /// Number of decision variables ``n``.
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

    /// Number of linear constraints ``m``.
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

    /// Solve the configured convex QP on GPU using ADMM.
    ///
    /// Runs ADMM iterations (with optional adaptive-``ρ`` refactorizations,
    /// Farkas infeasibility checks, and active-set polishing) starting from
    /// the current solver state (zero initially, or warm-started via
    /// `warm_start` or a previous `solve`).
    ///
    /// Returns
    /// -------
    /// tuple of (DeviceVec, DeviceVec, DeviceVec, AdmmQpReport)
    ///     ``(x, z, y, report)`` where:
    ///     - `x` is the primal decision vector of length `num_vars`,
    ///     - `z` is the constraint slack vector ``z ≈ A x`` of length
    ///       `num_constraints`,
    ///     - `y` is the dual multiplier vector of length `num_constraints`, and
    ///     - `report` is an `AdmmQpReport` with termination status, objective
    ///       value, residuals, and iteration/polishing diagnostics.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If GPU execution or KKT refactorization fails.
    fn solve(&mut self) -> PyResult<(PyDeviceVec, PyDeviceVec, PyDeviceVec, PyAdmmQpReport)> {
        match (&mut self.inner, self.ctx.handle.as_ref()) {
            #[cfg(feature = "cuda")]
            (AdmmQpInner::CudaF32(s), ClientHandle::Cuda { client, .. }) => {
                let sol = s.solve(client).map_err(map_err)?;
                Ok((
                    PyDeviceVec {
                        ctx: self.ctx.clone(),
                        inner: VecInner::CudaF32(sol.x),
                    },
                    PyDeviceVec {
                        ctx: self.ctx.clone(),
                        inner: VecInner::CudaF32(sol.z),
                    },
                    PyDeviceVec {
                        ctx: self.ctx.clone(),
                        inner: VecInner::CudaF32(sol.y),
                    },
                    sol.report.into(),
                ))
            }
            #[cfg(feature = "cuda")]
            (AdmmQpInner::CudaF64(s), ClientHandle::Cuda { client, .. }) => {
                let sol = s.solve(client).map_err(map_err)?;
                Ok((
                    PyDeviceVec {
                        ctx: self.ctx.clone(),
                        inner: VecInner::CudaF64(sol.x),
                    },
                    PyDeviceVec {
                        ctx: self.ctx.clone(),
                        inner: VecInner::CudaF64(sol.z),
                    },
                    PyDeviceVec {
                        ctx: self.ctx.clone(),
                        inner: VecInner::CudaF64(sol.y),
                    },
                    sol.report.into(),
                ))
            }
            #[cfg(feature = "wgpu")]
            (AdmmQpInner::WgpuF32(s), ClientHandle::Wgpu { client, .. }) => {
                let sol = s.solve(client).map_err(map_err)?;
                Ok((
                    PyDeviceVec {
                        ctx: self.ctx.clone(),
                        inner: VecInner::WgpuF32(sol.x),
                    },
                    PyDeviceVec {
                        ctx: self.ctx.clone(),
                        inner: VecInner::WgpuF32(sol.z),
                    },
                    PyDeviceVec {
                        ctx: self.ctx.clone(),
                        inner: VecInner::WgpuF32(sol.y),
                    },
                    sol.report.into(),
                ))
            }
            #[cfg(feature = "wgpu-spirv")]
            (AdmmQpInner::WgpuF64(s), ClientHandle::Wgpu { client, .. }) => {
                let sol = s.solve(client).map_err(map_err)?;
                Ok((
                    PyDeviceVec {
                        ctx: self.ctx.clone(),
                        inner: VecInner::WgpuF64(sol.x),
                    },
                    PyDeviceVec {
                        ctx: self.ctx.clone(),
                        inner: VecInner::WgpuF64(sol.z),
                    },
                    PyDeviceVec {
                        ctx: self.ctx.clone(),
                        inner: VecInner::WgpuF64(sol.y),
                    },
                    sol.report.into(),
                ))
            }
            _ => unreachable!(),
        }
    }

    /// Warm-start primal ``x`` and/or dual ``y`` iterates on GPU before calling `solve`.
    ///
    /// Accelerates convergence when solving sequences of closely related QPs
    /// (e.g., receding-horizon MPC or homotopy continuation). Pass ``None`` to
    /// leave either iterate unchanged.
    ///
    /// Parameters
    /// ----------
    /// x0 : DeviceVec, optional
    ///     Initial primal iterate of length `num_vars` matching the solver's
    ///     backend and dtype.
    /// y0 : DeviceVec, optional
    ///     Initial dual iterate of length `num_constraints` matching the
    ///     solver's backend and dtype.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If `x0` or `y0` does not match the solver's GPU backend or dtype.
    /// RuntimeError
    ///     If vector lengths are incompatible or GPU copy fails.
    #[pyo3(signature = (x0=None, y0=None))]
    fn warm_start(&mut self, x0: Option<&PyDeviceVec>, y0: Option<&PyDeviceVec>) -> PyResult<()> {
        macro_rules! do_ws {
            ($client:expr, $s:expr, $v_var:ident) => {{
                let xv = match x0 {
                    Some(v) => match &v.inner {
                        VecInner::$v_var(inner) => Some(inner),
                        _ => {
                            return Err(PyTypeError::new_err(
                                "warm_start x0 backend/dtype mismatch",
                            ));
                        }
                    },
                    None => None,
                };
                let yv = match y0 {
                    Some(v) => match &v.inner {
                        VecInner::$v_var(inner) => Some(inner),
                        _ => {
                            return Err(PyTypeError::new_err(
                                "warm_start y0 backend/dtype mismatch",
                            ));
                        }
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

    /// Reset primal ``x``, slack ``z``, and dual ``y`` iterates to zero on GPU.
    ///
    /// Preserves the Ruiz equilibration scaling and cached sparse KKT LDLᵀ
    /// factorization so subsequent solves start cold without refactorizing.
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

    /// Update the linear objective vector ``q`` on GPU with zero KKT refactorization.
    ///
    /// Applies the existing Ruiz equilibration scaling to `new_q` in place so
    /// parametric QP families sharing ``(P, A)`` can be re-solved in
    /// microseconds.
    ///
    /// Parameters
    /// ----------
    /// new_q : DeviceVec
    ///     Replacement linear cost vector of length `num_vars` matching the
    ///     solver's GPU backend and dtype.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If `new_q` does not match the solver's GPU backend or dtype.
    /// RuntimeError
    ///     If ``len(new_q) != num_vars`` or GPU update fails.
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

    /// Update the constraint bounds ``(l, u)`` on GPU.
    ///
    /// Replaces both lower and upper constraint bounds without touching ``P``
    /// or ``A``; triggers KKT refactorization only if constraint types switch
    /// between equality (``l_i == u_i``) and inequality (``l_i < u_i``).
    ///
    /// Parameters
    /// ----------
    /// new_l : DeviceVec
    ///     Replacement lower bounds of length `num_constraints` matching the
    ///     solver's GPU backend and dtype.
    /// new_u : DeviceVec
    ///     Replacement upper bounds of length `num_constraints` matching the
    ///     solver's GPU backend and dtype.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If `new_l` or `new_u` does not match the solver's GPU backend or
    ///     dtype.
    /// RuntimeError
    ///     If vector lengths do not equal `num_constraints`, ``l_i > u_i``, or
    ///     GPU update fails.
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
