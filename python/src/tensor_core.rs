//! Python `PyO3` bindings for hardware Tensor Core & low-precision mixed-precision
//! (`f16` / `bf16` / `tf32`) GEMM, CSR SpMM, CSR SDDMM, and iterative refinement.
//!
//! Exposes hardware capability discovery (`TensorCoreCapabilities`, `tensor_core_capabilities`,
//! `supports_tensor_core`), mixed-precision kernels (`gemm_mixed`, `csr_spmm_mixed`,
//! `csr_sddmm_mixed`), and GMRES-IR / classical iterative refinement solvers
//! (`mixed_precision_dense_cholesky_lowp_solve`, `mixed_precision_dense_lu_lowp_solve`,
//! `mixed_precision_sparse_cholesky_lowp_solve`, `mixed_precision_sparse_lu_lowp_solve`).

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

/// Hardware Tensor Core / cooperative matrix capabilities of a GPU `Context`.
///
/// Reports which low-precision matrix multiply-accumulate (MMA) tile formats
/// are natively accelerated on the active CUDA or WGPU device. Commonly used
/// to select the fastest supported precision (`'f16'`, `'bf16'`, or `'tf32'`)
/// before invoking mixed-precision GEMM, SpMM, SDDMM, or iterative refinement.
///
/// Attributes
/// ----------
/// f16_f32 : bool
///     `True` if FP16 inputs with FP32 accumulation are hardware-accelerated.
/// bf16_f32 : bool
///     `True` if BF16 inputs with FP32 accumulation are hardware-accelerated.
/// tf32_f32 : bool
///     `True` if TF32 inputs with FP32 accumulation are hardware-accelerated.
/// f16_f16 : bool
///     `True` if FP16 inputs with FP16 accumulation are hardware-accelerated.
#[pyclass(name = "TensorCoreCapabilities")]
#[derive(Clone, Copy, Debug)]
pub struct PyTensorCoreCapabilities {
    /// `True` if FP16 inputs with FP32 accumulation are hardware-accelerated.
    #[pyo3(get)]
    pub f16_f32: bool,
    /// `True` if BF16 inputs with FP32 accumulation are hardware-accelerated.
    #[pyo3(get)]
    pub bf16_f32: bool,
    /// `True` if TF32 inputs with FP32 accumulation are hardware-accelerated.
    #[pyo3(get)]
    pub tf32_f32: bool,
    /// `True` if FP16 inputs with FP16 accumulation are hardware-accelerated.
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
    /// Return whether any hardware Tensor Core / cooperative matrix format is available.
    ///
    /// Returns
    /// -------
    /// bool
    ///     `True` if at least one of `f16_f32`, `bf16_f32`, `tf32_f32`, or
    ///     `f16_f16` is `True`; otherwise `False`.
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

/// Convergence report for mixed-precision iterative refinement linear solvers.
///
/// Returned alongside the refined solution vector `x` by
/// `mixed_precision_dense_cholesky_lowp_solve`,
/// `mixed_precision_dense_lu_lowp_solve`,
/// `mixed_precision_sparse_cholesky_lowp_solve`, and
/// `mixed_precision_sparse_lu_lowp_solve` to diagnose accuracy and iteration
/// count after recovering FP32/FP64 precision from low-precision Tensor Core
/// factorizations.
///
/// Attributes
/// ----------
/// iterations : int
///     Number of outer iterative refinement (or GMRES-IR) steps performed.
/// residual_norm : float
///     Final absolute residual Euclidean norm ``‖b - A x‖₂``.
/// relative_residual : float
///     Final relative residual ``‖b - A x‖₂ / ‖b‖₂``.
/// converged : bool
///     `True` if the stopping tolerance (`rtol` / `atol`) was met within
///     `max_iters`.
#[pyclass(name = "RefinementReport")]
#[derive(Clone, Copy, Debug)]
pub struct PyRefinementReport {
    /// Number of outer iterative refinement steps performed.
    #[pyo3(get)]
    pub iterations: usize,
    /// Final absolute residual Euclidean norm ``‖b - A x‖₂``.
    #[pyo3(get)]
    pub residual_norm: f64,
    /// Final relative residual ``‖b - A x‖₂ / ‖b‖₂``.
    #[pyo3(get)]
    pub relative_residual: f64,
    /// `True` if convergence tolerance was satisfied within `max_iters`.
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

/// Query hardware Tensor Core / cooperative matrix capabilities of a GPU `Context`.
///
/// Inspects the CUDA architecture or WGPU cooperative-matrix extensions of
/// `ctx` to determine which low-precision MMA formats (`f16`, `bf16`, `tf32`)
/// are natively accelerated in hardware.
///
/// Parameters
/// ----------
/// ctx : Context
///     Active GPU execution context.
///
/// Returns
/// -------
/// TensorCoreCapabilities
///     Capability flags (`f16_f32`, `bf16_f32`, `tf32_f32`, `f16_f16`).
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

/// Check whether `ctx` supports hardware Tensor Core MMA for a given precision.
///
/// Queries whether FP32-accumulating hardware matrix multiply-accumulate
/// instructions are available on `ctx` for `precision`. When `False`, the
/// mixed-precision kernels (`gemm_mixed`, `csr_spmm_mixed`, `csr_sddmm_mixed`)
/// still execute via an accurate software-emulated quantized fallback.
///
/// Parameters
/// ----------
/// ctx : Context
///     Active GPU execution context.
/// precision : str
///     Low-precision input format: ``'f16'`` (aliases ``'fp16'``, ``'float16'``,
///     ``'half'``), ``'bf16'`` (alias ``'bfloat16'``), or ``'tf32'`` (alias
///     ``'tensorfloat32'``). Case-insensitive.
///
/// Returns
/// -------
/// bool
///     `True` if native hardware Tensor Core MMA is supported for `precision`.
///
/// Raises
/// ------
/// ValueError
///     If `precision` is not one of the supported format strings.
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

/// Mixed-precision Tensor Core GEMM on `float32` GPU dense matrices.
///
/// Computes ``C <- α · op(A) @ op(B) + β · C`` by casting tiles of ``A`` and
/// ``B`` on the fly to the requested low-precision format (`f16`, `bf16`, or
/// `tf32`) and accumulating in FP32 using hardware Tensor Cores / cooperative
/// matrices when available (with a quantized FP32 software fallback otherwise).
///
/// Parameters
/// ----------
/// a : DenseMatrix
///     Left input matrix in ``float32``. Shape ``(m, k)`` if ``trans_a=False``,
///     or ``(k, m)`` if ``trans_a=True``.
/// b : DenseMatrix
///     Right input matrix in ``float32`` on the same backend as `a`. Shape
///     ``(k, n)`` if ``trans_b=False``, or ``(n, k)`` if ``trans_b=True``.
/// precision : str, default='tf32'
///     Tile compute precision: ``'tf32'`` (10-bit mantissa, FP32 range),
///     ``'bf16'`` (7-bit mantissa, FP32 range), or ``'f16'`` (10-bit mantissa,
///     FP16 range). Case-insensitive aliases ``'fp16'``, ``'float16'``,
///     ``'half'``, ``'bfloat16'``, ``'tensorfloat32'`` are also accepted.
/// trans_a : bool, default=False
///     If `True`, transpose `a` before multiplication (``op(A) = Aᵀ``).
/// trans_b : bool, default=False
///     If `True`, transpose `b` before multiplication (``op(B) = Bᵀ``).
/// alpha : float, default=1.0
///     Scalar multiplier for ``op(A) @ op(B)``.
/// beta : float, default=0.0
///     Scalar multiplier for the existing entries of `out`.
/// out : DenseMatrix, optional
///     Optional pre-allocated ``float32`` output matrix of shape ``(m, n)`` on
///     the same backend. If ``None``, a zero-initialized ``(m, n)`` matrix is
///     allocated.
///
/// Returns
/// -------
/// DenseMatrix
///     The ``float32`` result matrix ``C`` of shape ``(m, n)`` (the same
///     object as `out` if provided).
///
/// Raises
/// ------
/// ValueError
///     If `precision` is unrecognized.
/// TypeError
///     If `a`, `b`, or `out` are not ``float32`` `DenseMatrix` instances on
///     the same GPU backend.
/// RuntimeError
///     If matrix dimensions are incompatible or kernel execution fails.
///
/// References
/// ----------
/// Haidar, A., Tomov, S., Dongarra, J., & Higham, N. J. (2018). "Harnessing
/// GPU Tensor Cores for fast FP16 arithmetic to speed up mixed-precision
/// iterative refinement solvers." *Proceedings of SC18*, 603–613.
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

/// Mixed-precision Tensor Core CSR SpMM on `float32` GPU matrices.
///
/// Computes ``C <- α · op(A) @ B + β · C`` for a sparse `CsrMatrix` ``A`` and
/// dense `DenseMatrix` ``B``, quantizing tiles to `precision` (`f16`, `bf16`,
/// or `tf32`) with FP32 accumulation on Tensor Cores / cooperative matrices
/// when supported (falling back to quantized FP32 emulation otherwise).
///
/// Parameters
/// ----------
/// a : CsrMatrix
///     Sparse input matrix in ``float32``. Shape ``(m, k)`` if
///     ``trans_a=False``, or ``(k, m)`` if ``trans_a=True``.
/// b : DenseMatrix
///     Dense right-hand matrix in ``float32`` of shape ``(k, n)`` on the same
///     backend as `a`.
/// precision : str, default='tf32'
///     Tile compute precision: ``'tf32'``, ``'bf16'``, or ``'f16'``
///     (case-insensitive aliases ``'fp16'``, ``'float16'``, ``'half'``,
///     ``'bfloat16'``, ``'tensorfloat32'`` accepted).
/// trans_a : bool, default=False
///     If `True`, multiply by ``Aᵀ`` instead of ``A``.
/// alpha : float, default=1.0
///     Scalar multiplier for ``op(A) @ B``.
/// beta : float, default=0.0
///     Scalar multiplier for existing entries in `out`.
/// out : DenseMatrix, optional
///     Optional pre-allocated ``float32`` output matrix of shape ``(m, n)`` on
///     the same backend. If ``None``, a zero-initialized matrix is allocated.
///
/// Returns
/// -------
/// DenseMatrix
///     The ``float32`` result matrix ``C`` of shape ``(m, n)`` (the same
///     object as `out` if provided).
///
/// Raises
/// ------
/// ValueError
///     If `precision` is unrecognized.
/// TypeError
///     If `a`, `b`, or `out` are not ``float32`` matrices on the same GPU
///     backend.
/// RuntimeError
///     If dimensions are incompatible or GPU kernel execution fails.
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

/// In-place mixed-precision Tensor Core CSR SDDMM on `float32` GPU matrices.
///
/// Computes the Sampled Dense-Dense Matrix Multiplication
/// ``C <- α · (op(A) @ op(B)) ⊙ pattern(C) + β · C`` in place on the nonzero
/// sparsity pattern of `c`, casting dense factor tiles to `precision`
/// (`f16`, `bf16`, or `tf32`) with FP32 accumulation. Commonly used in graph
/// neural networks (GNN attention), sparse transformers, and collaborative
/// filtering.
///
/// Parameters
/// ----------
/// a : DenseMatrix
///     Left dense factor in ``float32``. Shape ``(m, k)`` if ``trans_a=False``,
///     or ``(k, m)`` if ``trans_a=True``.
/// b : DenseMatrix
///     Right dense factor in ``float32`` on the same backend as `a`. Shape
///     ``(k, n)`` if ``trans_b=False``, or ``(n, k)`` if ``trans_b=True``.
/// c : CsrMatrix
///     Target sparse matrix in ``float32`` of shape ``(m, n)`` on the same
///     backend, updated in place on its existing sparsity pattern.
/// precision : str, default='tf32'
///     Tile compute precision: ``'tf32'``, ``'bf16'``, or ``'f16'``
///     (case-insensitive aliases accepted).
/// trans_a : bool, default=False
///     If `True`, transpose `a` (``op(A) = Aᵀ``).
/// trans_b : bool, default=False
///     If `True`, transpose `b` (``op(B) = Bᵀ``).
/// alpha : float, default=1.0
///     Scalar multiplier for the sampled product.
/// beta : float, default=0.0
///     Scalar multiplier for the prior values of `c`.
///
/// Returns
/// -------
/// None
///     Updates `c` in place on the GPU.
///
/// Raises
/// ------
/// ValueError
///     If `precision` is unrecognized.
/// TypeError
///     If `a`, `b`, and `c` are not ``float32`` matrices on the same backend.
/// RuntimeError
///     If matrix dimensions are incompatible or GPU execution fails.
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

/// Solve dense SPD ``A x = b`` via low-precision Tensor Core Cholesky + iterative refinement.
///
/// Factorizes ``A`` (optionally diagonally equilibrated) in low precision
/// (`f16`, `bf16`, or `tf32`) using Tensor Core mixed-precision GEMM trailing
/// updates, then recovers full working precision (``float32`` or ``float64``)
/// via GMRES-based iterative refinement (GMRES-IR, Carson & Higham 2018;
/// Haidar et al. 2018) or classical iterative refinement.
///
/// Parameters
/// ----------
/// a : DenseMatrix
///     Square ``n × n`` symmetric positive definite GPU matrix in ``float32``
///     or ``float64``.
/// b : DeviceVec
///     Right-hand side GPU vector of length ``n`` matching `a`'s backend and
///     dtype.
/// precision : str, default='tf32'
///     Low-precision factorization arithmetic: ``'tf32'``, ``'bf16'``, or
///     ``'f16'`` (case-insensitive aliases accepted).
/// strategy : str, default='gmres_ir'
///     Iterative refinement algorithm: ``'gmres_ir'`` (aliases ``'gmres-ir'``,
///     ``'gmres'``; handles much higher condition numbers ``κ(A)``) or
///     ``'classical'`` (alias ``'ir'``).
/// equilibrate : bool, default=True
///     If `True`, apply symmetric diagonal equilibration ``D A D`` before
///     low-precision casting to prevent FP16 overflow/underflow.
/// max_iters : int, optional
///     Maximum number of outer iterative refinement iterations. If ``None``,
///     uses the precision-appropriate default.
/// gmres_restart : int, default=20
///     Inner GMRES restart dimension when ``strategy='gmres_ir'`` (clamped to
///     ``>= 1``).
/// rtol : float, optional
///     Target relative residual tolerance ``‖b - A x‖₂ / ‖b‖₂``. If ``None``,
///     defaults near working-precision unit roundoff.
/// atol : float, default=0.0
///     Absolute residual tolerance ``‖b - A x‖₂``.
///
/// Returns
/// -------
/// tuple[DeviceVec, RefinementReport]
///     Refined solution vector ``x`` (same backend and dtype as `a`) and
///     convergence diagnostics `RefinementReport`.
///
/// Raises
/// ------
/// ValueError
///     If `precision` or `strategy` is unrecognized.
/// TypeError
///     If `a` and `b` have mismatched backends or dtypes.
/// RuntimeError
///     If `a` is non-square, not SPD, or GPU factorization/refinement fails.
///
/// References
/// ----------
/// Haidar, A., Tomov, S., Dongarra, J., & Higham, N. J. (2018). "Harnessing
/// GPU Tensor Cores for fast FP16 arithmetic to speed up mixed-precision
/// iterative refinement solvers." *Proceedings of SC18*, 603–613.
///
/// Carson, E., & Higham, N. J. (2018). "Accelerating the solution of linear
/// systems by iterative refinement in three precisions." *SIAM Journal on
/// Scientific Computing*, 40(2), A817–A847.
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
    let rep =
        match (&a.inner, &b.inner, &mut x.inner, a.ctx.handle.as_ref()) {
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

/// Solve general dense ``A x = b`` via low-precision Tensor Core LU + iterative refinement.
///
/// Computes an LU factorization with partial pivoting in low precision
/// (`f16`, `bf16`, or `tf32`) accelerated by Tensor Core mixed-precision GEMM
/// Schur-complement updates, then refines the solution to full ``float32`` or
/// ``float64`` accuracy via GMRES-IR (Carson & Higham 2018; Haidar et al.
/// 2018) or classical iterative refinement.
///
/// Parameters
/// ----------
/// a : DenseMatrix
///     General square ``n × n`` nonsingular GPU matrix in ``float32`` or
///     ``float64``.
/// b : DeviceVec
///     Right-hand side GPU vector of length ``n`` matching `a`'s backend and
///     dtype.
/// precision : str, default='tf32'
///     Low-precision factorization arithmetic: ``'tf32'``, ``'bf16'``, or
///     ``'f16'`` (case-insensitive aliases accepted).
/// strategy : str, default='gmres_ir'
///     Iterative refinement algorithm: ``'gmres_ir'`` (aliases ``'gmres-ir'``,
///     ``'gmres'``) or ``'classical'`` (alias ``'ir'``).
/// equilibrate : bool, default=True
///     If `True`, apply row/column equilibration before low-precision casting
///     to keep entries within FP16/BF16 dynamic range.
/// max_iters : int, optional
///     Maximum number of outer iterative refinement iterations (defaults
///     automatically when ``None``).
/// gmres_restart : int, default=20
///     Inner GMRES restart dimension when ``strategy='gmres_ir'`` (clamped to
///     ``>= 1``).
/// rtol : float, optional
///     Target relative residual tolerance ``‖b - A x‖₂ / ‖b‖₂`` (defaults near
///     working-precision machine epsilon when ``None``).
/// atol : float, default=0.0
///     Absolute residual tolerance ``‖b - A x‖₂``.
///
/// Returns
/// -------
/// tuple[DeviceVec, RefinementReport]
///     Refined solution vector ``x`` (same backend and dtype as `a`) and
///     convergence diagnostics `RefinementReport`.
///
/// Raises
/// ------
/// ValueError
///     If `precision` or `strategy` is unrecognized.
/// TypeError
///     If `a` and `b` have mismatched backends or dtypes.
/// RuntimeError
///     If `a` is non-square, singular, or GPU factorization/refinement fails.
///
/// References
/// ----------
/// Haidar, A., Tomov, S., Dongarra, J., & Higham, N. J. (2018). "Harnessing
/// GPU Tensor Cores for fast FP16 arithmetic to speed up mixed-precision
/// iterative refinement solvers." *Proceedings of SC18*, 603–613.
///
/// Carson, E., & Higham, N. J. (2018). "Accelerating the solution of linear
/// systems by iterative refinement in three precisions." *SIAM Journal on
/// Scientific Computing*, 40(2), A817–A847.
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

/// Solve a sparse SPD linear system ``A x = b`` via low-precision Tensor Core
/// supernodal Cholesky factorization and iterative refinement on GPU.
///
/// Factors a sparse symmetric positive definite CSR matrix `a` using
/// low-precision (``fp16``, ``bf16``, or ``tf32``) Tensor Core frontal-matrix
/// updates inside supernodal Cholesky, then refines the solution to full
/// working precision (``float32`` or ``float64``) via GMRES-IR or classical
/// iterative refinement. Useful for accelerating large 3D PDE and FEM SPD
/// solves where dense frontal-matrix GEMMs dominate runtime.
///
/// Parameters
/// ----------
/// a : CsrMatrix
///     Square ``n × n`` sparse SPD CSR matrix on GPU (``float32`` or
///     ``float64``).
/// b : DeviceVec
///     Right-hand-side GPU vector of length ``n`` matching the backend and
///     dtype of `a`.
/// precision : str, default='tf32'
///     Low-precision arithmetic for frontal-matrix Tensor Core GEMMs:
///     ``'tf32'`` (alias ``'tensorfloat32'``), ``'bf16'`` (alias
///     ``'bfloat16'``), or ``'f16'`` (aliases ``'fp16'``, ``'float16'``,
///     ``'half'``).
/// ordering : str, default='amd'
///     Fill-reducing permutation used when `solver` is ``None``: ``'amd'``,
///     ``'colamd'``, ``'nd'`` (aliases ``'nested_dissection'``,
///     ``'nesteddissection'``), or ``'natural'`` (alias ``'none'``).
/// strategy : str, default='gmres_ir'
///     Refinement algorithm: ``'gmres_ir'`` (aliases ``'gmres-ir'``,
///     ``'gmres'``) or ``'classical'`` (alias ``'ir'``).
/// equilibrate : bool, default=True
///     Whether to apply diagonal scaling before low-precision factorization to
///     guard against overflow/underflow in reduced precision.
/// max_iters : int, optional
///     Maximum number of outer iterative-refinement sweeps (default selected
///     from working precision).
/// gmres_restart : int, default=20
///     Inner GMRES restart dimension when ``strategy='gmres_ir'``.
/// rtol : float, optional
///     Target relative residual tolerance ``‖b - A x‖₂ / ‖b‖₂`` (default
///     selected from working precision).
/// atol : float, default=0.0
///     Target absolute residual tolerance ``‖b - A x‖₂``.
/// solver : SparseCholesky, optional
///     Optional pre-analyzed ``float32`` `SparseCholesky` solver on the same
///     GPU backend. When supplied, its symbolic analysis is reused instead of
///     recomputing the fill-reducing ordering and elimination tree.
///
/// Returns
/// -------
/// tuple of (DeviceVec, RefinementReport)
///     ``(x, report)`` where `x` is the refined GPU solution vector of length
///     ``n`` and `report` contains convergence and residual diagnostics.
///
/// Raises
/// ------
/// ValueError
///     If `precision`, `ordering`, or `strategy` is unrecognized.
/// TypeError
///     If `a` and `b` have mismatched backends or dtypes, or if `solver` is
///     not a ``float32`` `SparseCholesky` on the same backend.
/// RuntimeError
///     If `a` is non-square, not positive definite, or GPU factorization /
///     refinement fails.
///
/// References
/// ----------
/// Haidar, A., Tomov, S., Dongarra, J., & Higham, N. J. (2018). "Harnessing
/// GPU Tensor Cores for fast FP16 arithmetic to speed up mixed-precision
/// iterative refinement solvers." *Proceedings of SC18*, 603–613.
///
/// Carson, E., & Higham, N. J. (2018). "Accelerating the solution of linear
/// systems by iterative refinement in three precisions." *SIAM Journal on
/// Scientific Computing*, 40(2), A817–A847.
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
                let mut sf =
                    SparseCholesky::<_, f32>::analyze_csr(client, am, ord).map_err(map_err)?;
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
                let mut sf =
                    SparseCholesky::<_, f32>::analyze_csr(client, am, ord).map_err(map_err)?;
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
                let mut sf =
                    SparseCholesky::<_, f32>::analyze_csr(client, am, ord).map_err(map_err)?;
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
                let mut sf =
                    SparseCholesky::<_, f32>::analyze_csr(client, am, ord).map_err(map_err)?;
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

/// Solve a general non-symmetric sparse linear system ``A x = b`` via
/// low-precision Tensor Core supernodal LU factorization and iterative
/// refinement on GPU.
///
/// Factors a general non-symmetric sparse CSR matrix `a` using low-precision
/// (``fp16``, ``bf16``, or ``tf32``) Tensor Core frontal-matrix updates inside
/// supernodal LU, then recovers full working-precision accuracy (``float32``
/// or ``float64``) via GMRES-IR or classical iterative refinement. Useful for
/// accelerating non-symmetric PDE, CFD, and circuit-simulation linear solves.
///
/// Parameters
/// ----------
/// a : CsrMatrix
///     Square ``n × n`` general sparse CSR matrix on GPU (``float32`` or
///     ``float64``).
/// b : DeviceVec
///     Right-hand-side GPU vector of length ``n`` matching the backend and
///     dtype of `a`.
/// precision : str, default='tf32'
///     Low-precision arithmetic for frontal-matrix Tensor Core GEMMs:
///     ``'tf32'`` (alias ``'tensorfloat32'``), ``'bf16'`` (alias
///     ``'bfloat16'``), or ``'f16'`` (aliases ``'fp16'``, ``'float16'``,
///     ``'half'``).
/// ordering : str, default='colamd'
///     Column fill-reducing permutation used when `solver` is ``None``:
///     ``'colamd'``, ``'amd'``, ``'nd'`` (aliases ``'nested_dissection'``,
///     ``'nesteddissection'``), or ``'natural'`` (alias ``'none'``).
/// strategy : str, default='gmres_ir'
///     Refinement algorithm: ``'gmres_ir'`` (aliases ``'gmres-ir'``,
///     ``'gmres'``) or ``'classical'`` (alias ``'ir'``).
/// equilibrate : bool, default=True
///     Whether to apply row/column equilibration before low-precision
///     factorization to guard against overflow/underflow in reduced precision.
/// max_iters : int, optional
///     Maximum number of outer iterative-refinement sweeps (default selected
///     from working precision).
/// gmres_restart : int, default=20
///     Inner GMRES restart dimension when ``strategy='gmres_ir'``.
/// rtol : float, optional
///     Target relative residual tolerance ``‖b - A x‖₂ / ‖b‖₂`` (default
///     selected from working precision).
/// atol : float, default=0.0
///     Target absolute residual tolerance ``‖b - A x‖₂``.
/// solver : SparseLu, optional
///     Optional pre-analyzed ``float32`` `SparseLu` solver on the same GPU
///     backend. When supplied, its symbolic analysis is reused instead of
///     recomputing the ordering and elimination structure.
///
/// Returns
/// -------
/// tuple of (DeviceVec, RefinementReport)
///     ``(x, report)`` where `x` is the refined GPU solution vector of length
///     ``n`` and `report` contains convergence and residual diagnostics.
///
/// Raises
/// ------
/// ValueError
///     If `precision`, `ordering`, or `strategy` is unrecognized.
/// TypeError
///     If `a` and `b` have mismatched backends or dtypes, or if `solver` is
///     not a ``float32`` `SparseLu` on the same backend.
/// RuntimeError
///     If `a` is non-square, singular, or GPU factorization / refinement
///     fails.
///
/// References
/// ----------
/// Haidar, A., Tomov, S., Dongarra, J., & Higham, N. J. (2018). "Harnessing
/// GPU Tensor Cores for fast FP16 arithmetic to speed up mixed-precision
/// iterative refinement solvers." *Proceedings of SC18*, 603–613.
///
/// Carson, E., & Higham, N. J. (2018). "Accelerating the solution of linear
/// systems by iterative refinement in three precisions." *SIAM Journal on
/// Scientific Computing*, 40(2), A817–A847.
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
