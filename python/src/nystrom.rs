//! Python `PyO3` bindings for GPU Randomized Nyström Low-Rank Approximation and
//! Frangella–Tropp–Udell Nyström-PCG Preconditioning (`NystromResult`, `nystrom_approx`,
//! `nystrom_pcg`, `Preconditioner.nystrom`).
//!
//! Targets symmetric positive semi-definite (SPSD) kernel, graph Laplacian, covariance,
//! and regularized least-squares operators `(A + μ I) x = b`.

use libresparse::{
    Client, DeviceVec, IterativeConfig, LibreSparseError, LinearOperator, NystromApprox,
    NystromConfig, NystromPreconditioner, NystromSketch, Result as CoreResult, Scalar,
    nystrom_approx as core_nystrom_approx, nystrom_approx_csr, nystrom_approx_dense,
    nystrom_pcg_solve,
};

use numpy::PyReadonlyArray1;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::{
    CsrInner, DenseInner, Dtype, PrecondInner, PyContext, PyCsrMatrix, PyDenseMatrix, PyDeviceVec,
    PyPreconditioner, PySolveReport, VecInner, map_err,
};

pub(crate) fn parse_nystrom_sketch(s: &str) -> PyResult<NystromSketch> {
    match s.to_ascii_lowercase().as_str() {
        "gaussian" | "gauss" => Ok(NystromSketch::Gaussian),
        "srht" | "hadamard" => Ok(NystromSketch::Srht),
        other => Err(PyValueError::new_err(format!(
            "unknown sketch `{other}` (expected 'gaussian' or 'srht')"
        ))),
    }
}

pub(crate) fn build_nystrom_config(
    rank: usize,
    oversampling: usize,
    shift: Option<f64>,
    power_iters: usize,
    sketch: &str,
    seed: Option<u64>,
) -> PyResult<NystromConfig> {
    let mut cfg = NystromConfig::new(rank)
        .with_oversampling(oversampling)
        .with_shift(shift)
        .with_power_iters(power_iters)
        .with_sketch(parse_nystrom_sketch(sketch)?);
    if let Some(s) = seed {
        cfg = cfg.with_seed(s);
    }
    Ok(cfg)
}

// ============================================================================
// Python Matrix-Free Callback Operator Adapter
// ============================================================================

trait PyNystromScalar: Scalar {
    fn wrap_vec(ctx: PyContext, v: DeviceVec<Self>) -> PyDeviceVec;
    fn copy_py_vec_into(
        ctx: &PyContext,
        client: &Client,
        obj: &Bound<'_, PyAny>,
        out: &mut DeviceVec<Self>,
    ) -> CoreResult<()>;
}

impl PyNystromScalar for f32 {
    fn wrap_vec(ctx: PyContext, v: DeviceVec<f32>) -> PyDeviceVec {
        PyDeviceVec {
            ctx,
            inner: VecInner::F32(v),
        }
    }

    fn copy_py_vec_into(
        ctx: &PyContext,
        client: &Client,
        obj: &Bound<'_, PyAny>,
        out: &mut DeviceVec<f32>,
    ) -> CoreResult<()> {
        if let Ok(v) = obj.extract::<PyRef<'_, PyDeviceVec>>() {
            if ctx.handle.check_same_backend(&v.ctx.handle).is_err() {
                return Err(LibreSparseError::DeviceError(
                    "callback returned DeviceVec with mismatched backend/dtype (expected f32)"
                        .into(),
                ));
            }
            return match &v.inner {
                VecInner::F32(dv) => out.copy_from(client, dv),
                _ => Err(LibreSparseError::DeviceError(
                    "callback returned DeviceVec with mismatched backend/dtype (expected f32)"
                        .into(),
                )),
            };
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

impl PyNystromScalar for f64 {
    fn wrap_vec(ctx: PyContext, v: DeviceVec<f64>) -> PyDeviceVec {
        PyDeviceVec {
            ctx,
            inner: VecInner::F64(v),
        }
    }

    fn copy_py_vec_into(
        ctx: &PyContext,
        client: &Client,
        obj: &Bound<'_, PyAny>,
        out: &mut DeviceVec<f64>,
    ) -> CoreResult<()> {
        if let Ok(v) = obj.extract::<PyRef<'_, PyDeviceVec>>() {
            if ctx.handle.check_same_backend(&v.ctx.handle).is_err() {
                return Err(LibreSparseError::DeviceError(
                    "callback returned DeviceVec with mismatched backend/dtype (expected f64)"
                        .into(),
                ));
            }
            return match &v.inner {
                VecInner::F64(dv) => out.copy_from(client, dv),
                _ => Err(LibreSparseError::DeviceError(
                    "callback returned DeviceVec with mismatched backend/dtype (expected f64)"
                        .into(),
                )),
            };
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

struct PyCallbackLinearOp {
    ctx: PyContext,
    dim: usize,
    matvec: Py<PyAny>,
}

impl<F: PyNystromScalar> LinearOperator<F> for PyCallbackLinearOp {
    fn nrows(&self) -> usize {
        self.dim
    }

    fn apply(&self, client: &Client, x: &DeviceVec<F>, y: &mut DeviceVec<F>) -> CoreResult<()> {
        Python::attach(|py| {
            let x_py = F::wrap_vec(self.ctx.clone(), x.clone_device(client));
            let py_x = Py::new(py, x_py)
                .map_err(|e| LibreSparseError::DeviceError(format!("Python error: {e}")))?;
            let res =
                self.matvec.bind(py).call1((py_x,)).map_err(|e| {
                    LibreSparseError::DeviceError(format!("Python matvec error: {e}"))
                })?;
            F::copy_py_vec_into(&self.ctx, client, &res, y)
        })
    }
}

// ============================================================================
// NystromResult Class
// ============================================================================

enum NystromInner {
    F32(NystromApprox<f32>),
    F64(NystromApprox<f64>),
}

/// Result of a GPU Randomized Nyström low-rank approximation.
///
/// Stores the truncated eigendecomposition of the Nyström surrogate
/// ``Â = U @ diag(eigenvalues) @ Uᵀ ≈ A`` for an ``n × n`` symmetric positive
/// semi-definite (SPSD) linear operator ``A``, where ``U`` is ``n × k`` with
/// orthonormal columns and ``eigenvalues`` are non-negative and sorted in
/// descending order.
///
/// Commonly used for scalable kernel ridge regression, Gaussian process
/// approximations, spectral clustering, effective-dimension estimation, and
/// constructing Frangella–Tropp–Udell Nyström preconditioners for
/// ``(A + μ I) x = b`` without re-sketching ``A``.
///
/// Attributes
/// ----------
/// nrows : int
///     Ambient dimension ``n`` of the approximated square operator.
/// rank : int
///     Approximation rank ``k``.
/// eigenvalues : DeviceVec
///     GPU-resident vector of length ``k`` holding the top approximate
///     eigenvalues in descending order.
/// eigenvalues_host : list[float]
///     Host copy of the top ``k`` approximate eigenvalues in ``float64``.
/// eigenvectors : DenseMatrix
///     GPU-resident ``n × k`` matrix ``U`` of orthonormal approximate
///     eigenvectors.
/// tail_eigenvalue : float
///     Smallest retained approximate eigenvalue ``λ_k`` (or oversampled tail
///     estimate) used to set the complementary spectrum in Nyström
///     preconditioning.
/// shift_used : float
///     Numerical stabilization shift ``ν`` added during the Cholesky step of
///     the shifted Nyström factorization.
#[pyclass(name = "NystromResult")]
pub struct PyNystromResult {
    ctx: PyContext,
    dtype: Dtype,
    inner: NystromInner,
}

#[pymethods]
impl PyNystromResult {
    /// Ambient operator dimension `n`.
    #[getter]
    fn nrows(&self) -> usize {
        match &self.inner {
            NystromInner::F32(a) => a.nrows(),
            NystromInner::F64(a) => a.nrows(),
        }
    }

    /// Approximation rank `k`.
    #[getter]
    fn rank(&self) -> usize {
        match &self.inner {
            NystromInner::F32(a) => a.rank(),
            NystromInner::F64(a) => a.rank(),
        }
    }

    /// GPU-resident `DeviceVec` of the top `k` approximate eigenvalues (descending).
    #[getter]
    fn eigenvalues(&self) -> PyResult<PyDeviceVec> {
        let client = self.ctx.handle.client();
        let inner = match &self.inner {
            NystromInner::F32(a) => VecInner::F32(a.eigenvalues.clone_device(client)),
            NystromInner::F64(a) => VecInner::F64(a.eigenvalues.clone_device(client)),
        };
        Ok(PyDeviceVec {
            ctx: self.ctx.clone(),
            inner,
        })
    }

    /// Host list of the top `k` approximate eigenvalues in `float64`.
    #[getter]
    fn eigenvalues_host(&self) -> Vec<f64> {
        match &self.inner {
            NystromInner::F32(a) => a.eigenvalues_host.clone(),
            NystromInner::F64(a) => a.eigenvalues_host.clone(),
        }
    }

    /// GPU-resident `DenseMatrix` (`n x k`) of orthonormal approximate eigenvectors `U`.
    #[getter]
    fn eigenvectors(&self) -> PyResult<PyDenseMatrix> {
        let client = self.ctx.handle.client();
        let inner = match &self.inner {
            NystromInner::F32(a) => DenseInner::F32(a.eigenvectors.clone_device(client)),
            NystromInner::F64(a) => DenseInner::F64(a.eigenvectors.clone_device(client)),
        };
        Ok(PyDenseMatrix {
            ctx: self.ctx.clone(),
            inner,
        })
    }

    /// Tail eigenvalue used for Frangella–Tropp–Udell preconditioning.
    #[getter]
    fn tail_eigenvalue(&self) -> f64 {
        match &self.inner {
            NystromInner::F32(a) => a.tail_eigenvalue,
            NystromInner::F64(a) => a.tail_eigenvalue,
        }
    }

    /// Stabilization shift `nu` used during factorization.
    #[getter]
    fn shift_used(&self) -> f64 {
        match &self.inner {
            NystromInner::F32(a) => a.shift_used,
            NystromInner::F64(a) => a.shift_used,
        }
    }

    /// Estimate the effective dimension (degrees of freedom) ``d_eff(μ)``.
    ///
    /// Evaluates ``d_eff(μ) = ∑_{i=1}^k λ_i / (λ_i + μ)`` from the top ``k``
    /// approximate eigenvalues of ``A``. Useful for diagnosing whether the
    /// sketch rank ``k`` is large enough to achieve rapid Nyström-PCG
    /// convergence (Frangella, Tropp & Udell 2023 show near-constant iteration
    /// counts once ``k ≳ d_eff(μ)``).
    ///
    /// Parameters
    /// ----------
    /// mu : float
    ///     Non-negative Tikhonov / ridge regularization shift ``μ``.
    ///
    /// Returns
    /// -------
    /// float
    ///     Estimated effective dimension ``d_eff(μ) ∈ [0, k]``.
    ///
    /// References
    /// ----------
    /// Frangella, Z., Tropp, J. A., & Udell, M. (2023). "Randomized Nyström
    /// preconditioning." *SIAM Journal on Matrix Analysis and Applications*,
    /// 44(2), 718–752.
    fn effective_dimension(&self, mu: f64) -> f64 {
        match &self.inner {
            NystromInner::F32(a) => a.effective_dimension(mu),
            NystromInner::F64(a) => a.effective_dimension(mu),
        }
    }

    /// Apply the low-rank Nyström surrogate to a GPU vector: ``y = Â x``.
    ///
    /// Computes ``y = U @ (diag(eigenvalues) @ (Uᵀ @ x))`` in ``O(n k)``
    /// operations on the GPU without forming the dense ``n × n`` matrix.
    ///
    /// Parameters
    /// ----------
    /// x : DeviceVec
    ///     Input GPU vector of length ``nrows`` matching this result's backend
    ///     and dtype.
    ///
    /// Returns
    /// -------
    /// DeviceVec
    ///     Output GPU vector of length ``nrows``.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If `x` has a mismatched backend or dtype.
    /// RuntimeError
    ///     If ``len(x) != nrows`` or GPU execution fails.
    fn apply(&self, x: &PyDeviceVec) -> PyResult<PyDeviceVec> {
        self.ctx.handle.check_same_backend(&x.ctx.handle)?;
        let client = self.ctx.handle.client();
        let n = self.nrows();
        let inner = match (&self.inner, &x.inner) {
            (NystromInner::F32(a), VecInner::F32(xv)) => {
                let mut y = DeviceVec::<f32>::zeros(client, n);
                a.apply(client, xv, &mut y).map_err(map_err)?;
                VecInner::F32(y)
            }
            (NystromInner::F64(a), VecInner::F64(xv)) => {
                let mut y = DeviceVec::<f64>::zeros(client, n);
                a.apply(client, xv, &mut y).map_err(map_err)?;
                VecInner::F64(y)
            }
            _ => {
                return Err(PyTypeError::new_err(
                    "backend or dtype mismatch in NystromResult.apply",
                ));
            }
        };
        Ok(PyDeviceVec {
            ctx: self.ctx.clone(),
            inner,
        })
    }

    /// Materialize the dense ``n × n`` Nyström approximation on GPU.
    ///
    /// Computes ``Â = U @ diag(eigenvalues) @ Uᵀ`` as a GPU `DenseMatrix`.
    /// Intended for moderate ``n`` or verification; for large ``n``, prefer
    /// `apply` or `to_preconditioner`.
    ///
    /// Returns
    /// -------
    /// DenseMatrix
    ///     Symmetric positive semi-definite GPU matrix of shape
    ///     ``(nrows, nrows)`` with the same backend and dtype.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If GPU allocation or GEMM fails.
    fn reconstruct_dense(&self) -> PyResult<PyDenseMatrix> {
        let client = self.ctx.handle.client();
        let inner = match &self.inner {
            NystromInner::F32(a) => DenseInner::F32(a.reconstruct_dense(client).map_err(map_err)?),
            NystromInner::F64(a) => DenseInner::F64(a.reconstruct_dense(client).map_err(map_err)?),
        };
        Ok(PyDenseMatrix {
            ctx: self.ctx.clone(),
            inner,
        })
    }

    /// Build a GPU Nyström `Preconditioner` for ``(A + μ I) x = b`` without re-sketching.
    ///
    /// Constructs the Frangella–Tropp–Udell randomized Nyström preconditioner
    /// ``P⁻¹ = (λ_k + μ) U (Λ + μ I)⁻¹ Uᵀ + (I - U Uᵀ)`` directly from this
    /// cached approximation. Especially useful when sweeping over multiple
    /// regularization values ``μ`` (e.g., cross-validation in kernel ridge
    /// regression or interior-point Newton steps) while reusing a single
    /// randomized sketch of ``A``.
    ///
    /// Parameters
    /// ----------
    /// mu : float, default=0.0
    ///     Non-negative regularization shift ``μ`` for ``(A + μ I)``.
    ///
    /// Returns
    /// -------
    /// Preconditioner
    ///     GPU preconditioner compatible with `pcg_solve` and other Krylov
    ///     solvers on the same backend and dtype.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If `mu` is invalid (e.g., negative or leads to a singular
    ///     preconditioner) or GPU construction fails.
    ///
    /// References
    /// ----------
    /// Frangella, Z., Tropp, J. A., & Udell, M. (2023). "Randomized Nyström
    /// preconditioning." *SIAM Journal on Matrix Analysis and Applications*,
    /// 44(2), 718–752.
    #[pyo3(signature = (mu=0.0))]
    fn to_preconditioner(&self, mu: f64) -> PyResult<PyPreconditioner> {
        let n = self.nrows();
        let client = self.ctx.handle.client();
        let inner = match &self.inner {
            NystromInner::F32(a) => {
                let cloned = NystromApprox {
                    eigenvalues: a.eigenvalues.clone_device(client),
                    eigenvalues_host: a.eigenvalues_host.clone(),
                    eigenvectors: a.eigenvectors.clone_device(client),
                    tail_eigenvalue: a.tail_eigenvalue,
                    shift_used: a.shift_used,
                };
                PrecondInner::F32(Box::new(
                    NystromPreconditioner::from_approx(client, cloned, mu).map_err(map_err)?,
                ))
            }
            NystromInner::F64(a) => {
                let cloned = NystromApprox {
                    eigenvalues: a.eigenvalues.clone_device(client),
                    eigenvalues_host: a.eigenvalues_host.clone(),
                    eigenvectors: a.eigenvectors.clone_device(client),
                    tail_eigenvalue: a.tail_eigenvalue,
                    shift_used: a.shift_used,
                };
                PrecondInner::F64(Box::new(
                    NystromPreconditioner::from_approx(client, cloned, mu).map_err(map_err)?,
                ))
            }
        };
        Ok(PyPreconditioner::from_parts(
            self.ctx.clone(),
            n,
            self.dtype,
            "nystrom",
            inner,
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "NystromResult(nrows={}, rank={}, tail_eigenvalue={:.3e}, shift_used={:.3e}, dtype='{}')",
            self.nrows(),
            self.rank(),
            self.tail_eigenvalue(),
            self.shift_used(),
            self.dtype.as_str()
        )
    }
}

// ============================================================================
// Top-Level Functions: `nystrom_approx` and `nystrom_pcg`
// ============================================================================

/// Compute a shifted/truncated GPU Randomized Nyström approximation ``A ≈ U Λ Uᵀ``.
///
/// Forms a stabilized Nyström surrogate of an ``n × n`` symmetric positive
/// semi-definite (SPSD) linear operator ``A`` using a single randomized sketch
/// ``Y = A Ω`` (Tropp et al. 2017): applies a small stabilization shift ``ν``
/// to ``Ωᵀ Y``, computes its Cholesky factor, and extracts the top ``rank``
/// approximate eigenpairs via GPU SVD/eigendecomposition.
///
/// Commonly used for scalable kernel methods, Gaussian processes, spectral
/// analysis, effective-dimension estimation, and building reusable Nyström
/// preconditioners (`NystromResult.to_preconditioner`).
///
/// Parameters
/// ----------
/// a : CsrMatrix or DenseMatrix or callable
///     Square ``n × n`` SPSD operator. May be a GPU `CsrMatrix`, a GPU
///     `DenseMatrix`, or a matrix-free Python callable
///     ``matvec(x: DeviceVec) -> DeviceVec | ndarray`` (in which case `ctx`
///     and `dim` must be provided).
/// rank : int, default=16
///     Target truncation rank ``k``.
/// oversampling : int, default=0
///     Extra sketch columns ``p >= 0`` (total sketch width ``l = rank + p``)
///     to improve spectral accuracy and estimate the tail eigenvalue.
/// shift : float, optional
///     Explicit Cholesky stabilization shift ``ν >= 0``. If ``None``, chosen
///     automatically proportional to ``ε_mach · ‖Y‖_F``.
/// power_iters : int, default=0
///     Number of subspace power iterations applied to sharpen the sketch for
///     slowly decaying spectra.
/// sketch : str, default='gaussian'
///     Random test-matrix distribution: ``'gaussian'`` (alias ``'gauss'``) or
///     ``'srht'`` (alias ``'hadamard'``; Subsampled Randomized Hadamard
///     Transform).
/// seed : int, optional
///     Optional 64-bit RNG seed for reproducible sketch generation.
/// ctx : Context, optional
///     GPU execution context. Required when `a` is a matrix-free callable;
///     ignored for `CsrMatrix` and `DenseMatrix`.
/// dim : int, optional
///     Operator dimension ``n``. Required when `a` is a matrix-free callable;
///     ignored for `CsrMatrix` and `DenseMatrix`.
/// dtype : str, default='float64'
///     Scalar dtype (``'float32'``/``'f32'`` or ``'float64'``/``'f64'``) used
///     when `a` is a matrix-free callable.
///
/// Returns
/// -------
/// NystromResult
///     GPU-resident truncated eigendecomposition ``U Λ Uᵀ`` and metadata.
///
/// Raises
/// ------
/// ValueError
///     If `sketch` or `dtype` is invalid, or if `a` is callable without `ctx`
///     or `dim`.
/// TypeError
///     If `a` is not a `CsrMatrix`, `DenseMatrix`, or callable.
/// RuntimeError
///     If `dtype='float64'` is requested on a backend without FP64 support, or
///     if the operator is non-square / GPU factorization fails.
///
/// References
/// ----------
/// Tropp, J. A., Yurtsever, A., Udell, M., & Cevher, V. (2017). "Fixed-rank
/// approximation of a positive-semidefinite matrix from streaming data."
/// *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
///
/// Frangella, Z., Tropp, J. A., & Udell, M. (2023). "Randomized Nyström
/// preconditioning." *SIAM Journal on Matrix Analysis and Applications*,
/// 44(2), 718–752.
#[pyfunction]
#[pyo3(signature = (
    a,
    rank=16,
    oversampling=0,
    shift=None,
    power_iters=0,
    sketch="gaussian",
    seed=None,
    ctx=None,
    dim=None,
    dtype="float64"
))]
#[allow(clippy::too_many_arguments)]
fn nystrom_approx(
    a: &Bound<'_, PyAny>,
    rank: usize,
    oversampling: usize,
    shift: Option<f64>,
    power_iters: usize,
    sketch: &str,
    seed: Option<u64>,
    ctx: Option<&PyContext>,
    dim: Option<usize>,
    dtype: &str,
) -> PyResult<PyNystromResult> {
    let cfg = build_nystrom_config(rank, oversampling, shift, power_iters, sketch, seed)?;

    if let Ok(csr) = a.extract::<PyRef<'_, PyCsrMatrix>>() {
        let (_, _, _, dt) = csr.shape_nnz();
        let client = csr.ctx.handle.client();
        let inner = match &csr.inner {
            CsrInner::F32(m) => {
                NystromInner::F32(nystrom_approx_csr(client, m, cfg).map_err(map_err)?)
            }
            CsrInner::F64(m) => {
                NystromInner::F64(nystrom_approx_csr(client, m, cfg).map_err(map_err)?)
            }
        };
        return Ok(PyNystromResult {
            ctx: csr.ctx.clone(),
            dtype: dt,
            inner,
        });
    }

    if let Ok(dense) = a.extract::<PyRef<'_, PyDenseMatrix>>() {
        let dt = dense.dtype_enum();
        let client = dense.ctx.handle.client();
        let inner = match &dense.inner {
            DenseInner::F32(m) => {
                NystromInner::F32(nystrom_approx_dense(client, m, cfg).map_err(map_err)?)
            }
            DenseInner::F64(m) => {
                NystromInner::F64(nystrom_approx_dense(client, m, cfg).map_err(map_err)?)
            }
        };
        return Ok(PyNystromResult {
            ctx: dense.ctx.clone(),
            dtype: dt,
            inner,
        });
    }

    if a.is_callable() {
        let ctx = ctx.ok_or_else(|| {
            PyValueError::new_err("ctx must be provided when `a` is a matrix-free callable")
        })?;
        let dim = dim.ok_or_else(|| {
            PyValueError::new_err("dim must be provided when `a` is a matrix-free callable")
        })?;
        let dt = Dtype::parse(dtype)?;
        if dt == Dtype::F64 {
            ctx.handle.require_f64()?;
        }
        let client = ctx.handle.client();
        let op = PyCallbackLinearOp {
            ctx: ctx.clone(),
            dim,
            matvec: a.clone().unbind(),
        };
        let inner = match dt {
            Dtype::F32 => {
                NystromInner::F32(core_nystrom_approx::<f32, _>(client, &op, cfg).map_err(map_err)?)
            }
            Dtype::F64 => {
                NystromInner::F64(core_nystrom_approx::<f64, _>(client, &op, cfg).map_err(map_err)?)
            }
        };
        return Ok(PyNystromResult {
            ctx: ctx.clone(),
            dtype: dt,
            inner,
        });
    }

    Err(PyTypeError::new_err(
        "nystrom_approx expects a CsrMatrix, DenseMatrix, or callable matvec",
    ))
}

/// Build a `Preconditioner` using Frangella–Tropp–Udell Nyström preconditioning.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_nystrom_precond(
    a: &Bound<'_, PyAny>,
    mu: f64,
    rank: usize,
    oversampling: usize,
    shift: Option<f64>,
    power_iters: usize,
    sketch: &str,
    seed: Option<u64>,
) -> PyResult<PyPreconditioner> {
    let cfg = build_nystrom_config(rank, oversampling, shift, power_iters, sketch, seed)?;

    if let Ok(csr) = a.extract::<PyRef<'_, PyCsrMatrix>>() {
        let (n, _, _, dt) = csr.shape_nnz();
        let client = csr.ctx.handle.client();
        let inner = match &csr.inner {
            CsrInner::F32(m) => PrecondInner::F32(Box::new(
                NystromPreconditioner::from_csr(client, m, mu, cfg).map_err(map_err)?,
            )),
            CsrInner::F64(m) => PrecondInner::F64(Box::new(
                NystromPreconditioner::from_csr(client, m, mu, cfg).map_err(map_err)?,
            )),
        };
        return Ok(PyPreconditioner::from_parts(
            csr.ctx.clone(),
            n,
            dt,
            "nystrom",
            inner,
        ));
    }

    if let Ok(dense) = a.extract::<PyRef<'_, PyDenseMatrix>>() {
        let (n, _) = dense.shape_tuple();
        let dt = dense.dtype_enum();
        let client = dense.ctx.handle.client();
        let inner = match &dense.inner {
            DenseInner::F32(m) => PrecondInner::F32(Box::new(
                NystromPreconditioner::from_dense(client, m, mu, cfg).map_err(map_err)?,
            )),
            DenseInner::F64(m) => PrecondInner::F64(Box::new(
                NystromPreconditioner::from_dense(client, m, mu, cfg).map_err(map_err)?,
            )),
        };
        return Ok(PyPreconditioner::from_parts(
            dense.ctx.clone(),
            n,
            dt,
            "nystrom",
            inner,
        ));
    }

    Err(PyTypeError::new_err(
        "Preconditioner.nystrom expects a CsrMatrix or DenseMatrix (or call nystrom_approx(...).to_preconditioner(mu) for matrix-free callables)",
    ))
}

/// Solve ``(A + μ I) x = b`` on GPU using Frangella–Tropp–Udell Nyström-PCG.
///
/// Builds a randomized Nyström preconditioner for the symmetric positive
/// semi-definite operator ``A`` (plus regularization shift ``μ >= 0``) and
/// solves ``(A + μ I) x = b`` via Preconditioned Conjugate Gradient on the
/// GPU. Achieves near-constant PCG iteration counts independent of condition
/// number whenever ``rank ≳ d_eff(μ)`` (Frangella, Tropp & Udell 2023).
///
/// Commonly used for large-scale kernel ridge regression, Gaussian process
/// inference, regularized graph Laplacian systems, and ill-conditioned Tikhonov
/// normal equations.
///
/// Parameters
/// ----------
/// a : CsrMatrix or DenseMatrix
///     Square ``n × n`` symmetric positive semi-definite GPU matrix.
/// b : DeviceVec
///     Right-hand side GPU vector of length ``n`` matching `a`'s backend and
///     dtype.
/// mu : float, default=0.0
///     Non-negative Tikhonov / ridge regularization shift ``μ`` added to the
///     diagonal of ``A`` (forming ``A + μ I``).
/// rank : int, default=16
///     Nyström approximation rank ``k``.
/// oversampling : int, default=0
///     Extra sketch columns ``p >= 0`` beyond `rank`.
/// shift : float, optional
///     Explicit stabilization shift ``ν`` for the Nyström Cholesky step; if
///     ``None``, chosen automatically.
/// power_iters : int, default=0
///     Number of subspace power iterations for sharpening the Nyström sketch.
/// sketch : str, default='gaussian'
///     Random sketch distribution: ``'gaussian'`` (alias ``'gauss'``) or
///     ``'srht'`` (alias ``'hadamard'``).
/// seed : int, optional
///     Optional 64-bit RNG seed for reproducible sketching.
/// tol : float, default=1e-8
///     Relative residual stopping tolerance ``rtol`` for PCG.
/// max_iters : int, default=1000
///     Maximum number of PCG iterations.
///
/// Returns
/// -------
/// tuple[DeviceVec, SolveReport]
///     Solution vector ``x`` on GPU (same backend and dtype as `a`) and
///     convergence diagnostics `SolveReport`.
///
/// Raises
/// ------
/// ValueError
///     If `sketch` is invalid.
/// TypeError
///     If `a` is not a `CsrMatrix` or `DenseMatrix`, or if `a` and `b` have
///     mismatched GPU backends or dtypes.
/// RuntimeError
///     If `a` is non-square, `len(b) != n`, `mu < 0`, or GPU execution fails.
///
/// References
/// ----------
/// Frangella, Z., Tropp, J. A., & Udell, M. (2023). "Randomized Nyström
/// preconditioning." *SIAM Journal on Matrix Analysis and Applications*,
/// 44(2), 718–752.
///
/// Tropp, J. A., Yurtsever, A., Udell, M., & Cevher, V. (2017). "Fixed-rank
/// approximation of a positive-semidefinite matrix from streaming data."
/// *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
#[pyfunction]
#[pyo3(signature = (
    a,
    b,
    mu=0.0,
    rank=16,
    oversampling=0,
    shift=None,
    power_iters=0,
    sketch="gaussian",
    seed=None,
    tol=1e-8,
    max_iters=1000
))]
#[allow(clippy::too_many_arguments)]
fn nystrom_pcg(
    a: &Bound<'_, PyAny>,
    b: &PyDeviceVec,
    mu: f64,
    rank: usize,
    oversampling: usize,
    shift: Option<f64>,
    power_iters: usize,
    sketch: &str,
    seed: Option<u64>,
    tol: f64,
    max_iters: usize,
) -> PyResult<(PyDeviceVec, PySolveReport)> {
    let nys_cfg = build_nystrom_config(rank, oversampling, shift, power_iters, sketch, seed)?;
    let pcg_cfg = IterativeConfig {
        rtol: tol,
        max_iters,
        ..Default::default()
    };

    if let Ok(csr) = a.extract::<PyRef<'_, PyCsrMatrix>>() {
        csr.ctx.handle.check_same_backend(&b.ctx.handle)?;
        let client = csr.ctx.handle.client();
        let (x_inner, rep) = match (&csr.inner, &b.inner) {
            (CsrInner::F32(am), VecInner::F32(bv)) => {
                let mut x = DeviceVec::<f32>::zeros(client, am.nrows());
                let rep = nystrom_pcg_solve(client, am, mu, bv, &mut x, nys_cfg, &pcg_cfg)
                    .map_err(map_err)?;
                (VecInner::F32(x), rep)
            }
            (CsrInner::F64(am), VecInner::F64(bv)) => {
                let mut x = DeviceVec::<f64>::zeros(client, am.nrows());
                let rep = nystrom_pcg_solve(client, am, mu, bv, &mut x, nys_cfg, &pcg_cfg)
                    .map_err(map_err)?;
                (VecInner::F64(x), rep)
            }
            _ => {
                return Err(PyTypeError::new_err(
                    "backend or dtype mismatch between `a` and `b` in nystrom_pcg",
                ));
            }
        };
        return Ok((
            PyDeviceVec {
                ctx: csr.ctx.clone(),
                inner: x_inner,
            },
            PySolveReport::from(rep),
        ));
    }

    if let Ok(dense) = a.extract::<PyRef<'_, PyDenseMatrix>>() {
        dense.ctx.handle.check_same_backend(&b.ctx.handle)?;
        let client = dense.ctx.handle.client();
        let (x_inner, rep) = match (&dense.inner, &b.inner) {
            (DenseInner::F32(am), VecInner::F32(bv)) => {
                let mut x = DeviceVec::<f32>::zeros(client, am.nrows());
                let rep = nystrom_pcg_solve(client, am, mu, bv, &mut x, nys_cfg, &pcg_cfg)
                    .map_err(map_err)?;
                (VecInner::F32(x), rep)
            }
            (DenseInner::F64(am), VecInner::F64(bv)) => {
                let mut x = DeviceVec::<f64>::zeros(client, am.nrows());
                let rep = nystrom_pcg_solve(client, am, mu, bv, &mut x, nys_cfg, &pcg_cfg)
                    .map_err(map_err)?;
                (VecInner::F64(x), rep)
            }
            _ => {
                return Err(PyTypeError::new_err(
                    "backend or dtype mismatch between `a` and `b` in nystrom_pcg",
                ));
            }
        };
        return Ok((
            PyDeviceVec {
                ctx: dense.ctx.clone(),
                inner: x_inner,
            },
            PySolveReport::from(rep),
        ));
    }

    Err(PyTypeError::new_err(
        "nystrom_pcg expects a CsrMatrix or DenseMatrix",
    ))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNystromResult>()?;
    m.add_function(wrap_pyfunction!(nystrom_approx, m)?)?;
    m.add_function(wrap_pyfunction!(nystrom_pcg, m)?)?;
    Ok(())
}
